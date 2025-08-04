"""
main.py – FastAPI service that
• ingests recent agent-run data from ClickHouse,
• lets an OpenAI model grade the run and conversation flow,
• stores the results back in ClickHouse,
• exposes endpoints for manual triggering and read-back.

A single file, ready to be copied into the post-eval-service image.
"""

# ──────────────────────────────────────────────────────────────────────────────
#  Standard library
# ──────────────────────────────────────────────────────────────────────────────
import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, List

# ──────────────────────────────────────────────────────────────────────────────
#  Third-party
# ──────────────────────────────────────────────────────────────────────────────
import clickhouse_connect
from fastapi import BackgroundTasks, FastAPI
from openai import OpenAI, OpenAIError, RateLimitError
from pydantic import BaseModel
import schedule
import uvicorn

# ──────────────────────────────────────────────────────────────────────────────
#  Logging
# ──────────────────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    format="%(levelname)s | %(asctime)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=LOG_LEVEL,
)
logger = logging.getLogger("evaluator")

# ──────────────────────────────────────────────────────────────────────────────
#  FastAPI app
# ──────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Agent Quality Evaluator", version="1.0.0")


# ──────────────────────────────────────────────────────────────────────────────
#  Pydantic model for in-memory use
# ──────────────────────────────────────────────────────────────────────────────
class EvaluationResult(BaseModel):
    evaluation_id: str
    agent_run_id: str
    evaluation_type: str
    quality_score: float
    quality_grade: str
    detailed_feedback: str
    suggestions: str


# ──────────────────────────────────────────────────────────────────────────────
#  Core evaluator
# ──────────────────────────────────────────────────────────────────────────────
class QualityEvaluator:
    """
    One singleton per process.
    Initialised lazily *after* env-vars are present (inside the container).
    """

    # ──────────────────────────────────────────────────────────────────────
    #  Init
    # ──────────────────────────────────────────────────────────────────────
    def __init__(self) -> None:
        # ---------- ClickHouse ----------
        self.ch_client = clickhouse_connect.get_client(
            host=os.getenv("CLICKHOUSE_HOST", "localhost"),
            port=int(os.getenv("CLICKHOUSE_PORT", "8123")),
            username=os.getenv("CLICKHOUSE_USER", "default"),
            password=os.getenv("CLICKHOUSE_PASSWORD", "admin"),
            database=os.getenv("CLICKHOUSE_DATABASE", "default"),
        )
        logger.info("Connected to ClickHouse at %s:%s",
                    os.getenv("CLICKHOUSE_HOST", "localhost"),
                    os.getenv("CLICKHOUSE_PORT", "8123"))

        # ---------- OpenAI ----------
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.critical("OPENAI_API_KEY not set – aborting start-up")
            raise RuntimeError("OPENAI_API_KEY env-var missing")

        # Small log snippet, but never print full key
        logger.info("Using OpenAI key starting with %s…", api_key[:8])
        self.openai_client = OpenAI(api_key=api_key)
        logger.info("OpenAI client initialised")

        # ---------- DB bootstrap ----------
        self._ensure_tables()

    # ──────────────────────────────────────────────────────────────────────
    #  ClickHouse DDL
    # ──────────────────────────────────────────────────────────────────────
    def _ensure_tables(self) -> None:
        ddl = """
        CREATE TABLE IF NOT EXISTS agent_quality_evaluations
        (
            evaluation_id        String,
            agent_run_id         String,
            evaluation_type      Enum('run_quality','task_quality',
                                      'message_quality','conversation_flow'),
            evaluation_timestamp DateTime,
            quality_score        Float32,
            quality_grade        Enum('excellent','good','fair','poor'),
            evaluation_criteria  String,
            detailed_feedback    String,
            suggestions          String,
            metadata             String
        ) ENGINE = MergeTree()
        ORDER BY (evaluation_timestamp, agent_run_id)
        """
        self.ch_client.command(ddl)
        logger.info("Checked/created agent_quality_evaluations table")

    # ──────────────────────────────────────────────────────────────────────
    #  Data-fetch helpers
    # ──────────────────────────────────────────────────────────────────────
    def fetch_recent_agent_runs(self, hours_back: int = 24) -> List[Dict]:
        sql = """
        SELECT  agent_run_id, objective, start_time, end_time, state,
                execution_time_sec, agent, team, usecase
        FROM    agent_runs
        WHERE   start_time >= now() - INTERVAL {hours_back:UInt32} HOUR
          AND   agent_run_id NOT IN
                (
                    SELECT DISTINCT agent_run_id
                    FROM   agent_quality_evaluations
                    WHERE  evaluation_timestamp >= now()
                           - INTERVAL {hours_back:UInt32} HOUR
                )
        ORDER BY start_time DESC
        """
        res = self.ch_client.query(sql, {"hours_back": hours_back})
        return [dict(zip(res.column_names, r)) for r in res.result_set]

    def fetch_run_tasks(self, run_id: str) -> List[Dict]:
        sql = """
        SELECT  sys_id, description, type, start_time, end_time, status,
                `order`, parent, metadata, output
        FROM    agent_tasks
        WHERE   agent_run_id = {id:String}
        ORDER BY `order`
        """
        res = self.ch_client.query(sql, {"id": run_id})
        return [dict(zip(res.column_names, r)) for r in res.result_set]

    def fetch_run_messages(self, run_id: str) -> List[Dict]:
        sql = """
        SELECT  sys_id, role, name, message, message_sequence,
                user_message, timestamp
        FROM    agent_messages
        WHERE   agent_run_id = {id:String}
        ORDER BY message_sequence
        """
        res = self.ch_client.query(sql, {"id": run_id})
        return [dict(zip(res.column_names, r)) for r in res.result_set]

    # ──────────────────────────────────────────────────────────────────────
    #  OpenAI helper – always returns a dict, never raises
    # ──────────────────────────────────────────────────────────────────────
    def _call_openai(self, prompt: str) -> Dict:
        logger.debug("Calling OpenAI – prompt tokens ≈ %s", len(prompt) // 4)

        try:
            resp = self.openai_client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"),
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert AI agent evaluator. "
                            "Return JSON with keys score, grade, "
                            "feedback, suggestions."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                max_tokens=1_500,
                temperature=0.1,
            )
            content = resp.choices[0].message.content

        # Any quota / abuse / transient failure ends up here
        except (RateLimitError, OpenAIError) as exc:
            logger.warning("OpenAI call failed (%s) – using fallback", exc)
            content = json.dumps(
                {
                    "score": 0.0,
                    "grade": "poor",
                    "feedback": "LLM error",
                    "suggestions": "Retry later",
                }
            )

        # Parse JSON or fall back to free-text
        try:
            parsed = json.loads(content)
        except Exception:
            parsed = {
                "score": 0.0,
                "grade": "poor",
                "feedback": content,
                "suggestions": "",
            }

        # Normalise values
        parsed["score"] = float(max(0, min(1, parsed.get("score", 0))))
        parsed["grade"] = str(parsed.get("grade", "poor")).lower()
        if parsed["grade"] not in ("excellent", "good", "fair", "poor"):
            parsed["grade"] = "fair"

        return parsed

    # ──────────────────────────────────────────────────────────────────────
    #  Evaluation logic
    # ──────────────────────────────────────────────────────────────────────
    def _evaluate_run(
        self, run: Dict, tasks: List[Dict], msgs: List[Dict]
    ) -> EvaluationResult:
        completed = sum(
            1 for t in tasks if str(t.get("status", "")).lower() in ("success", "completed")
        )
        total = len(tasks)

        prompt = f"""
        OBJECTIVE: {run.get('objective')}
        EXECUTION TIME (s): {run.get('execution_time_sec')}
        SUCCEEDED TASKS: {completed}/{total}

        Provide JSON with keys:
          score (0-1), grade (excellent/good/fair/poor),
          feedback, suggestions.
        """

        res = self._call_openai(prompt)

        return EvaluationResult(
            evaluation_id=str(uuid.uuid4()),
            agent_run_id=run["agent_run_id"],
            evaluation_type="run_quality",
            quality_score=res["score"],
            quality_grade=res["grade"],
            detailed_feedback=res["feedback"],
            suggestions=res["suggestions"],
        )

    def _evaluate_conversation(self, run_id: str, msgs: List[Dict]) -> EvaluationResult:
        if not msgs:  # trivial fallback
            return EvaluationResult(
                evaluation_id=str(uuid.uuid4()),
                agent_run_id=run_id,
                evaluation_type="conversation_flow",
                quality_score=0.0,
                quality_grade="poor",
                detailed_feedback="No messages present",
                suggestions="Ensure messages are logged",
            )

        prompt = (
            f"There are {len(msgs)} messages in this run. "
            "Assess the overall conversation flow and coherence."
        )
        res = self._call_openai(prompt)

        return EvaluationResult(
            evaluation_id=str(uuid.uuid4()),
            agent_run_id=run_id,
            evaluation_type="conversation_flow",
            quality_score=res["score"],
            quality_grade=res["grade"],
            detailed_feedback=res["feedback"],
            suggestions=res["suggestions"],
        )

    # ──────────────────────────────────────────────────────────────────────
    #  Persistence helper
    # ──────────────────────────────────────────────────────────────────────
    def _save(self, ev: EvaluationResult) -> None:
        row = [
            ev.evaluation_id,
            ev.agent_run_id,
            ev.evaluation_type,
            datetime.now(timezone.utc),
            ev.quality_score,
            ev.quality_grade,
            "automated_llm_evaluation",
            ev.detailed_feedback,
            ev.suggestions,
            json.dumps(
                {"model": os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")}
            ),
        ]
        self.ch_client.insert("agent_quality_evaluations", [row])
        logger.debug(
            "Inserted evaluation row %s (%.2f, %s)",
            ev.evaluation_id,
            ev.quality_score,
            ev.quality_grade,
        )

    # ──────────────────────────────────────────────────────────────────────
    #  Main orchestration API
    # ──────────────────────────────────────────────────────────────────────
    def run_evaluations(self, *, verbose: bool = True) -> None:
        start = time.perf_counter()
        logger.info("⏩ evaluation pass STARTED")

        runs = self.fetch_recent_agent_runs(720)
        logger.info("Found %s candidate runs", len(runs))

        for run in runs:
            run_id = run["agent_run_id"]
            try:
                tasks = self.fetch_run_tasks(run_id)
                msgs = self.fetch_run_messages(run_id)

                ev_run = self._evaluate_run(run, tasks, msgs)
                self._save(ev_run)

                ev_conv = self._evaluate_conversation(run_id, msgs)
                self._save(ev_conv)

                if verbose:
                    logger.info(
                        "✓ %s | score %.2f | grade %s",
                        run_id,
                        ev_run.quality_score,
                        ev_run.quality_grade,
                    )
            except Exception as exc:
                logger.exception("Run %s failed: %s", run_id, exc)

        logger.info(
            "✅ evaluation pass FINISHED | elapsed %.1fs",
            time.perf_counter() - start,
        )


# ──────────────────────────────────────────────────────────────────────────────
#  Global singleton
# ──────────────────────────────────────────────────────────────────────────────
evaluator = QualityEvaluator()

# ──────────────────────────────────────────────────────────────────────────────
#  Background scheduler – one pass every hour
# ──────────────────────────────────────────────────────────────────────────────
def _scheduler_loop() -> None:
    schedule.every(1).hours.do(evaluator.run_evaluations)
    while True:
        schedule.run_pending()
        time.sleep(60)


threading.Thread(target=_scheduler_loop, daemon=True).start()

# ──────────────────────────────────────────────────────────────────────────────
#  FastAPI routes
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/health")
async def health() -> Dict:
    return {"status": "ok", "time": datetime.utcnow().isoformat()}


@app.post("/evaluate/manual")
async def manual_evaluation(background_tasks: BackgroundTasks):
    logger.info("HTTP POST /evaluate/manual received – scheduling background task")

    def _run_evaluations_with_logs():
        start = time.perf_counter()
        logger.info("⏩ manual evaluation STARTED")
        try:
            evaluator.run_evaluations()
            logger.info(
                "✅ manual evaluation FINISHED | elapsed %.1fs",
                time.perf_counter() - start,
            )
        except Exception as e:
            logger.exception("❌ manual evaluation CRASHED: %s", e)

    background_tasks.add_task(_run_evaluations_with_logs)
    return {"message": "manual evaluation triggered"}


@app.get("/evaluations/{run_id}")
async def evaluations(run_id: str):
    sql = """
    SELECT *
    FROM   agent_quality_evaluations
    WHERE  agent_run_id = {id:String}
    ORDER BY evaluation_timestamp DESC
    """
    res = evaluator.ch_client.query(sql, {"id": run_id})
    return [dict(zip(res.column_names, r)) for r in res.result_set]


@app.get("/evaluations/recent/{hours}")
async def recent(hours: int = 24):
    sql = """
    SELECT *
    FROM   agent_quality_evaluations
    WHERE  evaluation_timestamp >= now() - INTERVAL {h:UInt32} HOUR
    ORDER BY evaluation_timestamp DESC
    """
    res = evaluator.ch_client.query(sql, {"h": hours})
    return [dict(zip(res.column_names, r)) for r in res.result_set]


@app.get("/debug/data-check")
async def debug():
    runs_total = evaluator.ch_client.query(
        "SELECT count() FROM agent_runs"
    ).result_set[0][0]
    evals_total = evaluator.ch_client.query(
        "SELECT count() FROM agent_quality_evaluations"
    ).result_set[0][0]
    return {"runs": runs_total, "evaluations": evals_total}


# ──────────────────────────────────────────────────────────────────────────────
#  Entry-point when run via “python main.py”
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
