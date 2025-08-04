"""
main.py – Agent post-evaluation service  (stable + robust Gemini JSON)
──────────────────────────────────────────────────────────────────────
• Computes 11 metrics for each agent run (7 logged, 4 Gemini).
• Writes to agent_quality_metrics + agent_quality_evaluations.
• Background job every hour; manual trigger /evaluate/manual.
"""


# ─ standard lib ─────────────────────────────────────────────
import json, logging, os, re, threading, time, uuid
from datetime import datetime, timezone
from typing import Dict, List


# ─ 3rd-party ───────────────────────────────────────────────
import clickhouse_connect, schedule, uvicorn
from fastapi import BackgroundTasks, FastAPI, Path, Query
import google.generativeai as genai
from google.generativeai.types import GenerationConfig


# ─ logging ─────────────────────────────────────────────────
logging.basicConfig(
    format="%(levelname)s | %(asctime)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
)
log = logging.getLogger("evaluator")


# ─ FastAPI ─────────────────────────────────────────────────
app = FastAPI(title="Agent Quality Evaluator (Gemini)", version="3.4.0")


# ─ metric columns ──────────────────────────────────────────
METRIC_COLS = {
    "tool_usage_accuracy":        "Float32",
    "tool_argument_correctness":  "Float32",
    "session_goal_completion":    "Float32",
    "agent_drift_detection":      "Float32",
    "step_efficiency":            "Float32",
    "redundant_call_rate":        "Float32",
    "backtrack_frequency":        "Float32",
    "agent_convergence_rate":     "Float32",
    "tool_timeout_error_rate":    "Float32",
    "planner_vs_executor_split":  "Float32",
    "cot_length":                 "UInt32",
}
METRIC_ORDER = list(METRIC_COLS)


# ═════════ core evaluator ═══════════════════════════════════
class Evaluator:
    def __init__(self) -> None:
        # ClickHouse
        self.ch = clickhouse_connect.get_client(
            host=os.getenv("CLICKHOUSE_HOST", "localhost"),
            port=int(os.getenv("CLICKHOUSE_PORT", "8123")),
            username=os.getenv("CLICKHOUSE_USER", "default"),
            password=os.getenv("CLICKHOUSE_PASSWORD", "admin"),
            database=os.getenv("CLICKHOUSE_DATABASE", "default"),
        )
        log.info("Connected to ClickHouse")


        # Gemini
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY missing")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(os.getenv("GEMINI_MODEL", "gemini-1.5-flash"))
        log.info("Gemini initialised")


        self._ensure_tables()


    # ─ DDL ────────────────────────────────────────────────
    def _ensure_tables(self) -> None:
        cols_sql = ",\n            ".join(f"{c} {t}" for c, t in METRIC_COLS.items())
        self.ch.command(f"""
        CREATE TABLE IF NOT EXISTS agent_quality_metrics (
            evaluation_id        String,
            agent_run_id         String,
            evaluation_timestamp DateTime,
            {cols_sql},
            detailed_feedback    String,
            suggestions          String
        ) ENGINE = MergeTree()
        ORDER BY (evaluation_timestamp, agent_run_id)
        """)
        self.ch.command("""
        CREATE TABLE IF NOT EXISTS agent_quality_evaluations (
            evaluation_id        String,
            agent_run_id         String,
            evaluation_type      Enum('run_quality','conversation_flow'),
            evaluation_timestamp DateTime,
            quality_score        Float32,
            quality_grade        Enum('excellent','good','fair','poor'),
            detailed_feedback    String,
            suggestions          String,
            metadata             String
        ) ENGINE = MergeTree()
        ORDER BY (evaluation_timestamp, agent_run_id)
        """)
        log.info("ClickHouse tables ready")


    # ─ fetch helpers ─────────────────────────────────────
    def _recent_runs(self, hours: int, force: bool) -> List[Dict]:
        filter_evaluated = "" if force else """
            AND agent_run_id NOT IN (
                SELECT DISTINCT agent_run_id
                FROM agent_quality_metrics
                WHERE evaluation_timestamp >= now() - INTERVAL {h:UInt32} HOUR)
        """
        sql = f"""
        SELECT agent_run_id, objective, execution_time_sec
        FROM   agent_runs
        WHERE  start_time >= now() - INTERVAL {{h:UInt32}} HOUR
        {filter_evaluated}
        """
        res = self.ch.query(sql, {"h": hours})
        return [dict(zip(res.column_names, r)) for r in res.result_set]


    def _tasks(self, run_id: str) -> List[Dict]:
        res = self.ch.query(
            "SELECT type, status, metadata FROM agent_tasks "
            "WHERE agent_run_id = {id:String} ORDER BY `order`",
            {"id": run_id},
        )
        return [dict(zip(res.column_names, r)) for r in res.result_set]


    def _msgs(self, run_id: str) -> List[Dict]:
        res = self.ch.query(
            "SELECT role, message FROM agent_messages "
            "WHERE agent_run_id = {id:String} ORDER BY message_sequence",
            {"id": run_id},
        )
        return [dict(zip(res.column_names, r)) for r in res.result_set]


    # ─ logged metrics (📊) ───────────────────────────────
    def _logged(self, tasks: List[Dict], msgs: List[Dict]) -> Dict:
        steps = len(tasks) or 1
        converged = sum(1 for t in tasks if t["status"] in ("success", "completed"))
        retries = sum(1 for t in tasks if t["status"] == "retry")
        errors = sum(1 for t in tasks if t["status"] == "error")
        dup_calls = steps - len({(t["type"], json.dumps(t["metadata"])) for t in tasks})
        assistant_msgs = len([m for m in msgs if m["role"] == "assistant"])
        cot_tokens = sum(len(m["message"].split()) for m in msgs)


        return {
            "step_efficiency": steps / max(converged, 1),
            "redundant_call_rate": dup_calls / steps,
            "backtrack_frequency": retries / steps,
            "agent_convergence_rate": converged / steps,
            "tool_timeout_error_rate": errors / steps,
            "planner_vs_executor_split": assistant_msgs / steps,
            "cot_length": cot_tokens // max(len(msgs), 1),
        }


    # ─ Gemini metrics (🧠) ───────────────────────────────
    def _clean_json(self, txt: str) -> Dict:
        """
        Strip code-block fences / prose, return first valid { … } parsed as dict.
        """
        txt = txt.strip()
        if txt.startswith("```"): 
            txt = txt.strip("`").lstrip("json").strip()
        m = re.search(r"\{.*}", txt, re.S)
        if m:
            txt = m.group(0)
        try:
            return json.loads(txt)
        except Exception:
            return {}


    def _judge(self) -> Dict:
        base_prompt = """
You are a rubric-based evaluator.  Reply ONLY with JSON:


{
 "tool_usage_accuracy":       0-1,
 "tool_argument_correctness": 0-1,
 "session_goal_completion":   0-1,
 "agent_drift_detection":     0-1,
 "feedback": "one sentence",
 "suggestions": "one sentence"
}
"""
        for attempt in (1, 2):          # retry once with stricter wording
            try:
                resp = self.model.generate_content(
                    base_prompt,
                    generation_config=GenerationConfig(
                        temperature=0.0,
                        max_output_tokens=500,
                        response_mime_type="application/json",    # 👈 forces JSON
                    ),
                )
                data = self._clean_json(resp.text)
                if {"tool_usage_accuracy", "session_goal_completion"} <= data.keys():
                    break
            except Exception as e:
                log.debug("Gemini raw error (attempt %s): %s", attempt, e)
                data = {}
            base_prompt = "STRICT JSON ONLY. " + base_prompt  # tighten prompt for retry


        def num(k: str) -> float:
            try:
                return float(data.get(k, 0))
            except Exception:
                return 0.0


        return {
            "tool_usage_accuracy":       num("tool_usage_accuracy"),
            "tool_argument_correctness": num("tool_argument_correctness"),
            "session_goal_completion":   num("session_goal_completion"),
            "agent_drift_detection":     num("agent_drift_detection"),
            "feedback":      data.get("feedback", ""),
            "suggestions":   data.get("suggestions", ""),
        }


    # ─ evaluate one run ─────────────────────────────────
    def _evaluate(self, run: Dict):
        run_id = run["agent_run_id"]
        logged = self._logged(self._tasks(run_id), self._msgs(run_id))
        judged = self._judge()


        row_metrics = {
            "evaluation_id": str(uuid.uuid4()),
            "agent_run_id": run_id,
            "evaluation_timestamp": datetime.now(timezone.utc),
            **logged,
            **{k: judged[k] for k in (
                "tool_usage_accuracy",
                "tool_argument_correctness",
                "session_goal_completion",
                "agent_drift_detection",
            )},
            "detailed_feedback": judged["feedback"],
            "suggestions": judged["suggestions"],
        }


        row_grade = {
            "evaluation_id": row_metrics["evaluation_id"],
            "agent_run_id": run_id,
            "evaluation_type": "run_quality",
            "evaluation_timestamp": row_metrics["evaluation_timestamp"],
            "quality_score": row_metrics["session_goal_completion"],
            "quality_grade": (
                "excellent" if row_metrics["session_goal_completion"] >= 0.85 else
                "good"      if row_metrics["session_goal_completion"] >= 0.65 else
                "fair"      if row_metrics["session_goal_completion"] >= 0.40 else
                "poor"
            ),
            "detailed_feedback": judged["feedback"],
            "suggestions": judged["suggestions"],
            "metadata": json.dumps(
                {"model": os.getenv("GEMINI_MODEL", "gemini-1.5-flash")}
            ),
        }
        return row_metrics, row_grade


    # ─ insert rows ──────────────────────────────────────
    def _insert(self, metrics: List[Dict], grades: List[Dict]) -> None:
        if metrics:
            cols_m = (
                ["evaluation_id", "agent_run_id", "evaluation_timestamp"]
                + METRIC_ORDER + ["detailed_feedback", "suggestions"]
            )
            self.ch.insert(
                "agent_quality_metrics",
                [[r[c] for c in cols_m] for r in metrics],
                column_names=cols_m,
            )
        if grades:
            cols_g = [
                "evaluation_id", "agent_run_id", "evaluation_type",
                "evaluation_timestamp", "quality_score", "quality_grade",
                "detailed_feedback", "suggestions", "metadata",
            ]
            self.ch.insert(
                "agent_quality_evaluations",
                [[r[c] for c in cols_g] for r in grades],
                column_names=cols_g,
            )


    # ─ orchestrator ─────────────────────────────────────
    def run(self, hours: int = 24, force: bool = False) -> None:
        runs = self._recent_runs(hours, force)
        log.info("%d runs to evaluate (hours=%s, force=%s)", len(runs), hours, force)
        metrics, grades = [], []
        for r in runs:
            try:
                m, g = self._evaluate(r)
                metrics.append(m)
                grades.append(g)
            except Exception as ex:
                log.exception("Run %s failed: %s", r["agent_run_id"], ex)
        self._insert(metrics, grades)


# ─ singleton + scheduler ───────────────────────────────────
evaluator = Evaluator()


def _loop() -> None:
    schedule.every(1).hours.do(evaluator.run)
    while True:
        schedule.run_pending()
        time.sleep(60)


threading.Thread(target=_loop, daemon=True).start()


# ─ FastAPI routes ──────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "time": datetime.utcnow().isoformat()}


@app.post("/evaluate/manual")
def manual(
    bg: BackgroundTasks,
    hours: int = Query(24, ge=1, le=24 * 30),
    force: bool = Query(False),
):
    bg.add_task(evaluator.run, hours, force)
    return {"msg": f"evaluation queued (hours={hours}, force={force})"}


@app.get("/evaluations/{run_id}")
def by_run(run_id: str):
    r = evaluator.ch.query(
        "SELECT * FROM agent_quality_metrics "
        "WHERE agent_run_id = {id:String} ORDER BY evaluation_timestamp DESC",
        {"id": run_id},
    )
    return [dict(zip(r.column_names, row)) for row in r.result_set]


@app.get("/evaluations/recent/{hours}")
def metrics_recent(hours: int = Path(..., ge=1, le=24 * 30)):
    r = evaluator.ch.query(
        "SELECT * FROM agent_quality_metrics "
        "WHERE evaluation_timestamp >= now() - INTERVAL {h:UInt32} HOUR "
        "ORDER BY evaluation_timestamp DESC",
        {"h": hours},
    )
    return [dict(zip(r.column_names, row)) for row in r.result_set]


@app.get("/grades/recent/{hours}")
def grades_recent(hours: int = Path(..., ge=1, le=24 * 30)):
    r = evaluator.ch.query(
        "SELECT * FROM agent_quality_evaluations "
        "WHERE evaluation_timestamp >= now() - INTERVAL {h:UInt32} HOUR "
        "ORDER BY evaluation_timestamp DESC",
        {"h": hours},
    )
    return [dict(zip(r.column_names, row)) for row in r.result_set]


# ─ entry-point ────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)