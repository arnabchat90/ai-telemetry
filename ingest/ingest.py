import os
import json
from datetime import datetime
from clickhouse_connect import get_client


def parse_time(value):
    try:
        if not value or value == "":
            return datetime(1983, 1, 1, 0, 0, 0)
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
    except Exception:
        return datetime(1983, 1, 1, 0, 0, 0)


def safe_string(value):
    """Convert None or empty values to empty string"""
    return str(value) if value is not None else ""


def safe_int(value, default=0):
    """Convert None or invalid values to default integer"""
    try:
        return int(value) if value is not None else default
    except (ValueError, TypeError):
        return default


def safe_float(value, default=0.0):
    """Convert None or invalid values to default float"""
    try:
        return float(value) if value is not None else default
    except (ValueError, TypeError):
        return default


def safe_json(value):
    """Convert None or invalid values to empty JSON string"""
    if value is None:
        return "{}"
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return str(value)


def parse_message_sequence(sequence_str):
    """Parse message sequence, handling hex values properly"""
    if not sequence_str:
        return 0
    
    try:
        # Handle hex sequences that start with "1983"
        if isinstance(sequence_str, str) and sequence_str.startswith("1983"):
            # Convert hex to int, but limit to 32-bit unsigned int range
            hex_val = int(sequence_str, 16)
            # Ensure it fits in UInt32 range (0 to 4294967295)
            return min(hex_val, 4294967295)
        else:
            return safe_int(sequence_str, 0)
    except (ValueError, TypeError):
        return 0


# ClickHouse config from env
CLICKHOUSE_HOST = os.environ.get("CLICKHOUSE_HOST", "localhost")
CLICKHOUSE_PORT = int(os.environ.get("CLICKHOUSE_PORT", "8123"))
CLICKHOUSE_USER = os.environ.get("CLICKHOUSE_USER", "default")
CLICKHOUSE_PASSWORD = os.environ.get("CLICKHOUSE_PASSWORD", "")
CLICKHOUSE_DATABASE = os.environ.get("CLICKHOUSE_DATABASE", "default")


print(f"[INFO] Connecting to ClickHouse at {CLICKHOUSE_HOST}:{CLICKHOUSE_PORT}")
client = get_client(
    host=CLICKHOUSE_HOST,
    port=CLICKHOUSE_PORT,
    username=CLICKHOUSE_USER,
    password=CLICKHOUSE_PASSWORD,
    database=CLICKHOUSE_DATABASE,
)
print("[INFO] Connected to ClickHouse")


# Create tables
client.command("""
CREATE TABLE IF NOT EXISTS agent_runs (
    `agent_run_id` String,
    `objective` String,
    `start_time` DateTime,
    `end_time` DateTime,
    `state` String,
    `execution_time_ms` Float32,
    `execution_time_sec` Float32,
    `agent` String,
    `team` String,
    `usecase` String,
    `conversation` String,
    `run_type` String,
    `execution_mode` String
) ENGINE = MergeTree()
ORDER BY (`start_time`)
""")

client.command("""
CREATE TABLE IF NOT EXISTS agent_tasks (
    `sys_id` String,
    `agent_run_id` String,
    `description` String,
    `type` String,
    `start_time` DateTime,
    `end_time` DateTime,
    `status` String,
    `order` UInt32,
    `parent` String,
    `metadata` String,
    `output` String,
    `child_tasks` Array(String),
    `tool_executions` String
) ENGINE = MergeTree()
ORDER BY (`start_time`)
""")

client.command("""
CREATE TABLE IF NOT EXISTS agent_messages (
    `sys_id` String,
    `agent_run_id` String,
    `role` String,
    `name` String,
    `message` String,
    `message_sequence` UInt32,
    `user_message` String,
    `timestamp` DateTime
) ENGINE = MergeTree()
ORDER BY (`timestamp`)
""")
print("[INFO] Tables created or verified.")


# Read traces file
with open("traces.json", "r") as f:
    all_runs = json.load(f)


if not isinstance(all_runs, list):
    raise ValueError("Expected top-level JSON array")


for run in all_runs:
    agent_run_id = safe_string(run.get("sys_id", ""))
    print(f"[INFO] Processing run: {agent_run_id}")

    # Insert agent run data with safe conversions
    agent_run_data = [
        agent_run_id,
        safe_string(run.get("objective", "")),
        parse_time(run.get("start_time", "")),
        parse_time(run.get("end_time", "")),
        safe_string(run.get("state", "")),
        safe_float(run.get("execution_time_ms", 0.0)),
        safe_float(run.get("execution_time_sec", 0.0)),
        safe_string(run.get("agent", "")),
        safe_string(run.get("team", "")),
        safe_string(run.get("usecase", "")),
        safe_string(run.get("conversation", "")),
        safe_string(run.get("run_type", "")),
        safe_string(run.get("execution_mode", ""))
    ]

    client.insert("agent_runs", [agent_run_data])

    # Process tasks recursively
    def process_tasks(tasks, parent_id=""):
        task_rows = []
        for task in tasks:
            # Handle child_tasks - ensure it's a list of strings
            child_tasks = task.get("child_tasks", [])
            if child_tasks and isinstance(child_tasks, list):
                # Filter out None values and convert to strings
                child_task_ids = [safe_string(child.get("sys_id", "")) 
                                for child in child_tasks 
                                if isinstance(child, dict) and child.get("sys_id")]
            else:
                child_task_ids = []
            
            task_row = [
                safe_string(task.get("sys_id", "")),
                agent_run_id,
                safe_string(task.get("description", "")),
                safe_string(task.get("type", "")),
                parse_time(task.get("start_time", "")),
                parse_time(task.get("end_time", "")),
                safe_string(task.get("status", "")),
                safe_int(task.get("order", 0)),
                safe_string(parent_id),
                safe_json(task.get("metadata", {})),
                safe_json(task.get("output", {})),
                child_task_ids,
                safe_json(task.get("tool_executions", []))
            ]
            task_rows.append(task_row)
            
            # Process child tasks recursively
            if task.get("child_tasks") and isinstance(task.get("child_tasks"), list):
                child_task_rows = process_tasks(task.get("child_tasks", []), task.get("sys_id", ""))
                task_rows.extend(child_task_rows)
        
        return task_rows

    # Process all tasks
    all_task_rows = process_tasks(run.get("tasks", []))
    if all_task_rows:
        client.insert("agent_tasks", all_task_rows)

    # Process messages with enhanced error handling
    message_rows = []
    for msg in run.get("messages", []):
        try:
            message = msg.get("message", "")
            if isinstance(message, dict):
                message = json.dumps(message)
            message = safe_string(message)

            user_message = msg.get("user_message", "")
            if isinstance(user_message, dict):
                user_message = json.dumps(user_message)
            user_message = safe_string(user_message)

            # Parse message sequence with proper handling
            sequence = parse_message_sequence(msg.get("message_sequence", "0"))

            message_row = [
                safe_string(msg.get("sys_id", "")),
                agent_run_id,
                safe_string(msg.get("role", "")),
                safe_string(msg.get("name", "")),
                message,
                sequence,
                user_message,
                parse_time(msg.get("timestamp", "1983-01-01 00:00:00"))
            ]
            message_rows.append(message_row)
            print(f"[DEBUG] Processed message with sequence: {sequence}")
        except Exception as e:
            print(f"[WARN] Failed to parse message: {msg} | Error: {e}")
    
    if message_rows:
        print(f"[INFO] Inserting {len(message_rows)} message rows")
        try:
            client.insert("agent_messages", message_rows)
            print(f"[INFO] Successfully inserted {len(message_rows)} messages")
        except Exception as e:
            print(f"[ERROR] Failed to insert messages: {e}")
            # Print problematic data for debugging
            for i, row in enumerate(message_rows):
                print(f"Row {i}: {row}")
            raise

print("[INFO] Ingestion complete.")
