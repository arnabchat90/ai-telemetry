#!/bin/bash

echo "=========================================="
echo "FIXING EXISTING DEPLOYMENT"
echo "=========================================="

# Step 1: Fix the OpenAI model and restart deployment
echo "1. Updating OpenAI model to gpt-4o and restarting deployment..."
kubectl patch configmap post-eval-config -n ai-telemetry --patch '{"data":{"OPENAI_MODEL":"gpt-4o"}}'
kubectl rollout restart deployment/post-eval-service -n ai-telemetry
kubectl rollout status deployment/post-eval-service -n ai-telemetry

# Step 2: Deploy ClickHouse (using your files from root directory)
echo "2. Deploying ClickHouse..."
kubectl apply -f ../clickhouse-users-config.yaml
kubectl apply -f ../clickhouse-deployment.yaml
kubectl wait --for=condition=available deployment/clickhouse --timeout=120s

# Step 3: Run data ingestion from correct directory
echo "3. Running data ingestion..."
kubectl port-forward service/clickhouse 8123:8123 &
PF_PID=$!
sleep 10

# Navigate to the correct directory (one level up to ingest folder)
cd ../ingest

# Set environment variables
export CLICKHOUSE_HOST="localhost"
export CLICKHOUSE_PORT="8123"
export CLICKHOUSE_USER="default"
export CLICKHOUSE_PASSWORD="admin"
export CLICKHOUSE_DATABASE="default"

# Run ingestion with python3
if command -v python3 &> /dev/null; then
    echo "Using python3..."
    python3 ingest.py
elif command -v python &> /dev/null; then
    echo "Using python..."
    python ingest.py
else
    echo "Installing Python..."
    # Try to install python if on Windows
    winget install Python.Python.3 2>/dev/null || echo "Please install Python manually"
    python3 ingest.py
fi

cd ../post-eval
kill $PF_PID 2>/dev/null

# Step 4: Test the fixed evaluation
echo "4. Testing evaluation with gpt-4o..."
kubectl port-forward service/post-eval-service 8000:8000 -n ai-telemetry &
kubectl port-forward service/clickhouse 8123:8123 &
sleep 10

# Check data
RUNS_COUNT=$(curl -s "http://default:admin@localhost:8123/?query=SELECT COUNT(*) FROM agent_runs FORMAT TabSeparated")
echo "✓ Data check - Agent runs: $RUNS_COUNT"

# Trigger evaluation
curl -X POST http://localhost:8000/evaluate/manual
echo "✓ Evaluation triggered, waiting 45 seconds..."
sleep 45

# Check results
RESULTS=$(curl -s http://localhost:8000/evaluations/recent/24)
echo "Results:"
echo "$RESULTS" | head -c 800

if echo "$RESULTS" | grep -q "gpt-4o"; then
    echo ""
    echo "✅ SUCCESS: GPT-4o evaluation working!"
else
    echo ""
    echo "⚠️ Still having issues. Let's check the pod environment:"
    kubectl exec deployment/post-eval-service -n ai-telemetry -- env | grep OPENAI_MODEL
    echo ""
    echo "Recent logs:"
    kubectl logs deployment/post-eval-service -n ai-telemetry --tail=10
fi

echo "=========================================="
echo "FIX COMPLETE"
echo "=========================================="
