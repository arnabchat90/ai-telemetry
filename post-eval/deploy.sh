#!/bin/bash

echo "Deploying Post-Eval Service to Kubernetes..."

# Apply namespace first
kubectl apply -f k8s/namespace.yaml

# Apply configurations
kubectl apply -f k8s/configmap.yaml

# Apply secrets (make sure to update the OpenAI API key first!)
echo "WARNING: Make sure to update the OPENAI_API_KEY in k8s/secret.yaml before deploying!"
kubectl apply -f k8s/secret.yaml

# Apply deployment and service
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml

echo "Deployment complete!"
echo "Check status with: kubectl get pods -n ai-telemetry"
echo "View logs with: kubectl logs -f deployment/post-eval-service -n ai-telemetry"
