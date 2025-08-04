#!/bin/bash

echo "Building Post-Eval Service Docker image..."
docker build -t post-eval-service:latest .

echo "Loading image into Kubernetes cluster..."
# For Docker Desktop Kubernetes
docker save post-eval-service:latest | kubectl load --stdin

# For minikube
# minikube image load post-eval-service:latest

echo "Build complete!"
