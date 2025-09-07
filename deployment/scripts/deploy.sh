#!/bin/bash

# This script is for manual deployment. The CI/CD pipeline in .github/workflows/deploy.yml
# is the recommended way to deploy the application.

set -e

# --- Configuration ---
AWS_REGION="us-east-1"
PROJECT_NAME="kitab-search"
IMAGE_TAG=$(git rev-parse --short HEAD)

# --- Terraform ---
echo "Initializing and applying Terraform..."
terraform -chdir=../terraform init
terraform -chdir=../terraform apply -auto-approve

# --- ECR Login ---
echo "Logging in to Amazon ECR..."
aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $(aws ecr describe-repositories --repository-names $PROJECT_NAME/backend --query "repositories[0].repositoryUri" --output text | cut -d/ -f1)

# --- Build and Push Backend ---
echo "Building and pushing backend image..."
BACKEND_ECR_REPO=$(terraform -chdir=../terraform output -raw backend_ecr_repo_url)
docker build -t $BACKEND_ECR_REPO:$IMAGE_TAG -f ../../backend/Dockerfile ../../backend
docker push $BACKEND_ECR_REPO:$IMAGE_TAG

# --- Build and Push Frontend ---
echo "Building and pushing frontend image..."
FRONTEND_ECR_REPO=$(terraform -chdir=../terraform output -raw frontend_ecr_repo_url)
docker build -t $FRONTEND_ECR_REPO:$IMAGE_TAG -f ../../ui/Dockerfile ../../ui
docker push $FRONTEND_ECR_REPO:$IMAGE_TAG

# --- Update ECS Services ---
echo "Updating ECS services..."
CLUSTER_NAME="${PROJECT_NAME}-cluster"
aws ecs update-service --cluster $CLUSTER_NAME --service "${PROJECT_NAME}-backend-service" --force-new-deployment
aws ecs update-service --cluster $CLUSTER_NAME --service "${PROJECT_NAME}-frontend-service" --force-new-deployment

echo "Deployment complete."