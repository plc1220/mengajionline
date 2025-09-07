output "rds_instance_endpoint" {
  description = "The endpoint of the RDS instance."
  value       = aws_db_instance.default.endpoint
}

output "s3_bucket_name" {
  description = "The name of the S3 bucket for uploads."
  value       = aws_s3_bucket.default.bucket
}

output "backend_ecr_repo_url" {
  description = "The URL of the backend ECR repository."
  value       = aws_ecr_repository.backend.repository_url
}

output "frontend_ecr_repo_url" {
  description = "The URL of the frontend ECR repository."
  value       = aws_ecr_repository.frontend.repository_url
}