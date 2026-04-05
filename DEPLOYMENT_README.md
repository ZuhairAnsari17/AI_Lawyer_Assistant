# AI Lawyer — AWS Production Deployment Guide

## Architecture

```
Internet → ALB (HTTPS) → EC2 t3.large
                              ├── ai-lawyer-api  (FastAPI, port 8000)
                              ├── qdrant         (vector DB, port 6333)
                              ├── mlflow         (experiment tracking, port 5000)
                              └── redis          (cache, port 6379)
```

All services run via `docker-compose` on a single EC2 instance.
Scale to ECS Fargate when you exceed ~100 DAU.

---

## Prerequisites

- AWS account with billing enabled
- AWS CLI configured: `aws configure`
- Docker Desktop running locally
- Domain name (optional — needed for HTTPS)

---

## Step 1 — Create ECR Repository

```bash
# Create repo
aws ecr create-repository \
  --repository-name ai-lawyer \
  --region ap-south-1

# Note the repositoryUri — looks like:
# 123456789.dkr.ecr.ap-south-1.amazonaws.com/ai-lawyer
export ECR_URI=123456789.dkr.ecr.ap-south-1.amazonaws.com/ai-lawyer
```

---

## Step 2 — Build and Push Docker Image

```bash
# Login to ECR
aws ecr get-login-password --region ap-south-1 \
  | docker login --username AWS --password-stdin $ECR_URI

# Build
docker build -t ai-lawyer .

# Tag and push
docker tag ai-lawyer:latest $ECR_URI:latest
docker push $ECR_URI:latest
```

---

## Step 3 — Create S3 Buckets

```bash
# DVC cache (data versioning)
aws s3 mb s3://ai-lawyer-dvc-store --region ap-south-1

# Vector store backup (Qdrant snapshots)
aws s3 mb s3://ai-lawyer-vector-backup --region ap-south-1
```

---

## Step 4 — IAM Role for EC2

```bash
# Create role
aws iam create-role \
  --role-name ai-lawyer-ec2-role \
  --assume-role-policy-document '{
    "Version":"2012-10-17",
    "Statement":[{
      "Effect":"Allow",
      "Principal":{"Service":"ec2.amazonaws.com"},
      "Action":"sts:AssumeRole"
    }]
  }'

# Attach policies
aws iam attach-role-policy \
  --role-name ai-lawyer-ec2-role \
  --policy-arn arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly

aws iam attach-role-policy \
  --role-name ai-lawyer-ec2-role \
  --policy-arn arn:aws:iam::aws:policy/AmazonS3FullAccess

aws iam attach-role-policy \
  --role-name ai-lawyer-ec2-role \
  --policy-arn arn:aws:iam::aws:policy/SecretsManagerReadWrite

# Create instance profile
aws iam create-instance-profile --instance-profile-name ai-lawyer-profile
aws iam add-role-to-instance-profile \
  --instance-profile-name ai-lawyer-profile \
  --role-name ai-lawyer-ec2-role
```

---

## Step 5 — Launch EC2 Instance

```bash
# Create security group
aws ec2 create-security-group \
  --group-name ai-lawyer-sg \
  --description "AI Lawyer security group"

export SG_ID=$(aws ec2 describe-security-groups \
  --group-names ai-lawyer-sg \
  --query 'SecurityGroups[0].GroupId' --output text)

# Allow HTTPS and SSH (restrict SSH to your IP)
aws ec2 authorize-security-group-ingress --group-id $SG_ID \
  --protocol tcp --port 443 --cidr 0.0.0.0/0

aws ec2 authorize-security-group-ingress --group-id $SG_ID \
  --protocol tcp --port 80 --cidr 0.0.0.0/0

aws ec2 authorize-security-group-ingress --group-id $SG_ID \
  --protocol tcp --port 22 --cidr YOUR_IP/32

# Launch t3.large (2 vCPU, 8GB RAM)
aws ec2 run-instances \
  --image-id ami-0f5ee92e2d63afc18 \
  --instance-type t3.large \
  --key-name your-key-pair \
  --security-group-ids $SG_ID \
  --iam-instance-profile Name=ai-lawyer-profile \
  --block-device-mappings '[{"DeviceName":"/dev/xvda","Ebs":{"VolumeSize":30,"VolumeType":"gp3"}}]' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=ai-lawyer}]' \
  --region ap-south-1

export EC2_IP=$(aws ec2 describe-instances \
  --filters "Name=tag:Name,Values=ai-lawyer" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
```

---

## Step 6 — Configure Server

```bash
# SSH in
ssh -i your-key.pem ec2-user@$EC2_IP

# Install Docker
sudo yum update -y
sudo yum install -y docker git
sudo service docker start
sudo usermod -aG docker ec2-user

# Install docker-compose
sudo curl -L "https://github.com/docker/compose/releases/download/v2.24.0/docker-compose-$(uname -s)-$(uname -m)" \
  -o /usr/local/bin/docker-compose
sudo chmod +x /usr/local/bin/docker-compose

# Create app directory
sudo mkdir -p /opt/ai-lawyer
sudo chown ec2-user:ec2-user /opt/ai-lawyer
cd /opt/ai-lawyer
```

---

## Step 7 — Upload Config and Secrets

```bash
# From your local machine:
scp -i your-key.pem docker-compose.yml ec2-user@$EC2_IP:/opt/ai-lawyer/
scp -i your-key.pem config/config.yaml ec2-user@$EC2_IP:/opt/ai-lawyer/config/

# Create .env on the server (never commit this file)
ssh -i your-key.pem ec2-user@$EC2_IP << 'ENV'
cat > /opt/ai-lawyer/.env << EOF
GROQ_API_KEY=your_real_groq_key
AILAWYER_API_KEYS=prod-key-1,prod-key-2
ADMIN_API_KEY=your-admin-key
REDIS_HOST=redis
REDIS_PORT=6379
MLFLOW_TRACKING_URI=https://dagshub.com/Zappy17/ai-lawyer.mlflow
MLFLOW_TRACKING_USERNAME=Zappy17
MLFLOW_TRACKING_PASSWORD=your_dagshub_token
APP_ENV=prod
EOF
ENV
```

---

## Step 8 — Pull Image and Start

```bash
# On EC2
cd /opt/ai-lawyer

# Login to ECR
aws ecr get-login-password --region ap-south-1 \
  | docker login --username AWS --password-stdin $ECR_URI

# Update docker-compose to use ECR image
sed -i "s|build:|# build:|g" docker-compose.yml
sed -i "s|context: .|image: $ECR_URI:latest|g" docker-compose.yml

# Start all services
docker-compose --env-file .env up -d

# Check status
docker-compose ps
docker-compose logs -f ai-lawyer-api
```

---

## Step 9 — Nginx + HTTPS

```bash
# Install Nginx and Certbot
sudo amazon-linux-extras install nginx1 -y
sudo yum install -y certbot python3-certbot-nginx

# Basic Nginx config
sudo tee /etc/nginx/conf.d/ai-lawyer.conf << 'NGINX'
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_read_timeout 120s;
    }

    location /streamlit {
        proxy_pass http://localhost:8501;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
    }
}
NGINX

sudo nginx -t && sudo systemctl start nginx && sudo systemctl enable nginx

# SSL certificate (replace with your domain)
sudo certbot --nginx -d your-domain.com --non-interactive --agree-tos -m your@email.com

# Auto-renew
echo "0 12 * * * /usr/bin/certbot renew --quiet" | sudo crontab -
```

---

## Step 10 — Smoke Test

```bash
# Health check
curl https://your-domain.com/health

# Test a query
curl -X POST https://your-domain.com/query/ask \
  -H "Content-Type: application/json" \
  -H "X-API-Key: prod-key-1" \
  -d '{"query": "What is Article 21 of the Indian Constitution?"}'

# Check all 13 domains
python DOMAIN_TEST_GUIDE.py --base-url https://your-domain.com
```

---

## Step 11 — CloudWatch Monitoring

```bash
# Install CloudWatch agent
sudo yum install -y amazon-cloudwatch-agent

# Basic config — CPU, memory, disk
sudo tee /opt/aws/amazon-cloudwatch-agent/etc/amazon-cloudwatch-agent.json << 'CW'
{
  "metrics": {
    "metrics_collected": {
      "cpu": {"measurement": ["cpu_usage_active"], "metrics_collection_interval": 60},
      "mem": {"measurement": ["mem_used_percent"], "metrics_collection_interval": 60},
      "disk": {"measurement": ["disk_used_percent"], "metrics_collection_interval": 60,
               "resources": ["/"]}
    }
  }
}
CW

sudo /opt/aws/amazon-cloudwatch-agent/bin/amazon-cloudwatch-agent-ctl \
  -a fetch-config -m ec2 \
  -c file:/opt/aws/amazon-cloudwatch-agent/etc/amazon-cloudwatch-agent.json -s

# Create alarms
aws cloudwatch put-metric-alarm \
  --alarm-name ai-lawyer-high-cpu \
  --metric-name CPUUtilization \
  --namespace AWS/EC2 \
  --statistic Average \
  --period 300 \
  --threshold 80 \
  --comparison-operator GreaterThanThreshold \
  --evaluation-periods 2 \
  --alarm-actions arn:aws:sns:ap-south-1:ACCOUNT:your-topic
```

---

## GitHub Actions CI/CD

Add `.github/workflows/deploy.yml`:

```yaml
name: Deploy to AWS

on:
  push:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.11" }
      - run: pip install pytest && pytest tests/ -v

  deploy:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Configure AWS credentials
        uses: aws-actions/configure-aws-credentials@v4
        with:
          aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          aws-region: ap-south-1

      - name: Login to ECR
        run: |
          aws ecr get-login-password --region ap-south-1 \
            | docker login --username AWS --password-stdin ${{ secrets.ECR_URI }}

      - name: Build and push
        run: |
          docker build -t ai-lawyer .
          docker tag ai-lawyer:latest ${{ secrets.ECR_URI }}:latest
          docker push ${{ secrets.ECR_URI }}:latest

      - name: Deploy to EC2
        run: |
          echo "${{ secrets.EC2_SSH_KEY }}" > key.pem && chmod 600 key.pem
          ssh -i key.pem -o StrictHostKeyChecking=no ec2-user@${{ secrets.EC2_IP }} \
            "cd /opt/ai-lawyer && \
             aws ecr get-login-password --region ap-south-1 | docker login --username AWS --password-stdin ${{ secrets.ECR_URI }} && \
             docker-compose pull && \
             docker-compose up -d --no-build && \
             docker-compose ps"
```

---

## Cost Summary (ap-south-1, 1-year reserved)

| Resource | Monthly cost |
|---|---|
| EC2 t3.large | ~₹2,800 |
| EBS gp3 30GB | ~₹200 |
| S3 (DVC + backups) | ~₹50 |
| Data transfer | ~₹100 |
| **Total** | **~₹3,150/month** |

---

## Qdrant Migration Notes

When switching from FAISS to Qdrant:

1. Start Qdrant: `docker-compose up -d qdrant`
2. Set `config.yaml → vector_db.provider: qdrant`
3. Run `python main.py` — rebuilds all 13 collections into Qdrant
4. Verify: `curl http://localhost:6333/collections`
5. Run `python eval_runner.py` — confirm 98%+ routing accuracy

FAISS indices in `vector_db/` remain as fallback.
If Qdrant is unreachable, `query_router.py` automatically falls back to FAISS.

---

## Assumptions

- AWS region: `ap-south-1` (Mumbai) — closest to India, lowest latency for Indian legal queries
- Single EC2 instance is sufficient for up to ~100 DAU with the current model size
- DagsHub is used for MLflow remote tracking (free tier)
- Qdrant runs self-hosted in Docker (not Qdrant Cloud) to avoid extra cost
- S3 bucket name `ai-lawyer-dvc-store` — change to something globally unique
