#!/usr/bin/env bash
set -e

echo "=== RecoMart Pipeline Bootstrap ==="

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Initialize git if not already
if [ ! -d ".git" ]; then
    git init
    git add .
    git commit -m "initial: project scaffold"
fi

# Initialize DVC
dvc init || true

# Set up local DVC remote
mkdir -p /tmp/recomart_dvc_remote
dvc remote add -d localremote /tmp/recomart_dvc_remote || true

git add .dvc/ .dvcignore 2>/dev/null || true
git commit -m "chore: init DVC" 2>/dev/null || echo "DVC already committed"

echo ""
echo "=== Setup complete ==="
echo "Activate the environment: source .venv/bin/activate"
echo "Run full pipeline:        python orchestration/pipeline.py"
echo "Run individual stages:"
echo "  python ingestion/ingest.py"
echo "  python validation/validate.py"
echo "  python preparation/prepare.py"
echo "  python features/run_features.py"
echo "  python training/train.py"
echo "  mlflow ui"
