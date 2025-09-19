#!/bin/bash

set -e

# Change to the code directory
cd "$(dirname "$0")/../code"

echo "🚀 Boiler60 Fault Detection Pipeline"
echo ""

uv run -m fehlernen train-test --explain ../data/boiler60.json

# Uncomment the following line to include only specific models (e.g., decision trees and logistic regression)
# uv run -m fehlernen train-test --explain --include-regexp "(dt|lr).*" ../data/boiler60.json

# After training completes, generate the dashboard
echo ""
echo "📊 Generating dashboard for quick testing..."
uv run python dashboards/dashboard.py

echo ""
echo "✅ Pipeline completed! Models trained, explanations generated, dashboard ready."
