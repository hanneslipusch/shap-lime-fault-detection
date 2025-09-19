#!/bin/bash

# Test script for the example dataset
# This script runs the fehlernen pipeline on the small example dataset

set -e  # Exit on error

echo "Testing the example dataset..."

# Change to the code directory
cd "$(dirname "$0")/../code"


# Run training and testing on the example dataset
echo "Running train-test on example dataset..."
uv run python -m fehlernen train-test ./example/example.json

echo ""
echo "Running cross-validation on example dataset..."
uv run python -m fehlernen cross-validate --splits 3 ./example/example.json

echo ""
echo "Example test completed successfully!"