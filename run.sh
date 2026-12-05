
#!/bin/bash

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
PARENT_DIR="$(dirname "$PROJECT_DIR")"

echo "=================================="
echo " CUDA Batch Image Smoothing"
echo "=================================="

make -C "$PROJECT_DIR"

echo ""
echo "Starting Gaussian Blur processing..."

cd "$PARENT_DIR"

"$PROJECT_DIR/batch_processor" \
    "$PROJECT_DIR/data/ppm" \
    "$PROJECT_DIR/output"

echo ""
echo "Execution completed successfully!"
