#!/usr/bin/env bash
set -e

echo "=== Cleaning previous build artifacts ==="
rm -rf build/ dist/

echo "=== Building Standalone Desktop Executable ==="
uv run pyinstaller --noconfirm desktop.spec

echo "=== Setting execution permissions ==="
chmod +x dist/agentic-rag-desktop/agentic-rag-desktop

echo "================================================="
echo "Build complete! Executable located at:"
echo "  $(pwd)/dist/agentic-rag-desktop/agentic-rag-desktop"
echo "================================================="