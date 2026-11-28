#!/usr/bin/env sh
# Install the locked dependencies with CPU-only torch (Linux: Docker, CI).
# The default Linux torch wheel bundles CUDA (several GB); this service only
# needs CPU inference for the embedding and reranker models.
#   scripts/install_deps_cpu.sh [--dev]
set -eu
cd "$(dirname "$0")/.."
extra="--no-dev"
[ "${1:-}" = "--dev" ] && extra=""
uv venv --allow-existing "${UV_PROJECT_ENVIRONMENT:-.venv}"
export VIRTUAL_ENV="${UV_PROJECT_ENVIRONMENT:-$PWD/.venv}"
uv export --frozen --no-hashes --no-emit-project $extra \
  | grep -v -E '^(torch|triton|nvidia-|cuda-)' > /tmp/requirements-cpu.txt
torch_version=$(uv export --frozen --no-hashes | sed -n 's/^torch==\([0-9.]*\).*/\1/p')
uv pip install --index-url https://download.pytorch.org/whl/cpu "torch==${torch_version}"
uv pip install -r /tmp/requirements-cpu.txt
