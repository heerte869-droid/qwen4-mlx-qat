#!/usr/bin/env bash
set -euo pipefail

# One-command Apple Silicon launcher for Qwen4-35B-A3B-QAT-5.2bit-MLX via Splash + DFlash2.
# Usage:
#   ./scripts/run_splash_mac.sh              # Print auto-tuned commands for this Mac
#   ./scripts/run_splash_mac.sh --execute    # Launch splash serve directly
#   ./scripts/run_splash_mac.sh --ram-gb 32  # Preview 32GB Mac profile

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHONPATH="${REPO_ROOT}" python3 -m qwen4_mlx_qat.launch "$@"
