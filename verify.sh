#!/usr/bin/env bash
set -euo pipefail

if [[ "${PYTHONOPTIMIZE:-}" != "" ]]; then
  echo "ERROR: PYTHONOPTIMIZE must not be set (python3 -O is refused)." >&2
  exit 2
fi

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TMPDIR_BUILD="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_BUILD"' EXIT

# 1. Recompile zero-dependency ISO C++17 engine with strict warnings-as-errors and verify byte-identical outputs
g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror "$SCRIPT_DIR/src/heterotic_check.cpp" -o "$TMPDIR_BUILD/heterotic_check"
"$TMPDIR_BUILD/heterotic_check" "$SCRIPT_DIR/data/cpp_inputs.json" "$TMPDIR_BUILD/cpp_out" >/dev/null

for f in cpp_results.json cpp_summary.csv; do
    diff -u "$SCRIPT_DIR/data/$f" "$TMPDIR_BUILD/cpp_out/$f"
done
echo "CPP17_DETERMINISTIC_REBUILD=2/2_BYTE_IDENTICAL"

# 2. Run strict Python verifier (refuses python3 -O / -OO)
python3 -B "$SCRIPT_DIR/verify.py" "$@"
