#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "=== [1/4] Support-ticket intent unit tests & offline replay ==="
(cd final_project && python3 -m unittest tests.test_protocols -v && python3 -m a5.replay)

echo "=== [2/4] LoCoMo memory & RSI unit tests ==="
python3 -m unittest discover -s cosmo_memory_a5/tests -p "test_*.py" -v

echo "=== [3/4] Regenerate LoCoMo figures from saved summary (offline, 0 API calls) ==="
python3 -m cosmo_memory_a5.plot_results \
  --summary cosmo_memory_a5/results/deepseek_summary.json \
  --out-dir cosmo_memory_a5/results

echo "=== [4/4] Regenerate LoCoMo RESULTS.md from saved summary ==="
python3 -m cosmo_memory_a5.write_report \
  --summary cosmo_memory_a5/results/deepseek_summary.json \
  --out cosmo_memory_a5/RESULTS.md

echo "=== Done! All offline checks, replays, figures, and tables reproduced cleanly. ==="
