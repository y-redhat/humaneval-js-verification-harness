#!/usr/bin/env bash
# regen_full_cmp.sh — results/full_cmp_20261230/REPORT.md を master_summary.json から再生成する。
#   API 0・GPU 0。原本は書き換えず、一時ディレクトリで実行して差分だけ報告する。
# 使い方:  bash benchmarks/scripts/regen_full_cmp.sh
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SRC="$ROOT/results/full_cmp_20261230"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

cp "$SRC/master_summary.json" "$SRC/filter_diag_n158.json" "$WORK/"
cp "$HERE/gen_report.py" "$HERE/stats_fix.py" "$WORK/"

( cd "$WORK" && PYTHONIOENCODING=utf-8 python gen_report.py )

if diff -q "$WORK/REPORT.md" "$SRC/REPORT.md" >/dev/null; then
  echo "OK: 再生成した REPORT.md は同梱版と完全一致（差分 0 行）"
else
  echo "DIFF: 同梱版と差分があります"
  diff "$SRC/REPORT.md" "$WORK/REPORT.md" | head -40
  exit 1
fi
