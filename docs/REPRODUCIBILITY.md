# 再現手順・検証ゲート・再集計

## 1. オフライン単体テスト（API 0・GPU 0）

```bash
# リポジトリルートで実行（一時ディレクトリに複製してから走らせるので原本は汚れない）
bash tests/run_all_tests.sh
```

実測結果（2026-12-30, Python 3.14 / 合成フィクスチャ使用）:

| スイート | テスト数 | 結果 |
|---|---:|---|
| `test_harness_step1.py`（config / ports / core） | 49 | PASS 49 |
| `test_next_modules.py`（helper_resolver / feedback_to_train ほか） | 54 | PASS 54 |
| `test_harness_step2.py`（adapters / tools / mcp、モック完結） | 130 | PASS 130 |
| `test_section5_gates.py`（phase1 / phase2 切り捨て撤廃） | 46 | PASS 44, skip 2 |
| `test_cf_bench.py`（cf proxy / client / metrics） | 57 | 実データ 58/58 PASS（合成フィクスチャでは 51 PASS / 6 FAIL） |

- skip 2 件は (a) `node` 側モジュール未配置、(b) v5 の実データ非同梱（再配布しない方針）による。
- `tests/fixtures/*.sample.jsonl` は **合成ダミー**（1〜2 行）であり、HumanEval-JS の問題本文や学習データではありません。実データ環境では `test_cf_bench.py` が 58/58 になります。
- 個別実行: `python tests/tree/v3/next_modules/test_harness_step1.py` など（`tests/tree/` は元の相対レイアウトを保ったままの実行用ミラー）。

## 2. 集計・レポート・図の再生成（API 0・GPU 0）

```bash
# (a) full_cmp_20261230 の REPORT.md を master_summary.json から再生成（決定論的・差分 0 を確認済み）
bash benchmarks/scripts/regen_full_cmp.sh

# (b) Cloudflare 集計（cf_live）の再集計
python benchmarks/colab_paper_bench/cf_bench/analyze_cf_bench.py \
    --run-dir results/cf_live --tag cf

# (c) mt1024 診断（diag_summary.json / k_curve_all_models.csv / 図）の再生成
python benchmarks/scripts/run_diag_mt1024.py --runs-dir <RAW_RUNS_DIR> --out-dir results/diag_mt1024_20261229
```

- `regen_full_cmp.sh` は `benchmarks/scripts/{gen_report.py,stats_fix.py}` と `results/full_cmp_20261230/{master_summary.json,filter_diag_n158.json}` を一時ディレクトリへ集めて実行します（原本は書き換えません）。出力 `REPORT.md` は同梱版と **バイト一致**（差分 0 行）を確認済み。
- `make_figs.py`（fig1〜fig5）は `master_summary.json` に加えて**生ログ**（`colab_runs/*.jsonl`, `cf_live/slots_raw.jsonl`, `aider_*.jsonl` 等）を読むため、生ログ非同梱の本リポジトリでは fig4 系の完全再生成はできません。図そのものは `results/full_cmp_20261230/figs/` に同梱しています。
- `run_full_cmp.py`（統一集計）も生ログを入力にするため、生ログがある環境でのみ実行可能です。
- 対応あり Newcombe CI の単体再計算は `benchmarks/scripts/stats_fix.py` の `paired_newcombe_ci(a_pass, b_pass, b_only, c_only, n)` で行えます（`master_summary.json` の `ci_paired_lo_pp` / `ci_paired_hi_pp` はこの関数の出力）。

## 3. 推論を再実行する場合（外部取得が必要）

1. MultiPL-E `humaneval-js`（`n=161`、欠番 `32, 38, 50`）を各自の環境で取得し、公開プロンプトと隠しテストを物理分離する。
2. 以下の SHA-256 と一致することを確認する：
   - `items_full161.jsonl`: `2734faf7249d377f3d3f0ffb51d4757c36ef38ed7dd587e99f0f5529d5d4c74f`
   - `pubverify`: `fe26494f6c9886d89d291358b77639fea01c85a0050fea037976625f81d66112`
   - `flags.json`: `9fac0a196240e10d8dce7bd7756c9b241b1bb8e1e4d901869192792b16fb3445`
   - `qwen2.5-coder-3b-instruct-q4_k_m.gguf`: `724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7`
3. 推論側には隠しテストを置かない（`ls | grep -i hidden = 0`）。
4. `llama-server b13735` を `--ctx-size 8192 --parallel 1 -ngl 99 --jinja --reasoning-budget 0 --host 127.0.0.1 --port 8090` で起動し、`phase1.py` / Aider `0.86.2`（Python 3.11 venv）/ OpenCode `1.19.6` を実行。
   - **`phase1.py` の再開注意点**: `--out` 追記時に `config_hash` 不一致を停止しない仕様のため、resume 時は絶対に引数を変えないこと。
5. ローカル回収後、`phase2.py` で隠し採点を実行。
