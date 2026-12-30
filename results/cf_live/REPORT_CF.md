# REPORT_CF — Cloudflare Workers AI 2モデル × 2条件（単発 / ハーネス）

flags SHA-256: `9fac0a196240e10d8dce7bd7756c9b241b1bb8e1e4d901869192792b16fb3445` / ラダー: {'all': 161, 'minus_pub_io_bug': 156, 'minus_ext_dep_or_spec': 151, 'minus_no_pub_io': 148}

## 1. 事前固定の主検定 4 本（n=148, exact McNemar 両側 + Holm M=4）

| 検定 | n | A | B | 不一致 Aのみ/Bのみ | p | Holm 調整後 |
|---|---:|---:|---:|---|---:|---:|
| H1_@cf/google/gemma-4-26b-a4b-it_single_vs_harness | 148 | 137 | 138 | 0 / 1 | 1.0000 | 1.0000 |
| H2_@cf/openai/gpt-oss-20b_single_vs_harness | 148 | 134 | 138 | 0 / 4 | 0.1250 | 0.5000 |
| H3_@cf/google/gemma-4-26b-a4b-it_single_vs_@cf/openai/gpt-oss-20b_single | 148 | 137 | 134 | 7 / 4 | 0.5488 | 1.0000 |
| H4_@cf/openai/gpt-oss-20b_harness_vs_@cf/google/gemma-4-26b-a4b-it_single | 148 | 138 | 137 | 5 / 4 | 1.0000 | 1.0000 |

## 2. ラダー感度（161 / 156 / 151 / 148）

| subset | n | @cf/google/gemma-4-26b-a4b-it single | @cf/openai/gpt-oss-20b single | @cf/google/gemma-4-26b-a4b-it harness | @cf/openai/gpt-oss-20b harness |
|---|---:|---:|---:|---:|---:|
| n161 | 161 | 146 | 140 | 145 | 144 |
| n156 | 156 | 141 | 136 | 141 | 140 |
| n151 | 151 | 140 | 136 | 141 | 140 |
| n148 | 148 | 137 | 134 | 138 | 138 |

## 3. 救済前後分離・切断率・空回答率

| 指標 | 値 |
|---|---|
| 初回行 | 450 |
| 救済行 | 0 |
| 救済で公開通過 | 0 |
| 初回で公開通過 | 292 |
| finish_reason=length | 0 |
| 空コード | 0 |

## 4. 早期停止の節約

```
{"pairs_public_pass": 292, "pairs_harness_hidden_pass": 289, "k_max_observed": 5, "calls_possible_without_early_stop": 1610, "calls_actually_made": 450, "slot_calls_saved": 1160, "saved_ratio": 0.7205, "note": "公開 IO 全通過した (model,task) では残りスロットを省略"}
```

## 5. ローカル mt1024 とのペア比較（harness vs mt B1@8）

| 比較 | n | A | B | 不一致 | p |
|---|---:|---:|---:|---|---:|
| @cf/google/gemma-4-26b-a4b-it|3B | 161 | 145 | 130 | 18/3 | 0.0015 |
| @cf/openai/gpt-oss-20b|3B | 161 | 144 | 130 | 17/3 | 0.0026 |
| @cf/google/gemma-4-26b-a4b-it|1.5B | 161 | 145 | 109 | 38/2 | 0.0000 |
| @cf/openai/gpt-oss-20b|1.5B | 161 | 144 | 109 | 38/3 | 0.0000 |
| @cf/google/gemma-4-26b-a4b-it|7B | 161 | 145 | 137 | 13/5 | 0.0963 |
| @cf/openai/gpt-oss-20b|7B | 161 | 144 | 137 | 13/6 | 0.1671 |

## 5b. FP/FN 2×2（slot 0）と B1@k カーブ

* **@cf/google/gemma-4-26b-a4b-it**: FP 8/144 = 0.0556 / cells={'pub_pass_hidden_pass': 136, 'pub_pass_hidden_fail': 8, 'pub_fail_hidden_pass': 10, 'pub_fail_hidden_fail': 7}
  * B1@k 正答: {"k1": 146, "k2": 145, "k3": 144, "k4": 146, "k5": 145}
* **@cf/openai/gpt-oss-20b**: FP 9/142 = 0.0634 / cells={'pub_pass_hidden_pass': 133, 'pub_pass_hidden_fail': 9, 'pub_fail_hidden_pass': 7, 'pub_fail_hidden_fail': 12}
  * B1@k 正答: {"k1": 140, "k2": 144, "k3": 144, "k4": 144, "k5": 144}

## 5c. 衛生監査

```
{
 "n_rows": 450,
 "cache_hits": 0,
 "cache_miss": 450,
 "neurons": 3565.0,
 "finish_reason": {
  "stop": 450
 },
 "chunk_fr_mismatch": 0,
 "empty_code": 0,
 "thought_unclosed": 0,
 "reasoning_tokens_sum": 0,
 "chars_per_token_mean": 2.969,
 "neurons_slots_sum": 3565.0,
 "run_mode_counts": {
  "test": 18,
  "main": 432
 },
 "seed_echo_true": 0,
 "reasoning_tokens_returned": 0,
 "raw_reasoning_nonempty": 225,
 "ledger": {
  "utc_day": "2026-12-29",
  "total_neurons": 3754.85,
  "test_neurons": 412.3,
  "main_neurons": 3342.55,
  "real_calls": 460,
  "cache_hits": 27
 },
 "error_class_dist": {
  "PASS": 348,
  "AssertionFail": 92,
  "Other": 8,
  "TypeError": 1,
  "ReferenceError": 1
 }
}
```


## 6. 衛生・注意

* 本集計はすべてオフライン再計算（API 0 回）。隠しテスト採点はローカル phase2.py のみ。
* 複数回テスト時は、同一 `(model, task, slot)` の再実行が cache HIT になることを
  確認し、cherry-picking（都合の良い結果だけ残す）を避けること。
* 救済行は主報告で必ず分離（初回のみ / 救済込み）。
