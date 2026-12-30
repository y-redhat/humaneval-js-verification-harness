# Phase 0 基準 H0（mt1024, slots 0..7, early-stop OFF, logprobs ON）— Colab T4 実測

取得: 2026-12-28 Colab T4 (llama.cpp b13735 CUDA 12.8, Qwen2.5-Coder Q4_K_M, seed 42,
`--max-tokens 1024 --min-n-ctx 4096 --n-ctx-fail-fast`, port 8090)。
生データ: `colab_runs/full161_mt1024_{,qwen1.5b_,qwen7b_}20261228.jsonl` ＋
`phase2_scores_full161_mt1024_*_20261228.jsonl`。

## 注意: config_hash
Colab の 8080 は node が占有していたため llama-server は **port 8090** で起動。
`port` は resolved_config に含まれるため Colab の config_hash は **`f9564934b89e`**
（ローカル 8080 の `c2f948b27687` と差分は `port` のみ。他フィールドは完全一致）。
`--max-tokens 512` へ変えた場合の期待 hash は `d47ab5388fcc`（exit 2 ガード確認済み）。

## H0 数値（n=161）

| model | A (slot0, T=0) | B1@5 | B1@8 | Oracle@8 | FP率（公開全通過のうち隠しFAIL） |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-Coder-3B | .7453 | .7888 | **.8075** | .8571 | .110 (136/…) |
| Qwen2.5-Coder-1.5B | .5404 | .6584 | **.6770** | .7764 | .198 (126/…) |
| Qwen2.5-Coder-7B | .8075 | .8385 | **.8509** | .8634 | .073 (137/…) |

- **H0 の主指標は B1@8**（5 技術検証の基準）。既存ベンチ比較線は B1@5 を併記。
- Oracle@8 − B1@8 のギャップ（選別余力）: 1.5B = **+0.0994 (16 問)** / 3B = +0.0496 (8 問) /
  7B = +0.0125 (2 問)。
- 7B は Oracle@8 自体は 3B とほぼ同等（.8634 vs .8571）で、**選別（B1@8）は 7B が明確に優位**。

## スモーク検証（9 問, 3B, port 8090）
- `lp_source="openai_chat_logprobs"` 全スロット、`n_lp_tokens == completion_tokens`（16486/16486）
- `timings` 実キー: `cache_n, prompt_n, prompt_ms, prompt_per_token_ms, prompt_per_second,
  predicted_n, predicted_ms, predicted_per_token_ms, predicted_per_second`
- `logprobs.content` の要素キー: `id, token, bytes, logprob, top_logprobs`
- `/tokenize` → `{"tokens": [...]}`（13 tokens 応答）
- `usage.prompt_tokens_details.cached_tokens` あり
- resume: torn tail → `.corrupt` 退避＋`.pre_repair.bak`＋完走（2/2 行）
- 別 `--max-tokens` で **exit 2**（`FATAL: config_hash mismatch: expected d47ab5388fcc / found ['f9564934b89e']`）
- スモーク JSONL サイズ: 9 問 1.05MB → 161 問 ≈ 9MB/model（公表値 `colab_runs/*.jsonl` 7.5–9.0MB）

## 事前登録（Phase 2 / 3 実行前に固定）

- **Family A（σ 検定・M=4、Holm-Bonferroni α=0.05）**:
  1. E2a（verificationAgent Differential）vs E0
  2. E3a（fork_clean_spec）vs fresh 同予算対照
  3. E3b（fork_minimal_diff）vs fresh 同予算対照
  4. E4b（advisor_hint）vs E3 最良
- **主評価モデル**: 3B（主軸）＋ 1.5B（選別余力・検出力確保）。7B は上位対照および advisor 役。
- **ラダー**: 主報告 n=148（sidecar SSOT）、感度 n=156 / n=161 並記。
- **対照群必須**: E3a/b ← fresh 再サンプリング同予算、E4a ← ランダム同率 7B 委譲 + 全問 7B + 全問 3B。
- **主指標**: H0 基準 = B1@8、既存ベンチ比較線 = B1@5、常時 k=1/3/5/8 曲線併記。

## v3 側メモ（hash 2 本の説明、1 行）
`c8bc7e0d7b87` = **v3 harness** の既定 57 キー × `profile=baseline_legacy` の config_hash
（`test_phase1_platform.py` のスナップショット）、`a7cecd2a93a4` = 同 57 キーに
`ABLATION_BASELINE`（fix_max_retries=0 / inject_retry=False / use_*=False など 20 キー上書き）を
適用したときの hash。**Colab の phase1 とは別物**で、Colab の期待値は `c2f948b27687`（port 8080）／
`f9564934b89e`（port 8090）。
