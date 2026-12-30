# Lightweight Verification Harness & Empirical Benchmark (HumanEval-JS)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25786550.svg)](https://doi.org/10.5281/zenodo.25786550)
> **Summary (EN):** A stdlib-only, model-agnostic Best-of-N + public-IO verification harness with strict hidden-test isolation, paired statistical evaluation, and a full engineering log of what worked, what failed, and what was pruned.

JavaScript 関数生成タスク（MultiPL-E `humaneval-js`、`n=161` / クリーン主評価 `n=148`）を題材にした、**超軽量・モデル非依存の検証ハーネス実装**と、**「何が効き、何が効かず、何を捨てたか」の再現可能な実証レポート**です。

## このリポジトリの正直な位置づけ

本リポジトリは「論文級の新規アルゴリズム」や「小型モデルの反復で大型モデルを逆転した」という主張を行うものでは**ありません**。期待値なしの差分テストや出力クラスタリングといった着想は既存研究（DiffCodeGen / S* / CodeChemist / TIPCODER 等）が先行しており、HumanEval 単一関数ベンチマーク自体もすでに飽和域にあります。

本リポジトリが提供する実務・技術上の価値は以下の 4 点です。

1. **軽量・安全なハーネス実装（作品本体）**: Python 標準ライブラリのみで動作する `OpenAICompatAdapter` + 15 状態ステートマシン + 予算管理 + 厳格なリーク遮断（G1/G2）・設定ハッシュ固定（`config_hash`）。
2. **同一モデル条件での定量比較**: ローカル `Qwen2.5-Coder-3B`（Q4_K_M）上で、軽量検証ハーネス（`B1@5` / `B1@8`）が既製編集ハーネス `aider 0.86.2`（単発 whole-edit）を **+9.46 pp / +11.49 pp** 上回ったこと（`n=148`, Holm 調整後 `p=0.00515` / `0.000664`, 対応あり Newcombe 95% CI が 0 を非包含）。
3. **コール数削減の実測**: 公開 IO 通過時の即終了（early-stop）により、推論コール数を **`-64.0%〜-73.5%`**（ローカル `mt1024`）および **`-72.0%`**（Cloudflare API `cf_live`）削減。
4. **徹底した失敗記録と統計修正の透明性**: 放棄した自作 24.8M/361M MoE モデル（HumanEval-JS `0/20`）、効果ゼロで剪定した `FIX_LOOP`・値クラスタ・`E2a` 差分テスト・`E4a` 7B 委譲、公開前に検出して直した **Aider トークン二重計上バグ** や **非対応 Newcombe CI バグ** まで全記録を残しています。

## 主な結果サマリ（クリーン主評価 `n=148`）

| 条件 | 正答数 (`n=148`) | 正答率 [Wilson 95% CI] | `n=161` | 備考 |
|---|---:|---|---:|---|
| `cf_gemma_harness` (`gemma-4-26b-a4b-it`) | 138 / 148 | 93.2% [88.0, 96.3] | 145 / 161 (90.1%) | コール `-72.0%`（API 2 モデル合算） |
| `cf_gpt-oss_harness` (`gpt-oss-20b`) | 138 / 148 | 93.2% [88.0, 96.3] | 144 / 161 (89.4%) | slot0 中央値 `1.040s`（gemma 比 `13.16×` 高速） |
| `mt7B_B1@8` (`Qwen2.5-Coder-7B`) | 129 / 148 | 87.2% [80.8, 91.6] | 137 / 161 (85.1%) | 上位ローカル対照 |
| `mt3B_B1@8` (`Qwen2.5-Coder-3B`) | 124 / 148 | 83.8% [77.0, 88.9] | 130 / 161 (80.7%) | `mt7B_A` 123/148 と有意差なし（`p=1.000`） |
| `mt7B_A` (`Qwen2.5-Coder-7B` 単発) | 123 / 148 | 83.1% [76.3, 88.3] | 130 / 161 (80.7%) | 直列 OFF 比では `3B×8` より `4.11×` 高速 |
| `mt3B_B1@5` (`Qwen2.5-Coder-3B`) | 121 / 148 | 81.8% [74.8, 87.1] | 127 / 161 (78.9%) | `aider` 比 `+9.46 pp`（Holm `p=0.00515`） |
| `mt3B_A` (`Qwen2.5-Coder-3B` 単発) | 114 / 148 | 77.0% [69.6, 83.1] | 120 / 161 (74.5%) | `aider` 比 `+4.73 pp`（有意差未検出 `p=0.167`） |
| `aider` (`aider 0.86.2`, 3B whole-edit) | 107 / 148 | 72.3% [64.6, 78.9] | 112 / 161 (69.6%) | `extract_failed: 4`（本物・救済不可） |
| `opencode` (`1.19.6`, 3B agent-edit) | 1 / 148 | 0.7% [0.1, 3.7] | 1 / 161 (0.6%) | `apply_failed: 161/161`（1 件は `n_hidden=0` の空スタブ偶発通過） |

> 詳細な全 20 条件表・感度分析・レイテンシ・トークン表は [`docs/RESULTS.md`](docs/RESULTS.md) および [`results/full_cmp_20261230/REPORT.md`](results/full_cmp_20261230/REPORT.md) を参照してください。

## 含まれないもの（再配布・機密・容量の制約）

- HumanEval-JS の問題本文・公開/隠しテスト本文（`items_full161.jsonl`, `tests_hidden*.jsonl`）は再配布しません。本リポジトリには SHA-256 とタスクフラグ定義（`flags.json`）のみを含めます。
- 学習済みモデル重み（`*.pt`, `*.gguf`）および大容量合成学習データは含めません。

## ドキュメント案内

- **[`docs/METHOD.md`](docs/METHOD.md)** — 作品（ハーネス）の設計・アーキテクチャ・採用手法と剪定した手法
- **[`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md)** — 実証方法（ゼロリーク分離・環境固定・フラグ設計・対照群）
- **[`docs/ANALYSIS_METHOD.md`](docs/ANALYSIS_METHOD.md)** — 統計・分析方法（Wilson / 対応あり Newcombe / McNemar / Holm / Fisher / キャッシュ込みトークン）
- **[`docs/HISTORY_AND_FAILURES.md`](docs/HISTORY_AND_FAILURES.md)** — 開発史・失敗歴・放棄した仮説とバグ修正ログ
- **[`docs/RESULTS.md`](docs/RESULTS.md)** — 全実験結果・図表・剪定サマリ
- **[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)** — 再現手順（API/GPU 不要の再集計コマンド・SHA-256・テストゲート）
- **[`docs/LIMITATIONS.md`](docs/LIMITATIONS.md)** — 限界・未達成項目・公平性上の留保事項
- **[`docs/PAPER.md`](docs/PAPER.md)** — 技術報告書（プレプリント形式・図表 5 点と全 60 ペアの検定表つき）

## テスト実行（オフライン・モック完結）

```bash
# リポジトリルートで実行（一時ディレクトリに複製してから走らせるので原本は汚れない）
bash tests/run_all_tests.sh

# 実測（2026-12-30, Python 3.14）:
#   test_harness_step1.py    49 PASS
#   test_next_modules.py     54 PASS
#   test_harness_step2.py   130 PASS
#   test_section5_gates.py   46 件（44 PASS / 2 skip: node 未配置・実データ非同梱）
#   test_cf_bench.py         実データ環境で 58/58 PASS（合成フィクスチャでは 51 PASS / 6 FAIL）
#   → 合計 277 PASS / 0 FAIL / 2 skip（ハーネス 4 スイート）
```

## License

**GNU Affero General Public License v3.0 (AGPL-3.0)** — 全文は [`LICENSE`](LICENSE) を参照。

Copyright (C) 2026 y-redhat

- 本リポジトリのコード・ドキュメント・図表はすべて AGPL-3.0 の下で提供されます。
- AGPL 第 13 条により、**改変版をネットワークサービスとして提供する場合**は、その改変版の完全な対応ソースコードの提供義務が生じます。
- 同梱しないデータ（HumanEval-JS の問題文・隠しテスト本文・モデル重み）は本ライセンスの対象外であり、それぞれの権利者・元ライセンスに従います。
- 研究・報道・レビュー目的の引用は、出典（本リポジトリ URL）を明示のうえ行ってください。
