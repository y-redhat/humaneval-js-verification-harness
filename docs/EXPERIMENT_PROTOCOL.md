# 実証方法（ゼロリーク設計・環境固定・フラグ設計・対照群）

## 1. ベンチマークとデータ再配布ポリシー

- 対象ベンチマーク: MultiPL-E **`humaneval-js`**（**`n=161`**、`HumanEval_0`〜`163`、JS 版に存在しない欠番 `32, 38, 50` の 3 問を除く）。
- 再配布回避: 問題文および隠しテストの本文はリポジトリに含めず、評価入力ファイルの **SHA-256** のみ固定して管理します。

| ファイル種別（非同梱・ローカル/検証用） | SHA-256 | 備考 |
|---|---|---|
| `items_full161.jsonl` | `2734faf7249d377f3d3f0ffb51d4757c36ef38ed7dd587e99f0f5529d5d4c74f` | 公開プロンプト＋公開 IO 例 |
| `pubverify` スクリプト | `fe26494f6c9886d89d291358b77639fea01c85a0050fea037976625f81d66112` | 公開 IO 検証器 |
| `flags.json`（同梱） | `9fac0a196240e10d8dce7bd7756c9b241b1bb8e1e4d901869192792b16fb3445` | 品質フラグ定義・13 問除外ラダー |
| `tests_hidden_full161.jsonl` | `e549401d1e1e5e3039027b16344b52b484ce01f9490a7bae9e50d938a070364f` | **ローカル隔離のみ**（推論環境へ非転送・本文は非公開） |

## 2. ゼロリーク分離（推論環境 vs 採点環境）

1. **物理分離**: 推論環境（Colab T4 上の `phase1.py`、Aider、OpenCode）には隠しテストを一切配置しない。実行時に `ls | grep -i hidden = 0` および `.meta.json` の `"hidden_tests_present": false` を毎回確認。
2. **二段階評価**: 推論フェーズ（`phase1.py` / 外部ハーネス）が候補コードを JSONL 保存し、全件回収後に**ローカルの `phase2.py`** でのみ隠しテスト採点を行う。
3. **公開 IO 検証の境界**: ハーネスの選択・early-stop が参照してよいのは `pubverify` が返す公開例の結果のみ。
4. **合成データとのリーク遮断**: 旧自作モデル工程（`data_clean1/`）でも `eval_hashes.json`（1,616 hashes）との積集合 0 を独立バリデータで強制（参照バケット 199 hashes を別管理、`18/18 PASS`）。

## 3. 品質フラグと 4 段ラダー（SSOT: `flags.json`）

全 161 問の機械走査・監査により、以下の 13 問を 3 群に分類しました。主評価は全品質課題を除外した **`n=148`** とし、全段（`161 / 156 / 151 / 148`）で感度を確認します。

| ラダー | 除外群 | 残問数 | 対象 `task_id` |
|---|---|---:|---|
| `all` | なし | 161 | 全問（欠番 `32, 38, 50` 除く） |
| `minus_pub_io_bug` | 公開 IO・呼び出し名バグ（5 問） | 156 | `HumanEval_47_median`（期待値 15、真値 8.0）, `HumanEval_116_sort_array`（期待値 `[1,2,3,4,5]`、真値 `[1,2,4,3,5]`）, `HumanEval_133_sum_squares`（`lst is not defined`）, `HumanEval_142_sum_squares`（`lst is not defined`）, `HumanEval_81_numerical_letter_grade`（IO 呼び出し名 `grade_equation` 不一致） |
| `minus_ext_dep_or_spec` | 外部依存・仕様不整合（5 問） | 151 | `HumanEval_103_rounded_avg`, `HumanEval_128_prod_signs`, `HumanEval_148_bf`, `HumanEval_149_sorted_list_sum`（IO 呼び出し名 `list_sort`）, `HumanEval_162_string_to_md5`（組み込み MD5 なし / `CryptoJS`） |
| `minus_no_pub_io` | 公開 IO なし（3 問） | **148** | `HumanEval_41_car_race_collision`, `HumanEval_83_starts_one_ends`, `HumanEval_160_do_algebra` |

> **追加の衛生発見**: `HumanEval_51_remove_vowels` は `n_hidden == 0` であり、空関数スタブでも `pass: True` となります（上記 13 問には含まれない）。そのため `aider` vs `opencode` 比較では `n=160` / `n=147` の感度値も併記します。

## 4. 実験環境・パラメータ固定

### ローカル / Colab 推論環境（`aider` / `opencode` / `mt1024`）
- GPU: `Tesla T4`（15,360 MiB, driver `580.82.07`）
- Runtime: `Python 3.13.18`（Aider のみ `Python 3.11` venv。py3.13 直入れは依存ビルド失敗のため）、`Node.js v22.23.5`
- 推論サーバ: `llama-server b13735`
  - 引数（Aider/OpenCode）: `--ctx-size 8192 --parallel 1 -ngl 99 --jinja --reasoning-budget 0 --host 127.0.0.1 --port 8090`（Colab 側 node が `8080` を占有していたため `8090`）
  - 量子化モデル: `qwen2.5-coder-3b-instruct-q4_k_m.gguf`（`2,104,932,800 B`, SHA-256 `724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7`）
- `mt1024` 共通設定: `max_tokens=1024`, `n_ctx=4096`, `total_max_tokens=2048`, `seed=42`, early-stop OFF で全 8 スロット取得後、OFF/ON を同一ログから厳密再構成。

### Cloudflare Workers AI（`cf_live`）
- 対象モデル: `@cf/google/gemma-4-26b-a4b-it`, `@cf/openai/gpt-oss-20b`
- プロキシ経由で認証情報をエージェントから隔離（モード別トークン上限・レスポンスキャッシュ記録）。
- 思考抑止設定はモデル別辞書（`thinking_by_model`）に分離（共有による `gemma` タイムアウト回避）。
- 実測衛生: `450/450` 完了、`cache_hits=0`, `finish_reason=length: 0`, `empty_code: 0`, `thought_unclosed: 0`, `chunk_finish_reasons` 不一致 0、`chars/token` 平均 `2.969`。

## 5. 交絡排除・対照群・回帰テスト

- **単一因子と計算量対照**: 新機構（`fork` / `FIX_LOOP` / `advisor` 等）を評価する際は、単に試行数が増えただけの効果を分離するため、必ず「**同予算の fresh `T=0.7` 追加サンプリング**」または「**ランダム同率委譲**」を対照に置く設計を採用しました。
- **事前固定の仮説ファミリー**: `cf_live` では主検定 4 本（H1〜H4, `n=148`, Holm `M=4`）を事前固定し、事後探索と区別。
- **回帰・負例テスト**:
  - `validate_data_clean1.py`: 未修正の元データ `planner_mix.jsonl` にかけたとき既知バグ項目が確実に FAIL する Negative Test を実施（8/11 FAIL、残 3 件は正常系コントロール）。
  - `phase1.py`: `_vr_from_record()` 修正後に「実エラー文字列が FIX プロンプトへ届くこと」のエンドツーエンド・モック回帰テストを追加。
  - 既存単体ゲート: `test_next_modules.py` / `test_harness_step1.py` / `test_harness_step2.py` / `test_cf_bench.py`（58/58）/ `test_section5_gates`（46 件、うち 2 skip）。
  - 数値自動突合: `master_summary.json` と `REPORT.md` の全数突合（初期版 229 項目一致＋修正後の CI/分母再検査）。
