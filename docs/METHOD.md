# 作品と手法（アーキテクチャ・採用アルゴリズム・剪定済み要素）

## 1. 作品本体：モデル非依存・超軽量検証ハーネス

本リポジトリの主役は、特定のモデル重みに依存せず任意の OpenAI 互換エンドポイント（`llama-server` / Ollama / LM Studio / 外部互換 API）に差し替えられる**超軽量検証ハーネス**（`harness/`）です。外部重量ライブラリ（`torch` 等）に依存せず、Python 標準ライブラリ中心で動作します。

### レイヤ構成（Ports & Adapters）

| 層 | モジュール | 責務・主要契約 |
|---|---|---|
| 外窓口 A：Python API | `api.py` | `HarnessEngine`, `run()`, `run_batch()`, `seed_list` 集計の薄いファサード |
| 外窓口 B：CLI / REPL | `cli.py` | `--profile` 必須・主要軸フラグ・`--override`・接続設定フラグ（OS シェル直結なし） |
| 外窓口 C：MCP Server | `mcp_server.py` | `stdio` JSON-RPC 公開。`mcp_locked_nokb=1` 時にリーク系・外部通信系を物理拒否 |
| 極薄コア | `core.py` | 15 状態ステートマシン、不変 `RunState`、共有 `BudgetTracker`（`BudgetExceeded -> VOTE`）、クラスタキー定数 |
| 設定・排他検査 | `config.py` | 57 キー（v1 対象 50 + Phase 9 予約 7）・5 プロファイル・fail-fast 8 項・`config_hash`（SHA-256 先頭 12 桁） |
| 抽象ポート | `ports.py` | `GeneratorPort`, `PlannerPort`, `VerifierPort`, `SupervisorPort`, `WebProviderPort`, `ToolSpec` |
| アダプタ | `adapters.py` | `OpenAICompatAdapter`（`urllib.request` のみ）、`JsRunnerVerifier`、出力パーサ分離、`LegacyJsSolverAdapter`（既定 OFF） |
| ツール窓口 | `tools.py` | `ToolRegistry` による 6 種 `leak_class` 物理遮断（G2）、`eval_hashes` 照合 |
| 機構 | `mechanisms/` | `sampling.py` / `voting.py` / `loops.py` / `resolver.py` |
| 計測・記録 | `telemetry.py` | 固定スキーマ JSONL、`resolved_config.json`（`profile` 刻印）、`feedback_assisted.jsonl` 分離 |
| 補助モジュール | `helper_resolver.py`, `web_rag.py` | 5 段階 fail-closed 補助関数名解決（評価時は厳格除外）、ローカルキャッシュ参照ガード |

### 安全ガード（組み込み済み）

- **G1 / G2 リーク遮断**: 評価プロファイル（`eval_nokb_strict` / `eval_nokb_cases` / `eval_kb` / `baseline_legacy` / `prod_hybrid`）に基づき、許可されない知識ベース・ツール・エイリアスをロード時・実行時に fail-closed で拒否。
- **リモート誤送信防止**: `OpenAICompatAdapter` は `localhost` / `127.0.0.1` / `::1` 以外への接続を既定で拒否（`allow_remote_api=True` 明示時のみ許可）。
- **API キー非露出**: キー本体ではなく環境変数名（`api_key_env`）のみを受け取り、ログ・`resolved_config.json` には生値を一切出さない。
- **出力パーサ分離**: `<think>...</think>` 除去や Markdown コードブロック抽出はモデル出力側にのみ適用し、プロンプト入力を破壊しない。旧自作 JS モデル専用の `strip_leading_thought_tags()` は `LegacyJsSolverAdapter` 内に閉じ込め、汎用モデル経路には混入させない。
- **サンプリング決定性**: サーバー実装差を避けるため、`n` 件要求は直列ループ呼出 + 各回 `derive_seed` 付与。レスポンスに seed エコーがない場合は `seed_echo=False` / `nondeterministic=True` として正直に記録する。

### 着脱式レガシー機構（既定 OFF）

初期に開発した自作超小型 JS モデル（`moe_stage4.pt` + `strip_leading_thought_tags.py` + `planner_a2b_drop0.pt` + `catalog.json` 169 原語 + `primitive_graph.json`）は、未知汎化 `0/20` を確認したため本線から外し、既存定型 JS 向けプラグイン口（`LegacyJsSolverAdapter` / `legacy_js_solve` ツール）としてのみ設計上に分離しています（本リポジトリに `.pt` 重みは同梱しません）。`planner.py` 呼び出し時は仕様上 **import 前の環境変数 `PLANNER_CAP_DICT=off`** 設定（またはサブプロセス分離）が必要です。

## 2. 本線で残したコア手法（最小構成）

実測・剪定（`mt180` での `α=0.01` 基準）を経て最終的に残ったコアは、驚くほど単純な **3 要素のみ** です。

1. **複数サンプル生成（Best-of-N）**: `slot 0` を温度 `T=0.0`（再現性アンカー）または `T=0.7` で生成し、`slot 1..k_max-1` を `T=0.7` で生成（既定評価では `B1@5`: `slots 0..4`、`B1@8`: `slots 0..7`、`B0`: `slots 1..5`）。
2. **隔離公開 IO 実行検証（`pubverify`）**: 問題文中の公開例のみをサンドボックス Node.js で実行し、全件一致する候補を通過とする。隠しテストには一切触れない。
3. **公開 IO 通過時の即終了（Early-Stop）**: 最初に公開 IO を全通過した候補を採用して残りスロット生成を打ち切る。全滅時のみ先頭スロットへフォールバック。

`mt180` の手元ログでは、`k_max=1..8` の全設定・両モデル（1.5B/3B）で「公開 IO 全通過後に値クラスタや `max_pub_ok` を掛けて選んだ結果」と「最初に通過した 1 本で即終了した結果」の正答数が **1 問の狂いもなく完全一致** しました。

### `mt1024` による打ち切り解消設定

初期ベースライン `mt180`（`max_tokens=180`）では `SyntaxError` で大量切断されていたため、`max_tokens=1024` / `n_ctx=4096` / `total_max_tokens=2048` へ拡張し、自動継続（auto-continuation）と反復ループ検出（`repeat_loop_detected`）を実装しました。9 問スモークで初回 chunk `length` は `60/72 -> 0/72` へ解消し、本実験 `mt1024`（1.5B/3B/7B × 161 問 × 8 スロット）では `finish_reason=="length"` **0 件**・`repeat_loop_detected` **0 件**を達成しています。

## 3. 実験のうえで「剪定・不採用」にした手法

| 手法 | 剪定理由（実測根拠） | 扱い |
|---|---|---|
| **低温度 `FIX_LOOP`（`T=0.0` / `0.3`）** | 1.5B・3B とも B1 比 **±0 問**（`p=1.000`）。`r1` が直前コードをコピーする強烈な慣性が発生し、`modp` は `1/5 -> 0/5` 悪化 | 本線から除外（高温度再検証のみ未実施で保留） |
| **値クラスタリング（公開 IO 通過後）** | 公開全通過候補は期待出力ベクトルが同一で常に 1 クラスタにしか割れず（2 クラスタ以上 **0/161**）、全 8 条件で `diff=0, p=1.000` | 本線から除外（ラベルなし比較時のみ理論上有意義） |
| **`max_pub_ok` タイブレーク** | 全滅時に別スロットを選んでもすべて hidden FAIL（`diff=0, p=1.000`） | 本線から除外 |
| **純粋 SC（公開 IO なし）** | `1.5B`: `86 vs 102`（`p=3.05e-5`）、`3B`: `117 vs 122`（`p=0.0625`）で公開 IO 検証に劣る | 不採用 |
| **最短コード選択（`io_shortest`）** | `1.5B`: `+1`（`p=1.000`）、`3B`: **`-4 問`**（`p=0.219`） | 不採用 |
| **グリーディアンカーの精度優位主張** | `B0 -> B1@5`: `1.5B -3 問` / `3B -2 問`（`p=0.581 / 0.754`）。`T=0.7` より高い根拠なし | 再現性目的の任意オプション扱い |
| **期待値なし差分テスト（`E2a`）** | 3B `n=148` の残失敗 8 問中、救出上限は最大 3 問（`b=0, c=3`, `p=0.25`、Holm `α=0.0125` 未達） | 本線不採用（軽量性質検査のみ別案） |
| **詰まり時 7B 委譲（`E4a`）** | `125/148`（3B 単独 `+1 問`、ランダム同率委譲期待 `123.9` とほぼ同値） | 不採用 |
| **`mean_lp` 最大選択** | 3B で改善ゼロ（`130/161` のまま） | 不採用 |

## 4. 比較対象ハーネスの起動条件

| ハーネス | バージョン | 実行形式・主要フラグ |
|---|---|---|
| **Aider** | `0.86.2`（Python 3.11 venv） | `--edit-format whole --yes-always --no-git --no-auto-commits --no-analytics`、単一ターン編集 |
| **OpenCode** | `1.19.6` | `opencode run --format json --auto`、`permission.edit=allow, bash=deny` |

両者とも `llama-server b13735`（`--ctx-size 8192 --parallel 1 -ngl 99 --jinja --reasoning-budget 0 --host 127.0.0.1 --port 8090`）の OpenAI 互換エンドポイントに接続しました。CLI 経由で実効 `temperature` を指定・取得できないためログ上は `null`（サーバー既定 `/props` の `0.8`）としています。
