# 開発史・失敗歴・放棄した仮説とバグ修正ログ

本プロジェクトは最初から現在のハーネス設計だったわけではありません。**超小型自作モデルの学習・検証から出発し、明確な失敗数値を見て方針転換し、さらに複数の仮説を自分で棄却し、統計レビューで自分のバグを暴いた経緯**をそのまま記録します。

## タイムライン概要

```text
[Phase 1] 自作超小型 JS モデル (24.8M active MoE + 6.48M Planner) 開発・データ浄化
          └→ Stage 4 + strip で既知・定型タスクは高精度達成
          └→ HumanEval-JS CPU 20問スモーク: 0/20（リネーム後も 0/20）
          └→ 決定: モデル学習を放棄し、モデル非依存の検証ハーネスへ転換

[Phase 2] 汎用検証ハーネス Step 1〜2 構築（デッドコード・env順序・fail-open監査）

[Phase 3] mt180 初期アブレーション & α=0.01 剪定
          └→ 180 tok 打ち切り問題を発見 → mt1024 へ拡張
          └→ FIX_LOOP(T=0/0.3)・値クラスタ・max_pub_ok・純SC・最短コードを剪定

[Phase 4] mt1024 診断（E2a / E4a / "Fewer Bits, More Tries" 仮説の検証と棄却）
          └→ 3B×8 は 7B×1 を逆転できず（p=1.000, OFF 4.11×遅い）
          └→ E2a 最大+3問（Holm未達）、E4a +1問（ランダム並み）で不採用

[Phase 5] Cloudflare API (cf_live) 比較 & 既製ハーネス (Aider / OpenCode) 比較
          └→ API 側では正答率向上は非有意だがコール -72.0%
          └→ 同一 3B 上で自前ハーネス > Aider (+9.46/+11.49pp), OpenCode apply_failed 161/161
          └→ Aider トークン二重計上バグ・extract_failed 4件を実データで確定

[Phase 6] 第三者レビューによる公開前統計・描画バグ修正（full_cmp_20261230）
          └→ 非対応Newcombe CI -> 対応ありNewcombe Method 10 へ修正
          └→ n=161/158 混在、b/c 定義文、McNemar/Fisher 混同、PDF余白を修正
```

---

## Phase 1：自作超小型モデルと「未知汎化 0/20」の壁（放棄）

当初は CPU でも高速に回る超小型 JS 生成モデル（Main LM V2 MoE: 最大 32 experts, total `361,057,536` / active `24,857,856` params）と、169 原語カタログ上で合成計画を組む Planner（`planner_a2b_drop0.pt` 約 6.48M）を自作していました。

### 1.1 データ浄化で発覚した大規模バグ（`data_clean1/`）
独立バリデータ（Negative Test 付き）を作って元データを検査した結果、以下が判明し全修正しました。
- `file_io` 非ホワイトリスト誤付与: **7,092 行（35.6%）**
- `think` プロンプトへの依頼文混入: **2,683 行**
- `merge_sorted` の未ソート出力: **1,129 行 / 2,287 例**
- 二重前置きプロンプト: **543 行**
- `null` 出力トリアージ対象: **341 行**
- `selected_primitives` と AST の不一致: **191 行**
- 環境依存パス `/content` 混入: **6 行**
- `join_words` のセパレータ矛盾（spec は single spaces なのに `-` 結合）→ `join_with_space` へ修正（fix 5 行 / aug 16 行）
- `unknown` holdout 汚染の発見: 15 tid のうち `average`（83 行）・`sort_by_length`（49 行）・`pick_keys`（6 行）が既存データに混入していたため、**主 12 tid + 参考 3 tid** に分離。
- 最終ロック版（参考記録）: `fix 19,382 行`（SHA `f9fedad2…`）/ `aug 22,538 行`（SHA `e7cda91b…`）、`val 1,956 行` 一致、`169/169` 原語 `min_known >= 20`、`eval_hash_overlap 18/18 PASS`（1,616 hashes + 参照 199 hashes）。

### 1.2 学習インフラ障害と Stage 4 の「全滅モード」
- **Colab 121 分切断**: Stage 3（24 experts, best val `0.1054 @step1000`, step 2500 early stop）の終了時に接続が切れ `report.json` 未生成 → ローカル救出した `moe_best.pt`（1.08 GB）から復元し再開。
- **転送・DL 障害**: `train.jsonl` は `TimeoutError` を 3 回出し 4 回目で成功。`moe_stage4.pt` の初回ダウンロードは書き込み中の 556 MB 部分ファイルだったためサイズ検証で検出し、再取得して正当サイズ `1,444,253,301 B` を確認。`drive.mount` の headless 失敗も多発。
- **Stage 4 の故障モード（GEN/FIX 全滅）**: 追加した 8 experts が reasoning 寄りだったため、`<GEN>`/`<FIX>` 出力先頭に `<PLAN>…</PLAN>` や `<RATIONALE>…</RATIONALE>` が無条件に前置され、Node 検証器が `SyntaxError: Unexpected token '<'` で **comp / fix_seen / fix_unseen がすべて `0.0000`** になった。
- **救済（ポストプロセス）**: `strip_leading_thought_tags()` を入れただけで再学習なしに回復し、全指標で Stage 3 を上回った（下表）。ただし残失敗の最大要因はヘルパー名不一致（`ReferenceError`: `parseCSV`, `sortByLength`, `avgPos`, `chunkArray` 等）だった。

| セット | `n` | Stage 1 | Stage 2 | Stage 3 (復元) | Stage 4 (生) | Stage 4 + `strip` |
|---|---:|---:|---:|---:|---:|---:|
| `rw_hold` | 300 | .983 | .992 | .9733 | .4867 | **.9800** |
| `comp` | 300 | .825 | .850 | .8667 | .0000 | **.8700** |
| `fix_seen` | 268 | .000 | .992 | .9701 | .0000 | **.9851** |
| `fix_unseen` | 274 | .000 | .708 | .7153 | .0000 | **.7372** |
| `plan` | 300 | — | — | .0000 | .8700 | **.8700**（no-op） |
| `fixr` | 268 | — | — | .0000 | .9888 | **.9888**（no-op） |
| `exp` | 100 | .002 | .512 | .4718 | .4494 | 対象外 |
| `unknown` | 300 | .000 | .000 | .0000 | .0000 | .0000 |

### 1.3 決定打：HumanEval-JS スモーク `0/20` と方針転換
隔離した HumanEval-JS 20 問を CPU で評価したところ、**正答 `0/20`**。関数名一致が `0/20` だったため「名前さえ直せば通るか」とリネーム再評価しても **`0/20`**（AssertionFail 6 / TypeError 5 / ReferenceError 4 / SyntaxError 4 / Timeout 1）。一方、`is_unknown = 17/20`・`REJECT = 20/20` と「分からないものを安全に断る」挙動自体は壊れていませんでした。

**教訓**: 24.8M 規模に未知アルゴリズムを覚えさせるのは非現実的。**「モデル学習を打ち切り、任意の軽量モデルに載せて性能とコストを改善できるハーネスを主役にする」** へ方針を転換しました（HumanEval-JS フル 161 問の旧モデル実行も無駄なので中止）。

---

## Phase 2：ハーネス実装時に捕まえた実バグ

- **検証器 fail-open**: 初期内蔵 JS ランナーの `catch` が fail-open だった問題、`PLAN`/`FIXR` が単語一致率採点になっていた問題、`eval_v3.py` が評価中にオンラインフィードバック汚染を起こしていた問題（`EVAL_ONLINE_FEEDBACK=0` 既定化）を修正。
- **エージェント途中切断とデッドコード混入**: Step 2 の `adapters.py` 実装途中でセッション切断。再監査で `if False else False` のような常に False になる三項演算子大量混入、`POST_STRIP` がプロンプト入力を削りうる誤爆リスク、`RealConnection.strip()` の返り値タプル流用、`load_eval_hashes` の二重定義・循環 import 懸念を検出し清掃。
- **`PLANNER_CAP_DICT` 仕様誤認**: 当初ドキュメントに「`planner.load_cap_dict('off')` 呼出を基本」と書いたが、実機ではパス解釈エラーになるため **import 前の環境変数 `PLANNER_CAP_DICT=off`**（またはサブプロセス分離）へ訂正。
- **`phase1.py` `_vr_from_record()` 回帰**: `public_detail()` へスロットレコードをそのまま渡してしまい、FIX 試行が `actual: <missing>`・`First error: <none>`・`0/5` と壊れたエラー文を受け取っていた。また `ReferenceError: ReferenceError:` の二重プレフィックスも併発。変換関数と回帰テスト 2 件を追加して `r2` を再実行。
- **`phase1.py` `resume` のサイレント混在**: `--out` 既存行をスキップして追記する際、`config_hash` 不一致を警告・停止せず上書きする仕様をテストで確認（再開時は引数変更厳禁を明記）。
- **ログ仕様の罠**: `mt180` 集計で `finish_reason` 合計 `88` が総 chunk `178` と合わず、「全 chunk 合計」ではなく「各呼び出し最終 chunk の合計」だったことを検出。

---

## Phase 3：`mt180` 打ち切り問題と大幅剪定

- **打ち切り災害（9 問スモーク）**: `max_tokens=180` では初回 chunk `length` が **`60/72`** に達し、`chosen 1/9`（`any-slot 2/9`）。`max_tokens=1024` では **`length 0/72`**・`chosen 6/9`（`any-slot 7/9`）へ激変。
- **`FIX_LOOP` の正体は「コピペ慣性」**: 1.5B/3B とも `r1 (T=0.0)` が直前の B1 選択コードと完全一致（`33/35`, `25/28`）、`r2 (T=0.3)` が `r1` と完全一致（`34/35`, `26/28`）。B1 が `T=0.7` のドラフトを選んだ場合ですら **`10/10`（1.5B）・`1/1`（3B）で丸コピー**。hidden 改善は両モデルとも **`±0 問`**、`3B` の `HumanEval_49_modp` は 180 tok で切れて `1/5 -> 0/5` に悪化。同予算で `T=0.7` 新規 2 本を追加した方が `1.5B +2 問` / `3B +5 問` と上回った。
- **値クラスタの寄与ゼロ**: 公開 IO 全通過候補は期待出力が同一なため、1.5B/3B とも 2 クラスタ以上に割れた問題が **`0/161`**。全 8 条件で `diff=0, b=0, c=0, p=1.000`。
- **公開 IO バグ 4 問と非バグ例外 1 問**: 監査で `47`, `116`, `133`, `142` のデータ品質問題を特定し、一方 `1.5B` の `HumanEval_59_largest_prime_factor`（`n=2048` で `3` を返す本物のバグを hidden 5 件が見逃していた）は例外として区別。
- **剪定結果**: `FIX_LOOP`・値クラスタ・`max_pub_ok`・純 SC・最短コード・アンカー精度主張をすべて本線から削除。

---

## Phase 4：`mt1024` で棄却・保留となった仮説

- **「Fewer Bits, More Tries」逆転せず（`n=148`）**: `3B×8 = 124/148 (83.8%)` vs `7B×1 = 123/148 (83.1%)`（`7/6, p=1.000`）。差は検出されず（同等性の証明でもない）。直列 OFF の実時間は **`10.71s vs 2.61s`（`4.11×` 遅い）**、トークンは **`769 vs 81.8`（`9.4×`）**、損益分岐 `K=7` でも時間 `3.6×`、同時間 `K=2` では `-4 問`。ON（early-stop）では `2.31s`（`0.89×`）まで縮むが、7B 側への `pubverify` 付与や並列比較は未計測。
- **`E2a`（期待値なし差分テスト）不発**: 3B `n=148` で選別余地がある失敗 8 問（すべて slot 0 選択）のうち、`◎` は 3 問のみ（`count_upper`, `closest_integer`, `match_parens`）。最良でも `b=0, c=3`（`p=0.25`、Holm `α=0.0125` 未達）。`△2`（`double_the_difference`, `even_odd_count`）は割れても過半数が誤答、`✕3`（`parse_music`, `fix_spaces`, `bf`）は 1/8 稀少解や仕様不備。
- **`E4a`（7B 委譲）不発**: `125/148`（3B 単独比 `+1 問`、ランダム同率委譲期待 `123.9`）。
- **天井の発見**: `3B ∪ 7B Oracle@8 = 134/148 (90.5%)`。残り **14 問** はいかなる選別・委譲でも到達不能。
- **`seed_echo=False` 副作用**: サーバーが seed を返さないため全行で `nondeterministic=True` になるフラグ副作用を検出（サーバー非返却か実非決定論かは未確定）。

---

## Phase 5：Cloudflare API・Aider・OpenCode で起きた不具合

- **Cloudflare `cf_live` 実装時の 3 修正**: (1) `/ai/v1/models` が 405 で非存在 → `ai/models/search` 経由＋一覧なし続行へ、(2) 思考抑止設定がモデル間共有され `gemma` がタイムアウト → `thinking_by_model` 分離へ、(3) `phase2.py` への相対パス渡し → 絶対パス化。
- **Aider トークン二重計上＋キャッシュ欠落**: `llama-server` の `prompt eval`（未キャッシュのみ）と `eval`（`prompt_n + predicted_n`）をそのまま集計していたため、真の `Tokens: X sent, Y received` に対して **`sent - prompt_tokens` 中央値 `419`**、**`completion_tokens - received` 中央値 `472`** ズレていた。`179,633 -> 169,340`（`sent 145,666 + recv 23,674`）に全 161 行訂正。
- **Aider `extract_failed: 4`（本物・救済不可）**: `HumanEval_79`, `91`, `101`, `153` を Colab で 2 回再実行し確認。差分出力には正しいコードが出ているのに、ファイルに適用された中身が 50 バイトのプレースホルダ（`// entire file content ...\n// ... goes in between`）であり別ファイルも未生成。加点なし。
- **OpenCode `1.19.6` の `apply_failed: 161/161`**: 全件で編集適用失敗（`raw_code` は空スタブに近い一方 `text_code` は存在）。唯一の隠し PASS である `HumanEval_51_remove_vowels` は **`n_hidden=0` かつ `function remove_vowels(text){\n}` の空スタブによる偶発通過**。また `total_tokens=46,409` は `n_llm_calls=322` に比して過小（下限 `1,146,167`）。
- **Python 3.13 依存失敗**: `aider` を py3.13 へ直接入れると `aider 0.16.0 + numpy 1.24.3` でビルド失敗 → Python 3.11 venv 経由で `0.86.2` を導入。

---

## Phase 6：公開前の第三者統計レビューで発見・修正したバグ

`full_cmp_20261230/REPORT.md` の初版は、自動数値突合（229 項目一致）を通った後でも**統計定義の誤り**が残っていました。第三者レビューで以下を検出・修正しています。

1. **非対応 Newcombe CI 混入**: `REPORT.md` §4 / `fig2` の 95% CI が独立 2 標本（非対応）版になっており、Holm `< 0.05` の **4 ペアで 0 を跨ぐ矛盾** が発生（例: `mt3B_B1@5 vs aider` `n=148` `[-18.86, +0.14]` -> 正: **`[-15.36, -3.73]`**）。→ **対応あり Newcombe（Method 10）** へ全面差替。
2. **フィルタ診断の分母不統一（`n=161` vs `n=158`）**: `mt1024`/`cf_live` だけ `no_pub_io` 3 問が混入して `cf_gemma` の NPV を人工的に押し下げていた可能性を検出。→ 全 7 条件 `n=158` に統一。
3. **`b_only`/`c_only` 定義文の誤り**: 「優位側のみ通過」→「1 番目（左側）のみ／2 番目（右側）のみ通過」へ修正。
4. **McNemar と Fisher 検定の説明混同**: 役割別に分離記述。
5. **図クリッピング・表記ズレ**: `fig1`〜`fig4` の PDF 余白、`fig2` 図外点注記、`fig4b` 日本語フォント埋込、同率順位（`1=`, `7=`）、`2–3 pp -> 1.4–3.8 pp`、`72.1% -> 72.0%`、`z=1.96` 明記。
