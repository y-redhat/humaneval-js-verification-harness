# cf_bench — Cloudflare Workers AI 2モデル × 2条件 (単発 / ハーネス)

**エージェントは実認証情報を持たない。** 認証は人間が別ウィンドウで起動する
`cf_auth_proxy.py`（盲目認証プロキシ）の RAM 内にだけ存在する。
ベンチ本体は `http://127.0.0.1:18765/ai/v1` に `Bearer blind-proxy`（ダミー）で接続する。

---

## 1. 人間がやること（初回だけ）

### 1-1. 最小権限トークンを作る（Cloudflare ダッシュボード）

1. `dash.cloudflare.com` → 右上アカウント → **API Tokens** → *Create Token*
2. **Custom token** を選択し、権限を **Workers AI: Read** のみ（Account スコープ）
3. 有効期限を設定（例: 当日 24h）。発行後に表示される文字列を控える（再表示不可）
4. **Account ID** は Workers & Pages の概要ページ右側に表示される 32 桁の hex

> トークンはワークスペースにもリポジトリにも書かない。`cf_auth_proxy.py` は
> `getpass` でしか受け取らない（CLI 引数・環境変数・ファイル読み込みは実装していない）。

### 1-2. プロキシを外部コピーして読み取り専用にし、別ウィンドウで起動

```powershell
# ワークスペース外へコピー（Chiaki を残さないため）
mkdir C:\cf_proxy -Force
Copy-Item <REPO>\benchmarks\colab_paper_bench\cf_bench\cf_auth_proxy.py C:\cf_proxy\
attrib +R C:\cf_proxy\cf_auth_proxy.py

# テスト枠（1000 Neurons）だけ許可して起動
cd C:\cf_proxy
python cf_auth_proxy.py
```
（プロンプトで Account ID と API Token を尋ねられる。入力は画面に出ない）

本番（8500 N 枠）も使うときだけ:
```powershell
python cf_auth_proxy.py --allow-main
```

起動ログは `listening http://127.0.0.1:18765 main_allowed=... caps ...` の 1 行のみ。
**プロンプト・コード・秘密値は出力しない。**

### 1-3. 監査チェックリスト（目視 30 秒）

- [ ] `cf_auth_proxy.py` を `grep` して、トークンを受ける経路が `getpass` だけか
      （`--api-token` / `os.environ` / `open(..., 'r')` が無い）
- [ ] 上流 URL が `UPSTREAM_HOST = 'https://api.cloudflare.com'` のハードコードか
- [ ] 起動ログに秘密が出ていない
- [ ] `C:\cf_proxy\` に利用台帳 JSON ができるが、中身は数値カウンタのみ

---

## 2. 実行（エージェントに依頼するコマンド）

```powershell
cd <REPO>\benchmarks\colab_paper_bench\cf_bench
$env:PYTHONIOENCODING='utf-8'

# 0) ネットワーク 0 の見積り
python run_cf_bench.py --dry-run

# 1) プローブだけ（テスト枠・両モデルの能力判定）
python run_cf_bench.py --probe-only --run-mode test

# 2) スモーク 9 問（両モデル × slot0）
python run_cf_bench.py --smoke-only --run-mode test

# 3) 本番（プロキシが --allow-main で起動していること）
python run_cf_bench.py --run-mode main
```

`--run-mode test` は `X-Proxy-Mode: test` を送るので **テスト枠 1000 N** しか使わない。
`main` は `--allow-main` で起動したプロキシでないと 403 になる（誤発火防止）。

### 再開（日跨ぎ）
```powershell
python run_cf_bench.py --run-mode main --resume-dir runs\cf_main_20261229_123456
```
同じ設定なら 0 件重複で続きから。`config_hash` が違うと exit 2 で停止する。
日付が変わると台帳は 00:00 UTC（日本時間 9:00）で自動リセットされる。

### 再集計（API 0 回）
```powershell
python analyze_cf_bench.py --run-dir runs\cf_main_20261229_123456
```

---

## 3. 実行順序（幅優先・対称 2×2 保証）

| Tier | 内容 | 完了時点で確定 |
|---|---|---|
| 1 | 両モデル `slot 0`（161 問） | 単発条件 A |
| 2 | 両モデル `slots 1..2` | **対称な 2×2（k=3）** |
| 3 | 両モデル `slots 3..4` | k=5 |

各スロットは `item` ループの中で **モデルを交互**に回すので、途中停止でも非対称が最小。
予算到達（`proxy_budget_exceeded` またはローカル予測超過）で **exit 3** で安全停止し、
完了済みの最大対称 k で採点・レポートまで自動で作る。

---

## 4. 4層防御（途中切断・空回答ゼロ）

1. `messages[].content` を必ず `str` に正規化（`content: null` の 400 を回避）
2. `message.reasoning` / `reasoning_content` → `raw_reasoning`、`content` → `raw_content` に
   **完全分離**（`raw_reasoning` からコードを抽出しない）。`<think>` 未閉じは `thought_unclosed`
3. `finish_reason == "length"` かつコード空 / フェンス未閉じ → 初回を **消さずに** `attempts[]` へ
   保存し、最大 2 回救済（`bump_max_tokens` → 「思考を省きコードのみ出力」+ `enable_thinking=false`）。
   **主報告では「初回のみ」と「救済込み」を必ず分離集計**
4. 1 コールごとに flush、`config_hash` 一致ガード、末尾破損行は `.corrupt` 退避、
   `(model, task_id, slot, salvage_attempt)` で冪等再開、`allow_nan=False`

---

## 5. 予算・統計の衛生

- 台帳 `proxy_usage_ledger.json` は `utc_day` / `total_neurons` / `test_neurons` /
  `main_neurons` / `real_calls` / `cache_hits` / `by_model` のみ（秘密・プロンプト非含有）。
- 消費は `usage` の `completion_tokens` 基準（`reasoning_tokens` を二重計上しない）。
- 単価は起動時定数: gemma-4 in 9091 / out 27273、gpt-oss-20b in 18182 / out 27273
  （1M token あたり推定 Neurons）。**ダッシュボードの実表示と再確認すること**。
- 同一リクエストの再送は `X-Proxy-Cache: HIT`（Neurons 0 増）。`X-Proxy-Bypass-Cache: 1`
  で強制再取得。
- **複数回テスト時の注意**: 何度でも同じ入力を再実行できるため、「都合の良い結果だけ残す」
  cherry-picking が構造的に可能になる。`slots_raw.jsonl` の `cache_status` と
  `salvage_attempt_index` を見て、初回結果を含めて必ず分離報告すること。
- 主検定は n=148（`items_full161.flags.json` 正本ラダー 161→156→151→148）。
  4 本の事前固定仮説のみ Holm 補正 M=4 を適用し、それ以外は探索的と明記する。

---

## 6. ファイル一覧

| ファイル | 役割 |
|---|---|
| `cf_auth_proxy.py` | 盲目認証プロキシ（RAM 内秘密・予算台帳・キャッシュ・CSRF/DNS・3xx 非追従） |
| `cf_client.py` | プロキシ経由の HTTP クライアント（能力プローブ・バックオフ・Neurons 積算） |
| `metrics_and_extract.py` | reasoning 分離・コード抽出・logprobs 統計・公開 IO 検証 |
| `run_cf_bench.py` | 幅優先 3 段階ランチャー（救済 4 層・resume・セーフ停止） |
| `analyze_cf_bench.py` | 主検定 4 本 + Holm、ラダー、救済分離、mt1024 比較、`slots_flat.csv` 他 |
| `test_cf_bench.py` | モック完結の自動テスト 58 アサーション |
