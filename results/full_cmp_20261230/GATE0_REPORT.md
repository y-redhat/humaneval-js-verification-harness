# GATE 0 — 棚卸し・照合レポート（**解析前の停止ゲート / 承認待ち**）

- 実行: `python gate0_inventory.py`（読み取り専用・推論 0 コール）
- 出力: `gate0_inventory.json`
- 結果: **checks 46 / FAIL 0**

## 1. 使用ファイルと SHA-256 先頭 16 桁（SSOT 照合）

| ファイル | サイズ | 更新 | sha16 | SSOT |
|---|---|---|---|---|
| `items_full161.jsonl` | 189,416 | 2026-12-27 22:22 | `2734faf7249d377f` | ✅ 期待 `2734faf7249d377f` |
| `tests_hidden_full161.jsonl` | 91,568 | 2026-12-27 22:22 | `e549401d1e1e5e30` | ✅ 期待 `e549401d` |
| `dataset_manifest.json` | 968 | 2026-12-27 22:22 | `f4db39e5806231dd` | ✅ 期待 `f4db39e5` |
| `items_full161.flags.json`（正本） | 1,698 | 2026-12-28 17:17 | `9fac0a196240e10d` | ✅ 期待 `9fac0a19` |
| `pubverify.js` | 4,081 | 2026-12-28 17:14 | `fe26494f6c9886d8` | ✅ 期待 `fe26494f` |

フラグ内訳: `pub_io_bug=5`, `ext_dep_or_spec=5`, `no_pub_io=3`（計 13）→ ラダー `161 → 156 → 151 → 148`。

（`gate0_inventory.json` の `files[]` に 26 ファイルの絶対パス・サイズ・更新時刻・sha16 を全件記録）

## 2. `task_id` 集合の一致（全 7 条件）

| 条件 | 件数 | missing | extra |
|---|---|---|---|
| mt1024 1.5B / 3B / 7B | 各 161 | 0 | 0 |
| cf_live gemma / gpt-oss | 各 161 | 0 | 0 |
| Aider / OpenCode | 各 161 | 0 | 0 |

## 3. アンカー照合（**全項目 PASS**）

### 実験① mt1024（n=161）
| モデル | config_hash | A | B1@5 | B1@8 | Oracle@8 |
|---|---|---|---|---|---|
| 1.5B | ✅ 386b1b7b610d | 87 | 106 | 109 | 125 |
| 3B | ✅ f9564934b89e | 120 | 127 | 130 | 138 |
| 7B | ✅ 600e8a6cbfa0 | 130 | 135 | 137 | 139 |

### 実験② cf_live
- `slots_raw.jsonl` = **450 行** ✅
- **phase2_scores の欠落スロット = 0**（現行ファイル）。※ `_phase2_old/`（17:12 の退避）側には
  4 件（`HumanEval_81_numerical_letter_grade` の slots 1..4）の欠落があるが、**現行採点は 450/450 完備**。
  → ハンドオフ記載の「12 件欠落」は旧状態。**現行データでは欠落 0** を確認（要認識合わせ）。
- n=148: gemma `single=137 / harness=138 / oracle=138` ✅、gpt-oss `single=134 / harness=138 / oracle=138` ✅
- n=161: gpt-oss `single=140 / harness=144` ✅、gemma `single=146` ✅

### **gemma n=161 harness の 145 vs 146 — 原因を特定済み**
| 定義 | 値 | 差分タスク |
|---|---|---|
| `select_b`（`phase1.py` 正本：公開 IO 全通過クラスタ優先 → 多数決クラスタ優先） | **145** | — |
| 代替（公開 IO 通過が無い場合は **slot 0 を使う**） | 146 | **`HumanEval_116_sort_array`**（select_b は slot1 を選び hidden False / slot0 なら hidden True） |

### 実験③ 他ハーネス
| 項目 | 値 | 判定 |
|---|---|---|
| Aider `pub_pass` | 118/161 | ✅ |
| Aider hidden | 112/161（107/148） | ✅ |
| Aider `extract_failed` | 4（HE79 / HE91 / HE101 / HE153） | ✅ |
| Aider 訂正トークン | sent 145,666 + received 23,674 = **169,340** | ✅ |
| OpenCode `pub_pass` | 0/161 | ✅ |
| OpenCode hidden | 1/161 = **`HumanEval_51_remove_vowels`** のみ | ✅ |

## 4. 計測定義の差（生データのキーで確認）

| 項目 | mt1024 | cf_live | Aider / OpenCode |
|---|---|---|---|
| `n_hidden == 0` のタスク | `HumanEval_51_remove_vowels`（全 7 条件で同一） | 同 | 同 |
| temperature（slot0 / 実行値） | **0.0**（`slots[0].temperature`） | **0.0** | **null**（Aider/OpenCode とも記録なし、llama-server 既定 `0.8`） |
| トークンキー | `prompt_tokens` = `prompt_tokens_total`（同値・**キャッシュ込み総数**）、`completion_tokens` | `prompt_tokens` / `completion_tokens` / `total_tokens` / `reasoning_tokens`(null) / `cache_status`(HIT/MISS) | `prompt_tokens` / `completion_tokens` / `total_tokens` / `n_llm_calls` / `token_source`。**Aider 訂正値は `tokens_corrected.json` の sent / received** |
| time 定義 | `elapsed_s` = urllib 往復のみ（pubverify 含まず） | `elapsed_s` = 1 コールの HTTP 往復 | `api_elapsed_s` = サーバログの total time、`wall_sec_item` = CLI 起動込み実測 |
| seed/nondet | `seed_echo=False` → `nondeterministic=True` 全件 | — | — |
| `select_b` フォールバック | （同ロジック） | 公開 IO 無し時のフォールバックは **select_b の多数決クラスタ**（slot0 固定ではない） | — |

## 5. 確認したい点（**この 4 点の承認まで §2 以降に進みません**）

1. **`cf_live` gemma `n=161 harness` は 145 を採用**（`phase1.py` の `select_b` 正本）で良いですか？
   146 は「公開 IO 通過が無いとき slot 0 を使う」代替定義の値で、差分は `HumanEval_116_sort_array` の 1 問のみです。
2. **ハンドオフ記載の「phase2 12 スロット欠落」は現行データでは 0 件**でした（`_phase2_old` に 4 件の退避あり）。
   レポートには「欠落 0（旧退避に 4 件）」と記載して進めて良いですか？
3. **Aider/OpenCode の temperature が null（実効 llama-server 既定 0.8）** で、mt1024 `slot 0` / cf_live `slot 0` は **0.0**。
   したがって「単発同士」の比較（`mt1024 3B A` vs `Aider`）は温度交絡ありとして **注記付き・参考扱い**にし、
   主比較は「ハーネス同士（`3B B1@8` vs Aider 等）」にする、この扱いで良いですか？
4. **OpenCode の「全ステップ合計トークン」は復元不可**（保存した tail に step_finish が 1 件しか入っておらず、
   `tokens_corrected.json` の `last_step_total` 中央値 7,094 は下限値。1 問 2 ステップ = コール 2 回と判明）。
   レポートでは「**最終ステップ値（下限）**」と明記し「全ステップ合計」は **欠測 (N/A)** と記載して良いですか？
   （推定値を書く場合は「推定」と明記します）
