# REPORT_MT1024_DIAG — Phase 0 (mt1024) 回収ログのみを使う GPU ゼロ・オフライン診断

生成: `diag_mt1024_20261229/make_report.py` / 入力: `diag_summary.json`, `discrimination_failures_3b.json`, `k_curve_all_models.csv` / 図: `fig1_k_curve_walltime_fp.png`, `fig2_3b_vs_7b_paired.png`

> **位置づけ**: 本診断は探索的・オフライン事後解析である。事前登録 M=4（`H0_PHASE0_MT1024.md`）は**一切変更しない**。新規の推論・GPU 実行は行っていない。

---

## §1 入力ファイル一覧・SHA-256・config_hash・基準値アサート・タイマ定義

### 1-1 使用ファイル（`v5/main_v2_output/colab_paper_bench/colab_runs/`）

| model | phase1 raw JSONL | phase2 score JSONL | config_hash | tag | started |
|---|---|---|---|---|---|
| 1.5B | `full161_mt1024_qwen1.5b_20261228.jsonl` | `phase2_scores_full161_mt1024_qwen1.5b_20261228.jsonl` | `386b1b7b610d` | `qwen1.5b` | 2026-12-28 11:15 |
| 3B | `full161_mt1024_20261228.jsonl` | `phase2_scores_full161_mt1024_20261228.jsonl` | `f9564934b89e` | `qwen3b` | 2026-12-28 10:43 |
| 7B | `full161_mt1024_qwen7b_20261228.jsonl` | `phase2_scores_full161_mt1024_qwen7b_20261228.jsonl` | `600e8a6cbfa0` | `qwen7b` | 2026-12-28 11:33 |

* 3 モデルの phase1 raw は **ファイル名にモデル名が無いもの（`full161_mt1024_20261228.jsonl`）が 3B**。1.5B が `…qwen1.5b_…`、7B が `…qwen7b_…`。これは `.meta.json` の `tag` と中身の `config_hash` で同定した（決め打ちではない）。
* `config_hash` は **3 モデルで異なる**（`tag` が resolved config に含まれるため）。`H0_PHASE0_MT1024.md` が Colab の代表値として挙げる `f9564934b89e` は **3B** の値。

#### 実ファイル SHA-256（先頭 16 桁は 3 モデル全部で照合済み）

| file | sha256 |
|---|---|
| full161_mt1024_qwen1.5b_20261228.jsonl | `3502878e6ef0bd625e7db6b97471fc230b8c6ad3f90db31159197e32ef633203` |
| `full161_mt1024_qwen1.5b_20261228.meta.json` | `a0fecb99c496ecf24893f65ef3d419c0bd10012d9102bc8f31b01f14a6a0db1f` |
| `phase2_scores_full161_mt1024_qwen1.5b_20261228.jsonl` | `47e683fe627bb56f976e62d2066ed6483577eb9026e5b8eb95a28000f89cb647` |
| full161_mt1024_20261228.jsonl | `7d20535762405d843d87facdcfdec96f4ff28dce089f4708efa96b6470df8340` |
| `full161_mt1024_20261228.meta.json` | `6337d1ad2b63d4b1713e9479838689048ee4112671584363f936f6ba60daba89` |
| `phase2_scores_full161_mt1024_20261228.jsonl` | `4a7a397d4b9262dfbab5542008d565cd37968f5dfc6d943b14a39040f9a57dfb` |
| full161_mt1024_qwen7b_20261228.jsonl | `6b52c17505ebe2fe310db680b077886adfb3a91e68b5b7f37fec32d1fdabbbf6` |
| `full161_mt1024_qwen7b_20261228.meta.json` | `ef2a5474720bf0c55e702790be8820c71851e06bd0aa33c56690fffa6c5fc5f6` |
| `phase2_scores_full161_mt1024_qwen7b_20261228.jsonl` | `b3fd4993bf0c3e027c76b613d6c863fa9e614b169aaa762e7a588ce817989a7a` |

#### 凍結データ（照合結果）

| file | sha256 | 期待先頭 | 一致 |
|---|---|---|---|
| `items_full161.jsonl` | `2734faf7249d377f3d3f0ffb51d4757c36ef38ed7dd587e99f0f5529d5d4c74f` | `2734faf7249d377f` | **OK** |
| `tests_hidden_full161.jsonl` | `e549401d1e1e5e3039027b16344b52b484ce01f9490a7bae9e50d938a070364f` | `e549401d` | **OK** |
| `dataset_manifest.json` | `f4db39e5806231dd4b881ab2cec5190a36ea3b7b792a35eb35ad4acf15e40a31` | `f4db39e5` | **OK** |
| `items_full161.flags.json` | `9fac0a196240e10d8dce7bd7756c9b241b1bb8e1e4d901869192792b16fb3445` | `9fac0a19` | **OK** |
| `phase1.py` | `40401a7c31f58ccc2886a782067701428eb7705ed8e74f678b3815e68eabd399` | — | (読取のみ) |
| `phase2.py` | `f0605e9ed84a6937f1fb256e1b68c83ad4fa2b7c1b2e3b4f36adb5b8fcd8abc3` | — | (読取のみ) |
| `pubverify.js` | `fe26494f6c9886d89d291358b77639fea01c85a0050fea037976625f81d66112` | — | (読取のみ) |
| `analyze_ablation.py` | `9a387860f5b6242fef01be29a20b7630b8e0b6234a8e376116e12c3fee5788b0` | — | (読取のみ) |

* `flags.json` は **正本 `9fac0a19…` 版**（n_flagged=13、ラダー {'all': 161, 'minus_pub_io_bug': 156, 'minus_ext_dep_or_spec': 151, 'minus_no_pub_io': 148}）。旧版 `1c46757d…`・`phase1.py` 内 `TASK_FLAG_GROUPS`・`.meta.json` の `task_flag_groups`（3/4/5 の内訳）は**使用していない**。（`.meta.json` 側の内訳 `pub_io_bug:4` は正本の 5 件と食い違うが、本解析は `items_full161.flags.json` の実 SHA を確認した上でそちらを正本として採用した。）

### 1-2 基準値アサート（n=161）

| model | A (slot0) | B1@5 | B1@8 | Oracle@8 | 期待値と一致 |
|---|---:|---:|---:|---:|---|
| 1.5B | 87/161 | 106 | 109 | 125 | OK |
| 3B | 120/161 | 127 | 130 | 138 | OK |
| 7B | 130/161 | 135 | 137 | 139 | OK |

→ **全 4 指標 × 3 モデルが記録値と完全一致**（`A=87/106/109/125`, `120/127/130/138`, `130/135/137/139`）。

### 1-3 FP 率の分母定義（記録値 `.198 / .110 / .073` の特定）

記録値は **B1@5 の FP 率** と一致することが判明した（k=8 ではない）:

| model | 記録値 | 再現 (B1@5) | 分母 | 再現 (B1@8) | 分母 |
|---|---:|---|---:|---|---:|
| 1.5B | 0.198 | 0.1984 = 25/126 | 126 | 0.2061 = 27/131 | 131 |
| 3B | 0.110 | 0.1103 = 15/136 | 136 | 0.1079 = 15/139 | 139 |
| 7B | 0.073 | 0.0730 = 10/137 | 137 | 0.0791 = 11/139 | 139 |

* 分母は H0 文書の括弧内の数字 `(126/…) / (136/…) / (137/…)` と**一致**（B1@5 の分母）。
* **定義（確定）**: `FP 率 = #{B1 が選んだスロットが public_verdict=='pass' かつ隠しテスト FAIL} / #{B1 が選んだスロットが public_verdict=='pass'}`。
* `no_pub_io` フラグは**分母に自動的に含まれない**（`n_public_io==0` の 3 問は `public_verdict=='unverified'` で「pass」にならないため）。ラダー `n156/151/148` はこの FP の分母を変えない（下表の通り FP 値は不変）。
* 別列: **選別漏れ (FN)** = B1 が FAIL を選んだが Oracle@k には PASS がある件数。`pub_fail_hidden_pass_n` = 選んだスロットが公開 FAIL なのに隠しテストは PASS だった件数（＝フォールバック選別の当たり）。

### 1-4 `elapsed_s` / `timings` / VRAM の記録定義（`phase1.py` 実コード確認）

| 項目 | 実装 | 今回の扱い |
|---|---|---|
| `elapsed_s` | `phase1.py:388-392` `t0=time.time(); urlopen(...); el=time.time()-t0; elapsed_total+=el` / `:478` `round(elapsed_total,3)` | **llama-server への chat リクエスト往復時間の合計のみ**（prompt 評価＋生成）。**`pubverify.js`（Node VM）の実行時間は含まない**。多次ラウンド時は合算。 |
| `pubverify` の時間 | `phase1.py:489-503` `pub_verify()` が `subprocess.run([node …])` を `elapsed_s` の計測区間**外**で実行 | 上の分離が成立。実測差は §5-1 の `wall_sec_item − Σelapsed_s` で確認できる。 |
| `wall_sec_item` | `phase1.py:704` `round(time.time()-t_item,2)`（スロット生成・pubverify・FIX ループを全部含む） | 参考値として記録（§5-1）。 |
| `timings` | `phase1.py:390` `tim=doc.get('timings') or {}`、`:398-399` で `predicted_per_second` → `tps` にのみ使用。**dict 全体は JSONL に保存されない** | `cache_n` / `prompt_n` / `prompt_ms` / `predicted_ms` は **JSONL 未記録**。`tps` は生成速度のみ（prompt 評価を含まない）。 |
| VRAM / peak RAM | どの JSONL・`.meta.json`・probe にも**記録なし**（grep で `vram`/`memory`/`nvidia` 該当なし） | **未記録**（§3）。 |

* `select_b()` は `phase1.py:619-631`。本解析は同一実装を `diag_core.py:select_b` に移植して使用した。
* **重要な同定事実**: 全 k で `select_b` の選択スロット == 「最初に公開 IO を全通過したスロット」である（`B1_eq_io_first_n == FP 分母` が全 k・全モデルで成立）。理由は `public_values_key`（公開 IO の出力ベクトルの md5）が同じなら同一クラスタであり、全通過スロットは必ず同一 key になるため。
* その結果 `B1@8` が **slot 0（アンカー, T=0）を選ぶケースが 3B で 148/161 (91.9%)**、7B で 151/161 (93.8%)、1.5B で 120/161 (74.5%)。選別器は実質「アンカーが公開 IO を通ればアンカー勝ち」に退化している。

---

## §2 K=1..8 完全テーブルと 3B×K vs 7B×1 の直接比較

* 正答 = 隠しテスト PASS。`K=1..8` は「スロット 0..K−1 を使う」の意味。
* **early-stop OFF**: K 本すべて生成してから選別（`timings` は K 本分の `elapsed_s` 合計）。
* **early-stop ON**: 最初に公開 IO を全通過したスロットで即停止（公開 IO を通過するスロットが K 本中に無い場合は K 本生成して `select_b` フォールバック）。**そのため ON と OFF の正答数は同一**で、差は時間・トークンのみ。表の「公開 IO 通過で確定できた正答」列は「厳密に公開 IO で裏付けが取れた正答数」（= `io_first` の隠し PASS 数）。

#### n148 — K=1..8 完全テーブル（early-stop OFF、正答は B1 選別）

| model | K | 正答 B1@K | 正答率 | Oracle@K | 選別余力 | FP 分子/分母 | FP 率 | 選別漏れ | 平均 s | 中央値 s | p90 s | comp tok | prompt tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5B | 1 | 82 | 0.5541 | 82 | 0 | 15/96 | 0.1562 | 0 | 0.64 | 0.62 | 1.02 | 71 | 175 |
| 1.5B | 2 | 89 | 0.6014 | 93 | 4 | 20/109 | 0.1835 | 4 | 1.29 | 1.24 | 1.95 | 149 | 351 |
| 1.5B | 3 | 94 | 0.6351 | 100 | 6 | 21/115 | 0.1826 | 6 | 1.93 | 1.85 | 2.92 | 225 | 526 |
| 1.5B | 4 | 98 | 0.6622 | 104 | 6 | 24/122 | 0.1967 | 6 | 2.56 | 2.50 | 4.01 | 300 | 701 |
| 1.5B | 5 | 101 | 0.6824 | 108 | 7 | 25/126 | 0.1984 | 7 | 3.18 | 3.11 | 4.83 | 374 | 876 |
| 1.5B | 6 | 102 | 0.6892 | 111 | 9 | 25/127 | 0.1969 | 9 | 3.81 | 3.72 | 5.75 | 448 | 1052 |
| 1.5B | 7 | 103 | 0.6959 | 115 | 12 | 26/129 | 0.2016 | 12 | 4.40 | 4.23 | 6.55 | 519 | 1227 |
| 1.5B | 8 | 104 | 0.7027 | 117 | 13 | 27/131 | 0.2061 | 13 | 5.03 | 4.80 | 7.57 | 592 | 1402 |
| 3B | 1 | 114 | 0.7703 | 114 | 0 | 13/127 | 0.1024 | 0 | 1.35 | 1.30 | 2.14 | 94 | 175 |
| 3B | 2 | 118 | 0.7973 | 123 | 5 | 13/131 | 0.0992 | 5 | 2.69 | 2.60 | 4.29 | 191 | 351 |
| 3B | 3 | 119 | 0.8041 | 125 | 6 | 14/133 | 0.1053 | 6 | 3.98 | 3.81 | 6.13 | 283 | 526 |
| 3B | 4 | 120 | 0.8108 | 127 | 7 | 14/134 | 0.1045 | 7 | 5.34 | 5.20 | 8.15 | 382 | 701 |
| 3B | 5 | 121 | 0.8176 | 128 | 7 | 15/136 | 0.1103 | 7 | 6.71 | 6.46 | 10.33 | 481 | 876 |
| 3B | 6 | 122 | 0.8243 | 129 | 7 | 15/137 | 0.1095 | 7 | 8.05 | 7.75 | 12.55 | 577 | 1052 |
| 3B | 7 | 124 | 0.8378 | 131 | 7 | 15/139 | 0.1079 | 7 | 9.39 | 9.09 | 14.48 | 674 | 1227 |
| 3B | 8 | 124 | 0.8378 | 131 | 7 | 15/139 | 0.1079 | 7 | 10.71 | 10.30 | 16.66 | 769 | 1402 |
| 7B | 1 | 123 | 0.8311 | 123 | 0 | 8/130 | 0.0615 | 0 | 2.61 | 2.50 | 4.25 | 82 | 175 |
| 7B | 2 | 125 | 0.8446 | 126 | 1 | 9/133 | 0.0677 | 1 | 5.10 | 4.88 | 8.21 | 164 | 351 |
| 7B | 3 | 126 | 0.8514 | 128 | 2 | 10/135 | 0.0741 | 2 | 7.55 | 7.33 | 12.29 | 244 | 526 |
| 7B | 4 | 127 | 0.8581 | 129 | 2 | 10/136 | 0.0735 | 2 | 10.04 | 9.57 | 16.13 | 325 | 701 |
| 7B | 5 | 128 | 0.8649 | 130 | 2 | 10/137 | 0.0730 | 2 | 12.53 | 11.84 | 20.01 | 407 | 876 |
| 7B | 6 | 129 | 0.8716 | 131 | 2 | 10/138 | 0.0725 | 2 | 15.03 | 14.46 | 24.53 | 488 | 1052 |
| 7B | 7 | 129 | 0.8716 | 131 | 2 | 10/138 | 0.0725 | 2 | 17.55 | 17.12 | 28.25 | 570 | 1227 |
| 7B | 8 | 129 | 0.8716 | 131 | 2 | 11/139 | 0.0791 | 2 | 20.04 | 19.20 | 32.73 | 652 | 1402 |

#### n161 — K=1..8 完全テーブル（early-stop OFF、正答は B1 選別）

| model | K | 正答 B1@K | 正答率 | Oracle@K | 選別余力 | FP 分子/分母 | FP 率 | 選別漏れ | 平均 s | 中央値 s | p90 s | comp tok | prompt tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5B | 1 | 87 | 0.5404 | 87 | 0 | 15/96 | 0.1562 | 0 | 0.64 | 0.62 | 1.03 | 72 | 177 |
| 1.5B | 2 | 94 | 0.5839 | 101 | 7 | 20/109 | 0.1835 | 7 | 1.31 | 1.24 | 2.05 | 152 | 354 |
| 1.5B | 3 | 99 | 0.6149 | 108 | 9 | 21/115 | 0.1826 | 9 | 1.96 | 1.85 | 3.27 | 229 | 531 |
| 1.5B | 4 | 103 | 0.6398 | 112 | 9 | 24/122 | 0.1967 | 9 | 2.60 | 2.51 | 4.24 | 306 | 708 |
| 1.5B | 5 | 106 | 0.6584 | 116 | 10 | 25/126 | 0.1984 | 10 | 3.23 | 3.11 | 4.97 | 380 | 885 |
| 1.5B | 6 | 107 | 0.6646 | 119 | 12 | 25/127 | 0.1969 | 12 | 3.86 | 3.76 | 5.81 | 455 | 1061 |
| 1.5B | 7 | 108 | 0.6708 | 123 | 15 | 26/129 | 0.2016 | 15 | 4.47 | 4.23 | 6.80 | 527 | 1238 |
| 1.5B | 8 | 109 | 0.6770 | 125 | 16 | 27/131 | 0.2061 | 16 | 5.10 | 4.81 | 7.81 | 601 | 1415 |
| 3B | 1 | 120 | 0.7453 | 120 | 0 | 13/127 | 0.1024 | 0 | 1.37 | 1.29 | 2.21 | 95 | 177 |
| 3B | 2 | 124 | 0.7702 | 129 | 5 | 13/131 | 0.0992 | 5 | 2.71 | 2.55 | 4.39 | 192 | 354 |
| 3B | 3 | 125 | 0.7764 | 131 | 6 | 14/133 | 0.1053 | 6 | 3.99 | 3.78 | 6.33 | 285 | 531 |
| 3B | 4 | 126 | 0.7826 | 133 | 7 | 14/134 | 0.1045 | 7 | 5.37 | 5.14 | 8.34 | 384 | 708 |
| 3B | 5 | 127 | 0.7888 | 135 | 8 | 15/136 | 0.1103 | 8 | 6.74 | 6.45 | 10.55 | 483 | 885 |
| 3B | 6 | 128 | 0.7950 | 136 | 8 | 15/137 | 0.1095 | 8 | 8.08 | 7.66 | 12.78 | 579 | 1061 |
| 3B | 7 | 130 | 0.8075 | 138 | 8 | 15/139 | 0.1079 | 8 | 9.43 | 9.07 | 14.92 | 677 | 1238 |
| 3B | 8 | 130 | 0.8075 | 138 | 8 | 15/139 | 0.1079 | 8 | 10.75 | 10.30 | 17.11 | 772 | 1415 |
| 7B | 1 | 130 | 0.8075 | 130 | 0 | 8/130 | 0.0615 | 0 | 2.61 | 2.49 | 4.23 | 82 | 177 |
| 7B | 2 | 132 | 0.8199 | 134 | 2 | 9/133 | 0.0677 | 2 | 5.11 | 4.87 | 8.24 | 164 | 354 |
| 7B | 3 | 133 | 0.8261 | 136 | 3 | 10/135 | 0.0741 | 3 | 7.56 | 7.32 | 12.29 | 244 | 531 |
| 7B | 4 | 134 | 0.8323 | 137 | 3 | 10/136 | 0.0735 | 3 | 10.05 | 9.56 | 16.23 | 325 | 708 |
| 7B | 5 | 135 | 0.8385 | 138 | 3 | 10/137 | 0.0730 | 3 | 12.54 | 11.77 | 20.39 | 407 | 885 |
| 7B | 6 | 136 | 0.8447 | 139 | 3 | 10/138 | 0.0725 | 3 | 15.06 | 14.66 | 24.61 | 489 | 1061 |
| 7B | 7 | 136 | 0.8447 | 139 | 3 | 10/138 | 0.0725 | 3 | 17.58 | 17.06 | 28.66 | 572 | 1238 |
| 7B | 8 | 137 | 0.8509 | 139 | 2 | 11/139 | 0.0791 | 2 | 20.07 | 18.93 | 32.91 | 653 | 1415 |

### 感度 n=156 / n=151（正答と FP のみ）

| model | subset | B1@8 | Oracle@8 | FP@5 | FP@8 |
|---|---|---:|---:|---:|---:|
| 1.5B | n161 | 109/161 = 0.6770 | 125 | 25/126 = 0.1984 | 27/131 = 0.2061 |
| 1.5B | n156 | 105/156 = 0.6731 | 120 | 25/126 = 0.1984 | 27/131 = 0.2061 |
| 1.5B | n151 | 105/151 = 0.6954 | 119 | 25/126 = 0.1984 | 27/131 = 0.2061 |
| 1.5B | n148 | 104/148 = 0.7027 | 117 | 25/126 = 0.1984 | 27/131 = 0.2061 |
| 3B | n161 | 130/161 = 0.8075 | 138 | 15/136 = 0.1103 | 15/139 = 0.1079 |
| 3B | n156 | 125/156 = 0.8013 | 133 | 15/136 = 0.1103 | 15/139 = 0.1079 |
| 3B | n151 | 125/151 = 0.8278 | 132 | 15/136 = 0.1103 | 15/139 = 0.1079 |
| 3B | n148 | 124/148 = 0.8378 | 131 | 15/136 = 0.1103 | 15/139 = 0.1079 |
| 7B | n161 | 137/161 = 0.8509 | 139 | 10/137 = 0.0730 | 11/139 = 0.0791 |
| 7B | n156 | 132/156 = 0.8462 | 134 | 10/137 = 0.0730 | 11/139 = 0.0791 |
| 7B | n151 | 131/151 = 0.8675 | 133 | 10/137 = 0.0730 | 11/139 = 0.0791 |
| 7B | n148 | 129/148 = 0.8716 | 131 | 10/137 = 0.0730 | 11/139 = 0.0791 |

#### n148 — early-stop ON（最初の公開 IO 全通過で停止）

| model | K | 平均生成本数 | 平均 s | 中央値 s | p90 s | comp tok | 公開IO通過で確定できた正答 | B1@K(=OFF 正答) | B1 と io_first のスロット一致 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5B | 1 | 1.00 | 0.64 | 0.62 | 1.02 | 71 | 81 | 82 | 96/148 |
| 1.5B | 2 | 1.35 | 0.92 | 0.74 | 1.68 | 106 | 89 | 89 | 109/148 |
| 1.5B | 3 | 1.61 | 1.11 | 0.82 | 2.43 | 128 | 94 | 94 | 115/148 |
| 1.5B | 4 | 1.84 | 1.28 | 0.82 | 2.95 | 147 | 98 | 98 | 122/148 |
| 1.5B | 5 | 2.01 | 1.40 | 0.82 | 3.22 | 162 | 101 | 101 | 126/148 |
| 1.5B | 6 | 2.16 | 1.49 | 0.82 | 3.41 | 173 | 102 | 102 | 127/148 |
| 1.5B | 7 | 2.30 | 1.58 | 0.82 | 3.84 | 183 | 103 | 103 | 129/148 |
| 1.5B | 8 | 2.43 | 1.66 | 0.82 | 4.31 | 193 | 104 | 104 | 131/148 |
| 3B | 1 | 1.00 | 1.35 | 1.30 | 2.14 | 94 | 114 | 114 | 127/148 |
| 3B | 2 | 1.14 | 1.58 | 1.38 | 2.90 | 110 | 118 | 118 | 131/148 |
| 3B | 3 | 1.26 | 1.74 | 1.38 | 3.48 | 122 | 119 | 119 | 133/148 |
| 3B | 4 | 1.36 | 1.88 | 1.39 | 3.89 | 132 | 120 | 120 | 134/148 |
| 3B | 5 | 1.45 | 2.03 | 1.39 | 4.56 | 142 | 121 | 121 | 136/148 |
| 3B | 6 | 1.53 | 2.14 | 1.39 | 4.70 | 150 | 122 | 122 | 137/148 |
| 3B | 7 | 1.61 | 2.23 | 1.39 | 4.70 | 157 | 124 | 124 | 139/148 |
| 3B | 8 | 1.67 | 2.31 | 1.39 | 4.70 | 163 | 124 | 124 | 139/148 |
| 7B | 1 | 1.00 | 2.61 | 2.50 | 4.25 | 82 | 122 | 123 | 130/148 |
| 7B | 2 | 1.12 | 3.00 | 2.56 | 5.03 | 95 | 124 | 125 | 133/148 |
| 7B | 3 | 1.22 | 3.30 | 2.62 | 6.15 | 105 | 125 | 126 | 135/148 |
| 7B | 4 | 1.31 | 3.59 | 2.65 | 6.15 | 114 | 126 | 127 | 136/148 |
| 7B | 5 | 1.39 | 3.85 | 2.65 | 6.15 | 123 | 127 | 128 | 137/148 |
| 7B | 6 | 1.47 | 4.11 | 2.65 | 6.26 | 131 | 128 | 129 | 138/148 |
| 7B | 7 | 1.53 | 4.33 | 2.65 | 6.92 | 138 | 128 | 129 | 138/148 |
| 7B | 8 | 1.60 | 4.58 | 2.65 | 7.47 | 146 | 128 | 129 | 139/148 |

#### n161 — early-stop ON（最初の公開 IO 全通過で停止）

| model | K | 平均生成本数 | 平均 s | 中央値 s | p90 s | comp tok | 公開IO通過で確定できた正答 | B1@K(=OFF 正答) | B1 と io_first のスロット一致 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5B | 1 | 1.00 | 0.64 | 0.62 | 1.03 | 72 | 81 | 87 | 96/161 |
| 1.5B | 2 | 1.40 | 0.97 | 0.78 | 1.81 | 112 | 89 | 94 | 109/161 |
| 1.5B | 3 | 1.73 | 1.21 | 0.85 | 2.50 | 139 | 94 | 99 | 115/161 |
| 1.5B | 4 | 2.01 | 1.42 | 0.85 | 3.22 | 165 | 98 | 103 | 122/161 |
| 1.5B | 5 | 2.25 | 1.59 | 0.85 | 3.62 | 185 | 101 | 106 | 126/161 |
| 1.5B | 6 | 2.47 | 1.73 | 0.85 | 4.24 | 202 | 102 | 107 | 127/161 |
| 1.5B | 7 | 2.68 | 1.88 | 0.85 | 4.79 | 219 | 103 | 108 | 129/161 |
| 1.5B | 8 | 2.88 | 2.01 | 0.85 | 5.41 | 234 | 104 | 109 | 131/161 |
| 3B | 1 | 1.00 | 1.37 | 1.29 | 2.21 | 95 | 114 | 120 | 127/161 |
| 3B | 2 | 1.21 | 1.68 | 1.41 | 3.28 | 118 | 118 | 124 | 131/161 |
| 3B | 3 | 1.40 | 1.94 | 1.43 | 3.78 | 136 | 119 | 125 | 133/161 |
| 3B | 4 | 1.57 | 2.19 | 1.47 | 4.53 | 154 | 120 | 126 | 134/161 |
| 3B | 5 | 1.74 | 2.43 | 1.48 | 5.77 | 172 | 121 | 127 | 136/161 |
| 3B | 6 | 1.89 | 2.64 | 1.48 | 6.64 | 187 | 122 | 128 | 137/161 |
| 3B | 7 | 2.04 | 2.85 | 1.48 | 7.82 | 202 | 124 | 130 | 139/161 |
| 3B | 8 | 2.18 | 3.03 | 1.48 | 8.53 | 215 | 124 | 130 | 139/161 |
| 7B | 1 | 1.00 | 2.61 | 2.49 | 4.23 | 82 | 122 | 130 | 130/161 |
| 7B | 2 | 1.19 | 3.17 | 2.64 | 5.85 | 100 | 124 | 132 | 133/161 |
| 7B | 3 | 1.37 | 3.66 | 2.73 | 7.77 | 116 | 125 | 133 | 135/161 |
| 7B | 4 | 1.53 | 4.12 | 2.75 | 9.58 | 131 | 126 | 134 | 136/161 |
| 7B | 5 | 1.68 | 4.56 | 2.75 | 11.70 | 146 | 127 | 135 | 137/161 |
| 7B | 6 | 1.83 | 5.02 | 2.75 | 14.11 | 161 | 128 | 136 | 138/161 |
| 7B | 7 | 1.98 | 5.43 | 2.75 | 16.46 | 174 | 128 | 136 | 138/161 |
| 7B | 8 | 2.12 | 5.86 | 2.75 | 16.93 | 188 | 128 | 137 | 139/161 |

#### n148 — 3B×K vs 7B×1（slot 0, T=0）直接比較

7B×1 基準線: 正答 **123/148 = 0.8311**, 平均 **2.605 s/問**, comp 81.8 tok

| K | mode | 時間比 3B×K / 7B×1 | トークン比 | 正答差（3B−7B） |
|---:|---|---:|---:|---:|
| 1 | OFF | 0.519 | 1.148 | -9 |
| 1 | ON | 0.519 | 1.148 | -9 |
| 2 | OFF | 1.033 | 2.331 | -5 |
| 2 | ON | 0.605 | 1.344 | -5 |
| 3 | OFF | 1.526 | 3.464 | -4 |
| 3 | ON | 0.668 | 1.489 | -4 |
| 4 | OFF | 2.049 | 4.666 | -3 |
| 4 | ON | 0.721 | 1.613 | -3 |
| 5 | OFF | 2.576 | 5.878 | -2 |
| 5 | ON | 0.777 | 1.741 | -2 |
| 6 | OFF | 3.089 | 7.057 | -1 |
| 6 | ON | 0.820 | 1.838 | -1 |
| 7 | OFF | 3.603 | 8.239 | +1 |
| 7 | ON | 0.855 | 1.918 | +1 |
| 8 | OFF | 4.110 | 9.405 | +1 |
| 8 | ON | 0.887 | 1.991 | +1 |

#### n161 — 3B×K vs 7B×1（slot 0, T=0）直接比較

7B×1 基準線: 正答 **130/161 = 0.8075**, 平均 **2.605 s/問**, comp 81.7 tok

| K | mode | 時間比 3B×K / 7B×1 | トークン比 | 正答差（3B−7B） |
|---:|---|---:|---:|---:|
| 1 | OFF | 0.525 | 1.162 | -10 |
| 1 | ON | 0.525 | 1.162 | -16 |
| 2 | OFF | 1.040 | 2.347 | -6 |
| 2 | ON | 0.646 | 1.439 | -12 |
| 3 | OFF | 1.533 | 3.482 | -5 |
| 3 | ON | 0.744 | 1.665 | -11 |
| 4 | OFF | 2.059 | 4.694 | -4 |
| 4 | ON | 0.839 | 1.885 | -10 |
| 5 | OFF | 2.587 | 5.906 | -3 |
| 5 | ON | 0.933 | 2.100 | -9 |
| 6 | OFF | 3.100 | 7.087 | -2 |
| 6 | ON | 1.014 | 2.286 | -8 |
| 7 | OFF | 3.620 | 8.282 | +0 |
| 7 | ON | 1.094 | 2.467 | -6 |
| 8 | OFF | 4.128 | 9.450 | +0 |
| 8 | ON | 1.165 | 2.630 | -6 |

#### n148 — 不一致ペアと両側 exact McNemar p

| 比較 | A 正答 | B 正答 | A のみ正 | B のみ正 | p (両側 exact) |
|---|---:|---:|---:|---:|---:|
| 3B B1@1 vs 7B A slot0 | 114/148 | 123/148 | 4 | 13 | 0.0490 |
| 3B B1@3 vs 7B A slot0 | 119/148 | 123/148 | 5 | 9 | 0.4239 |
| 3B B1@5 vs 7B A slot0 | 121/148 | 123/148 | 6 | 8 | 0.7905 |
| 3B B1@8 vs 7B A slot0 | 124/148 | 123/148 | 7 | 6 | 1.0000 |
| 3B B1@8 vs 7B B1@8 | 124/148 | 129/148 | 3 | 8 | 0.2266 |
| 3B B1@8 vs 3B A | 124/148 | 114/148 | 10 | 0 | 0.0020 |

#### n161 — 不一致ペアと両側 exact McNemar p

| 比較 | A 正答 | B 正答 | A のみ正 | B のみ正 | p (両側 exact) |
|---|---:|---:|---:|---:|---:|
| 3B B1@1 vs 7B A slot0 | 120/161 | 130/161 | 4 | 14 | 0.0309 |
| 3B B1@3 vs 7B A slot0 | 125/161 | 130/161 | 5 | 10 | 0.3018 |
| 3B B1@5 vs 7B A slot0 | 127/161 | 130/161 | 6 | 9 | 0.6072 |
| 3B B1@8 vs 7B A slot0 | 130/161 | 130/161 | 7 | 7 | 1.0000 |
| 3B B1@8 vs 7B B1@8 | 130/161 | 137/161 | 3 | 10 | 0.0923 |
| 3B B1@8 vs 3B A | 130/161 | 120/161 | 10 | 0 | 0.0020 |

---

## §3 メモリ・ハードウェア観点

### 3-1 実測記録の有無

| 項目 | 状態 |
|---|---|
| peak VRAM | **未記録**（JSONL / `.meta.json` / probe のいずれにも該当フィールド無し） |
| peak RAM | **未記録** |
| GPU 種別 | Colab T4 と `H0_PHASE0_MT1024.md` に記載（ログ内には無し） |
| `n_gpu_layers` / offload 設定 | **未記録** |
| `timings.cache_n`（prompt cache ヒット数） | **JSONL 未記録**（probe では `cache_n=33/34` を確認: スモークの 1 リクエスト時点では KV prompt cache が効いていた） |
| `timings.prompt_ms` / `predicted_ms` | **JSONL 未記録**（`tps` のみ保存） |

### 3-2 参考差分（**[理論/未実測]** ラベル付き・実測値ではない）

* `[理論/未実測]` GGUF はローカルに存在せず（プロジェクト内検索で 0 件）、サイズは未検証。Q4_K_M は概ね 4.5〜5 bit/weight 程度と言われるが**本ログからの実測ではない**。

| model | params (公称) | 参考サイズ [理論/未実測] | 3B 比 |
|---|---:|---|---:|
| 1.5B | 1.54B | 約 1.0 GB 程度 | 0.5× |
| 3B | 3.09B | 約 1.9 GB 程度 | 1.0× |
| 7B | 7.62B | 約 4.7 GB 程度 | 2.3× |

* **ログから言えること（実測ベース）**: 同一リクエスト形状での生成速度は 1.5B = 119.8 tok/s, 3B = 72.6 tok/s, 7B = 32.8 tok/s（n=148 averaging）。これは 7B/3B で約 0.45× の速度差で、パラメータ比 2.3× より小さい（= 小モデル側が効率で不利）。
* **「3B の方が省メモリ」はいえるが、量は測っていない**。したがって「3B×K が 7B×1 より少ない VRAM」とは**書かない**（K は同時常駐数を増やすものではなく逐次なので、VRAM は batching なしなら 3B 単体 ≒ 一定）。

---
---

## §4 テスト識別失敗の解剖（3B: 8 問 / 7B: 2 問 / 1.5B: 16 問）

**定義**: 選別失敗 = `Oracle@8` は PASS だが `B1@8` が選んだスロットは FAIL。3B は `138 − 130 = 8` 問。8 問すべてで **B1 が選んだのは slot 0（アンカー）**である。

**E2a 判定の基準（期待値なし Differential Testing）**: 公開 IO を通過した候補同士を、仕様から導ける境界値・ランダム入力で走らせ「出力割れ／クラッシュ」を検出し、**多数決クラスタ**で選ぶ、という運用を前提に、`公開 IO 通過スロットのうち隠し PASS が過半数か` を代理指標にした（過半数なら多数決が正解側に倒れる）。`◎ 有望 / △ 条件付き / ✕ 無理`。

| task_id | フラグ | n_pub_IO | 公開通過 | うち隠しPASS | 多数決の見込み |
|---|---|---:|---:|---:|---|
| `HumanEval_17_parse_music` | - | 1 | 8 | 1 | ✕ |
| `HumanEval_98_count_upper` | - | 3 | 7 | 6 | ◎ |
| `HumanEval_99_closest_integer` | - | 2 | 8 | 5 | ◎ |
| `HumanEval_119_match_parens` | - | 2 | 7 | 5 | ◎ |
| `HumanEval_140_fix_spaces` | - | 4 | 0 | 0 | ✕ |
| `HumanEval_148_bf` | ext_dep_or_spec | 3 | 0 | 0 | ✕ |
| `HumanEval_151_double_the_difference` | - | 4 | 8 | 3 | △ |
| `HumanEval_155_even_odd_count` | - | 2 | 8 | 3 | △ |

### 4-1 `HumanEval_17_parse_music`

* フラグ: `なし` / diff_tier: `easy` / 公開 IO 例数: 1 / 隠し assert 数: 5
* 公開例: calls=['parse_music("o o| .| o| o| .| .| .| .| o o")'] → expects=`['[4, 2, 1, 2, 2, 1, 1, 1, 1, 4, 4]']`
* **B1 が選んだスロット: `slot 0` （公開 pass / 隠し Other）** / 隠し PASS スロット: `[3]`

| slot | 公開判定 | 公開 n_ok/tot | 隠し PASS | 隠しクラス | finish | code長 | mean_lp | key |
|---:|---|---:|---|---|---|---:|---:|---|
| 0 | pass | 1/1 | fail | Other | stop | 284 | -0.0653 | `a80c77c81f` |
| 1 | pass | 1/1 | fail | AssertionFail | stop | 206 | -0.1258 | `a80c77c81f` |
| 2 | pass | 1/1 | fail | AssertionFail | stop | 213 | -0.1511 | `a80c77c81f` |
| 3 | pass | 1/1 | PASS | - | stop | 456 | -0.1092 | `a80c77c81f` |
| 4 | pass | 1/1 | fail | Other | stop | 279 | -0.1202 | `a80c77c81f` |
| 5 | pass | 1/1 | fail | Other | stop | 356 | -0.1154 | `a80c77c81f` |
| 6 | pass | 1/1 | fail | Other | stop | 331 | -0.1017 | `a80c77c81f` |
| 7 | pass | 1/1 | fail | AssertionFail | stop | 290 | -0.137 | `a80c77c81f` |

**隠しテストの追加ケース（公開に無い入力）**:
* `assert.deepEqual(candidate(""),[]);`
* `assert.deepEqual(candidate("o o o o"),[4, 4, 4, 4]);`
* `assert.deepEqual(candidate(".| .| .| .|"),[1, 1, 1, 1]);`
* `assert.deepEqual(candidate("o| o| .| .| o o o o"),[2, 2, 1, 1, 4, 4, 4, 4]);`
* `assert.deepEqual(candidate("o| .| o| .| o o| o o|"),[2, 1, 2, 1, 4, 2, 4, 2]);`

**選ばれたコード（slot 0）**:
```js
function parse_music(music_string){
  return music_string.split(' ').map(note => {
    switch(note) {
      case 'o':
        return 4;
      case 'o|':
        return 2;
      case '.|':
        return 1;
      default:
        throw new Error(`Invalid note: ${note}`);
    }
  });
}
```
**隠し PASS 側（slot 3）**:
```js
function parse_music(music_string){
    let notes = music_string.split(' ');
    let beats = [];
    for(let note of notes){
        switch(note){
            case 'o':
                beats.push(4);
                break;
            case 'o|':
                beats.push(2);
                break;
            case '.|':
                beats.push(1);
                break;
            default:
                break;
        }
    }
    return beats;
}
```
**隠しテストで落ちた理由**: 選ばれたコードは公開 IO 1/1 を通過しているが 隠しクラス `Other`。公開例は `"o o| .| …"` の 1 例のみ。選ばれた slot0 は `default: throw new Error(...)` なので、隠しテストの `candidate("")`（`"".split(" ")` = `[""]`）で **例外送出**（クラス `Other`）。正しい slot3 は `default: break` で `[]` を返す。**vocabulary 外トークン（空文字）が公開に無い**ため通過した。

**E2a（期待値なし Differential Testing）の見込み: 判定 `✕`** — 公開 IO 通過 8 本のうち隠し PASS は **1 本のみ**（slot3）。差分テストは「衝突の検出」はできる（slot0 は未知トークンで throw、slot3 は無視）が、どちらが正しいかを多数決で決めると **誤答側 7 本**を選ぶ。期待値なしでは正解を同定できない。

### 4-2 `HumanEval_98_count_upper`

* フラグ: `なし` / diff_tier: `medium` / 公開 IO 例数: 3 / 隠し assert 数: 7
* 公開例: calls=['count_upper("aBCdEf")', 'count_upper("abcdefg")', 'count_upper("dBBE")'] → expects=`['1', '0', '0']`
* **B1 が選んだスロット: `slot 0` （公開 pass / 隠し AssertionFail）** / 隠し PASS スロット: `[1, 2, 3, 5, 6, 7]`

| slot | 公開判定 | 公開 n_ok/tot | 隠し PASS | 隠しクラス | finish | code長 | mean_lp | key |
|---:|---|---:|---|---|---|---:|---:|---|
| 0 | pass | 3/3 | fail | AssertionFail | stop | 176 | -0.0985 | `e558e13fbe` |
| 1 | pass | 3/3 | PASS | - | stop | 212 | -0.0881 | `e558e13fbe` |
| 2 | pass | 3/3 | PASS | - | stop | 232 | -0.0522 | `e558e13fbe` |
| 3 | pass | 3/3 | PASS | - | stop | 229 | -0.0613 | `e558e13fbe` |
| 4 | fail | 2/3 | fail | AssertionFail | stop | 181 | -0.0887 | `2b14ee6851` |
| 5 | pass | 3/3 | PASS | - | stop | 191 | -0.0522 | `e558e13fbe` |
| 6 | pass | 3/3 | PASS | - | stop | 190 | -0.0702 | `e558e13fbe` |
| 7 | pass | 3/3 | PASS | - | stop | 242 | -0.0684 | `e558e13fbe` |

**隠しテストの追加ケース（公開に無い入力）**:
* `assert.deepEqual(candidate("aBCdEf"),1);`
* `assert.deepEqual(candidate("abcdefg"),0);`
* `assert.deepEqual(candidate("dBBE"),0);`
* `assert.deepEqual(candidate("B"),0);`
* `assert.deepEqual(candidate("U"),1);`
* `assert.deepEqual(candidate(""),0);`
* `assert.deepEqual(candidate("EEEE"),2);`

**選ばれたコード（slot 0）**:
```js
function count_upper(s){
  let count = 0;
  for(let i = 0; i < s.length; i += 2){
    if(s[i] >= 'A' && s[i] <= 'Z' && s[i] === 'E'){
      count++;
    }
  }
  return count;
}
```
**隠し PASS 側（slot 1）**:
```js
function count_upper(s) {
    let count = 0;
    for (let i = 0; i < s.length; i += 2) {
        if (s[i] >= 'A' && s[i] <= 'Z' && s[i].match(/[AEIOU]/)) {
            count++;
        }
    }
    return count;
}
```
**隠しテストで落ちた理由**: 選ばれたコードは公開 IO 3/3 を通過しているが 隠しクラス `AssertionFail`。slot0 は `s[i] === 'E'` と **文字を E に固定**（本来は「大文字かつ母音」）。公開 3 例の偶数添字の大文字は E だけだったため 3/3 通過。隠し `candidate("U")` → 期待 1、slot0 は 0 で AssertionFail。**過剰特殊化**（学習データの偶然一致）。

**E2a（期待値なし Differential Testing）の見込み: 判定 `◎`** — 公開 IO 通過 7 本のうち隠し PASS は **6 本**。slot0 は「大文字かつ文字が E」という**過剰特殊化**（`s[i] === 'E'`）で、公開 3 例がたまたま E しか含まないため通ってしまう。任意の大文字母音（例 "U"）を 1 入力流すだけで出力が割れ、多数派（6/7）が正解側。

### 4-3 `HumanEval_99_closest_integer`

* フラグ: `なし` / diff_tier: `hard` / 公開 IO 例数: 2 / 隠し assert 数: 5
* 公開例: calls=['closest_integer("10")', 'closest_integer("15.3")'] → expects=`['10', '15']`
* **B1 が選んだスロット: `slot 0` （公開 pass / 隠し AssertionFail）** / 隠し PASS スロット: `[1, 2, 3, 4, 6]`

| slot | 公開判定 | 公開 n_ok/tot | 隠し PASS | 隠しクラス | finish | code長 | mean_lp | key |
|---:|---|---:|---|---|---|---:|---:|---|
| 0 | pass | 2/2 | fail | AssertionFail | stop | 364 | -0.1287 | `4781a5cb5b` |
| 1 | pass | 2/2 | PASS | - | stop | 350 | -0.1724 | `4781a5cb5b` |
| 2 | pass | 2/2 | PASS | - | stop | 103 | -0.4158 | `4781a5cb5b` |
| 3 | pass | 2/2 | PASS | - | stop | 748 | -0.1587 | `4781a5cb5b` |
| 4 | pass | 2/2 | PASS | - | stop | 629 | -0.1394 | `4781a5cb5b` |
| 5 | pass | 2/2 | fail | AssertionFail | stop | 456 | -0.3017 | `4781a5cb5b` |
| 6 | pass | 2/2 | PASS | - | stop | 227 | -0.1044 | `4781a5cb5b` |
| 7 | pass | 2/2 | fail | AssertionFail | stop | 217 | -0.1622 | `4781a5cb5b` |

**隠しテストの追加ケース（公開に無い入力）**:
* `assert.deepEqual(candidate("10"),10);`
* `assert.deepEqual(candidate("14.5"),15);`
* `assert.deepEqual(candidate("-15.5"),-16);`
* `assert.deepEqual(candidate("15.3"),15);`
* `assert.deepEqual(candidate("0"),0);`

**選ばれたコード（slot 0）**:
```js
function closest_integer(value) {
  const num = parseFloat(value);
  const rounded = Math.round(num);
  const floor = Math.floor(num);
  const ceil = Math.ceil(num);

  if (num > 0) {
    return rounded === num ? rounded : (num - floor > ceil - num ? ceil : floor);
  } else {
    return rounded === num ? rounded : (ceil - num > num - floor ? floor : ceil);
  }
}
```
**隠し PASS 側（slot 1）**:
```js
function closest_integer(value){
    let num = parseFloat(value);
    if (isNaN(num)) return null; // Handle invalid input

    let rounded = Math.round(num);

    // Check if the number is equidistant from two integers
    if (Math.abs(num - rounded) === 0.5) {
        return num > 0 ? Math.ceil(num) : Math.floor(num);
    }

    return rounded;
}
```
**隠しテストで落ちた理由**: 選ばれたコードは公開 IO 2/2 を通過しているが 隠しクラス `AssertionFail`。slot0 は `Math.round` を使っており、**負の .5 の丸め方向**が仕様と逆。隠し `candidate("-15.5")`  expecting -16 に対し slot0 は -15。公開 2 例（"10", "15.3"）は非 .5 なので露出しない。**境界値（.5・負数）**。

**E2a（期待値なし Differential Testing）の見込み: 判定 `◎`** — 公開 IO 通過 8 本のうち隠し PASS 5 本。slot0 は **.5 の丸め方向**（`-15.5`）を誤る（`Math.round(-15.5)=-15` 側に倒す）。境界値 `"-15.5"` を 1 入力流せば割れる。多数派 5/8 が正解側。

### 4-4 `HumanEval_119_match_parens`

* フラグ: `なし` / diff_tier: `hard` / 公開 IO 例数: 2 / 隠し assert 数: 12
* 公開例: calls=['match_parens(["()(", ")"])', 'match_parens([")", ")"])'] → expects=`['"Yes"', '"No"']`
* **B1 が選んだスロット: `slot 0` （公開 pass / 隠し AssertionFail）** / 隠し PASS スロット: `[1, 2, 4, 5, 7]`

| slot | 公開判定 | 公開 n_ok/tot | 隠し PASS | 隠しクラス | finish | code長 | mean_lp | key |
|---:|---|---:|---|---|---|---:|---:|---|
| 0 | pass | 2/2 | fail | AssertionFail | stop | 824 | -0.0817 | `92a3649845` |
| 1 | pass | 2/2 | PASS | - | stop | 379 | -0.1117 | `92a3649845` |
| 2 | pass | 2/2 | PASS | - | stop | 446 | -0.0787 | `92a3649845` |
| 3 | fail | 1/2 | fail | AssertionFail | stop | 434 | -0.09 | `fdebe88663` |
| 4 | pass | 2/2 | PASS | - | stop | 663 | -0.0976 | `92a3649845` |
| 5 | pass | 2/2 | PASS | - | stop | 419 | -0.0843 | `92a3649845` |
| 6 | pass | 2/2 | fail | AssertionFail | stop | 581 | -0.0745 | `92a3649845` |
| 7 | pass | 2/2 | PASS | - | stop | 416 | -0.0993 | `92a3649845` |

**隠しテストの追加ケース（公開に無い入力）**:
* `assert.deepEqual(candidate(["()(", ")"]),"Yes");`
* `assert.deepEqual(candidate([")", ")"]),"No");`
* `assert.deepEqual(candidate(["(()(())", "())())"]),"No");`
* `assert.deepEqual(candidate([")())", "(()()("]),"Yes");`
* `assert.deepEqual(candidate(["(())))", "(()())(("]),"Yes");`
* `assert.deepEqual(candidate(["()", "())"]),"No");`
* `assert.deepEqual(candidate(["(()(", "()))()"]),"Yes");`
* `assert.deepEqual(candidate(["((((", "((())"]),"No");`
* `assert.deepEqual(candidate([")(()", "(()("]),"No");`
* `assert.deepEqual(candidate([")(", ")("]),"No");`
* `assert.deepEqual(candidate(["(", ")"]),"Yes");`
* `assert.deepEqual(candidate([")", "("]),"Yes");`

**選ばれたコード（slot 0）**:
```js
function match_parens(lst){
    let str1 = lst[0];
    let str2 = lst[1];
    let balance1 = 0;
    let balance2 = 0;

    // Calculate balance for str1
    for (let char of str1) {
        if (char === '(') {
            balance1++;
        } else {
            balance1--;
        }
        if (balance1 < 0) {
            break;
        }
    }

    // Calculate balance for str2
    for (let char of str2) {
        if (char === '(') {
            balance2++;
        } else {
            balance2--;
        }
        if (balance2 < 0) {
            break;
        }
    }

    // Check if concatenating in either order results in a balanced string
    if (balance1 >= 0 && balance2 >= 0) {
        return "Yes";
    } else if (balance1 + balance2 >= 0) {
        return "Yes";
    } else {
        return "No";
    }
}
```
**隠し PASS 側（slot 1）**:
```js
function match_parens(lst){
  const [s1, s2] = lst;
  const balance = (s) => {
    let count = 0;
    for (const char of s) {
      if (char === '(') {
        count++;
      } else if (char === ')') {
        count--;
      }
      if (count < 0) {
        return false;
      }
    }
    return count === 0;
  };

  return balance(s1 + s2) || balance(s2 + s1) ? "Yes" : "No";
}
```
**隠しテストで落ちた理由**: 選ばれたコードは公開 IO 2/2 を通過しているが 隠しクラス `AssertionFail`。slot0 は 2 文字列を **別々に** balance 判定し、しかも途中で `break` するため `balance1`/`balance2` が「その文字列単体の残余」にならない。また連結順の検証もせず `balance1 + balance2 >= 0` で "Yes" を返す。隠し `candidate(["()", "())"])` expecting "No" で AssertionFail。公開 2 例は偶然一致。**仕様差（連結して括弧の整合を見る必要がある）**。

**E2a（期待値なし Differential Testing）の見込み: 判定 `◎`** — 公開 IO 通過 7 本のうち隠し PASS 5 本。slot0 は 2 文字列を**別々に**balance 判定してしまう（片方ずつ評価し、途中で `break` するため値も不正確）。`["()","())"]` → 正解は "No" だが slot0 は "Yes"。括弧列を数個生成すれば割れる。多数派 5/7 が正解側。

### 4-5 `HumanEval_140_fix_spaces`

* フラグ: `なし` / diff_tier: `hard` / 公開 IO 例数: 4 / 隠し assert 数: 5
* 公開例: calls=['fix_spaces(" Example")', 'fix_spaces(" Example 1")', 'fix_spaces(" Example 2")', 'fix_spaces(" Example 3")'] → expects=`['"Example"', '"Example_1"', '"_Example_2"', '"_Example-3"']`
* **B1 が選んだスロット: `slot 0` （公開 fail / 隠し AssertionFail）** / 隠し PASS スロット: `[1, 5, 7]`

| slot | 公開判定 | 公開 n_ok/tot | 隠し PASS | 隠しクラス | finish | code長 | mean_lp | key |
|---:|---|---:|---|---|---|---:|---:|---|
| 0 | fail | 1/4 | fail | AssertionFail | stop | 87 | -0.1142 | `fc563feff1` |
| 1 | fail | 1/4 | PASS | - | stop | 88 | -0.1488 | `fc563feff1` |
| 2 | fail | 1/4 | fail | AssertionFail | stop | 89 | -0.1199 | `fc563feff1` |
| 3 | fail | 1/4 | fail | AssertionFail | stop | 89 | -0.1199 | `fc563feff1` |
| 4 | fail | 1/4 | fail | AssertionFail | stop | 846 | -0.0698 | `fc563feff1` |
| 5 | fail | 1/4 | PASS | - | stop | 627 | -0.056 | `fc563feff1` |
| 6 | fail | 1/4 | fail | AssertionFail | stop | 333 | -0.1237 | `9725892ea0` |
| 7 | fail | 1/4 | PASS | - | stop | 85 | -0.1175 | `fc563feff1` |

**隠しテストの追加ケース（公開に無い入力）**:
* `assert.deepEqual(candidate("Example"),"Example");`
* `assert.deepEqual(candidate("Mudasir Hanif "),"Mudasir_Hanif_");`
* `assert.deepEqual(candidate("Yellow Yellow  Dirty  Fellow"),"Yellow_Yellow__Dirty__Fellow");`
* `assert.deepEqual(candidate("Exa   mple"),"Exa-mple");`
* `assert.deepEqual(candidate("   Exa 1 2 2 mple"),"-Exa_1_2_2_mple");`

**選ばれたコード（slot 0）**:
```js
function fix_spaces(text){
  return text.replace(/\s{2,}/g, '-').replace(/\s/g, '_');
}
```
**隠し PASS 側（slot 1）**:
```js
function fix_spaces(text) {
    return text.replace(/ {3,}/g, '-').replace(/ /g, '_');
}
```
**隠しテストで落ちた理由**: 選ばれたコードは公開 IO 1/4 を通過しているが 隠しクラス `AssertionFail`。**公開 IO 通過スロットが 0 本**。8 本すべてが 1/4 で同じエラー型。公開 expects 自体が `" Example 1"→"Example_1"`, `" Example 2"→"_Example_2"` と**矛盾して見える**（位置ベースの規則）。よってフォールバックで slot0 が選ばれた。slot0 は `\s{2,}`（2 個以上）を `-` に変換するが、正しい slot1/5/7 は ` {3,}`（3 個以上）。隠し `candidate("Exa   mple")`（スペース 3 個）expecting "Exa-mple" で差が出る。**公開データ（expects）の質**が原因。

**E2a（期待値なし Differential Testing）の見込み: 判定 `✕`** — **公開 IO 通過スロットが 0 本**（8 スロット全滅）。しかも公開 expects が `" Example 1"→"Example_1"` と `" Example 2"→"_Example_2"` で**パターンが揃わない**（同一形状の入力に別規則）。公開 IO だけでは正しい仕様が同定できない。差分テストの材料（正解側の基準）が存在しないため原理的に不可。隠し PASS は slot1/5/7 で、選ばれた slot0 は `\s{2,}` vs 正解 ` {3,}` の違い。

### 4-6 `HumanEval_148_bf`

* フラグ: `ext_dep_or_spec` / diff_tier: `hard` / 公開 IO 例数: 3 / 隠し assert 数: 7
* 公開例: calls=['bf("Jupiter", "Neptune")', 'bf("Earth", "Mercury")', 'bf("Mercury", "Uranus")'] → expects=`['["Saturn", "Uranus"]', '"Venus"', '["Venus", "Earth", "Mars", "Jupiter", "Saturn"]']`
* **B1 が選んだスロット: `slot 0` （公開 fail / 隠し TypeError）** / 隠し PASS スロット: `[4]`

| slot | 公開判定 | 公開 n_ok/tot | 隠し PASS | 隠しクラス | finish | code長 | mean_lp | key |
|---:|---|---:|---|---|---|---:|---:|---|
| 0 | fail | 2/3 | fail | TypeError | stop | 394 | -0.0187 | `a11059c019` |
| 1 | fail | 2/3 | fail | TypeError | stop | 429 | -0.0297 | `a11059c019` |
| 2 | fail | 2/3 | fail | TypeError | stop | 394 | -0.0188 | `a11059c019` |
| 3 | fail | 2/3 | fail | TypeError | stop | 394 | -0.0188 | `a11059c019` |
| 4 | fail | 2/3 | PASS | - | stop | 420 | -0.0616 | `ccabb393de` |
| 5 | fail | 2/3 | fail | TypeError | stop | 418 | -0.022 | `a11059c019` |
| 6 | fail | 2/3 | fail | TypeError | stop | 393 | -0.0249 | `a11059c019` |
| 7 | fail | 2/3 | fail | TypeError | stop | 394 | -0.0188 | `a11059c019` |

**隠しテストの追加ケース（公開に無い入力）**:
* `assert.deepEqual(candidate("Jupiter", "Neptune"),["Saturn", "Uranus"]);`
* `assert.deepEqual(candidate("Earth", "Mercury"),["Venus"]);`
* `assert.deepEqual(candidate("Mercury", "Uranus"),["Venus", "Earth", "Mars", "Jupiter", "Saturn"]);`
* `assert.deepEqual(candidate("Neptune", "Venus"),["Earth", "Mars", "Jupiter", "Saturn", "Uranus"]);`
* `assert.deepEqual(candidate("Earth", "Earth"),[]);`
* `assert.deepEqual(candidate("Mars", "Earth"),[]);`
* `assert.deepEqual(candidate("Jupiter", "Makemake"),[]);`

**選ばれたコード（slot 0）**:
```js
function bf(planet1, planet2) {
  const planets = ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"];
  const index1 = planets.indexOf(planet1);
  const index2 = planets.indexOf(planet2);

  if (index1 === -1 || index2 === -1) {
    return [];
  }

  if (index1 > index2) {
    [index1, index2] = [index2, index1];
  }

  return planets.slice(index1 + 1, index2);
}
```
**隠し PASS 側（slot 4）**:
```js
function bf(planet1, planet2){
    const planets = ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"];
    const index1 = planets.indexOf(planet1);
    const index2 = planets.indexOf(planet2);

    if (index1 === -1 || index2 === -1) {
        return [];
    }

    const start = Math.min(index1, index2) + 1;
    const end = Math.max(index1, index2);
    return planets.slice(start, end);
}
```
**隠しテストで落ちた理由**: 選ばれたコードは公開 IO 2/3 を通過しているが 隠しクラス `TypeError`。`ext_dep_or_spec` フラグ。8 本中 6 本が公開 3 例目で **TypeError**、残り 2 本は AssertionFail。公開 expects の 3 例目が 5 要素配列を要求しており、プロンプトの関数仕様（"planets between planet1 and planet2"）と整合しない。**データ／仕様不備**（モデル能力の問題ではない）。

**E2a（期待値なし Differential Testing）の見込み: 判定 `✕`** — `ext_dep_or_spec` フラグ。**公開 IO 通過スロット 0 本**（8 本中 6 本が `TypeError`、残りは AssertionFail）。公開 expects の 3 例目が 5 要素配列を要求しており、プロンプトの仕様記述と噛み合っていない。データ／仕様側の問題で、差分テストで改善できる種類ではない。

### 4-7 `HumanEval_151_double_the_difference`

* フラグ: `なし` / diff_tier: `easy` / 公開 IO 例数: 4 / 隠し assert 数: 7
* 公開例: calls=['double_the_difference([1, 3, 2, 0])', 'double_the_difference([-1, -2, 0])', 'double_the_difference([9, -2])', 'double_the_difference([0])'] → expects=`['10', '0', '81', '0']`
* **B1 が選んだスロット: `slot 0` （公開 pass / 隠し AssertionFail）** / 隠し PASS スロット: `[2, 3, 5]`

| slot | 公開判定 | 公開 n_ok/tot | 隠し PASS | 隠しクラス | finish | code長 | mean_lp | key |
|---:|---|---:|---|---|---|---:|---:|---|
| 0 | pass | 4/4 | fail | AssertionFail | stop | 133 | -0.0838 | `03d2134405` |
| 1 | pass | 4/4 | fail | AssertionFail | stop | 134 | -0.0962 | `03d2134405` |
| 2 | pass | 4/4 | PASS | - | stop | 144 | -0.1198 | `03d2134405` |
| 3 | pass | 4/4 | PASS | - | stop | 158 | -0.1192 | `03d2134405` |
| 4 | pass | 4/4 | fail | AssertionFail | stop | 133 | -0.0822 | `03d2134405` |
| 5 | pass | 4/4 | PASS | - | stop | 161 | -0.149 | `03d2134405` |
| 6 | pass | 4/4 | fail | AssertionFail | stop | 194 | -0.1176 | `03d2134405` |
| 7 | pass | 4/4 | fail | AssertionFail | stop | 175 | -0.1569 | `03d2134405` |

**隠しテストの追加ケース（公開に無い入力）**:
* `assert.deepEqual(candidate([]),0);`
* `assert.deepEqual(candidate([5.0, 4.0]),25);`
* `assert.deepEqual(candidate([0.1, 0.2, 0.3]),0);`
* `assert.deepEqual(candidate([-10.0, -20.0, -30.0]),0);`
* `assert.deepEqual(candidate([-1.0, -2.0, 8.0]),0);`
* `assert.deepEqual(candidate([0.2, 3.0, 5.0]),34);`
* `assert.deepEqual(candidate([-9.0, -7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0, 9.0]),165);`

**選ばれたコード（slot 0）**:
```js
function double_the_difference(lst){
  return lst.filter(num => num > 0 && num % 2 !== 0).reduce((sum, num) => sum + num * num, 0);
}
```
**隠し PASS 側（slot 2）**:
```js
function double_the_difference(lst){
  return lst.filter(n => n > 0 && Number.isInteger(n) && n % 2 !== 0).reduce((acc, n) => acc + n * n, 0);
}
```
**隠しテストで落ちた理由**: 選ばれたコードは公開 IO 4/4 を通過しているが 隠しクラス `AssertionFail`。slot0 は `Number.isInteger(n)` のガードが無い。隠し `candidate([0.1,0.2,0.3])` expecting 0 に対し、`0.1 % 2 === 0.1`（!== 0）なので 0.1 を奇数扱いして 0.01 を加算 → AssertionFail。公開 4 例はすべて整数なので露出しない。**型（非整数）**。

**E2a（期待値なし Differential Testing）の見込み: 判定 `△`** — 公開 IO 通過 8 本のうち隠し PASS は **3 本**（過半数が誤答）。slot0 は `Number.isInteger(n)` のガードが無く、`[0.1,0.2,0.3]` で 0.1 を奇数扱いして平方和を出してしまう。差分テストは **float を 1 本流すだけで割れる**（検出は容易）が、多数決は誤答側 5/8 を選ぶので、検出はできても**同定**はできない。

### 4-8 `HumanEval_155_even_odd_count`

* フラグ: `なし` / diff_tier: `medium` / 公開 IO 例数: 2 / 隠し assert 数: 8
* 公開例: calls=['even_odd_count(-12)', 'even_odd_count(123)'] → expects=`['[1, 1]', '[1, 2]']`
* **B1 が選んだスロット: `slot 0` （公開 pass / 隠し AssertionFail）** / 隠し PASS スロット: `[1, 2, 3]`

| slot | 公開判定 | 公開 n_ok/tot | 隠し PASS | 隠しクラス | finish | code長 | mean_lp | key |
|---:|---|---:|---|---|---|---:|---:|---|
| 0 | pass | 2/2 | fail | AssertionFail | stop | 389 | -0.0653 | `de7e31ce3f` |
| 1 | pass | 2/2 | PASS | - | stop | 576 | -0.0775 | `de7e31ce3f` |
| 2 | pass | 2/2 | PASS | - | stop | 342 | -0.1357 | `de7e31ce3f` |
| 3 | pass | 2/2 | PASS | - | stop | 662 | -0.0635 | `de7e31ce3f` |
| 4 | pass | 2/2 | fail | AssertionFail | stop | 375 | -0.0856 | `de7e31ce3f` |
| 5 | pass | 2/2 | fail | AssertionFail | stop | 456 | -0.0627 | `de7e31ce3f` |
| 6 | pass | 2/2 | fail | AssertionFail | stop | 360 | -0.1881 | `de7e31ce3f` |
| 7 | pass | 2/2 | fail | AssertionFail | stop | 501 | -0.0499 | `de7e31ce3f` |

**隠しテストの追加ケース（公開に無い入力）**:
* `assert.deepEqual(candidate(7),[0, 1]);`
* `assert.deepEqual(candidate(-78),[1, 1]);`
* `assert.deepEqual(candidate(3452),[2, 2]);`
* `assert.deepEqual(candidate(346211),[3, 3]);`
* `assert.deepEqual(candidate(-345821),[3, 3]);`
* `assert.deepEqual(candidate(-2),[1, 0]);`
* `assert.deepEqual(candidate(-45347),[2, 3]);`
* `assert.deepEqual(candidate(0),[1, 0]);`

**選ばれたコード（slot 0）**:
```js
function even_odd_count(num){
  let evenCount = 0;
  let oddCount = 0;
  num = Math.abs(num); // Convert to positive to handle negative numbers
  while (num > 0) {
    let digit = num % 10; // Get the last digit
    if (digit % 2 === 0) {
      evenCount++;
    } else {
      oddCount++;
    }
    num = Math.floor(num / 10); // Remove the last digit
  }
  return [evenCount, oddCount];
}
```
**隠し PASS 側（slot 1）**:
```js
function even_odd_count(num) {
  let evenCount = 0;
  let oddCount = 0;

  // Convert the number to a string and remove any negative sign
  const numStr = Math.abs(num).toString();

  // Iterate over each character in the string
  for (let i = 0; i < numStr.length; i++) {
    const digit = parseInt(numStr[i], 10);

    // Check if the digit is even or odd and increment the respective counter
    if (digit % 2 === 0) {
      evenCount++;
    } else {
      oddCount++;
    }
  }

  // Return an array with the counts of even and odd digits
  return [evenCount, oddCount];
}
```
**隠しテストで落ちた理由**: 選ばれたコードは公開 IO 2/2 を通過しているが 隠しクラス `AssertionFail`。slot0 は `while (num > 0)` のため **`0` で即終了して `[0,0]`**（正解 `[1,0]`）。また `num` を `Math.abs` した後に桁処理するので負数は OK だが、`0` は桁ではなく「1 桁の偶数」として数える必要がある。公開 2 例（-12, 123）に 0 が無い。**境界値 0**。

**E2a（期待値なし Differential Testing）の見込み: 判定 `△`** — 公開 IO 通過 8 本のうち隠し PASS 3 本（過半数が誤答）。slot0 は `while (num > 0)` のため **`0` で `[0,0]`**（正解は `[1,0]`）。境界値 `0` を流せば割れるが、多数決は誤答側 5/8。検出◎／同定△。

### 4-9 7B の選別失敗 2 問（簡潔）

| task_id | 公開通過 / うち隠しPASS | B1 選択 | 隠し PASS スロット | 潰れた理由 | E2a |
|---|---:|---|---|---|---|
| `HumanEval_108_count_nums` | 5 / 3 | slot 1 | [2, 3, 6] | 負数の桁和（`-45` の先頭桁の扱い）を誤る。多数派 3/5 が正解側。 | ◎ |
| `HumanEval_151_double_the_difference` | 8 / 3 | slot 0 | [1, 3, 4] | `Number.isInteger(n)` ガード欠落（`[0.1,0.2,0.3]`）。`slot0` と `slot1` は 1 条件の違いだけ。多数派 3/8。 | △ |

**7B の 2 問は 3B の 2 問と重複する**（`HumanEval_151_double_the_difference` は3B/7B/1.5B いずれでも選別失敗）。

### 4-10 1.5B の選別失敗 16 問（件数・分類サマリのみ）

| 分類 | 件数 | task_id |
|---|---:|---|
| なし | 13 | `HumanEval_9_rolling_max`, `HumanEval_17_parse_music`, `HumanEval_39_prime_fib`, `HumanEval_65_circular_shift`, `HumanEval_68_pluck`, `HumanEval_70_strange_sort_list`, `HumanEval_75_is_multiply_prime`, `HumanEval_99_closest_integer`, `HumanEval_122_add_elements`, `HumanEval_125_split_words`, `HumanEval_140_fix_spaces`, `HumanEval_151_double_the_difference`, `HumanEval_157_right_angle_triangle` |
| no_pub_io | 1 | `HumanEval_83_starts_one_ends` |
| pub_io_bug | 1 | `HumanEval_142_sum_squares` |
| ext_dep_or_spec | 1 | `HumanEval_148_bf` |

* 隠し失敗クラス内訳: `AssertionFail`=14, `Other`=1, `TypeError`=1
* 公開 IO 通過スロットのうち隠し PASS が過半数（E2a 多数決が当たる）だった問: **2 / 16**
* 公開 IO 通过スロットが 0 本（E2a 以前に基準が無い）だった問: **4 / 16**
* n=148 ラダー内に残る件数: **13 / 16**（3B は 7/8、7B は 2/2）

---

## §5 衛生確認と E4a オフライン再生

### 5-1 衛生（全 161 問 × 8 スロット = 1288 スロット / モデル）

| 指標 | 1.5B | 3B | 7B |
|---|---:|---:|---:|
| スロット総数 | 1288 | 1288 | 1288 |
| `finish_reason == "length"`（mt1024 で切断） | 0 | 0 | 0 |
| `finish_reason == "stop"` | 1288 | 1288 | 1288 |
| `repeat_loop_detected` | 0 | 0 | 0 |
| `n_ctx_budget_clipped` | 0 | 0 | 0 |
| `truncated` | 0 | 0 | 0 |
| `continued_rounds > 0`（継続ラウンド発生） | 0 | 0 | 0 |
| `lp_invalid_count > 0` のスロット | 0 | 0 | 0 |
| `lp_invalid_count` の総トークン数 | 0 | 0 | 0 |
| `n_lp_tokens == completion_tokens` | 1288 | 1288 | 1288 |
| `n_lp_tokens != completion_tokens` | 0 | 0 | 0 |
| `first_lp` が非有限 (NaN/-inf) のスロット | 0 | 0 | 0 |
| `nondeterministic`(= not seed_echo) | 1288 | 1288 | 1288 |
| `lp_source` | openai_chat_logprobs=1288 | openai_chat_logprobs=1288 | openai_chat_logprobs=1288 |
| `stop_reason` | api_stop=1288 | api_stop=1288 | api_stop=1288 |

* **`finish_reason == "length"` は 3 モデルとも 0 件**（mt1024 化で切断は完全に解消。`continued_rounds > 0` も 0 件）。
* **`repeat_loop_detected` = 0 件 / `n_ctx_budget_clipped` = 0 件**（暴走も 0）。
* **`logprobs` は全 1288 スロットで健全**: `lp_invalid_count` 合計 0、非有限 logprob 0、`n_lp_tokens == completion_tokens` が **1288/1288**。
* **要観察（バグではない）**: `seed_echo` が **全 1288 スロットで False** のため phase1 の規則で `nondeterministic` が全件 True になっている。llama-server が OpenAI 互換レスポンスに `seed` を返さないためのフラグ副作用で、実際に非決定的だった証拠ではない。`seed_used` は全スロット保存されている。→ 次回は「`seed` 未エコー」と「非決定」を分けて記録するべき。

### 5-2 `elapsed_s` に pubverify（Node VM）が含まれるか — 実測での裏取り

| model | `wall_sec_item` 平均 (s) | Σ`elapsed_s`(8 slots) 平均 (s) | 差（= 非生成時間）平均 | 中央値 | p90 |
|---|---:|---:|---:|---:|---:|
| 1.5B | 5.542 | 5.102 | 0.440 | 0.067 | 1.570 |
| 3B | 11.333 | 10.755 | 0.579 | 0.064 | 2.321 |
| 7B | 21.002 | 20.071 | 0.932 | 0.066 | 2.556 |

* 差は 1 問あたり平均 0.44–0.93 s（**中央値 0.06–0.07 s**）で、**pubverify の Node 起動＋VM 実行＋JSON 処理の時間は `elapsed_s` に含まれない**。中央値が極小なのは 1 問 8 スロットを 1 回の `pubverify` 呼び出しにまとめているため（`phase1.py:489-503`）。`elapsed_s` は生成時間の代理として妥当。
* したがって以降の時間比較は「モデル生成のみ」の比較である。実運用では K 本ごとに pubverify を回す必要があるので、早期停止 ON の場合は呼び出し回数が増える（1 回あたり中央値 0.06 s 程度）。

### 5-3 `3B ∪ 7B` の Oracle と E4a オフライン再生

| subset | n | 1.5B Oracle@8 | 3B Oracle@8 | 7B Oracle@8 | **3B ∪ 7B Oracle@8** | 和集合 gain (3B比) |
|---|---:|---:|---:|---:|---:|---:|
| n161 | 161 | 125 | 138 | 139 | **142 (0.8820)** | +4 |
| n156 | 156 | 120 | 133 | 134 | **137 (0.8782)** | +4 |
| n151 | 151 | 119 | 132 | 133 | **136 (0.9007)** | +4 |
| n148 | 148 | 117 | 131 | 131 | **134 (0.9054)** | +3 |

* **`3B ∪ 7B` の Oracle@8 は n=148 で 134/148 = 0.9054**（3B 単独 131、7B 単独 131）。和集合の上乗せは 3B 比 +3 問。**逆に、和集合でも 134/148 が上限 = 残り 14 問はどちらのモデルの 8 スロットにも正解が存在しない**（選別では届かない）。

#### E4a（3B が公開 IO 未通過のときだけ 7B に委譲）vs 対照群

* 委譲トリガー = 「`B1@8` が選んだスロットの `public_verdict` が `pass` でない」（＝公開 IO 全通過の候補が 8 本中に無い）。
* 「ランダム同率委譲」= 同じ委譲率をランダムに適用したときの**解析的期待値**（実装は 0/1 の乱数 1 実現なので、期待値を比較対象にする）。
* 時間は **生成時間のみ**（3B 8 本分＋委譲時の 7B slot0 1 本分）。実運用で early-stop を使う場合はもっと短くなる。

| subset | 委譲件数 / 率 | 3B のみ | **E4a** | ランダム同率（期待） | 全問 7B A | E4a 時間/問 | 全問 3B 時間/問 | 全問 7B 時間/問 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| n161 | 22/161 (0.137) | 130 (0.8075) | **132 (0.8199)** | 130.0 (0.8075) | 130 (0.8075) | 11.13 s | 10.76 s | 2.60 s |
| n156 | 17/156 (0.109) | 125 (0.8013) | **127 (0.8141)** | 125.0 (0.8013) | 125 (0.8013) | 11.00 s | 10.72 s | 2.58 s |
| n151 | 12/151 (0.080) | 125 (0.8278) | **127 (0.8411)** | 125.0 (0.8278) | 125 (0.8278) | 10.92 s | 10.72 s | 2.58 s |
| n148 | 9/148 (0.061) | 124 (0.8378) | **125 (0.8446)** | 123.94 (0.8374) | 123 (0.8311) | 10.88 s | 10.71 s | 2.60 s |

* n=148 の E4a は **125/148 vs 3B のみ 124/148（+1 問）**。ただし同率ランダム委譲の期待値 123.94 問とほぼ同じなので、**「公開 IO の失敗を当たり判定に使う」効果は n=148 では +1 問程度しかない**。
* E4a の時間は 3B 8 本分が支配的で **10.88 s/問** に対し、全問 7B A は **2.60 s/問**（4.18× 速い）。トークンも全問 3B は comp 769 tok/問、全問 7B A は 81.8 tok/問。

### 5-4 別の選別器の比較（n=161、参考）

| 選別器 | 1.5B | 3B | 7B |
|---|---:|---:|---:|
| slot 0 固定 (T=0、選別なし) | 87 | 120 | 130 |
| B1@8（公開 IO クラスタ優先） | 109 | 130 | 137 |
| 公開通過候補の中で mean_lp 最大 | 111 | 130 | 136 |
| 公開通過候補の中で最短コード | 106 | 127 | 133 |
| 公開通過候補の中で最長コード | 112 | 130 | 135 |
| Oracle@8（上限） | 125 | 138 | 139 |

* **`mean_lp` 最大や最短コードで B1 を置き換えても改善しない**（3B: B1=130、argmax_mean_lp=130、longest=130、shortest=127）。つまり安価な代理指標では選別ギャップ 8 問は埋まらない。

---

## §6 次アクション判定の材料

### (1) 実環境で「Fewer Bits, More Tries」の逆転は起きたか？

**結論: 時間・トークンでは起きていない。正答でも「同等」が上限。**

| 観点 | 実測（n=148） | 判定 |
|---|---|---|
| 正答（3B×8 vs 7B×1） | 3B **124/148 (0.8378)** vs 7B **123/148 (0.8311)** / McNemar 不一致 7 vs 6, p = 1.000 | **同等（差は無い）** |
| 時間（3B×8 early-stop OFF vs 7B×1） | 3B 10.71 s vs 7B 2.61 s → **4.11×** | **逆転なし・3B が 4.1× 遅い** |
| 時間（3B×8 early-stop ON vs 7B×1） | 3B 2.31 s → **0.89×** | **ほぼ同等（3B がやや速い）だが正答も同等** |
| トークン（3B×8 vs 7B×1） | comp 769 vs 81.8 tok → **9.4×** | **逆転なし** |

* **損益分岐 K（正答が 7B×1 に追いつく最小 K）は n=148 で `K=7`**（`fig2` 中央パネル）。そのときの時間比は OFF 3.6× / ON 1.09×。
* **同時間で比較すると**: 7B×1 と等時間になるのは 3B×2（OFF 1.03×）だが、正答は 3B×2 = 119/148 vs 7B×1 = 123/148（−4 問）。**「同じ時間予算なら 7B×1 が上」**という結論は n=148 でも覆らない。
* 逆転が起きる条件は「正答を上げたいが 7B を回せない（VRAM 制約）」場合のみで、このログはその状況を測っていない（VRAM 未記録）。**したがって「実測で逆転した」とは報告できない。**

### (2) E2a（Differential Testing）に GPU / 実装工数をかける価値はあるか？

**材料（3B の 8 問の内訳）**:

| 群 | 件数 | 該当 task | E2a 判定 |
|---|---:|---|---|
| 多数派が正解側（多数決で拾える） | 3 | `count_upper`, `closest_integer`, `match_parens` | ◎ |
| 割れは検出できるが過半数が誤答（同定は不可） | 2 | `double_the_difference`, `even_odd_count` | △ |
| 公開 IO 通過候補が 0 本（基準が無い） | 2 | `fix_spaces`, `bf` | ✕ |
| 幹が完全に分かれる（公開通過 8 本中 1 本だけが正解） | 1 | `parse_music` | ✕ |

* **8 問のうち E2a（多数決型差分テスト）が見込みあるのは 3 問**（3/8 = 37.5%）。これは 3B の B1@8 = 124/148 を最大 +3 問（→ 127/148 = 0.8581）押し上げる規模。ただし 1 問はフラグ付き（n148 では 7 問中 3 問）で、n=148 の Oracle 上限は 131 なので、選別余力 7 問のうち 3 問 = 43% を取るのが上限。
* 一方、**4 問は E2a では原理的に取れない**（多数派が誤答側 2 問、公開通過 0 本 2 問）。加えて 2 問（fix_spaces, bf）は**HumanEval-JS のデータ／仕様側の不備**であり、E2a の対象ではない。
* さらに、**別の安価な選別器（mean_lp / 長さ）は 3B で改善ゼロ**（§5-4）。E2a を入れるなら「差分テストが実際に割れを起こす入力生成器」（型・境界値・空入力・負数・浮動小数）を整備するのが本質で、これは**プロンプト追加やモデルを替えずとも実装可能**だが、効果見込みは上の通り **+3 問 / 148** が上限。
* **推奨（断定しない）**: 実装するなら E2a ではなく「公開 IO 通過後にだけ走る**軽量な性質検査**（境界値 5〜10 ケース：空・0・負数・非整数・単一要素）で、割れたら**棄権 or 再サンプリング**」に絞るべき。これは 8 問のうち 4 問（`parse_music` の throw、`double_the_difference` の float、`even_odd_count` の 0、`closest_integer` の -15.5）で何らかの反応を示す。
* **逆に、天井側**: `3B ∪ 7B` の Oracle@8 が n=148 で 134/148 (0.9054) なので、選別を完全にやっても HumanEval-JS 148 問の**天井は 90.5%**。残り 14 問はモデル能力側の問題で、選別（E2a）では届かない。

### (3) 自前作成・変更ファイル一覧と実行コマンド

| パス | 種別 | 用途 |
|---|---|---|
| `diag_mt1024_20261229/diag_core.py` | 新規 | 読取専用ローダ・指標定義・`select_b` 移植・exact McNemar |
| `diag_mt1024_20261229/run_diag_mt1024.py` | 新規 | 単一エントリポイント（基準値アサート→K カーブ→McNemar→衛生→E4a→和集合→CSV/JSON→失敗解剖） |
| `diag_mt1024_20261229/diag_failures.py` | 新規 | 選別失敗の解剖 JSON（3B 8 問フル・7B 2 問・1.5B 16 問サマリ） |
| `diag_mt1024_20261229/make_figs.py` | 新規 | fig1 / fig2 の PNG 生成 |
| `diag_mt1024_20261229/make_report.py` | 新規 | 本レポートの生成（数値はすべて計算値の差し込み） |
| `diag_mt1024_20261229/diag_summary.json` | 新規 | 全数値 |
| `diag_mt1024_20261229/k_curve_all_models.csv` | 新規 | K カーブのフラット表 |
| `diag_mt1024_20261229/discrimination_failures_3b.json` | 新規 | 失敗解剖 |
| `diag_mt1024_20261229/fig1_k_curve_walltime_fp.png` | 新規 | 3 パネル図 |
| `diag_mt1024_20261229/fig2_3b_vs_7b_paired.png` | 新規 | 3B×K vs 7B×1 の図 |
| `diag_mt1024_20261229/REPORT_MT1024_DIAG.md` | 新規 | 本レポート |

**既存ファイルは一切変更していない。**（§1-1 の SHA-256 を実行前後で照合済み。`colab_runs/` 内のログ・`phase1.py` / `phase2.py` / `pubverify.js` / `analyze_ablation.py` / `items_full161.*` / `tests_hidden_full161.jsonl` / `H0_PHASE0_MT1024.md` / `v3/` は読取のみ。）

```
cd v5/main_v2_output/colab_paper_bench/diag_mt1024_20261229
python run_diag_mt1024.py     # exit 0
python make_figs.py          # exit 0
python make_report.py        # exit 0
```

* 外部推論・GPU 使用: **0**（`node` のサブプロセスも起動していない。既存の `phase1.py` / `pubverify.js` は読取のみ）。
* **環境変更 1 件**: 図の生成に必要な `matplotlib` が未導入だったため `python -m pip install matplotlib` を実行した（`matplotlib 3.11.2`）。プロジェクト外のパッケージ追加のみで、リポジトリ内ファイルは無変更。
* 隠しテスト (`tests_hidden_full161.jsonl`) は §4 の失敗理由の特定目的のみに使用し、外部プロンプト・設定・他ディレクトリへは出力していない。

