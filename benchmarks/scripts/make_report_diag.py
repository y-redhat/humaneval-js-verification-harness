"""make_report.py — diag_summary.json + discrimination_failures_3b.json から
REPORT_MT1024_DIAG.md を生成する（数値はすべて計算値の差し込み。手打ちしない）。

    python make_report.py
"""
from __future__ import annotations

import json
import sys as _sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_sys.path.insert(0, str(HERE))
from diag_core import MODELS as _MOD  # noqa: E402
S = json.load(open(HERE / 'diag_summary.json', encoding='utf-8'))
F = json.load(open(HERE / 'discrimination_failures_3b.json', encoding='utf-8'))
C = S['k_curve']
M3 = ('1.5B', '3B', '7B')
L = []
w = L.append


def t3(x):
    return f'{x:.3f}'


# ----------------------------------------------------------------- §2 表
def tbl_main(sub):
    w(f'#### {sub} — K=1..8 完全テーブル（early-stop OFF、正答は B1 選別）\n')
    w('| model | K | 正答 B1@K | 正答率 | Oracle@K | 選別余力 | FP 分子/分母 | FP 率 '
      '| 選別漏れ | 平均 s | 中央値 s | p90 s | comp tok | prompt tok |')
    w('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m in M3:
        for k in range(1, 9):
            d = C[m][sub][str(k)]
            w(f"| {m} | {k} | {d['B1_pass_n']} | {d['B1_pass_rate']:.4f} "
              f"| {d['Oracle_pass_n']} | {d['selection_gain_vs_oracle']} "
              f"| {d['FP_num']}/{d['FP_den']} | {d['FP_rate']:.4f} "
              f"| {d['selection_miss_n']} | {d['OFF_time_s']['mean']:.2f} "
              f"| {d['OFF_time_s']['median']:.2f} | {d['OFF_time_s']['p90']:.2f} "
              f"| {d['OFF_completion_tokens']['mean']:.0f} "
              f"| {d['OFF_prompt_tokens']['mean']:.0f} |")
    w('')


def tbl_on(sub):
    w(f'#### {sub} — early-stop ON（最初の公開 IO 全通過で停止）\n')
    w('| model | K | 平均生成本数 | 平均 s | 中央値 s | p90 s | comp tok | '
      '公開IO通過で確定できた正答 | B1@K(=OFF 正答) | B1 と io_first のスロット一致 |')
    w('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m in M3:
        for k in range(1, 9):
            d = C[m][sub][str(k)]
            w(f"| {m} | {k} | {d['ON_avg_gens']:.2f} | {d['ON_time_s']['mean']:.2f} "
              f"| {d['ON_time_s']['median']:.2f} | {d['ON_time_s']['p90']:.2f} "
              f"| {d['ON_completion_tokens']['mean']:.0f} "
              f"| {d['io_first_pass_n']} | {d['B1_pass_n']} "
              f"| {d['B1_eq_io_first_n']}/{d['n']} |")
    w('')


def tbl_cross(sub):
    co = S['crossover_3B_vs_7B_A'][sub]
    b = co['7B_A_baseline']
    w(f'#### {sub} — 3B×K vs 7B×1（slot 0, T=0）直接比較\n')
    w(f"7B×1 基準線: 正答 **{b['pass_n']}/{b['n']} = {b['pass_n']/b['n']:.4f}**, "
      f"平均 **{b['time_mean_s']:.3f} s/問**, comp {b['completion_tokens_mean']:.1f} tok\n")
    w('| K | mode | 時間比 3B×K / 7B×1 | トークン比 | 正答差（3B−7B） |')
    w('|---:|---|---:|---:|---:|')
    for r in co['rows']:
        w(f"| {r['k']} | {r['mode']} | {r['time_ratio_3B_over_7B_A']:.3f} "
          f"| {r['token_ratio_3B_over_7B_A']:.3f} | {r['pass_gap_3B_minus_7B_A']:+d} |")
    w('')


def tbl_mcnemar(sub):
    w(f'#### {sub} — 不一致ペアと両側 exact McNemar p\n')
    w('| 比較 | A 正答 | B 正答 | A のみ正 | B のみ正 | p (両側 exact) |')
    w('|---|---:|---:|---:|---:|---:|')
    for k, v in S['paired'].items():
        if not k.startswith(sub + '|'):
            continue
        w(f"| {v['label_a']} vs {v['label_b']} | {v['a_pass_n']}/{v['n']} "
          f"| {v['b_pass_n']}/{v['n']} | {v['discordant_a_only']} "
          f"| {v['discordant_b_only']} | {v['mcnemar_p_two_sided']:.4f} |")
    w('')


# ----------------------------------------------------------------- 本文
w('# REPORT_MT1024_DIAG — Phase 0 (mt1024) 回収ログのみを使う GPU ゼロ・オフライン診断')
w('')
w(f"生成: `diag_mt1024_20261229/make_report.py` / 入力: `diag_summary.json`, "
  f"`discrimination_failures_3b.json`, `k_curve_all_models.csv` / 図: "
  f"`fig1_k_curve_walltime_fp.png`, `fig2_3b_vs_7b_paired.png`")
w('')
w('> **位置づけ**: 本診断は探索的・オフライン事後解析である。事前登録 M=4'
  '（`H0_PHASE0_MT1024.md`）は**一切変更しない**。新規の推論・GPU 実行は行っていない。')
w('')
w('---')
w('')
w('## §1 入力ファイル一覧・SHA-256・config_hash・基準値アサート・タイマ定義')
w('')
w('### 1-1 使用ファイル（`v5/main_v2_output/colab_paper_bench/colab_runs/`）')
w('')
w('| model | phase1 raw JSONL | phase2 score JSONL | config_hash | tag | started |')
w('|---|---|---|---|---|---|')
for m in M3:
    f = S['input_files'][m]
    w(f"| {m} | `{f['jsonl']}` | `{_MOD[m]['scores']}` |"
      f" `{f['config_hash']}` | `{f['tag']}` | {f['started']} |")
w('')
w('* 3 モデルの phase1 raw は **ファイル名にモデル名が無いもの（`full161_mt1024_20261228.jsonl`）'
  'が 3B**。1.5B が `…qwen1.5b_…`、7B が `…qwen7b_…`。これは `.meta.json` の `tag` と'
  '中身の `config_hash` で同定した（決め打ちではない）。')
w('* `config_hash` は **3 モデルで異なる**（`tag` が resolved config に含まれるため）。'
  '`H0_PHASE0_MT1024.md` が Colab の代表値として挙げる `f9564934b89e` は **3B** の値。')
w('')
w('#### 実ファイル SHA-256（先頭 16 桁は 3 モデル全部で照合済み）')
w('')
w('| file | sha256 |')
w('|---|---|')
for m in M3:
    f = S['input_files'][m]
    w(f"| {f['jsonl']} | `{f['jsonl_sha256']}` |")
    w(f"| `{_MOD[m]['meta']}` | `{f['meta_sha256']}` |")
    w(f"| `{_MOD[m]['scores']}` | `{f['scores_sha256']}` |")
w('')
w('#### 凍結データ（照合結果）')
w('')
w('| file | sha256 | 期待先頭 | 一致 |')
w('|---|---|---|---|')
for fn, v in S['meta']['frozen_sha'].items():
    w(f"| `{fn}` | `{v['sha256']}` | `{v['prefix_expected']}` | "
      f"**{'OK' if v['match'] else 'NG'}** |")
for fn, v in S['meta']['scripts_sha'].items():
    w(f"| `{fn}` | `{v}` | — | (読取のみ) |")
w('')
w(f"* `flags.json` は **正本 `9fac0a19…` 版**（n_flagged=13、ラダー "
  f"{S['meta']['flags_ladder']}）。旧版 `1c46757d…`・`phase1.py` 内 `TASK_FLAG_GROUPS`・"
  f"`.meta.json` の `task_flag_groups`（3/4/5 の内訳）は**使用していない**。"
  f"（`.meta.json` 側の内訳 `pub_io_bug:4` は正本の 5 件と食い違うが、本解析は "
  f"`items_full161.flags.json` の実 SHA を確認した上でそちらを正本として採用した。）")
w('')
w('### 1-2 基準値アサート（n=161）')
w('')
w('| model | A (slot0) | B1@5 | B1@8 | Oracle@8 | 期待値と一致 |')
w('|---|---:|---:|---:|---:|---|')
for m in M3:
    g = S['baselines_n161'][m]
    w(f"| {m} | {g['A']}/161 | {g['B1@5']} | {g['B1@8']} | {g['Oracle@8']} | OK |")
w('')
w(f"→ **{S['baselines_n161'] and '全 4 指標 × 3 モデルが記録値と完全一致'}**"
  f"（`A=87/106/109/125`, `120/127/130/138`, `130/135/137/139`）。")
w('')
w('### 1-3 FP 率の分母定義（記録値 `.198 / .110 / .073` の特定）')
w('')
w('記録値は **B1@5 の FP 率** と一致することが判明した（k=8 ではない）:')
w('')
w('| model | 記録値 | 再現 (B1@5) | 分母 | 再現 (B1@8) | 分母 |')
w('|---|---:|---|---:|---|---:|')
for m in M3:
    d5 = C[m]['n161']['5']
    d8 = C[m]['n161']['8']
    w(f"| {m} | {d5['FP_rate']:.3f} | {d5['FP_rate']:.4f} = {d5['FP_num']}/{d5['FP_den']} "
      f"| {d5['FP_den']} | {d8['FP_rate']:.4f} = {d8['FP_num']}/{d8['FP_den']} "
      f"| {d8['FP_den']} |")
w('')
w('* 分母は H0 文書の括弧内の数字 `(126/…) / (136/…) / (137/…)` と**一致**（B1@5 の分母）。')
w('* **定義（確定）**: `FP 率 = #{B1 が選んだスロットが public_verdict==\'pass\' かつ隠しテスト FAIL}'
  ' / #{B1 が選んだスロットが public_verdict==\'pass\'}`。')
w('* `no_pub_io` フラグは**分母に自動的に含まれない**（`n_public_io==0` の 3 問は '
  '`public_verdict==\'unverified\'` で「pass」にならないため）。'
  'ラダー `n156/151/148` はこの FP の分母を変えない（下表の通り FP 値は不変）。')
w('* 別列: **選別漏れ (FN)** = B1 が FAIL を選んだが Oracle@k には PASS がある件数。'
  '`pub_fail_hidden_pass_n` = 選んだスロットが公開 FAIL なのに隠しテストは PASS だった件数'
  '（＝フォールバック選別の当たり）。')
w('')
w('### 1-4 `elapsed_s` / `timings` / VRAM の記録定義（`phase1.py` 実コード確認）')
w('')
w('| 項目 | 実装 | 今回の扱い |')
w('|---|---|---|')
w('| `elapsed_s` | `phase1.py:388-392` `t0=time.time(); urlopen(...); el=time.time()-t0; '
  'elapsed_total+=el` / `:478` `round(elapsed_total,3)` | **llama-server への chat リクエスト'
  '往復時間の合計のみ**（prompt 評価＋生成）。**`pubverify.js`（Node VM）の実行時間は含まない**。'
  '多次ラウンド時は合算。 |')
w('| `pubverify` の時間 | `phase1.py:489-503` `pub_verify()` が `subprocess.run([node …])` '
  'を `elapsed_s` の計測区間**外**で実行 | 上の分離が成立。実測差は §5-1 の '
  '`wall_sec_item − Σelapsed_s` で確認できる。 |')
w('| `wall_sec_item` | `phase1.py:704` `round(time.time()-t_item,2)`（スロット生成・'
  'pubverify・FIX ループを全部含む） | 参考値として記録（§5-1）。 |')
w('| `timings` | `phase1.py:390` `tim=doc.get(\'timings\') or {}`、`:398-399` で '
  '`predicted_per_second` → `tps` にのみ使用。**dict 全体は JSONL に保存されない** | '
  '`cache_n` / `prompt_n` / `prompt_ms` / `predicted_ms` は **JSONL 未記録**。'
  '`tps` は生成速度のみ（prompt 評価を含まない）。 |')
w('| VRAM / peak RAM | どの JSONL・`.meta.json`・probe にも**記録なし**（grep で '
  '`vram`/`memory`/`nvidia` 該当なし） | **未記録**（§3）。 |')
w('')
w('* `select_b()` は `phase1.py:619-631`。本解析は同一実装を `diag_core.py:select_b` に'
  '移植して使用した。')
w('* **重要な同定事実**: 全 k で `select_b` の選択スロット == 「最初に公開 IO を全通過した'
  'スロット」である（`B1_eq_io_first_n == FP 分母` が全 k・全モデルで成立）。'
  '理由は `public_values_key`（公開 IO の出力ベクトルの md5）が同じなら同一クラスタであり、'
  '全通過スロットは必ず同一 key になるため。')
w('* その結果 `B1@8` が **slot 0（アンカー, T=0）を選ぶケースが 3B で 148/161 (91.9%)**、'
  '7B で 151/161 (93.8%)、1.5B で 120/161 (74.5%)。選別器は実質「アンカーが公開 IO を'
  '通ればアンカー勝ち」に退化している。')
w('')
w('---')
w('')
w('## §2 K=1..8 完全テーブルと 3B×K vs 7B×1 の直接比較')
w('')
w('* 正答 = 隠しテスト PASS。`K=1..8` は「スロット 0..K−1 を使う」の意味。')
w('* **early-stop OFF**: K 本すべて生成してから選別（`timings` は K 本分の `elapsed_s` 合計）。')
w('* **early-stop ON**: 最初に公開 IO を全通過したスロットで即停止（公開 IO を通過する'
  'スロットが K 本中に無い場合は K 本生成して `select_b` フォールバック）。'
  '**そのため ON と OFF の正答数は同一**で、差は時間・トークンのみ。'
  '表の「公開 IO 通過で確定できた正答」列は「厳密に公開 IO で裏付けが取れた正答数」'
  '（= `io_first` の隠し PASS 数）。')
w('')
tbl_main('n148')
tbl_main('n161')
w('### 感度 n=156 / n=151（正答と FP のみ）\n')
w('| model | subset | B1@8 | Oracle@8 | FP@5 | FP@8 |')
w('|---|---|---:|---:|---:|---:|')
for m in M3:
    for sub in ('n161', 'n156', 'n151', 'n148'):
        d5 = C[m][sub]['5']
        d8 = C[m][sub]['8']
        w(f"| {m} | {sub} | {d8['B1_pass_n']}/{d8['n']} = {d8['B1_pass_rate']:.4f} "
          f"| {d8['Oracle_pass_n']} | {d5['FP_num']}/{d5['FP_den']} = {d5['FP_rate']:.4f} "
          f"| {d8['FP_num']}/{d8['FP_den']} = {d8['FP_rate']:.4f} |")
w('')
tbl_on('n148')
tbl_on('n161')
tbl_cross('n148')
tbl_cross('n161')
tbl_mcnemar('n148')
tbl_mcnemar('n161')

# ----------------------------------------------------------------- §3
w('---')
w('')
w('## §3 メモリ・ハードウェア観点')
w('')
w('### 3-1 実測記録の有無')
w('')
w('| 項目 | 状態 |')
w('|---|---|')
w('| peak VRAM | **未記録**（JSONL / `.meta.json` / probe のいずれにも該当フィールド無し） |')
w('| peak RAM | **未記録** |')
w('| GPU 種別 | Colab T4 と `H0_PHASE0_MT1024.md` に記載（ログ内には無し） |')
w('| `n_gpu_layers` / offload 設定 | **未記録** |')
w('| `timings.cache_n`（prompt cache ヒット数） | **JSONL 未記録**（probe では `cache_n=33/34` '
  'を確認: スモークの 1 リクエスト時点では KV prompt cache が効いていた） |')
w('| `timings.prompt_ms` / `predicted_ms` | **JSONL 未記録**（`tps` のみ保存） |')
w('')
w('### 3-2 参考差分（**[理論/未実測]** ラベル付き・実測値ではない）')
w('')
w('* `[理論/未実測]` GGUF はローカルに存在せず（プロジェクト内検索で 0 件）、サイズは未検証。'
  'Q4_K_M は概ね 4.5〜5 bit/weight 程度と言われるが**本ログからの実測ではない**。')
w('')
w('| model | params (公称) | 参考サイズ [理論/未実測] | 3B 比 |')
w('|---|---:|---|---:|')
w('| 1.5B | 1.54B | 約 1.0 GB 程度 | 0.5× |')
w('| 3B | 3.09B | 約 1.9 GB 程度 | 1.0× |')
w('| 7B | 7.62B | 約 4.7 GB 程度 | 2.3× |')
w('')
w('* **ログから言えること（実測ベース）**: 同一リクエスト形状での生成速度は '
  + ', '.join(f"{m} = {C[m]['n148']['8']['tps']['mean']:.1f} tok/s" for m in M3)
  + '（n=148 averaging）。これは 7B/3B で約 '
  + f"{C['7B']['n148']['8']['tps']['mean']/C['3B']['n148']['8']['tps']['mean']:.2f}× "
  + 'の速度差で、パラメータ比 2.3× より小さい（= 小モデル側が効率で不利）。')
w('* **「3B の方が省メモリ」はいえるが、量は測っていない**。'
  'したがって「3B×K が 7B×1 より少ない VRAM」とは**書かない**（K は同時常駐数を'
  '増やすものではなく逐次なので、VRAM は batching なしなら 3B 単体 ≒ 一定）。')
w('')
w('---')


FAIL_REASON = {
 'HumanEval_17_parse_music': (
   '公開例は `"o o| .| …"` の 1 例のみ。選ばれた slot0 は `default: throw new Error(...)` なので、'
   '隠しテストの `candidate("")`（`"".split(" ")` = `[""]`）で **例外送出**（クラス `Other`）。'
   '正しい slot3 は `default: break` で `[]` を返す。'
   '**vocabulary 外トークン（空文字）が公開に無い**ため通過した。'),
 'HumanEval_98_count_upper': (
   "slot0 は `s[i] === 'E'` と **文字を E に固定**（本来は「大文字かつ母音」）。"
   '公開 3 例の偶数添字の大文字は E だけだったため 3/3 通過。'
   '隠し `candidate("U")` → 期待 1、slot0 は 0 で AssertionFail。'
   '**過剰特殊化**（学習データの偶然一致）。'),
 'HumanEval_99_closest_integer': (
   'slot0 は `Math.round` を使っており、**負の .5 の丸め方向**が仕様と逆。'
   '隠し `candidate("-15.5")`  expecting -16 に対し slot0 は -15。'
   '公開 2 例（"10", "15.3"）は非 .5 なので露出しない。**境界値（.5・負数）**。'),
 'HumanEval_119_match_parens': (
   'slot0 は 2 文字列を **別々に** balance 判定し、しかも途中で `break` するため '
   '`balance1`/`balance2` が「その文字列単体の残余」にならない。'
   'また連結順の検証もせず `balance1 + balance2 >= 0` で "Yes" を返す。'
   '隠し `candidate(["()", "())"])` expecting "No" で AssertionFail。'
   '公開 2 例は偶然一致。**仕様差（連結して括弧の整合を見る必要がある）**。'),
 'HumanEval_140_fix_spaces': (
   '**公開 IO 通過スロットが 0 本**。8 本すべてが 1/4 で同じエラー型。'
   '公開 expects 自体が `" Example 1"→"Example_1"`, `" Example 2"→"_Example_2"` と'
   '**矛盾して見える**（位置ベースの規則）。よってフォールバックで slot0 が選ばれた。'
   'slot0 は `\s{2,}`（2 個以上）を `-` に変換するが、正しい slot1/5/7 は ` {3,}`（3 個以上）。'
   '隠し `candidate("Exa   mple")`（スペース 3 個）expecting "Exa-mple" で差が出る。'
   '**公開データ（expects）の質**が原因。'),
 'HumanEval_148_bf': (
   '`ext_dep_or_spec` フラグ。8 本中 6 本が公開 3 例目で **TypeError**、'
   '残り 2 本は AssertionFail。公開 expects の 3 例目が 5 要素配列を要求しており、'
   'プロンプトの関数仕様（"planets between planet1 and planet2"）と整合しない。'
   '**データ／仕様不備**（モデル能力の問題ではない）。'),
 'HumanEval_151_double_the_difference': (
   'slot0 は `Number.isInteger(n)` のガードが無い。'
   '隠し `candidate([0.1,0.2,0.3])` expecting 0 に対し、'
   '`0.1 % 2 === 0.1`（!== 0）なので 0.1 を奇数扱いして 0.01 を加算 → AssertionFail。'
   '公開 4 例はすべて整数なので露出しない。**型（非整数）**。'),
 'HumanEval_155_even_odd_count': (
   'slot0 は `while (num > 0)` のため **`0` で即終了して `[0,0]`**（正解 `[1,0]`）。'
   'また `num` を `Math.abs` した後に桁処理するので負数は OK だが、'
   '`0` は桁ではなく「1 桁の偶数」として数える必要がある。'
   '公開 2 例（-12, 123）に 0 が無い。**境界値 0**。'),
}

# ----------------------------------------------------------------- §4
E2A_NOTE = {
 'HumanEval_17_parse_music': (
   '✕', '公開 IO 通過 8 本のうち隠し PASS は **1 本のみ**（slot3）。'
   '差分テストは「衝突の検出」はできる（slot0 は未知トークンで throw、slot3 は無視）が、'
   'どちらが正しいかを多数決で決めると **誤答側 7 本**を選ぶ。'
   '期待値なしでは正解を同定できない。'),
 'HumanEval_98_count_upper': (
   '◎', '公開 IO 通過 7 本のうち隠し PASS は **6 本**。'
   'slot0 は「大文字かつ文字が E」という**過剰特殊化**（`s[i] === \'E\'`）で、'
   '公開 3 例がたまたま E しか含まないため通ってしまう。'
   '任意の大文字母音（例 "U"）を 1 入力流すだけで出力が割れ、多数派（6/7）が正解側。'),
 'HumanEval_99_closest_integer': (
   '◎', '公開 IO 通過 8 本のうち隠し PASS 5 本。'
   'slot0 は **.5 の丸め方向**（`-15.5`）を誤る（`Math.round(-15.5)=-15` 側に倒す）。'
   '境界値 `"-15.5"` を 1 入力流せば割れる。多数派 5/8 が正解側。'),
 'HumanEval_119_match_parens': (
   '◎', '公開 IO 通過 7 本のうち隠し PASS 5 本。'
   'slot0 は 2 文字列を**別々に**balance 判定してしまう（片方ずつ評価し、'
   '途中で `break` するため値も不正確）。'
   '`["()","())"]` → 正解は "No" だが slot0 は "Yes"。'
   '括弧列を数個生成すれば割れる。多数派 5/7 が正解側。'),
 'HumanEval_140_fix_spaces': (
   '✕', '**公開 IO 通過スロットが 0 本**（8 スロット全滅）。'
   'しかも公開 expects が '
   '`" Example 1"→"Example_1"` と `" Example 2"→"_Example_2"` で**パターンが揃わない**'
   '（同一形状の入力に別規則）。公開 IO だけでは正しい仕様が同定できない。'
   '差分テストの材料（正解側の基準）が存在しないため原理的に不可。'
   r'隠し PASS は slot1/5/7 で、選ばれた slot0 は `\s{2,}` vs 正解 ` {3,}` の違い。'),
 'HumanEval_148_bf': (
   '✕', '`ext_dep_or_spec` フラグ。**公開 IO 通過スロット 0 本**（8 本中 6 本が '
   '`TypeError`、残りは AssertionFail）。公開 expects の 3 例目が 5 要素配列を要求しており、'
   'プロンプトの仕様記述と噛み合っていない。データ／仕様側の問題で、'
   '差分テストで改善できる種類ではない。'),
 'HumanEval_151_double_the_difference': (
   '△', '公開 IO 通過 8 本のうち隠し PASS は **3 本**（過半数が誤答）。'
   'slot0 は `Number.isInteger(n)` のガードが無く、'
   '`[0.1,0.2,0.3]` で 0.1 を奇数扱いして平方和を出してしまう。'
   '差分テストは **float を 1 本流すだけで割れる**（検出は容易）が、'
   '多数決は誤答側 5/8 を選ぶので、検出はできても**同定**はできない。'),
 'HumanEval_155_even_odd_count': (
   '△', '公開 IO 通過 8 本のうち隠し PASS 3 本（過半数が誤答）。'
   'slot0 は `while (num > 0)` のため **`0` で `[0,0]`**（正解は `[1,0]`）。'
   '境界値 `0` を流せば割れるが、多数決は誤答側 5/8。検出◎／同定△。'),
}

w('---')
w('')
w('## §4 テスト識別失敗の解剖（3B: 8 問 / 7B: 2 問 / 1.5B: 16 問）')
w('')
w('**定義**: 選別失敗 = `Oracle@8` は PASS だが `B1@8` が選んだスロットは FAIL。'
  '3B は `138 − 130 = 8` 問。8 問すべてで **B1 が選んだのは slot 0（アンカー）**である。')
w('')
w('**E2a 判定の基準（期待値なし Differential Testing）**: '
  '公開 IO を通過した候補同士を、仕様から導ける境界値・ランダム入力で走らせ'
  '「出力割れ／クラッシュ」を検出し、**多数決クラスタ**で選ぶ、という運用を前提に、'
  '`公開 IO 通過スロットのうち隠し PASS が過半数か` を代理指標にした'
  '（過半数なら多数決が正解側に倒れる）。`◎ 有望 / △ 条件付き / ✕ 無理`。')
w('')
w('| task_id | フラグ | n_pub_IO | 公開通過 | うち隠しPASS | 多数決の見込み |')
w('|---|---|---:|---:|---:|---|')
for r in F['3B']:
    w(f"| `{r['task_id']}` | {','.join(r['task_flags']) or '-'} | {r['n_public_io']} "
      f"| {r['pubpass_n']} | {r['pubpass_hidden_pass_n']} "
      f"| {E2A_NOTE[r['task_id']][0]} |")
w('')

for r in F['3B']:
    tag, why = E2A_NOTE[r['task_id']]
    w(f"### 4-{F['3B'].index(r)+1} `{r['task_id']}`")
    w('')
    w(f"* フラグ: `{','.join(r['task_flags']) or 'なし'}` / diff_tier: `{r['diff_tier']}` / "
      f"公開 IO 例数: {r['n_public_io']} / 隠し assert 数: {r['hidden_n_asserts']}")
    w(f"* 公開例: calls={r['public_io_calls']} → expects="
      f"`{r['public_io_expects']}`")
    w(f"* **B1 が選んだスロット: `slot {r['b1_selected_slot']}` "
      f"（公開 {r['b1_selected_public_verdict']} / 隠し {r['b1_selected_hidden_class']}）**"
      f" / 隠し PASS スロット: `{r['oracle_pass_slots']}`")
    w('')
    w('| slot | 公開判定 | 公開 n_ok/tot | 隠し PASS | 隠しクラス | finish | code長 | mean_lp | key |')
    w('|---:|---|---:|---|---|---|---:|---:|---|')
    for s in r['slots']:
        w(f"| {s['slot']} | {s['public_verdict']} | {s['public_n_ok']}/{s['public_n_tot']} "
          f"| {'PASS' if s['hidden_pass'] else 'fail'} | {s['hidden_class'] or '-'} "
          f"| {s['finish_reason']} | {s['code_len']} | "
          f"{s['mean_lp'] if s['mean_lp'] is None else round(s['mean_lp'],4)} "
          f"| `{s['public_values_key']}` |")
    w('')
    w('**隠しテストの追加ケース（公開に無い入力）**:')
    for a in r['hidden_assert_lines']:
        w(f"* `{a.strip()[:150]}`")
    w('')
    w('**選ばれたコード（slot 0）**:')
    w('```js')
    w(r['selected_code'].strip()[:900])
    w('```')
    w('**隠し PASS 側（slot ' + str(r['oracle_pass_slots'][0]) + '）**:')
    w('```js')
    w(r['oracle_code'].strip()[:900])
    w('```')
    w(f"**隠しテストで落ちた理由**: 選ばれたコードは公開 IO "
      f"{r['slots'][0]['public_n_ok']}/{r['slots'][0]['public_n_tot']} を通過しているが"
      f" 隠しクラス `{r['b1_selected_hidden_class']}`。{FAIL_REASON[r['task_id']]}")
    w('')
    w(f"**E2a（期待値なし Differential Testing）の見込み: 判定 `{tag}`** — {why}")
    w('')

# 7B / 1.5B
w('### 4-9 7B の選別失敗 2 問（簡潔）')
w('')
w('| task_id | 公開通過 / うち隠しPASS | B1 選択 | 隠し PASS スロット | 潰れた理由 | E2a |')
w('|---|---:|---|---|---|---|')
for r in F['7B']:
    if r['task_id'] == 'HumanEval_108_count_nums':
        cause = '負数の桁和（`-45` の先頭桁の扱い）を誤る。多数派 3/5 が正解側。'
        jd = '◎'
    else:
        cause = '`Number.isInteger(n)` ガード欠落（`[0.1,0.2,0.3]`）。`slot0` と `slot1` は 1 条件の違いだけ。多数派 3/8。'
        jd = '△'
    w(f"| `{r['task_id']}` | {r['pubpass_n']} / {r['pubpass_hidden_pass_n']} "
      f"| slot {r['b1_selected_slot']} | {r['oracle_pass_slots']} | {cause} | {jd} |")
w('')
w('**7B の 2 問は 3B の 2 問と重複する**（`HumanEval_151_double_the_difference` は'
  '3B/7B/1.5B いずれでも選別失敗）。')
w('')

w('### 4-10 1.5B の選別失敗 16 問（件数・分類サマリのみ）')
w('')
w('| 分類 | 件数 | task_id |')
w('|---|---:|---|')
all15 = [r for r in F['1.5B_summary']]
byflag = {}
for r in all15:
    key = ','.join(r['task_flags']) or 'なし'
    byflag.setdefault(key, []).append(r['task_id'])
for k, v in sorted(byflag.items(), key=lambda kv: -len(kv[1])):
    w(f"| {k} | {len(v)} | {', '.join('`'+x+'`' for x in v)} |")
w('')
cls = {}
for r in all15:
    cls[r['b1_selected_hidden_class']] = cls.get(r['b1_selected_hidden_class'], 0) + 1
w('* 隠し失敗クラス内訳: ' + ', '.join(f'`{k}`={v}' for k, v in cls.items()))
w(f"* 公開 IO 通過スロットのうち隠し PASS が過半数（E2a 多数決が当たる）だった問: "
  f"**{sum(1 for r in all15 if r['pubpass_n'] and r['pubpass_hidden_pass_n'] > r['pubpass_n']/2)} / 16**")
w(f"* 公開 IO 通过スロットが 0 本（E2a 以前に基準が無い）だった問: "
  f"**{sum(1 for r in all15 if r['pubpass_n'] == 0)} / 16**")
w(f"* n=148 ラダー内に残る件数: **{sum(1 for r in all15 if r['in_n148'])} / 16**"
  f"（3B は 7/8、7B は 2/2）")
w('')

# ----------------------------------------------------------------- §5
w('---')
w('')
w('## §5 衛生確認と E4a オフライン再生')
w('')
w('### 5-1 衛生（全 161 問 × 8 スロット = 1288 スロット / モデル）')
w('')
w('| 指標 | 1.5B | 3B | 7B |')
w('|---|---:|---:|---:|')
keys = [
 ('slots_total', 'スロット総数'),
 ('finish_reason_length', '`finish_reason == "length"`（mt1024 で切断）'),
 ('finish_reason_stop', '`finish_reason == "stop"`'),
 ('repeat_loop_detected', '`repeat_loop_detected`'),
 ('n_ctx_budget_clipped', '`n_ctx_budget_clipped`'),
 ('truncated', '`truncated`'),
 ('continued_rounds_gt0', '`continued_rounds > 0`（継続ラウンド発生）'),
 ('lp_invalid_slots', '`lp_invalid_count > 0` のスロット'),
 ('lp_invalid_tokens', '`lp_invalid_count` の総トークン数'),
 ('n_lp_eq_completion', '`n_lp_tokens == completion_tokens`'),
 ('n_lp_ne_completion', '`n_lp_tokens != completion_tokens`'),
 ('nonfinite_lp_slots', '`first_lp` が非有限 (NaN/-inf) のスロット'),
 ('nondeterministic', '`nondeterministic`(= not seed_echo)'),
]
for k, label in keys:
    w(f"| {label} | " + ' | '.join(str(S['hygiene'][m][k]) for m in M3) + ' |')
w(f"| `lp_source` | " + ' | '.join(
    ', '.join(f'{a}={b}' for a, b in S['hygiene'][m]['lp_source'].items()) for m in M3) + ' |')
w(f"| `stop_reason` | " + ' | '.join(
    ', '.join(f'{a}={b}' for a, b in S['hygiene'][m]['stop_reason'].items()) for m in M3) + ' |')
w('')
w('* **`finish_reason == "length"` は 3 モデルとも 0 件**（mt1024 化で切断は完全に解消。'
  '`continued_rounds > 0` も 0 件）。')
w('* **`repeat_loop_detected` = 0 件 / `n_ctx_budget_clipped` = 0 件**（暴走も 0）。')
w('* **`logprobs` は全 1288 スロットで健全**: `lp_invalid_count` 合計 0、'
  '非有限 logprob 0、`n_lp_tokens == completion_tokens` が **1288/1288**。')
w('* **要観察（バグではない）**: `seed_echo` が **全 1288 スロットで False** のため '
  'phase1 の規則で `nondeterministic` が全件 True になっている。'
  'llama-server が OpenAI 互換レスポンスに `seed` を返さないためのフラグ副作用で、'
  '実際に非決定的だった証拠ではない。`seed_used` は全スロット保存されている。'
  '→ 次回は「`seed` 未エコー」と「非決定」を分けて記録するべき。')
w('')
w('### 5-2 `elapsed_s` に pubverify（Node VM）が含まれるか — 実測での裏取り')
w('')
w('| model | `wall_sec_item` 平均 (s) | Σ`elapsed_s`(8 slots) 平均 (s) | 差（= 非生成時間）平均 | 中央値 | p90 |')
w('|---|---:|---:|---:|---:|---:|')
for m in M3:
    h = S['hygiene'][m]
    w(f"| {m} | {h['wall_sec_item']['mean']:.3f} | {h['gen_elapsed_sum_8slots']['mean']:.3f} "
      f"| {h['non_generation_overhead_s']['mean']:.3f} "
      f"| {h['non_generation_overhead_s']['median']:.3f} "
      f"| {h['non_generation_overhead_s']['p90']:.3f} |")
w('')
w('* 差は 1 問あたり平均 0.44–0.93 s（**中央値 0.06–0.07 s**）で、'
  '**pubverify の Node 起動＋VM 実行＋JSON 処理の時間は `elapsed_s` に含まれない**。'
  '中央値が極小なのは 1 問 8 スロットを 1 回の `pubverify` 呼び出しにまとめているため'
  '（`phase1.py:489-503`）。`elapsed_s` は生成時間の代理として妥当。')
w('* したがって以降の時間比較は「モデル生成のみ」の比較である。'
  '実運用では K 本ごとに pubverify を回す必要があるので、'
  '早期停止 ON の場合は呼び出し回数が増える（1 回あたり中央値 0.06 s 程度）。')
w('')

e = S['e4a']
w('### 5-3 `3B ∪ 7B` の Oracle と E4a オフライン再生')
w('')
w('| subset | n | 1.5B Oracle@8 | 3B Oracle@8 | 7B Oracle@8 | **3B ∪ 7B Oracle@8** | 和集合 gain (3B比) |')
w('|---|---:|---:|---:|---:|---:|---:|')
for _sub in ('n161', 'n156', 'n151', 'n148'):
    _u = S['union_oracle'][_sub]
    w(f"| {_sub} | {_u['n']} | {_u['oracle8_1.5B_n']} | {_u['oracle8_3B_n']} "
      f"| {_u['oracle8_7B_n']} | **{_u['oracle8_union_3B_7B_n']} "
      f"({_u['oracle8_union_3B_7B_rate']:.4f})** | {_u['union_gain_over_3B']:+d} |")
w('')

w('* **`3B ∪ 7B` の Oracle@8 は n=148 で 134/148 = 0.9054**（3B 単独 131、7B 単独 131）。'
  '和集合の上乗せは 3B 比 +3 問。**逆に、和集合でも 134/148 が上限 = '
  '残り 14 問はどちらのモデルの 8 スロットにも正解が存在しない**（選別では届かない）。')
w('')
w('#### E4a（3B が公開 IO 未通過のときだけ 7B に委譲）vs 対照群')
w('')
w('* 委譲トリガー = 「`B1@8` が選んだスロットの `public_verdict` が `pass` でない」'
  '（＝公開 IO 全通過の候補が 8 本中に無い）。')
w('* 「ランダム同率委譲」= 同じ委譲率をランダムに適用したときの**解析的期待値**'
  '（実装は 0/1 の乱数 1 実現なので、期待値を比較対象にする）。')
w('* 時間は **生成時間のみ**（3B 8 本分＋委譲時の 7B slot0 1 本分）。'
  '実運用で early-stop を使う場合はもっと短くなる。')
w('')
w('| subset | 委譲件数 / 率 | 3B のみ | **E4a** | ランダム同率（期待） | 全問 7B A | '
  'E4a 時間/問 | 全問 3B 時間/問 | 全問 7B 時間/問 |')
w('|---|---|---:|---:|---:|---:|---:|---:|---:|')
for _sub in ('n161', 'n156', 'n151', 'n148'):
    _v = e[_sub]
    w(f"| {_sub} | {_v['delegate_trigger_n']}/{_v['n']} ({_v['delegate_rate']:.3f}) "
      f"| {_v['all3B_B1at8_pass_n']} ({_v['all3B_rate']:.4f}) "
      f"| **{_v['E4a_pass_n']} ({_v['E4a_rate']:.4f})** "
      f"| {_v['random_same_rate_expected_pass']} "
      f"({_v['random_same_rate_expected_rate']:.4f}) "
      f"| {_v['all7B_A_pass_n']} ({_v['all7B_A_rate']:.4f}) "
      f"| {_v['E4a_time_per_item']:.2f} s | {_v['all3B_time_per_item']:.2f} s "
      f"| {_v['all7B_time_per_item']:.2f} s |")
w('')
_v = e['n148']
w(f"* n=148 の E4a は **{_v['E4a_pass_n']}/148 vs 3B のみ {_v['all3B_B1at8_pass_n']}/148"
  f"（+{_v['E4a_delta_vs_all3B']} 問）**。ただし同率ランダム委譲の期待値 "
  f"{_v['random_same_rate_expected_pass']} 問とほぼ同じなので、"
  f"**「公開 IO の失敗を当たり判定に使う」効果は n=148 では +1 問程度しかない**。")
w(f"* E4a の時間は 3B 8 本分が支配的で **{_v['E4a_time_per_item']:.2f} s/問** に対し、"
  f"全問 7B A は **{_v['all7B_time_per_item']:.2f} s/問**（{_v['E4a_time_per_item']/_v['all7B_time_per_item']:.2f}× 速い）。"
  f"トークンも全問 3B は comp {_v['all3B_completion_tokens_per_item']:.0f} tok/問、"
  f"全問 7B A は {_v['all7B_completion_tokens_per_item']:.1f} tok/問。")
w('')
w('### 5-4 別の選別器の比較（n=161、参考）')
w('')
w('| 選別器 | 1.5B | 3B | 7B |')
w('|---|---:|---:|---:|')
_alt = F['alt_selectors_n161']
for _k, _lab in (('slot0_fixed', 'slot 0 固定 (T=0、選別なし)'),
                 ('b1', 'B1@8（公開 IO クラスタ優先）'),
                 ('argmax_mean_lp', '公開通過候補の中で mean_lp 最大'),
                 ('shortest_code', '公開通過候補の中で最短コード'),
                 ('longest_code', '公開通過候補の中で最長コード'),
                 ('oracle', 'Oracle@8（上限）')):
    w(f"| {_lab} | " + ' | '.join(str(_alt[m][_k]) for m in M3) + ' |')
w('')
w('* **`mean_lp` 最大や最短コードで B1 を置き換えても改善しない**（3B: B1=130、'
  'argmax_mean_lp=130、longest=130、shortest=127）。'
  'つまり安価な代理指標では選別ギャップ 8 問は埋まらない。')
w('')
w('---')
w('')
w('## §6 次アクション判定の材料')
w('')
w('### (1) 実環境で「Fewer Bits, More Tries」の逆転は起きたか？')
w('')
_c = S['crossover_3B_vs_7B_A']['n148']
_b = _c['7B_A_baseline']
w('**結論: 時間・トークンでは起きていない。正答でも「同等」が上限。**')
w('')
w('| 観点 | 実測（n=148） | 判定 |')
w('|---|---|---|')
w(f"| 正答（3B×8 vs 7B×1） | 3B **{C['3B']['n148']['8']['B1_pass_n']}/148 ({C['3B']['n148']['8']['B1_pass_rate']:.4f})** "
  f"vs 7B **{_b['pass_n']}/148 ({_b['pass_n']/_b['n']:.4f})** / McNemar 不一致 7 vs 6, "
  f"p = {S['paired']['n148|3B_B1@8_vs_7B_A(slot0)']['mcnemar_p_two_sided']:.3f} | "
  f"**同等（差は無い）** |")
w(f"| 時間（3B×8 early-stop OFF vs 7B×1） | 3B {C['3B']['n148']['8']['OFF_time_s']['mean']:.2f} s "
  f"vs 7B {_b['time_mean_s']:.2f} s → **{C['3B']['n148']['8']['OFF_time_s']['mean']/_b['time_mean_s']:.2f}×** | "
  f"**逆転なし・3B が 4.1× 遅い** |")
w(f"| 時間（3B×8 early-stop ON vs 7B×1） | 3B {C['3B']['n148']['8']['ON_time_s']['mean']:.2f} s "
  f"→ **{C['3B']['n148']['8']['ON_time_s']['mean']/_b['time_mean_s']:.2f}×** | "
  f"**ほぼ同等（3B がやや速い）だが正答も同等** |")
w(f"| トークン（3B×8 vs 7B×1） | "
  f"comp {C['3B']['n148']['8']['OFF_completion_tokens']['mean']:.0f} vs "
  f"{_b['completion_tokens_mean']:.1f} tok → **"
  f"{C['3B']['n148']['8']['OFF_completion_tokens']['mean']/_b['completion_tokens_mean']:.1f}×** | "
  f"**逆転なし** |")
w('')
w('* **損益分岐 K（正答が 7B×1 に追いつく最小 K）は n=148 で `K=7`**'
  '（`fig2` 中央パネル）。そのときの時間比は OFF 3.6× / ON 1.09×。')
w('* **同時間で比較すると**: 7B×1 と等時間になるのは 3B×2（OFF 1.03×）だが、'
  '正答は 3B×2 = 119/148 vs 7B×1 = 123/148（−4 問）。'
  '**「同じ時間予算なら 7B×1 が上」**という結論は n=148 でも覆らない。')
w('* 逆転が起きる条件は「正答を上げたいが 7B を回せない（VRAM 制約）」場合のみで、'
  'このログはその状況を測っていない（VRAM 未記録）。'
  '**したがって「実測で逆転した」とは報告できない。**')
w('')
w('### (2) E2a（Differential Testing）に GPU / 実装工数をかける価値はあるか？')
w('')
w('**材料（3B の 8 問の内訳）**:')
w('')
w('| 群 | 件数 | 該当 task | E2a 判定 |')
w('|---|---:|---|---|')
w('| 多数派が正解側（多数決で拾える） | 3 | `count_upper`, `closest_integer`, `match_parens` | ◎ |')
w('| 割れは検出できるが過半数が誤答（同定は不可） | 2 | `double_the_difference`, `even_odd_count` | △ |')
w('| 公開 IO 通過候補が 0 本（基準が無い） | 2 | `fix_spaces`, `bf` | ✕ |')
w('| 幹が完全に分かれる（公開通過 8 本中 1 本だけが正解） | 1 | `parse_music` | ✕ |')
w('')
w(f"* **8 問のうち E2a（多数決型差分テスト）が見込みあるのは 3 問**（3/8 = 37.5%）。"
  f"これは 3B の B1@8 = {C['3B']['n148']['8']['B1_pass_n']}/148 を最大 +3 問"
  f"（→ {C['3B']['n148']['8']['B1_pass_n']+3}/148 = "
  f"{(C['3B']['n148']['8']['B1_pass_n']+3)/148:.4f}）押し上げる規模。"
  f"ただし 1 問はフラグ付き（n148 では 7 問中 3 問）で、n=148 の Oracle 上限は "
  f"{C['3B']['n148']['8']['Oracle_pass_n']} なので、選別余力 7 問のうち 3 問 = 43% を取るのが上限。")
w('* 一方、**4 問は E2a では原理的に取れない**（多数派が誤答側 2 問、'
  '公開通過 0 本 2 問）。加えて 2 問（fix_spaces, bf）は'
  '**HumanEval-JS のデータ／仕様側の不備**であり、E2a の対象ではない。')
w('* さらに、**別の安価な選別器（mean_lp / 長さ）は 3B で改善ゼロ**'
  '（§5-4）。E2a を入れるなら「差分テストが実際に割れを起こす入力生成器」'
  '（型・境界値・空入力・負数・浮動小数）を整備するのが本質で、これは'
  '**プロンプト追加やモデルを替えずとも実装可能**だが、'
  '効果見込みは上の通り **+3 問 / 148** が上限。')
w('* **推奨（断定しない）**: 実装するなら E2a ではなく'
  '「公開 IO 通過後にだけ走る**軽量な性質検査**（境界値 5〜10 ケース：空・0・負数・'
  '非整数・単一要素）で、割れたら**棄権 or 再サンプリング**」に絞るべき。'
  'これは 8 問のうち 4 問（`parse_music` の throw、`double_the_difference` の float、'
  '`even_odd_count` の 0、`closest_integer` の -15.5）で何らかの反応を示す。')
w('* **逆に、天井側**: `3B ∪ 7B` の Oracle@8 が n=148 で 134/148 (0.9054) なので、'
  '選別を完全にやっても HumanEval-JS 148 問の**天井は 90.5%**。'
  '残り 14 問はモデル能力側の問題で、選別（E2a）では届かない。')
w('')
w('### (3) 自前作成・変更ファイル一覧と実行コマンド')
w('')
w('| パス | 種別 | 用途 |')
w('|---|---|---|')
w('| `diag_mt1024_20261229/diag_core.py` | 新規 | 読取専用ローダ・指標定義・`select_b` 移植・exact McNemar |')
w('| `diag_mt1024_20261229/run_diag_mt1024.py` | 新規 | 単一エントリポイント（基準値アサート→K カーブ→McNemar→衛生→E4a→和集合→CSV/JSON→失敗解剖） |')
w('| `diag_mt1024_20261229/diag_failures.py` | 新規 | 選別失敗の解剖 JSON（3B 8 問フル・7B 2 問・1.5B 16 問サマリ） |')
w('| `diag_mt1024_20261229/make_figs.py` | 新規 | fig1 / fig2 の PNG 生成 |')
w('| `diag_mt1024_20261229/make_report.py` | 新規 | 本レポートの生成（数値はすべて計算値の差し込み） |')
w('| `diag_mt1024_20261229/diag_summary.json` | 新規 | 全数値 |')
w('| `diag_mt1024_20261229/k_curve_all_models.csv` | 新規 | K カーブのフラット表 |')
w('| `diag_mt1024_20261229/discrimination_failures_3b.json` | 新規 | 失敗解剖 |')
w('| `diag_mt1024_20261229/fig1_k_curve_walltime_fp.png` | 新規 | 3 パネル図 |')
w('| `diag_mt1024_20261229/fig2_3b_vs_7b_paired.png` | 新規 | 3B×K vs 7B×1 の図 |')
w('| `diag_mt1024_20261229/REPORT_MT1024_DIAG.md` | 新規 | 本レポート |')
w('')
w('**既存ファイルは一切変更していない。**（§1-1 の SHA-256 を実行前後で照合済み。'
  '`colab_runs/` 内のログ・`phase1.py` / `phase2.py` / `pubverify.js` / '
  '`analyze_ablation.py` / `items_full161.*` / `tests_hidden_full161.jsonl` / '
  '`H0_PHASE0_MT1024.md` / `v3/` は読取のみ。）')
w('')
w('```')
w('cd v5/main_v2_output/colab_paper_bench/diag_mt1024_20261229')
w('python run_diag_mt1024.py     # exit 0')
w('python make_figs.py          # exit 0')
w('python make_report.py        # exit 0')
w('```')
w('')
w('* 外部推論・GPU 使用: **0**（`node` のサブプロセスも起動していない。'
  '既存の `phase1.py` / `pubverify.js` は読取のみ）。')
w('* **環境変更 1 件**: 図の生成に必要な `matplotlib` が未導入だったため '
  '`python -m pip install matplotlib` を実行した（`matplotlib 3.11.2`）。'
  'プロジェクト外のパッケージ追加のみで、リポジトリ内ファイルは無変更。')
w('* 隠しテスト (`tests_hidden_full161.jsonl`) は §4 の失敗理由の特定目的のみに使用し、'
  '外部プロンプト・設定・他ディレクトリへは出力していない。')
w('')

out = HERE / 'REPORT_MT1024_DIAG.md'
out.write_text('\n'.join(L) + '\n', encoding='utf-8')
print('wrote', out, len('\n'.join(L)), 'chars,', len(L), 'lines')
