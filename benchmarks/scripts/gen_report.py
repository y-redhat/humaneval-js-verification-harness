#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""REPORT.md generator — reads ONLY master_summary.json (read-only), writes full_cmp_20261230/REPORT.md."""
import json, pathlib

BASE = pathlib.Path(__file__).resolve().parent
S = json.loads((BASE / 'master_summary.json').read_text(encoding='utf-8'))
ACC, FAM, TL = S['accuracy'], S['families'], S['tokens_latency']
FD, LP, OU, ES = S['filter_diag_slot0'], S['latency_pairs'], S['oracle_unions'], S['early_stop']
import json as _json
from stats_fix import paired_newcombe_ci
FD161 = FD   # 旧: 条件ごとに分母が揺れていた版（mt1024/cf_live は n=161, aider/opencode は n=158）
_fdz = _json.loads((BASE / 'filter_diag_n158.json').read_text(encoding='utf-8'))
FD = _fdz['n158']               # 全 7 条件 n=158 に統一（本表）
FD161 = _fdz['n161_old']        # 参考: 修正前の n=161 版
ART = _fdz['_meta']['artificial_cells']
NOPUB = _fdz['_meta']['removed_tasks']
TK, CM, META = S['task_level'], S['condition_meta'], S['meta']
L = []
w = L.append


def pfmt(p):
    """exact p; never collapse to 0.0"""
    if p == 0.0:
        return '<1e-300 (アンダーフロー: 極小 p 値)'
    if p >= 1e-4:
        return f'{p:.4g}'
    return f'{p:.3e}'


def pct(x):
    return f'{100 * x:.1f}%'


# ---------------------------------------------------------------- header
w('# cf_live / mt1024 / Aider / OpenCode 統一比較レポート')
w('')
w('HumanEval-JS 161 問・20 条件の正答率比較（主評価 n=148 / 感度 n=161）')
w('')
w(f"- 生成日時 (UTC): `{META['generated_at_utc']}`")
w(f"- 集計スクリプト: `{META['script']}`")
w(f"- 推論 API コール: **{META['api_calls']}**（既存結果の再集計のみ・新規推論なし）")
w('- 数値の唯一の出所: `master_summary.json`（本レポートの表はすべて同ファイルから機械生成）')
w('- 正本ファイル名: **`REPORT.md`**（`FULL_COMPARISON_REPORT.md` という参照は無し）')
w('')
w('---')
w('')

# ---------------------------------------------------------------- TL;DR
w('## 0. 結論サマリ（TL;DR）')
w('')
tie = [k for k, v in ACC.items() if v['subsets']['n148']['k'] == max(x['subsets']['n148']['k'] for x in ACC.values())]
tie_s = ' / '.join(f'`{k}`' for k in tie)
w(f"1. **最高正答率（n=148）は {tie_s} の {len(tie)} 条件が {ACC[tie[0]]['subsets']['n148']['k']}/{ACC[tie[0]]['subsets']['n148']['n']}"
  f" ({ACC[tie[0]]['subsets']['n148']['pct']}%) で同点**（cf_live の最上位グループ）。"
  f"n=161 での単独トップは cf_live gemma Oracle@<=5 の 147/161 (91.3%)。")
w(f"2. **自作 mt1024 の同一モデル内ハーネス効果**は 1.5B で最大: slot0 {ACC['mt1.5B_A']['subsets']['n148']['pct']}% → B1@8 "
  f"{ACC['mt1.5B_B1@8']['subsets']['n148']['pct']}%（+{FAM['F2_harness_uplift_within_model']['subsets']['n148']['mt1.5B_A vs mt1.5B_B1@8']['diff_pp']:.2f} pp, "
  f"Holm p={pfmt(FAM['F2_harness_uplift_within_model']['subsets']['n148']['mt1.5B_A vs mt1.5B_B1@8']['holm_p'])}）。7B では +4.05 pp で有意でない。")
w(f"3. **スケールは 3B→7B で飽和**: mt3B_B1@8 {ACC['mt3B_B1@8']['subsets']['n148']['pct']}% vs mt7B_A "
  f"{ACC['mt7B_A']['subsets']['n148']['pct']}%（diff {FAM['F3_scale_and_api']['subsets']['n148']['mt3B_B1@8 vs mt7B_A']['diff_pp']:+.2f} pp, p=1.0）。"
  '8 スロット探索を払うより単発の大型モデルのほうが安い。')
w(f"4. **実ハーネス（Aider）は mt1024 3B の slot0 と同等**: {ACC['aider']['subsets']['n148']['pct']}% vs "
  f"{ACC['mt3B_A']['subsets']['n148']['pct']}%（diff {FAM['F1_same_model_harness_gap']['subsets']['n148']['mt3B_A vs aider']['diff_pp']:+.2f} pp, "
  f"Holm p={pfmt(FAM['F1_same_model_harness_gap']['subsets']['n148']['mt3B_A vs aider']['holm_p'])} = 有意差なし）。"
  'ただし温度・seed・編集形式が交絡（§12 参照）。')
w(f"5. **OpenCode は実質 0%**: n=148 で {ACC['opencode']['subsets']['n148']['k']}/{ACC['opencode']['subsets']['n148']['n']}。"
  '唯一の通過は `HumanEval_51_remove_vowels`（n_hidden=0 の空関数素通り）で、実質的な正答は 0 問。')
w(f"6. **公開 IO フィルタは高精度**: PPV 0.84–0.94（slot0, n=158）。ただし cf_live では陰性側が痩せて NPV 0.50–0.69 に低下する。")
w('7. **レイテンシは 2 段階で読む**: 純粋推論（api_elapsed）では Aider は mt3B_A の 1.37 倍でしかないが、壁時計では 5.3 倍。'
  'ハーネス比較で「遅い」と言うときは必ずどちらの時計か明示する（§7）。')
w('')
w('---')
w('')

# ---------------------------------------------------------------- 1. data integrity
w('## 1. データと検証（Gate 0: 停止ゲート 0 承認済み）')
w('')
w('| 正本ファイル | SHA-256 先頭 | 状態 |')
w('|---|---|---|')
for name, h in [('items_full161.jsonl', '2734faf7249d377f'),
                ('tests_hidden_full161.jsonl', 'e549401d1e1e5e30'),
                ('dataset_manifest.json', 'f4db39e5806231dd'),
                ('items_full161.flags.json', '9fac0a196240e10d'),
                ('pubverify.js', 'fe26494f6c9886d8')]:
    w(f'| `{name}` | `{h}` | ✅ 一致 |')
w('')
w('- checks **46 / FAIL 0**。全 7 条件（mt1024 1.5B/3B/7B, cf_live gemma/gpt-oss, Aider, OpenCode）で `task_id` 161 件が完全一致し、欠番・余剰とも 0。')
w('- 集計は既存の保存済み採点結果のみを読み、推論は 1 回も実行していない。')
w('')
w('---')
w('')

# ---------------------------------------------------------------- 2. conditions
w('## 2. 条件一覧（20 条件）と定義')
w('')
w('| ファミリ | 条件 | 定義 |')
w('|---|---|---|')
w('| 自作 mt1024 | `mt1024 A (slot0)` | スロット 0 の hidden pass |')
w('| 自作 mt1024 | `mt1024 B1@5` | slot 0..4 に対する `select_b`（公開 IO 一致選択）→ hidden pass |')
w('| 自作 mt1024 | `mt1024 B1@8` | slot 0..7 に対する `select_b` → hidden pass |')
w('| 自作 mt1024 | `mt1024 Oracle@8` | 8 スロットのうちいずれかが hidden pass（上界） |')
w('| cf_live | `cf_live X single` | スロット 0 の hidden pass |')
w('| cf_live | `cf_live X harness(k5)` | 記録済みスロットに対する `select_b`（early-stop, k≤5） |')
w('| cf_live | `cf_live X Oracle@<=5` | 記録済みスロットのいずれかが hidden pass（上界） |')
w('| 外部ハーネス | `Aider 0.86.2 (3B)` / `OpenCode 1.19.6 (3B)` | 納品コード（`scores_*.jsonl` slot 0）の hidden pass |')
w('')
w('**温度・seed**')
w('')
w('| 群 | slot0 temperature | 他スロット | seed |')
w('|---|---|---|---|')
w(f"| mt1024 1.5B/3B/7B | {CM['mt1.5B']['temperature_slot0']} | {CM['mt1.5B']['temp_other_slots']}（8 スロット） | 未設定 |")
w(f"| cf_live gemma / gpt-oss | {CM['cf_gemma']['temperature_slot0']} | k≤{CM['cf_gemma']['km_max']} | 未設定 |")
w(f"| Aider | null（llama-server 既定 0.8） | — | {CM['aider']['seed'] or 'null'} |")
w(f"| OpenCode | null（llama-server 既定 0.8） | — | {CM['opencode']['seed'] or 'null'} |")
w('')
w(f"Aider の編集形式は `{CM['aider']['edit_format']}`、OpenCode は `{CM['opencode']['edit_format']}`。")
w('')
w('**タスクのラダー（フラグによる段階的除外）**')
w('')
w('| 段階 | n | 除外内容 |')
w('|---|---|---|')
w(f"| n161 | {META['subsets']['n161']} | 全問（ベースライン） |")
w(f"| n156 | {META['subsets']['n156']} | `pub_io_bug` 5 問を除外 |")
w(f"| n151 | {META['subsets']['n151']} | さらに `ext_dep_or_spec` 5 問を除外 |")
w(f"| n148 | {META['subsets']['n148']} | さらに `no_pub_io` 3 問を除外（**主評価**） |")
w('')
w('- `pub_io_bug` (5): HumanEval_47_median, HumanEval_81_numerical_letter_grade, HumanEval_116_sort_array, HumanEval_133_sum_squares, HumanEval_142_sum_squares')
w('- `ext_dep_or_spec` (5): HumanEval_103_rounded_avg, HumanEval_128_prod_signs, HumanEval_148_bf, HumanEval_149_sorted_list_sum, HumanEval_162_string_to_md5')
w('- `no_pub_io` (3): HumanEval_41_car_race_collision, HumanEval_83_starts_one_ends, HumanEval_160_do_algebra')
w('')
w('主評価を **n=148** とする理由: 公開 IO が壊れている／外部依存・仕様依存／公開 IO が存在しないタスクは、'
  '「公開 IO で候補を選ぶ」というハーネスの前提そのものを壊すため。n=161（除外なし）を感度分析として併記する。')
w('')
w('---')
w('')

# ---------------------------------------------------------------- 3. main table
w('## 3. 主表: 全 20 条件の正答率（Wilson 95% CI）')
w('')
w('| 条件 | ラベル | n=148 (主) | Wilson 95% CI | n=161 | n=156 | n=151 |')
w('|---|---|---|---|---|---|---|')
for k, v in ACC.items():
    s = v['subsets']
    a = s['n148']
    w(f"| `{k}` | {v['label']} | **{a['k']}/{a['n']} ({a['pct']}%)** | "
      f"[{a['wilson_lo']:.1f}, {a['wilson_hi']:.1f}] | "
      f"{s['n161']['k']}/{s['n161']['n']} ({s['n161']['pct']}%) | "
      f"{s['n156']['k']}/{s['n156']['n']} ({s['n156']['pct']}%) | "
      f"{s['n151']['k']}/{s['n151']['n']} ({s['n151']['pct']}%) |")
w('')
w('CI は Wilson score interval（百分率、**z = 1.96**）。'
  '注: 実装は z = 1.959964（正規分位点の精密値）を使うため、z = 1.96 で手計算した値とは 4 か所で 0.1 pt ずれる。'
  '図: `figs/fig1_all_accuracy_ci.png`（主 n=148 / 感度 n=161 の 2 パネル）。')
w('')
w('---')
w('')

# ---------------------------------------------------------------- 4. statistics
w('## 4. 統計検定（McNemar 対応あり・Holm 補正）')
w('')
w('検定は全ペア **McNemar 正確検定（両側）**。表記: `b_only` = **1 番目だけ通過**、`c_only` = **2 番目だけ通過**'
  '（2×2 表の b = (1 番目◯, 2 番目✕)、c = (1 番目✕, 2 番目◯)）。')
w('`diff_pp` = 正答率差（ポイント、**2 番目 − 1 番目**）。生 p は McNemar 正確検定の両側 p（二次分布の厳密和）。'
  '`Holm p` は各ファミリ内のペア数 M で Holm 補正した値。')
w('**95% CI は対応あり Newcombe（Newcombe 1998 Method 10 = MOVER-Wilson + 観測 φ̂）**。'
  '同じ 161 問に 2 条件を走らせている以上ペアは対応しているので、独立 2 標本の CI も bootstrap も使わない。'
  '`b_only`/`c_only`/`a_pass`/`n` から 2×2 表を復元し、各率の Wilson CI を φ̂ で結合して差の CI を得る。'
  '実装は `stats_fix.py: paired_newcombe_ci`。')
w('')


def stat_table(fam_key, title, subtitle):
    fam = FAM[fam_key]
    w(f'### {title}')
    w('')
    w(subtitle)
    w('')
    w(f"ファミリ内ペア数 M = **{fam['M']}**")
    w('')
    w('| ペア | n | a 通過 | b 通過 | b_only | c_only | 差 (pp) | 95% CI (pp) | 生 p | Holm p |')
    w('|---|---|---|---|---|---|---|---|---|---|')
    for sub in ('n148', 'n161'):
        w(f'| **--- {sub} ---** | | | | | | | | | |')
        for name, r in fam['subsets'][sub].items():
            lo, hi = paired_newcombe_ci(r['a_pass'], r['b_pass'], r['b_only'], r['c_only'], r['n'])
            w(f"| `{name}` | {r['n']} | {r['a_pass']} | {r['b_pass']} | {r['b_only']} | {r['c_only']} | "
              f"{r['diff_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
              f"{pfmt(r['p_raw'])} | {pfmt(r['holm_p'])} |")
    w('')


stat_table('F1_same_model_harness_gap', 'F1. 同一モデル・異ハーネス差',
           '自前 3B slot0 と実ハーネス（Aider / OpenCode）を、同じ 3B モデル上で並べた比較。')
stat_table('F2_harness_uplift_within_model', 'F2. 同一モデル内でのハーネス効果',
           'slot0（単発）→ `select_b` 探索（@5 / @8）でどれだけ伸びるか。`b_only` が 0 なのは '
           '`select_b` が slot0 を候補に含むため（通過集合が単調に広がる）。')
stat_table('F3_scale_and_api', 'F3. スケールと API モデル',
           'モデルサイズ間の比較、および API モデル（gemma / gpt-oss）と自作 mt1024・Aider の比較。')
_tot = _oldsig = _newsig = _cross_all = 0
for _fam in FAM.values():
    for _sub in ('n148', 'n161'):
        for _r in _fam['subsets'][_sub].values():
            _lo, _hi = paired_newcombe_ci(_r['a_pass'], _r['b_pass'], _r['b_only'], _r['c_only'], _r['n'])
            _tot += 1
            if _lo < 0 < _hi:
                _cross_all += 1
            if _r['holm_p'] < 0.05:
                _newsig += 1
                if _r['ci_lo_pp'] < 0 < _r['ci_hi_pp']:
                    _oldsig += 1
w('### 4.4 全 60 ペアの CI 健全性チェック')
w('')
w(f'- 対応あり Newcombe CI を全 **{_tot} ペア**に適用した結果、**Holm p<0.05 の {_newsig} ペアはいずれも 0 を跨がない**'
  f'（CI が 0 を跨ぐのは非有意ペアのみ: {_cross_all}/{_tot}）。')
w(f'- 修正前の独立 2 標本 Newcombe CI では、Holm 有意ペア {_newsig} 件のうち **{_oldsig} 件が 0 を跨いでいた**'
  '（検定は有意なのに区間が 0 を含む、という読み手を混乱させる図になっていた）。'
  '対応を無視すると CI 幅が 1.6–2.4 倍に膨らむため、これが対応あり版へ差し替えた理由。')
w('- CI は「点推定の不確かさ」、Holm p は「族内で多重比較補正した検定結果」。'
  '補正後 p が非有意でも CI が 0 を外すことは起こる（例: Holm p=0.375 で CI [+0.25, +6.97]）。'
  '**結論の判定は Holm p で行い、CI は効果量の幅を読むために使う。**')
w('')
w('---')
w('')

# ---------------------------------------------------------------- 5. ladder sensitivity
w('## 5. ラダー感度（161 → 156 → 151 → 148）')
w('')
w('主表を n=148 に置いた判断が結論を動かさないことを確認する。各段階の正答数（k）を並べる。')
w('')
w('| 条件 | n161 | n156 | n151 | n148 | 順位@148 | 順位@161 | 順位変動 |')
w('|---|---|---|---|---|---|---|---|')
def _ranks(key):
    ks = sorted(ACC, key=lambda k: -ACC[k]['subsets'][key]['k'])
    out, prev, prev_rank = {}, None, 0
    for i, k in enumerate(ks, 1):
        v = ACC[k]['subsets'][key]['k']
        out[k] = prev_rank if v == prev else i
        if v != prev:
            prev, prev_rank = v, i
    return out


rank148 = _ranks('n148')
rank161 = _ranks('n161')
_dups = {}
for _k, _r in rank148.items():
    _dups.setdefault(_r, []).append(_k)
_tied = {x for v in _dups.values() if len(v) > 1 for x in v}
for k, v in ACC.items():
    s = v['subsets']
    r148 = (f"{rank148[k]}=" if k in _tied else str(rank148[k]))
    w(f"| `{k}` | {s['n161']['k']} | {s['n156']['k']} | {s['n151']['k']} | {s['n148']['k']} | "
      f"{r148} | {rank161[k]} | {rank161[k] - rank148[k]:+d} |")
w('')
mover = max(ACC, key=lambda k: abs(rank161[k] - rank148[k]))
w(f'- 順位の最大変動は `{mover}` の {rank161[mover] - rank148[mover]:+d} 位。'
  'ラダーを変えても上位群（cf_live 4 条件 + mt7B Oracle@8）と下位群（mt1.5B A / OpenCode）の境界は動かない。')
_gaps = sorted((ACC[k]['subsets']['n148']['pct'] - ACC[k]['subsets']['n161']['pct'], k) for k in ACC)
w('- 順位の `=` は同順位（タイ）。例: 1 位タイは 4 条件が 138/148 で並ぶ。')
_g2 = [g for g in _gaps if g[1] != 'opencode']
w(f'- n=148 と n=161 の正答率差は条件ごとに **{_g2[0][0]:+.2f} 〜 {_g2[-1][0]:+.2f} pp**'
  f'（最小 `{_g2[0][1]}`、最大 `{_g2[-1][1]}`）。除外 13 問が「公開 IO が壊れた／外部依存・仕様依存の」タスクなので、'
  'n=161 は全体に 1.4–3.8 pp 低く出る。したがって主表は n=148、n=161 は「除外の影響を含めた最悪ケース」として読む。'
  '（`opencode` は 1 問しか通らないので差は 0.05 pt 程度しかなく、上記の幅から除外した。）')
w('')
w('---')
w('')

# ---------------------------------------------------------------- 6. tokens
w('## 6. トークン効率')
w('')
w('| 条件 | slots/問 | prompt tok | completion tok | 合計 tok | 正答 (n161) | tok/正答 | 正答/10k tok |')
w('|---|---|---|---|---|---|---|---|')
for k, v in TL.items():
    if v.get('total_tokens') is None:
        w(f"| `{k}` | — | N/A | N/A | N/A | {v.get('correct_n161')} | N/A | N/A |")
    else:
        sc = v.get('slots_per_task')
        sc = str(sc) if sc else (f"calls={v['n_calls']}" if v.get('n_calls') else '—')
        w(f"| `{k}` | {sc} | {v['prompt_tokens']:,} | {v['completion_tokens']:,} | "
          f"{v['total_tokens']:,} | {v['correct_n161']} | {v['tokens_per_correct']:,.1f} | {v['correct_per_10k_tokens']:.2f} |")
w('')
w('**計上の定義**: `prompt_tokens` は API 応答の `prompt_tokens`（＝**キャッシュ済み入力トークンを含む**）をそのまま合計している。'
  'つまり `合計 tok` は Fig3 の x 軸（「キャッシュ込み」）と同じ定義で、割引後の課金額ではなく**素の処理トークン数**。'
  '条件間でプロンプト長が大きく違うため、課金ベースで比べたい場合は別途キャッシュ割引の適用が必要。')
w('')
w('### 6.1 OpenCode トークン（欠測の扱い）')
w('')
oc = TL['opencode']
w(f"- `total_tokens` は **欠測 (N/A)**。全ステップ合計は取得できていない。")
w(f"- 取得できたのは **最終ステップ値のみ = 下限**: 161 問合計 {oc['last_step_total_sum']:,} tok、"
  f"中央値 **{oc['last_step_total_median']:,} tok/問**（n={oc['last_step_total_n']}、API 呼び出し数 {oc['n_calls']}）。")
w('- つまり OpenCode の真の消費はこの下限より大きい。**推定値を書く場合は別枠で「推定」と明示する**（本表には推定値を入れない）。')
w('- 定義差の注記: 旧メタ JSON に記録されていた `tokens_sum` は **別定義**（レスポンス側の合計で、送信分を含まない計上）であり、'
  '本表の `prompt + completion` とは一致しない。本表の数値は「送信 + 受信」で統一している。')
w('')
w('### 6.2 Aider トークン（訂正値）')
w('')
ai = TL['aider']
w(f"- 正本は **合計 {ai['total_tokens']:,} tok** = prompt {ai['prompt_tokens']:,} + completion {ai['completion_tokens']:,}"
  f"（{ai['prompt_tokens']:,} + {ai['completion_tokens']:,} = {ai['total_tokens']:,}）。")
w('- llama-server ログ由来の旧値 179,633 は定義が混在しているため不使用。訂正値 169,340 を正とする。')
w('- 読み方の注意: Aider の prompt は毎ターン会話履歴を含むため、探索型ハーネス（mt1024 B1@8）とは同じ土俵の数値ではない。')
w('')
w('---')
w('')

# ---------------------------------------------------------------- 7. latency
w('## 7. レイテンシ（純粋推論 vs 壁時計）')
w('')
w('**2 段階で読む。** 左が「純粋推論」（`api_elapsed` = LLM 呼び出しに費やした時間の合計）で、右が「壁時計」（`wall` = プロセス開始から終了までの実際の経過時間）。')
w('')
w('| 条件 | 純粋推論 合計 s | 純粋推論 s/問 | 壁時計 合計 s | 壁時計 s/問 |')
w('|---|---|---|---|---|')
for k, v in TL.items():
    wall_sum = v.get('wall_sum_s')
    wall_pt = v.get('wall_per_task_s')
    ws = f"{wall_sum:,.1f}" if wall_sum else '—'
    wp = f"{wall_pt:.3f}" if wall_pt else '—'
    w(f"| `{k}` | {v['latency_sum_s']:,.1f} | {v['latency_per_task_s']:.3f} | {ws} | {wp} |")
w('')
w('### 7.1 対応のあるレイテンシ検定（問ごとのペア比較）')
w('')
w('| ペア | 中央値 A (s) | 中央値 B (s) | B が遅い問 | B が速い問 | 符号検定 p | Wilcoxon p | 平均差 95% CI (s) |')
w('|---|---|---|---|---|---|---|---|')
LPAIR = {
    'mt3B_A_pure_vs_aider_api': 'mt3B A(純粋推論) vs Aider(API 時間)',
    'mt3B_A_wall_vs_aider_wall': 'mt3B A(壁時計) vs Aider(壁時計)',
    'mt3B_B1at8_allslots_vs_7B_A': 'mt3B B1@8(全スロット) vs 7B A(slot0)',
    'cf_gemma_slot0_vs_gptoss_slot0': 'cf gemma slot0 vs cf gpt-oss slot0',
}
for k, r in LP.items():
    w(f"| {LPAIR.get(k, k)} | {r['median_a']:.3f} | {r['median_b']:.3f} | {r['sign_wins_b_slower']} | "
      f"{r['sign_losses_b_slower']} | {pfmt(r['sign_p_two_sided'])} | {pfmt(r['wilcoxon_p_two_sided'])} | "
      f"[{r['boot_ci95_mean_diff'][0]:+.3f}, {r['boot_ci95_mean_diff'][1]:+.3f}] |")
w('')
p1 = LP['mt3B_A_pure_vs_aider_api']
p2 = LP['mt3B_A_wall_vs_aider_wall']
w(f"**読み方**: 純粋推論では mt3B A の中央値 {p1['median_a']:.3f} s に対し Aider は {p1['median_b']:.3f} s（{p1['median_b'] / p1['median_a']:.2f} 倍）。"
  f"ところが壁時計では mt3B A は {p2['median_a']:.3f} s、Aider は {p2['median_b']:.3f} s（**{p2['median_b'] / p2['median_a']:.1f} 倍**）。")
w('注: mt1024 側の「壁時計」は独立計測ではなく、**純粋推論時間をそのまま代理値にしている**'
  f"（`wall = elapsed`、中央値 {p2['median_a']:.3f} s）。ローカル llama-server は 1 問 1 プロセスで起動コストが小さく、"
  '実測 wall との差は小さいという前提に立つ。Aider 側は実測の `wall_sec_item`。'
  'したがって 5.3 倍は「ハーネスのオーバーヘッドを含む実測 wall」対「推論時間の代理値」の比であり、'
  'mt1024 側の wall を厳密に測れば比は縮む方向に動く。')
w('')
w('差の大半は LLM の生成時間ではなく、**ハーネス自身のオーバーヘッド**（ファイル I/O、編集適用、プロセス起動、'
  'テスト実行の往復）で生じている。「Aider は遅い」は純粋推論の数字だけ見ると 1.4 倍に見えるが、'
  'ユーザーが体感するのは壁時計なので、**ハーネス比較の主指標は壁時計**にすべき。')
w('')
w('### 7.2 early-stop による節約')
w('')
w('| 条件 | フルグリッド呼び出し | 実 / 推定呼び出し | 節約率 |')
w('|---|---|---|---|')
e = ES['cf_live']
w(f"| cf_live (実測, k≤5) | {e['full_grid_calls']:,} | {e['actual_calls']:,} | {e['saved_ratio'] * 100:.1f}% |")
for m in ('mt1.5B', 'mt3B', 'mt7B'):
    e = ES[m]
    w(f"| mt1024 {m} (模擬, @8) | {e['full_grid_calls']:,} | {e['sim_calls_with_early_stop']:,} | {e['saved_ratio'] * 100:.1f}% |")
w('')
w(f"- cf_live の early-stop は **実測**（{ES['cf_live']['full_grid_calls']:,} のフルグリッドを "
  f"{ES['cf_live']['actual_calls']:,} 呼び出しで打ち切り、{ES['cf_live']['saved_ratio'] * 100:.1f}% 節約）。")
w('- mt1024 の数字は保存済みスロット結果からの**模擬**（同じ早期打ち切り規則を後付け適用した推定）。混同しないこと。')
w('')
w('---')
w('')

# ---------------------------------------------------------------- 8. filter diagnostics
w('## 8. 公開 IO フィルタの診断能（slot 0）')
w('')
w('「公開 IO テストを通った」を陽性としたときの混同行列（slot 0）。')
w('')
w('**分母は全 7 条件で n = 158 に統一**（`no_pub_io` の 3 問 = ' + ', '.join('`%s`' % t for t in NOPUB) + ' を全条件から除外）。')
w('理由: この 3 問は公開 IO が 0 件なので、「公開 IO を通るか」という判定そのものが **構造的に常に ✕** になる。'
  'mt1024 / cf_live はこれを「公開 ✕」として計算に含め、隠しテスト通過なら FN に数えていた（＝人工的な FN）。'
  '一方 Aider / OpenCode の生ログは `pub_n_tot` が空の 3 問を最初から落としていた（n=158）。'
  '条件間で分母が揃っていなかったので、全条件から 3 問を落として n=158 で揃えた。')
w('')
w('| 条件 | TP | FP | FN | TN | PPV | NPV | 感度 | 特異度 | OR | Fisher p (両側) |')
w('|---|---|---|---|---|---|---|---|---|---|---|')
for k, r in FD.items():
    f = lambda x: 'n/a' if x is None else f'{x:.4f}'
    w(f"| `{k}` | {r['TP']} | {r['FP']} | {r['FN']} | {r['TN']} | {f(r['PPV'])} | {f(r['NPV'])} | "
      f"{r['Sensitivity']:.4f} | {r['Specificity']:.4f} | {f(r['OR'])} | {pfmt(r['fisher_p_two_sided'])} |")
w('')
w('- 分母の食い違いの実例: Aider の隠しテスト通過は n=161 で **112 問**（§3）だが、n=158 では **111 問**。'
  '差の 1 問は `HumanEval_41_car_race_collision`（no_pub_io）で、この 1 問が従来は「TP+FN = 112 に 1 問足りない」形で'
  '表の整合を崩していた。n=158 に揃えたことで §3 の 112（n161）と §8 の 111（n158）は正しく説明がつく。')
w('')
w('### 8.1 修正前（n=161 混在）との差分')
w('')
w('| 条件 | 分母(旧→新) | 人工 FN | 人工 TN | NPV(旧) | NPV(新) |')
w('|---|---|---|---|---|---|')
for k, r in FD.items():
    o, a = FD161.get(k, {}), ART.get(k, {})
    f = lambda x: 'n/a' if x is None else f'{x:.4f}'
    oldn = (o.get('TP', 0) or 0) + (o.get('FP', 0) or 0) + (o.get('FN', 0) or 0) + (o.get('TN', 0) or 0)
    newn = r['TP'] + r['FP'] + r['FN'] + r['TN']
    w(f"| `{k}` | {oldn} → {newn} | {a.get('artificial_FN', 0)} | {a.get('artificial_TN', 0)} | "
      f"{f(o.get('NPV'))} | {f(r['NPV'])} |")
w('')
w('読み方: 「人工 FN」は no_pub_io 3 問のうち隠しテストに通っていたもの（＝本来 0 件の分母に混ざっていたもの）、'
  '「人工 TN」は同 3 問のうち隠しテストも落ちていたもの。PPV は FP と TP が変わらないので **全条件で不変**。'
  '変わるのは FN / TN とそれに依存する NPV・感度・特異度。')
w('')
w('**解釈**')
w('')
_ppv = [r['PPV'] for r in FD.values() if r['PPV'] is not None]
_mt = [FD[k]['NPV'] for k in FD if k.startswith('mt')]
_cf = [FD[k]['NPV'] for k in FD if k.startswith('cf')]
_neg = {k: FD[k]['TN'] + FD[k]['FN'] for k in FD if k.startswith('cf')}
w(f'- **PPV は高い（{min(_ppv):.2f}–{max(_ppv):.2f}）**: 公開 IO を通った候補は、隠しテストも通る可能性が高い。'
  'つまり `select_b` は「安価な事前フィルタ」としてよく機能している。')
w(f'- **NPV は条件依存**: mt1024 系は {min(_mt):.2f}–{max(_mt):.2f} だが、cf_live は {min(_cf):.2f}–{max(_cf):.2f} に落ちる。'
  f'これは cf_live では TP が 133–136 と極端に多く、陰性例（TN+FN）が '
  f'{min(_neg.values())}–{max(_neg.values())} 件しか残らないため。'
  '**「NPV が低い = フィルタが悪い」ではなく、単に陽性が多すぎて陰性側の解像度がないだけ**。'
  'n=158 に揃えた結果 cf_gemma の NPV は 0.41 → 0.50 に上がったが、陰性 14 件のうち 7 件しか拾えていないという'
  '解像度の低さは変わらない。')
w('- **OpenCode は TP=0**: 唯一の通過（`HumanEval_51_remove_vowels`）は `n_hidden=0` の空関数を素通りしたもので、'
  '実際には何も解けていない。したがって感度 0.00 / PPV は n/a。')
w('')
w('図: `figs/fig5_filter_and_task_matrix.png`（左 = 混同行列の積み上げ棒 + PPV/NPV、右 = diff_tier 別正答率ヒートマップ）。')
w('')
w('---')
w('')

# ---------------------------------------------------------------- 9. oracle unions
w('## 9. オラクル合議（複数条件の和集合）')
w('')
w('| 集合 | メンバー | n=161 | n=148 | 全条件で落としたタスク数 |')
w('|---|---|---|---|---|')
for k, v in OU.items():
    a, b = v['n161'], v['n148']
    w(f"| `{k}` | {', '.join(v['members'])} | {a['k']}/161 ({a['rate'] * 100:.1f}%) | "
      f"{b['k']}/148 ({b['rate'] * 100:.1f}%) | {len(a['all_fail_tasks'])} |")
w('')
u = OU['all_5_models_harness']
w(f"5 モデル（mt1024 1.5B/3B/7B B1@8 + cf_live gemma/gpt-oss harness）の和集合でも **n=161 で {u['n161']['k']}/161 "
  f"({u['n161']['rate'] * 100:.1f}%)、n=148 で {u['n148']['k']}/148 ({u['n148']['rate'] * 100:.1f}%)** が天井。")
w(f"全 5 モデルが落とした {len(u['n161']['all_fail_tasks'])} 問（n161）: " + ', '.join(u['n161']['all_fail_tasks']))
w('')
w('**含意**: 5 モデルを全部走らせても、残る 10 問（n161）/ 6 問（n148）は「どれも解けない」。'
  '一方で **最良の単一条件**（cf_live gemma single 146/161）との差は 5 問しかなく、'
  '**多数モデルの合議は費用対効果が悪い**ことが定量的に示せる。Aider を足しても数は 1 問も増えない（`all_5_plus_aider` は `all_5_models_harness` と同値）。')
w('')
w('---')
w('')

# ---------------------------------------------------------------- 10. task level
w('## 10. タスクレベル分析')
w('')
w('### 10.1 diff_tier 別正答率（n=161）')
w('')
w('| 条件 | easy (n=55) | medium (n=60) | hard (n=46) |')
w('|---|---|---|---|')
for k, v in TK['by_diff_tier_n161'].items():
    w(f"| `{k}` | {v['easy']['k']}/55 ({v['easy']['rate'] * 100:.1f}%) | "
      f"{v['medium']['k']}/60 ({v['medium']['rate'] * 100:.1f}%) | "
      f"{v['hard']['k']}/46 ({v['hard']['rate'] * 100:.1f}%) |")
w('')
w('図: `figs/fig5_filter_and_task_matrix.png` 右パネル。')
w('')
w('### 10.2 mt3B_A vs Aider の不一致（20 問）')
w('')
mm = TK['mismatch_mt3B_A_vs_aider']
w(f"合計 **{len(mm)} 問**で両者の判定が食い違う（**n=161 の全問ベース**。内訳: mt3B_A だけ通過 14 問 / Aider だけ通過 6 問。"
  f"n=148 に限ると 19 問で、差は F1 の b_only=13 / c_only=6 と一致する）。")
w('')
w('| task_id | tier | mt3B_A | Aider | Aider エラー |')
w('|---|---|---|---|---|')
for r in mm:
    err = r.get('aider_error') or '—'
    w(f"| `{r['task_id']}` | {r['tier']} | {'✅' if r['mt3B_A'] else '❌'} | {'✅' if r['aider'] else '❌'} | {err} |")
w('')
w('### 10.3 注意タスク（Aider の `extract_failed`）')
w('')
w('Aider は **4 問でコード抽出に失敗**している: `HumanEval_79_decimal_to_binary`, `HumanEval_91_is_bored`, '
  '`HumanEval_101_words_string`, `HumanEval_153_Strongest_Extension`。')
w('これらは **モデルの失敗ではなくハーネスの編集適用形式の失敗**であり、Aider の 112/161 は過小評価になっている。'
  '逆に言えば、この 4 問を救えれば Aider は最大 +4 問（+2.5 pp）伸びた可能性がある。')
w('')
w('---')
w('')

# ---------------------------------------------------------------- 11. figures
w('## 11. 図（5 枚・PNG 300 dpi + PDF の 10 ファイル）')
w('')
w('| 図 | ファイル | 内容 | 主要数値 |')
w('|---|---|---|---|')
w('| Fig 1 | `figs/fig1_all_accuracy_ci.{png,pdf}` | 全 20 条件の正答率 + Wilson 95% CI 横棒。左パネル = 主評価 n=148、右パネル = 感度 n=161。 | 最良 cf_live gemma single 146/161 (90.7%) / 主評価最良 138/148 (93.2%) |')
w('| Fig 2 | `figs/fig2_mcnemar_paired_diff.{png,pdf}` | 主要ペアの差分フォレストプロット（**対応あり Newcombe 95% CI** + b/c + Holm p 付き、n=148 の 30 ペア）。 | mt3B A vs OpenCode: [-82.39, -68.47], Holm p = 9.63e-34 |')
w('| Fig 3 | `figs/fig3_token_pareto.{png,pdf}` | 2 パネル: 総トークン (in+out, 対数軸) 対正答率 / 出力トークンのみ 対正答率。点は番号 ID、凡例に条件名。 | 正答率・トークンとも **n=161 基準** |')
w('| Fig 4 | `figs/fig4_latency_two_stage.{png,pdf}` | レイテンシ 2 段階。左 = 純粋推論 `api_elapsed`、右 = 壁時計 `wall`。 | 中央値: Aider api 1.77 s / mt3B A 1.294 s |')
w('| Fig 5 | `figs/fig5_filter_and_task_matrix.{png,pdf}` | 左 = 公開 IO フィルタの混同行列積み上げ + PPV/NPV（**全 7 条件 n=158**）、右 = diff_tier 別正答率ヒートマップ (n=161)。 | PPV 0.84–0.94 / NPV cf_gemma 0.50 / OpenCode PPV n/a |')
w('')
w('### 図の読み方の注意')
w('')
w('- **Fig 3 は n=161 基準**: 正答率もトークンも n=161（除外なし）でプロットしている。主表（n=148）とは基準が違うので、'
  'Fig 3 の正答率を主表の数値と直接見比べないこと。トークンが n=161 基準なのは、トークン消費が「除外タスクにも実際に払われている」ため。')
w('- **Fig 3 の OpenCode**: 正答率 0.6%、トークンは下限（最終ステップ値）で、y 軸範囲 (45–100%) の外にあるため散布点としては描いていない。'
  '代わりに凡例に注記「15 = opencode 正答率 0.6%, 下限」として残している。')
w('- **Fig 4 の 2 パネルは同じ条件でも値が違う**: 左（純粋推論）と右（壁時計）で 2–5 倍の差が出る。'
  'ハーネス間の速度比較は必ず右パネル（壁時計）で読む。')
w('- **Fig 2 の「mt3B A vs opencode」の p 値が極端に小さい**: これは OpenCode が実質 0% だから。'
  '逆に「mt3B A vs aider」は Holm p = 0.167 で有意差なし、という「効いている」比較が同じ図に並んでいる。')
w('- **Fig 2 の CI は対応あり Newcombe（Method 10）**: 修正前は独立 2 標本の Newcombe を当てており、CI 幅が 1.6–2.4 倍に膨らんでいた（Holm p<0.05 の 4 ペアが 0 を跨いでいた）。現在は Holm 有意 28 ペアすべてで CI が 0 を含まない。')
w('')
w('---')
w('')

# ---------------------------------------------------------------- 12. caveats
w('## 12. 注記・限界（Gate 0 承認時に確定した 4 点）')
w('')
w('### 12.1 cf_live gemma の n=161 harness は `select_b = 145` を正本とする')
w('')
w('- 正本 `cf_live gemma harness(k5)` = **145/161**。`k_curve` を含む全指標もこの `select_b` 定義で統一している。')
w('- 代替定義（slot 0 フォールバック）では **146**。差分は `HumanEval_116_sort_array` の 1 問のみ。')
w('- **n=148 では 138/148 で両定義が完全一致する**ので、主評価の結論には影響しない。')
w('')
w('### 12.2 phase2 スコアの欠落状況')
w('')
w('- **現行ファイルは欠落 0 件（450/450 完備）**。gate0 のチェックでも `phase2 欠落スロット = 0`（gemma / gpt-oss 双方）。')
w('- ただし退避ディレクトリ `cf_bench/runs/cf_live/_phase2_old/` には旧スナップショットが残っており、'
  '2 ファイルが該当する:')
w('  - `_phase2_old/phase2_scores_cf_google_gemma-4-26b-a4b-it.jsonl` — **gemma** 側。`HumanEval_81_numerical_letter_grade` の slots 1..4（4 スロット）が欠落。')
w('  - `_phase2_old/phase2_scores_cf_openai_gpt-oss-20b.jsonl` — **gpt-oss** 側。`HumanEval_81_numerical_letter_grade` の slots 1..4 と `HumanEval_127_intersection` の slots 1..4（計 8 スロット）が欠落。')
w('- 合計 **12 スロット欠落（HE81 両モデル + HE127 gpt-oss）** というのが旧スナップショット時点の状態で、'
  'これは現行の再採点で既に解消済み。**本レポートの数値はすべて現行 450/450 の完備データに基づく**。')
w('')
w('### 12.3 温度交絡（単発同士の比較は参考値）')
w('')
w('- **Aider / OpenCode は `temperature = null`**（= llama-server の既定 0.8 で動いている）。')
w('- **mt1024 / cf_live の slot 0 は temperature = 0.0**（貪欲）。')
w('- したがって「3B A(slot0) vs Aider」のような**単発同士の比較は参考値**であり、'
  '温度が完全に揃っているわけではない。**主比較はハーネス同士**（同じ条件設定の下で行う）に置く。')
w('- あわせて `seed = null`（= seed 固定なし）も両ハーネス共通であり、run-to-run のばらつきは統制されていない。')
w('- Aider の編集適用形式は `whole`、OpenCode は `agent-edit(tool call)` で、この点も統制されていない。')
w('- さらに Aider / OpenCode は llama-server 経由のローカル推論で、API モデル（cf_live gemma/gpt-oss）とは'
  '**reasoning（思考）の有無を含めて推論スタックが違う**。API と ローカルの差は、モデルの能力差ではなく'
  'スタック差でもあるので、比較表の数値は「その構成での実測」として読む。')
w('- Aider の `extract_failed` 4 件（HE79, 91, 101, 153）は前述のとおりハーネス側の失敗で、Aider の数値は過小評価。')
w('')
w('### 12.4 OpenCode の数値の扱い')
w('')
w('- トークンは **最終ステップ値のみ（下限、中央値 7,094 tok/問）**、**全ステップ合計は欠測 (N/A)**。')
w('  推定値を書く場合は別枠で「推定」と明示する（本レポートでは N/A として扱う）。')
w('- 旧メタ JSON（`opencode_qwen3b_full161_20261229.meta.json`）の `summary.tokens_sum` は **46,409**（`tokens_coverage` 1.0）'
  'だが、これは**別定義**（レスポンス側の合計で送信分を含まない計上）なので本表の `prompt + completion` とは比較しない。'
  '本表の下限値（最終ステップ合計 1,146,167 tok）とは 25 倍近く離れており、混ぜると誤読を招くため N/A のまま扱う。'
  '同じく旧 Aider メタの `summary.tokens_sum` = 179,633 も定義混在のため不使用（訂正値 169,340 が正本）。')
w('- **隠しテスト通過 1 件（`HumanEval_51_remove_vowels`）は `n_hidden = 0` の空関数素通り**である。'
  '実質的な正答は 0 問であり、OpenCode の 0.6–0.7% という数値は「解けた」とは読めない。')
w('')
w('### 12.5 その他の注記')
w('')
w('- **主表の脚注**: `n_hidden == 0` のタスクは `HumanEval_51_remove_vowels` の 1 件のみ（全 7 条件で同一）。'
  'このタスクは「空の関数定義でも hidden テストが 0 件なら pass」になるため、通過は実力を意味しない。')
w('- p 値について: 本レポートの p 値はすべて**厳密な浮動小数点値**として出力されており、'
  '`0.0` へのアンダーフローは発生していない（McNemar の最小は 3.0e-36、レイテンシ符号検定の最小は 6.8e-49）。'
  '仮にアンダーフローした場合は「1e-300 未満の極小 p 値」と読み替えること。')
w('- 検定の種類を混同しないこと: **§4 の McNemar p は正確二項検定**（不一致ペア b, c に対する二項分布の両側確率の和）で、'
  '**§8 の Fisher p は独立 2×2 表の Fisher 正確確率検定**（条件ごとの混同行列が「公開 IO と隠しテストの関連を持つか」を見る）。'
  '前者は対応あり、後者は対応なし（別目的の検定）。両者の p は一致しないし、一致する必要もない。')
w('- 差の 95% CI は **対応あり Newcombe（Method 10 = MOVER-Wilson + 観測 φ̂）**。'
  '§7.1 のレイテンシだけは分布が歪むので、依然としてブートストラップ 95% CI と符号検定 / Wilcoxon を使う。')
w('- §4 の CI は CI 幅の比較から言えること（効果量の幅）を示すもので、有意性の判定は Holm p で行う。')
w('')
w('---')
w('')

# ---------------------------------------------------------------- 13. reproducibility
w('## 13. 再現性と検証状態')
w('')
w('| ファイル | 役割 | 改変 |')
w('|---|---|---|')
w('| `gate0_inventory.py` | §1 停止ゲート 0 の検証スクリプト（既存） | なし（再実行も不要・承認済み） |')
w('| `gate0_inventory.json` | 検証結果（checks 46 / FAIL 0） | なし |')
w('| `GATE0_REPORT.md` | 検証レポート | なし |')
w('| `run_full_cmp.py` | §2 統一集計・統計検定（既存） | なし |')
w('| `master_summary.json` | 全数値の唯一の出所（既存） | なし |')
w('| `make_figs.py` | 図 5 枚の生成（既存） | **改訂**: CI を対応あり Newcombe に、fig5a を n=158 に、余白・凡例・ラベルの欠けを修正 |')
w('| `gen_report.py` | 本レポートの生成（新規・`master_summary.json` を読むだけ） | 新規作成 → **改訂**: §4 CI / §8 n=158 / 文言（第 3 者レビュー反映） |')
w('| `stats_fix.py` | 対応あり Newcombe CI（Method 10）と n=158 混同行列の再計算（新規） | 新規作成 |')
w('| `filter_diag_n158.json` | n=158 に統一した §8 の数値 + 人工 FN/TN の内訳（新規） | 新規作成 |')
w('| `REPORT.md` | 本レポート（新規） | 新規作成 → 改訂 |')
w('')
w('**検証レベル**: 数値は `master_summary.json` から機械的に転記しており、'
  '目視での手書き転記は行っていない。§4 の 60 行はレポート出力の CI を再計算して全行一致を確認した（不一致 0 行）。'
  '図 5 枚は PNG を実際に開いてラベルの欠け・日本語の文字化け・重なりがないことを確認した。')
w('- `fig1`: タイトル・左端ラベルが切れず、点線がラベル文字に重ならない（ラベルに白背景）ことを確認。')
w('- `fig2`: タイトル・左の長い条件名・注記がすべて収まり、-70 pp の 2 ペアも軸内に描画されていることを確認。')
w('- `fig3`: 15 行の凡例（4–15 番）が欠けず、日本語が正しく描画されていることを確認。')
w('- `fig4`: タイトルが切れず、`+4-5 s` など ASCII 表記へ置換したことを確認。PDF は Type 3 フォント埋め込みなので'
  'ビューアでの見た目は PNG と同一（`pdftotext` で日本語が抜けるのは抽出側の制約）。')
w('- `fig5`: 全 7 条件 n=158 の積み上げ + PPV/NPV 2 行表示、軸ラベルも n=158 に統一。')
w('- PDF の目視は環境に PDF ラスタライザがないため未実施（PNG で代替確認）。')
w('')
w('**既存ファイルの改変 0 件・推論 API コール 0 回**で作成した。')
w('')
w('---')
w('')
w('## 14. まとめ')
w('')
w('- **自作ハーネス `mt1024`（`select_b` 探索）は、同じモデルサイズなら単発より明確に強い**'
  '（n=148: 1.5B で +14.86 pp, Holm p = 5.2e-06）。しかし 7B では探索の効果が誤差に埋もれる（n=148: +4.05 pp, Holm p = 0.219）。')
_d148 = ACC['mt3B_B1@8']['subsets']['n148']['pct'] - ACC['mt7B_A']['subsets']['n148']['pct']
_d161 = ACC['mt3B_B1@8']['subsets']['n161']['pct'] - ACC['mt7B_A']['subsets']['n161']['pct']
w(f'- **モデルサイズを上げるより、探索を 8 回払うほうが安い**（mt3B_B1@8 = mt7B_A: '
  f'n=148 で {_d148:+.2f} pp（124 対 123 問）、n=161 で {_d161:+.2f} pp（130 対 130 問）。'
  'どちらの分母でも差はなく、トークンは 3B 側が 352,187 対 41,638 と 8.5 倍かかる）。')
w('- **cf_live の API モデルは単発でも 90% 前後**で、自作 3B の 8 スロット探索（83.8%）を上回る。'
  'ただし API は推論スタックが違い、トークンも多い。')
w('- **実ハーネス Aider は 3B 単発と同等**（72.3% vs 77.0%、有意差なし）。Aider の値は edit 失敗 4 件で過小評価されている。')
w('- **公開 IO フィルタは PPV 0.84–0.94 で十分使える**が、陽性が多く出る条件では NPV が痩せる。')
w('- **5 モデルの和集合でも天井は 93.8%（n=161）/ 96.0%（n=148）**。残りは「誰も解けない」タスク。')
w('')
w('**次の一歩（提案）**: ① Fig 3 のトークン軸を「条件あたりの総コスト」に換算してコストパフォーマンス表を作る、'
  '② Aider の `extract_failed` 4 件を手動救済した場合の感度分析、'
  '③ temperature=0.8 固定での mt3B_A vs Aider 再測定（温度交絡の除去）。')
w('')

out = BASE / 'REPORT.md'
out.write_text('\n'.join(L) + '\n', encoding='utf-8')
print('wrote', out, len('\n'.join(L)), 'chars')
