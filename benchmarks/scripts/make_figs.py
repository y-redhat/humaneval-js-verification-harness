"""make_figs.py — 5 図（PNG 300dpi + PDF）。master_summary.json と生ログのみ読む。"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats_fix import paired_newcombe_ci

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
CFLIVE = BENCH / 'cf_bench' / 'runs' / 'cf_live'
RUNS = BENCH / 'colab_runs'
HCMP = BENCH / 'cpullm_colab_harness_cmp_20261229'
FIGS = HERE / 'figs'
FIGS.mkdir(exist_ok=True)

plt.rcParams['font.family'] = ['Yu Gothic', 'Meiryo', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300

M = json.loads((HERE / 'master_summary.json').read_text(encoding='utf-8'))
POS = '#2E7D32'
NEG = '#C62828'
MAIN = '#1F4E79'

OFFS = {  # ラベル位置の手動オフセット（重なり回避）
    'cf_gemma_single': (-6, 6), 'cf_gemma_harness': (-4, -12),
    'cf_gpt-oss_single': (6, -3), 'cf_gpt-oss_harness': (4, 8),
    'mt7B_B1@5': (-6, 7), 'mt7B_B1@8': (5, -10),
    'mt3B_B1@5': (-6, -12), 'mt3B_B1@8': (5, 5),
    'mt1.5B_B1@5': (-6, 7), 'mt1.5B_B1@8': (5, -6)}

GROUPS = {  # 実験ごとの色
    'mt': '#4C72B0', 'cf': '#C44E52', 'h': '#55A868'}


def grp(name):
    if name.startswith('mt'):
        return 'mt'
    if name.startswith('cf'):
        return 'cf'
    return 'h'


def save(fig, name):
    fig.savefig(FIGS / (name + '.png'), dpi=300, bbox_inches='tight', pad_inches=0.3)
    fig.savefig(FIGS / (name + '.pdf'), bbox_inches='tight', pad_inches=0.3)
    plt.close(fig)
    print('saved', name)


# ------------------------------------------------------------------ fig 1
def fig1():
    order = ['mt1.5B_A', 'mt1.5B_B1@5', 'mt1.5B_B1@8', 'mt1.5B_O@8',
             'mt3B_A', 'mt3B_B1@5', 'mt3B_B1@8', 'mt3B_O@8',
             'mt7B_A', 'mt7B_B1@5', 'mt7B_B1@8', 'mt7B_O@8',
             'cf_gemma_single', 'cf_gemma_harness', 'cf_gemma_oracle',
             'cf_gpt-oss_single', 'cf_gpt-oss_harness', 'cf_gpt-oss_oracle',
             'aider', 'opencode']
    fig, axes = plt.subplots(1, 2, figsize=(15, 9), sharey=True)
    for ax, sub in zip(axes, ('n148', 'n161')):
        ys = np.arange(len(order))[::-1]
        for y, name in zip(ys, order):
            s = M['accuracy'][name]['subsets'][sub]
            lo, hi = s['wilson_lo'], s['wilson_hi']
            ax.barh(y, s['pct'], color=GROUPS[grp(name)], alpha=0.85, height=0.72)
            ax.plot([lo, hi], [y, y], color='#222', lw=1.2)
            ax.plot([lo, hi], [y, y], '|', color='#222', ms=7)
            ax.text(min(hi + 1.5, 97), y, ' %d/%d (%.1f%%)' % (s['k'], s['n'], s['pct']),
                    va='center', fontsize=7.5,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=0.5))
        ax.set_yticks(ys)
        ax.set_yticklabels([M['accuracy'][n]['label'] for n in order], fontsize=8)
        ax.set_xlim(0, 133)
        ax.set_xlabel('正答率 (%)  Wilson 95% CI')
        ax.set_title(('主評価 %s' % sub) if sub == 'n148' else ('感度 %s' % sub), fontsize=11)
        ax.grid(axis='x', alpha=0.25)
        ax.axvline(M['accuracy']['mt3B_B1@8']['subsets'][sub]['pct'], ls=':', color='#4C72B0', lw=1)
    axes[0].text(0.5, -0.075, '青=自作 mt1024 / 赤=API cf_live / 緑=他ハーネス。'
                 'OpenCode の唯一の通過は n_hidden=0 の HumanEval_51_remove_vowels 素通り。',
                 transform=axes[0].transAxes, ha='center', fontsize=7.5, color='#444')
    fig.suptitle('Fig1  3 実験・全 20 条件の正答率（HumanEval-JS 161 問）', fontsize=13, y=0.985)
    fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.955))
    save(fig, 'fig1_all_accuracy_ci')


# ------------------------------------------------------------------ fig 2
def fig2():
    rows = []
    for fam in ('F1_same_model_harness_gap', 'F2_harness_uplift_within_model',
                'F3_scale_and_api'):
        for k, v in M['families'][fam]['subsets']['n148'].items():
            rows.append((fam, k, v))
    rows.sort(key=lambda r: r[2]['diff_pp'])
    fig, ax = plt.subplots(figsize=(12.5, 0.34 * len(rows) + 2.6))
    lo_all, hi_all = 0.0, 0.0
    nsig = 0
    ncross_sig = 0
    for i, (fam, k, v) in enumerate(rows):
        lo, hi = paired_newcombe_ci(v['a_pass'], v['b_pass'], v['b_only'], v['c_only'], v['n'])
        lo_all, hi_all = min(lo_all, lo), max(hi_all, hi)
        if v['holm_p'] < 0.05:
            nsig += 1
            if lo < 0 < hi:
                ncross_sig += 1
        col = POS if v['diff_pp'] > 0 else (NEG if v['diff_pp'] < 0 else '#777')
        ax.plot([lo, hi], [i, i], color=col, lw=1.6)
        ax.plot(v['diff_pp'], i, 'o', color=col, ms=4)
        sig = '★' if v['holm_p'] < 0.05 else ''
        ax.text(hi_all + 4, i, '(b,c)=(%d,%d)  [%+.2f, %+.2f]  Holm p=%.3g %s'
                % (v['b_only'], v['c_only'], lo, hi, v['holm_p'], sig),
                fontsize=6.8, va='center')
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(['%s | %s' % (r[1].split(' vs ')[0] + ' vs ' + r[1].split(' vs ')[1],
                                      r[0].split('_')[0]) for r in rows], fontsize=6.8)
    ax.axvline(0, color='#888', lw=1)
    ax.set_xlabel('正答率差 (pp, 2番目 − 1番目)   対応あり Newcombe 95% CI（Method 10 = MOVER-Wilson + φ̂）')
    ax.set_xlim(-92, hi_all + 66)
    ax.set_title('Fig2  主要ペア比較フォレスト（n=148 の 3 ファミリ全 %d ペア）★=Holm<0.05' % len(rows), pad=12)
    ax.grid(axis='x', alpha=0.25)
    ax.text(0.995, -0.055,
            '注: 差が -70 pp 前後の 2 ペア（aider/mt3B_A vs opencode）も軸を広げて描画している。'
            'Holm p<0.05 の %d ペアのうち CI が 0 を含むものは %d 件。'
            'CI は対応あり Newcombe（MOVER-Wilson + 観測 φ、Method 10）。' % (nsig, ncross_sig),
            transform=ax.transAxes, ha='right', va='top', fontsize=6.8, color='#444')
    fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.985))
    save(fig, 'fig2_mcnemar_paired_diff')


# ------------------------------------------------------------------ fig 3
def fig3():
    names = ['mt1.5B_A', 'mt1.5B_B1@5', 'mt1.5B_B1@8',
             'mt3B_A', 'mt3B_B1@5', 'mt3B_B1@8',
             'mt7B_A', 'mt7B_B1@5', 'mt7B_B1@8',
             'cf_gemma_single', 'cf_gemma_harness',
             'cf_gpt-oss_single', 'cf_gpt-oss_harness', 'aider']
    ACC = {n: M['accuracy'][n]['subsets']['n161'] for n in M['accuracy']}
    TL = M['tokens_latency']
    pts = []
    for i, name in enumerate(names, 1):
        t = TL.get(name)
        if not t:
            continue
        pts.append((i, name, t['total_tokens'], t['completion_tokens'], ACC[name]['pct'], grp(name)))

    fig = plt.figure(figsize=(15.5, 10.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.0, 1.75], hspace=0.42, wspace=0.16)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    for ax, xtitle, xi in ((axes[0], '総トークン（入力＋出力, キャッシュ込み）', 2),
                           (axes[1], '出力トークンのみ', 3)):
        for idx, name, tot, comp, pct, g in pts:
            x = tot if xi == 2 else comp
            ax.scatter(x, pct, s=80, color=GROUPS[g], alpha=0.9, edgecolor='#333', lw=0.5, zorder=3)
            ax.annotate(str(idx), (x, pct), textcoords='offset points', xytext=(0, 0),
                        ha='center', va='center', fontsize=6.5, color='white', zorder=4)
        ax.set_xscale('log')
        ax.set_xlabel(xtitle + '（n=161 合計, log）')
        ax.set_ylabel('正答率 (%)')
        ax.grid(alpha=0.25)
        ax.set_ylim(45, 100)
        ax.margins(x=0.12)
    axes[1].set_title('Fig3  トークン vs 正答率パレート（n=161）', fontsize=11, pad=10)

    oc = TL.get('opencode', {})
    lines = ['%2d  %-30s 総%9s  出力%8s  %5.1f%%'
             % (i, n.replace('_', ' '), format(tot, ','), format(comp, ','), pct)
             for i, n, tot, comp, pct, g in pts]
    if oc.get('last_step_total_sum'):
        lines.append('15  opencode (最終ステップ下限)       総%s  出力       n/a    0.6%%  ※ylim(45-100) 外'
                     % format(oc['last_step_total_sum'], ','))
    axt = fig.add_subplot(gs[1, :])
    axt.axis('off')
    axt.text(0.0, 1.0, chr(10).join(lines), fontsize=7.2, va='top', ha='left', linespacing=1.35)
    axt.text(0.62, 1.0, '点の番号 = 上表の番号。色は Fig1 と同じ（青=自作 mt1024 / 赤=API cf_live / 緑=他ハーネス）。',
             fontsize=7.2, va='top', ha='left', color='#444')
    fig.tight_layout(rect=(0.0, 0.005, 1.0, 0.995))
    save(fig, 'fig3_token_pareto')


# ------------------------------------------------------------------ fig 4
def fig4():
    rows3 = {r['task_id']: r for r in
             (json.loads(l) for l in (RUNS / 'full161_mt1024_20261228.jsonl')
              .open(encoding='utf-8') if l.strip())}
    rows7 = {r['task_id']: r for r in
             (json.loads(l) for l in (RUNS / 'full161_mt1024_qwen7b_20261228.jsonl')
              .open(encoding='utf-8') if l.strip())}
    aid = {r['task_id']: r for r in
           (json.loads(l) for l in (HCMP / 'aider_qwen3b_full161_20261229.jsonl')
            .open(encoding='utf-8') if l.strip())}
    cfv = [json.loads(l) for l in (CFLIVE / 'slots_raw.jsonl').open(encoding='utf-8')
           if l.strip()]
    tids = sorted(rows3)
    series = {
        'mt1024 3B A (純推論)': [float(rows3[t]['slots'][0].get('elapsed_s') or 0) for t in tids],
        'Aider api_elapsed (純推論)': [float(aid[t].get('api_elapsed_s') or 0) for t in tids],
        'mt1024 3B B1@8 全8slot (純推論)': [sum(float(c.get('elapsed_s') or 0)
                                              for c in rows3[t]['slots']) for t in tids],
        'mt1024 7B A (純推論)': [float(rows7[t]['slots'][0].get('elapsed_s') or 0) for t in tids],
    }
    cf_g = [float(r['elapsed_s'] or 0) for r in cfv
            if r['model_requested'] == '@cf/google/gemma-4-26b-a4b-it' and int(r['slot']) == 0]
    cf_o = [float(r['elapsed_s'] or 0) for r in cfv
            if r['model_requested'] == '@cf/openai/gpt-oss-20b' and int(r['slot']) == 0]
    series['cf gemma slot0 (純推論)'] = cf_g
    series['cf gpt-oss slot0 (純推論)'] = cf_o

    wall = {
        'Aider wall_sec_item (実用)': [float(aid[t].get('wall_sec_item') or 0) for t in tids],
        'mt1024 3B A wall=elapsed(proxy)': [float(rows3[t]['slots'][0].get('elapsed_s') or 0) for t in tids],
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    ax = axes[0]
    data = [v for v in series.values()]
    bp = ax.boxplot(data, vert=True, widths=0.6, patch_artist=True,
                    showfliers=False)
    for patch, col in zip(bp['boxes'], ['#4C72B0', '#55A868', '#2E7D32', '#8172B3',
                                        '#C44E52', '#DD8452']):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.set_yscale('log')
    ax.set_xticklabels(list(series.keys()), rotation=18, ha='right', fontsize=7)
    ax.set_ylabel('1 問あたり秒（log）')
    ax.set_title('Fig4a  純推論レイテンシ（箱=IQR, 髭=1.5IQR）', pad=10)
    ax.grid(alpha=0.25)
    ax = axes[1]
    ax.boxplot([wall[k] for k in wall], vert=True, widths=0.5, patch_artist=True,
               showfliers=False)
    ax.set_yscale('log')
    ax.set_xticklabels(list(wall.keys()), rotation=12, ha='right', fontsize=7.5)
    ax.set_ylabel('1 問あたり秒（log）')
    ax.set_title('Fig4b  実用 wall（Aider は CLI 起動込み +4-5 s）', pad=10)
    ax.grid(alpha=0.25)
    fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.97))
    save(fig, 'fig4_latency_two_stage')


# ------------------------------------------------------------------ fig 5
def fig5():
    # 分母を全 7 条件で n=158（no_pub_io 3 問を除外）に統一した表を使う
    fd = json.loads((HERE / 'filter_diag_n158.json').read_text(encoding='utf-8'))['n158']
    names = list(fd.keys())
    tp = [fd[n]['TP'] for n in names]
    fp = [fd[n]['FP'] for n in names]
    fn = [fd[n]['FN'] for n in names]
    tn = [fd[n]['TN'] for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    ax = axes[0]
    x = np.arange(len(names))
    ax.bar(x, tp, color='#55A868', label='TP 公開◯隠し◯')
    ax.bar(x, fp, bottom=tp, color='#C44E52', label='FP 公開◯隠し✕')
    ax.bar(x, fn, bottom=np.array(tp) + np.array(fp), color='#DD8452', label='FN 公開✕隠し◯')
    ax.bar(x, tn, bottom=np.array(tp) + np.array(fp) + np.array(fn), color='#8172B3',
           label='TN 公開✕隠し✕')
    for i, n in enumerate(names):
        ax.text(i, tp[i] + fp[i] + fn[i] + tn[i] + 2,
                'PPV %s\nNPV %s' % (
                    ('%.2f' % fd[n]['PPV']) if fd[n]['PPV'] is not None else 'n/a',
                    ('%.2f' % fd[n]['NPV']) if fd[n]['NPV'] is not None else 'n/a'),
                ha='center', fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace('_slot0', '') for n in names], rotation=20, ha='right', fontsize=7.5)
    ax.set_ylim(0, 195)
    ax.set_ylabel('問数 (n=158, no_pub_io 3 問を除外)')
    ax.set_title('Fig5a  公開 IO フィルタ診断能（slot 0, 全条件 n=158）', pad=10)
    ax.legend(fontsize=7, loc='lower right')

    ax = axes[1]
    tiers = ['easy', 'medium', 'hard']
    names2 = list(M['task_level']['by_diff_tier_n161'].keys())
    mat = np.array([[M['task_level']['by_diff_tier_n161'][n][t]['rate'] or 0 for t in tiers]
                    for n in names2])
    im = ax.imshow(mat, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(3))
    ax.set_xticklabels(tiers)
    ax.set_yticks(range(len(names2)))
    ax.set_yticklabels(names2, fontsize=7.5)
    for i in range(len(names2)):
        for j in range(3):
            ax.text(j, i, '%.0f%%' % (100 * mat[i, j]), ha='center', va='center', fontsize=7)
    ax.set_title('Fig5b  diff_tier 別正答率（n=161）')
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    fig.tight_layout()
    save(fig, 'fig5_filter_and_task_matrix')


if __name__ == '__main__':
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    print('done')
