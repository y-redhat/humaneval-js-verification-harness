#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""stats_fix.py — 第三者レビュー指摘への統計的修正（読取専用・既存データ改変なし）。

提供するもの:
  1) paired_newcombe_ci: 対応あり Newcombe 95% CI（Newcombe 1998, Method 10 = MOVER-Wilson + phi）。
     master_summary.json の各ペアの a_pass / b_pass / b_only / c_only / n から算出する。
     符号規約は master_summary.json の diff_pp に合わせる（diff_pp = 2番目 − 1番目）。
  2) filter_diag_n158: 公開 IO フィルタ診断を全条件 n=158（no_pub_io 3 問を除外）に統一して再計算。
"""
from __future__ import annotations

import math

Z = 1.959963985


# ------------------------------------------------------------------ paired CI
def wilson(k: int, n: int, z: float = Z):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def paired_cells(a_pass: int, b_pass: int, b_only: int, c_only: int, n: int):
    """a = 両方通過, b = 1番目のみ通過, c = 2番目のみ通過, d = 両方失敗。"""
    a = a_pass - b_only
    b = b_only
    c = c_only
    d = n - a - b - c
    return a, b, c, d


def paired_newcombe_ci(a_pass: int, b_pass: int, b_only: int, c_only: int, n: int,
                       z: float = Z):
    """対応あり Newcombe（Method 10: MOVER-Wilson + 観測 phi）による 95% CI（ポイント差）。

    返り値は (lo_pp, hi_pp) で、master_summary の diff_pp（= 2番目 − 1番目）と同じ符号規約。
    """
    a, b, c, d = paired_cells(a_pass, b_pass, b_only, c_only, n)
    if b + c == 0:
        return 0.0, 0.0
    p1 = (a + b) / n          # 1番目の正答率
    p2 = (a + c) / n          # 2番目の正答率
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    den = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    phi = (a * d - b * c) / den if den else 0.0
    phi = max(-1.0, min(1.0, phi))
    lo = (p1 - p2) - math.sqrt(max(0.0, (p1 - l1) ** 2 + (u2 - p2) ** 2
                                   - 2 * phi * (p1 - l1) * (u2 - p2)))
    hi = (p1 - p2) + math.sqrt(max(0.0, (u1 - p1) ** 2 + (p2 - l2) ** 2
                                   - 2 * phi * (u1 - p1) * (p2 - l2)))
    # 報告規約は diff = p2 − p1 なので符号反転
    return -hi * 100.0, -lo * 100.0


def paired_wald_ci(a_pass: int, b_pass: int, b_only: int, c_only: int, n: int,
                   z: float = Z):
    """参考: 対応あり Wald（Newcombe 1998 の Method 1 相当）。"""
    a, b, c, d = paired_cells(a_pass, b_pass, b_only, c_only, n)
    if b + c == 0:
        return 0.0, 0.0
    delta = (c - b) / n
    var = (b + c) / n - ((c - b) / n) ** 2
    h = z * math.sqrt(max(0.0, var) / n)
    return (delta - h) * 100.0, (delta + h) * 100.0


# ------------------------------------------------------- filter diag (n=158)
def diag_cells(pub: dict, hid: dict, keep: set | None = None):
    tp = fp = fn = tn = 0
    for t, p in pub.items():
        if keep is not None and t not in keep:
            continue
        h = bool(hid.get(t))
        if p and h:
            tp += 1
        elif p and not h:
            fp += 1
        elif (not p) and h:
            fn += 1
        else:
            tn += 1
    return tp, fp, fn, tn


def diag_summary(tp, fp, fn, tn, fisher):
    ppv = tp / (tp + fp) if tp + fp else None
    npv = tn / (tn + fn) if tn + fn else None
    sens = tp / (tp + fn) if tp + fn else None
    spec = tn / (tn + fp) if tn + fp else None
    orr = (tp * tn) / (fp * fn) if fp * fn else None
    return {'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn, 'N_total': tp + fp + fn + tn,
            'PPV': None if ppv is None else round(ppv, 4),
            'NPV': None if npv is None else round(npv, 4),
            'Sensitivity': None if sens is None else round(sens, 4),
            'Specificity': None if spec is None else round(spec, 4),
            'OR': None if orr is None else round(orr, 3),
            'fisher_p_two_sided': float(fisher(tp, fp, fn, tn)),
            'FP_rate': None if ppv is None else round(1 - ppv, 4)}


def build_filter_diag_158(mt, cf, no_pub_io: set, rj, HCMP, fisher):
    """全 7 条件を n=158（no_pub_io 3 問を除外）に統一したフィルタ診断。"""
    out = {}
    keep = None  # 除外は各条件の pub キー集合から落とす
    for lab in ('1.5B', '3B', '7B'):
        rows, hid = mt[lab]['rows'], mt[lab]['hidden']
        pub = {}
        for t, r in rows.items():
            if t in no_pub_io:
                continue
            s0 = sorted(r['slots'], key=lambda s: int(s['slot']))[0]
            pub[t] = (s0.get('public_verdict') == 'pass' and s0.get('public_n_tot', 0) > 0)
        hid0 = {t: bool(hid[t].get('0')) for t in pub}
        out['mt%s_slot0' % lab] = diag_summary(*diag_cells(pub, hid0, keep), fisher)
    for lab in ('gemma', 'gpt-oss'):
        rows, hid = cf[lab]['rows'], cf[lab]['hidden']
        pub = {}
        for t, r in rows.items():
            if t in no_pub_io:
                continue
            s0 = sorted(r['slots'], key=lambda s: int(s['slot']))[0]
            pub[t] = (s0.get('public_verdict') == 'pass' and s0.get('public_n_tot', 0) > 0)
        hid0 = {t: bool(hid[t].get('0')) for t in pub}
        out['cf_%s_slot0' % lab] = diag_summary(*diag_cells(pub, hid0, keep), fisher)
    for h, f, sf in (('aider', 'aider_qwen3b_full161_20261229.jsonl', 'scores_aider.jsonl'),
                     ('opencode', 'opencode_qwen3b_full161_20261229.jsonl', 'scores_opencode.jsonl')):
        rows = {r['task_id']: r for r in rj(HCMP / f)}
        sa = {d['task_id']: d for d in rj(HCMP / sf)}
        pub = {t: bool(r.get('pub_pass')) for t, r in rows.items()
               if r.get('pub_n_tot') and t not in no_pub_io}
        hid0 = {t: bool(sa[t]['scores']['0']['pass']) for t in pub}
        out['%s_slot0' % h] = diag_summary(*diag_cells(pub, hid0, keep), fisher)
    return out
