# v3/next_modules/plan_output_schema.py — 出力モード整形と独立タグ抽出
#   新タグ: <PRIMITIVES> / <EXPR> / <WHY>  (MINIMAL / THINK / WHY の 3 モード)
#   後方互換: 既存 planner.py:129-152 の <PLAN> 形式をそのまま解釈し続ける
#   強制: max_primitives=5 (engine.py:19 MAX_PRIMITIVES と同値)
# 設計原則: 抽出は純粋関数。既存 planner.py は import しない (torch/sentencepiece を触らない)。
"""Plan output schema: prompt formatting + tag extraction with legacy <PLAN> fallback.

Usage::

    from next_modules.plan_output_schema import build_prompt, format_output, extract
    txt = format_output('THINK', ['map_square', 'prefix_sums'],
                        expr='map_square(prefix_sums(x))', why='...')
    ex = extract(txt)            # -> Extraction(primitives=[...], expr=..., why=..., format='new')
    ex = extract('<PLAN> goal: ... selected_primitives: a, b composition: a -> b status: COMPOSABLE </PLAN>')
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    'MODES', 'MAX_PRIMITIVES', 'Extraction', 'build_prompt', 'format_output',
    'format_output_ex', 'extract',
    'parse_legacy_plan', 'parse_legacy_target', 'parse_legacy_composition',
    'parse_legacy_status', 'enforce_max_primitives', 'build_planner_input',
    'LEGACY_RE_TARGET', 'LEGACY_RE_COMPOSITION', 'LEGACY_RE_STATUS',
]

MODES: Tuple[str, ...] = ('MINIMAL', 'THINK', 'WHY')
MAX_PRIMITIVES = 5          # engine.py:19 (MAX_PRIMITIVES) と同値
_REJECT_TOKENS = ('none', 'unsupported', 'too_complex')

# ---- planner.py:129-152 と同一の正規式 (ソース同期テストで照合する) ----
LEGACY_RE_COMPOSITION = r'composition:\s*(.*?)\s*status:'          # planner.py:131
LEGACY_RE_STATUS = r'status:\s*(\w+)'                               # planner.py:140
LEGACY_RE_TARGET = r'selected_primitives:\s*(.*?)\s*(composition:|</PLAN>)'   # planner.py:145

_RE_PRIMITIVES = re.compile(r'<PRIMITIVES>(.*?)</PRIMITIVES>', re.S | re.I)
_RE_EXPR = re.compile(r'<EXPR>(.*?)</EXPR>', re.S | re.I)
_RE_WHY = re.compile(r'<WHY>(.*?)</WHY>', re.S | re.I)
_RE_STATUS_TAG = re.compile(r'<STATUS>(.*?)</STATUS>', re.S | re.I)


@dataclass
class Extraction:
    """抽出結果。format は 'new' (独立タグ) / 'legacy' (<PLAN>) / 'none'。"""
    primitives: List[str] = field(default_factory=list)
    expr: Optional[str] = None
    why: Optional[str] = None
    think: Optional[str] = None
    status: Optional[str] = None
    format: str = 'none'
    truncated: bool = False
    too_complex: bool = False
    raw: str = ''

    @property
    def ok(self) -> bool:
        return bool(self.primitives)

    def as_dict(self) -> Dict[str, object]:
        return {'primitives': self.primitives, 'expr': self.expr, 'why': self.why,
                'think': self.think, 'status': self.status, 'format': self.format,
                'truncated': self.truncated, 'too_complex': self.too_complex,
                'ok': self.ok}


# ---------------- 後方互換: planner.py:129-152 の再実装 (逐次同一) ----------------
def parse_legacy_composition(text: str) -> Optional[str]:
    """planner.parse_composition と同一。"""
    m = re.search(LEGACY_RE_COMPOSITION, text, re.S)
    if not m:
        return None
    comp = m.group(1).strip()
    return comp or None


def parse_legacy_status(text: str) -> Optional[str]:
    """planner.parse_status と同一。"""
    m = re.search(LEGACY_RE_STATUS, text)
    return m.group(1).upper() if m else None


def parse_legacy_target(text: str) -> List[str]:
    """planner.parse_target と同一 (拒否語も同じ)。"""
    m = re.search(LEGACY_RE_TARGET, text, re.S)
    if not m:
        return []
    prims = [p.strip() for p in m.group(1).split(',') if p.strip()]
    if not prims or prims[0].lower() in _REJECT_TOKENS:
        return []
    return prims


def parse_legacy_plan(text: str) -> Extraction:
    return Extraction(primitives=parse_legacy_target(text),
                      expr=parse_legacy_composition(text),
                      status=parse_legacy_status(text),
                      format='legacy', raw=text)


# ---------------- max_primitives=5 強制 ----------------
def enforce_max_primitives(prims: Sequence[str], max_primitives: int = MAX_PRIMITIVES,
                           policy: str = 'reject') -> Tuple[List[str], bool, bool]:
    """(採用分, truncated, too_complex) を返す。

    policy='reject'   : 上限超過なら空計画 (engine.compose の TOO_COMPLEX と同義。既定)
    policy='truncate' : 先頭 max_primitives 値まで切詰めて truncated=True
    """
    prims = [str(p) for p in prims if str(p).strip()]
    if len(prims) <= max_primitives:
        return prims, False, False
    if policy == 'truncate':
        return prims[:max_primitives], True, False
    if policy == 'reject':
        return [], False, True
    raise ValueError(f'unknown policy: {policy!r}')


# ---------------- 新タグ抽出 ----------------
def extract(text: str, max_primitives: int = MAX_PRIMITIVES,
            policy: str = 'reject') -> Extraction:
    """独立タグを優先し、無ければ既存 <PLAN> にフォールバックする。"""
    text = text or ''
    prims_raw: Optional[List[str]] = None
    fmt = 'none'

    m = _RE_PRIMITIVES.search(text)
    if m:
        fmt = 'new'
        prims_raw = [p.strip() for p in re.split(r'[,\n]+', m.group(1)) if p.strip()]
        # 拒否語は planner.parse_target と同じ扱い
        if not prims_raw or prims_raw[0].lower() in _REJECT_TOKENS:
            prims_raw = []
    elif re.search(r'<PLAN>', text, re.I):
        fmt = 'legacy'
        prims_raw = parse_legacy_target(text)

    if prims_raw is None:
        prims_raw = []

    m_expr = _RE_EXPR.search(text)
    expr = m_expr.group(1).strip() if m_expr else None
    if expr is None and fmt == 'legacy':
        expr = parse_legacy_composition(text)
    m_why = _RE_WHY.search(text)
    why = m_why.group(1).strip() if m_why else None
    m_think = re.search(r'<THINK>(.*?)</THINK>', text, re.S | re.I)
    think = m_think.group(1).strip() if m_think else None

    m_status = _RE_STATUS_TAG.search(text)
    status = m_status.group(1).strip().upper() if m_status else parse_legacy_status(text)
    prims, truncated, too_complex = enforce_max_primitives(prims_raw, max_primitives, policy)
    if too_complex and status in (None, 'COMPOSABLE'):
        status = 'TOO_COMPLEX'
    return Extraction(primitives=prims, expr=expr, why=why, think=think, status=status,
                      format=fmt, truncated=truncated, too_complex=too_complex, raw=text)


# ---------------- プロンプト整形 ----------------
_INSTR = {
    'MINIMAL': 'Output ONLY the plan tags. Do not think out loud.',
    'THINK': 'Think step by step inside <THINK>, then output the plan tags.',
    'WHY': 'Explain why this plan is correct inside <WHY>, then output the plan tags.',
}


def build_prompt(spec: str, io: str = '', mode: str = 'MINIMAL',
                 catalog: Optional[Sequence[str]] = None,
                 constraints: Optional[Sequence[str]] = None,
                 max_primitives: int = MAX_PRIMITIVES,
                 definitions: Optional[Sequence[str]] = None) -> str:
    """固定形式入力 -> プロンプト。mode は MINIMAL/THINK/WHY。"""
    mode = (mode or 'MINIMAL').upper()
    if mode not in MODES:
        raise ValueError(f'unknown mode: {mode!r} (expected one of {MODES})')
    parts = [f'<SPEC>{spec}</SPEC>']
    if io:
        parts.append(f'<IO>{io}</IO>')
    if catalog:
        parts.append('CATALOG: ' + ', '.join(catalog))
    if definitions:
        parts.append('DEFINITIONS: ' + ' ; '.join(definitions))
    if constraints:
        parts.append('CONSTRAINTS: ' + ' ; '.join(str(c) for c in constraints))
    parts.append(_INSTR[mode])
    parts.append(f'Output tags: <PRIMITIVES> (max {max_primitives}), <EXPR>'
                 + (', <THINK>' if mode == 'THINK' else '')
                 + (', <WHY>' if mode == 'WHY' else '') + '.')
    return ' '.join(parts)


def format_output(mode: str, primitives: Sequence[str], expr: Optional[str] = None,
                  why: Optional[str] = None, think: Optional[str] = None,
                  status: str = 'COMPOSABLE', max_primitives: int = MAX_PRIMITIVES,
                  policy: str = 'reject') -> str:
    """正規の新タグ出力を組み立てる。"""
    mode = (mode or 'MINIMAL').upper()
    if mode not in MODES:
        raise ValueError(f'unknown mode: {mode!r} (expected one of {MODES})')
    prims, _trunc, too_complex = enforce_max_primitives(primitives, max_primitives, policy)
    if too_complex:
        return ('<PRIMITIVES> none </PRIMITIVES> <EXPR> none </EXPR>'
                f' <STATUS> TOO_COMPLEX </STATUS>')
    out = []
    if mode == 'THINK' or think is not None:
        out.append(f'<THINK> {think or ""} </THINK>')
    if mode == 'WHY' or why is not None:
        out.append(f'<WHY> {why or ""} </WHY>')
    out.append('<PRIMITIVES> ' + ', '.join(prims) + ' </PRIMITIVES>')
    if expr:
        out.append(f'<EXPR> {expr} </EXPR>')
    out.append(f'<STATUS> {status} </STATUS>')
    return ' '.join(out)


def format_output_ex(mode: str, primitives: Sequence[str], expr: Optional[str] = None,
                     why: Optional[str] = None, think: Optional[str] = None,
                     status: str = 'COMPOSABLE', max_primitives: int = MAX_PRIMITIVES,
                     policy: str = 'reject') -> Tuple[str, Dict[str, object]]:
    """``format_output`` と**同一の文字列**を、切り捨てメタデータ添えで返す（Section 2）。

    旧実装は ``enforce_max_primitives`` の ``truncated`` を ``_trunc`` として捨てていたため、
    上限で切られた計画が「完全な計画」に見えていた。文字列は完全に同一（後方互換）で、
    フラグだけを追加する。切らない policy（既定 ``reject``）でも ``n_input``/``n_kept`` を返す。
    """
    text = format_output(mode, primitives, expr=expr, why=why, think=think,
                         status=status, max_primitives=max_primitives, policy=policy)
    kept, trunc, too = enforce_max_primitives(primitives, max_primitives, policy)
    n_in = len([p for p in primitives if str(p).strip()])
    return text, {'truncated': bool(trunc), 'too_complex': bool(too),
                  'n_input': n_in, 'n_kept': len(kept),
                  'max_primitives': int(max_primitives), 'policy': policy,
                  'dropped': (list(primitives)[len(kept):] if (trunc and not too) else [])}


def build_planner_input(spec: str, catalog_ids: Sequence[str],
                        definitions: Optional[Sequence[str]] = None) -> str:
    """engine.py:311-319 の planner 入力文と同一の形に整形する (A/B で入力差を作らない)。"""
    src_text = 'TASK: ' + spec + ' CATALOG: ' + ', '.join(catalog_ids)
    if definitions:
        src_text += ' DEFINITIONS: ' + ' ; '.join(definitions)
    return src_text


if __name__ == '__main__':      # pragma: no cover - 人手確認用
    import json
    print(json.dumps(extract(format_output('THINK', ['a', 'b'], expr='b(a(x))',
                                              think='chain of two')).as_dict(),
                     ensure_ascii=False, indent=1))
