# v3/next_modules/form_input.py — 固定形式入力 → {spec, manual, constraints} アダプタ
#   入力: OP / 引数 / 入出力型 / モード / 制約 の固定スキーマ
#   出力: engine.solve(spec, tests, ..., manual=...) にそのまま渡せる辞書
# 設計原則: 既存 engine.py / router3.py には依存しない (疎結合)。
#   mode の既定は 'AUTO' (= engine.py:394 の既定値) で旧互換。
"""Adapter from a fixed request form to the engine's `{spec, manual, constraints}`.

Usage::

    from next_modules.form_input import adapt, FormInput
    d = adapt({'op': 'chunk', 'args': ['arr', 'n'], 'in_types': ['array<number>', 'number'],
               'out_type': 'array<array<number>>', 'mode': 'PLAN',
               'constraints': ['no mutation', 'pure function']})
    # {'spec': ..., 'manual': 'PLAN', 'constraints': [...], 'io': '', ...}
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = ['MODES', 'FormInput', 'adapt', 'to_spec', 'to_manual', 'to_constraints',
           'validate_form', 'validate_against_catalog', 'spec_from_op']

MODES: Tuple[str, ...] = ('AUTO', 'FAST', 'PLAN', 'DEEP')   # engine.py:394 の manual と同一語彙
_OP_TOK = re.compile(r'^[a-z][a-z0-9_]*$')


@dataclass
class FormInput:
    """固定形式入力の正規形。"""
    op: str
    args: Sequence[str] = ()
    in_types: Sequence[str] = ()
    out_type: str = 'unknown'
    mode: str = 'AUTO'
    constraints: Sequence[str] = ()
    spec: str = ''
    io: str = ''
    tests: Sequence[Mapping[str, object]] = ()
    extra: Mapping[str, object] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        return {'op': self.op, 'args': list(self.args), 'in_types': list(self.in_types),
                'out_type': self.out_type, 'mode': self.mode,
                'constraints': list(self.constraints), 'spec': self.spec, 'io': self.io,
                'tests': [dict(t) for t in self.tests], 'extra': dict(self.extra)}


def _as_list(v) -> List[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v.strip() else []
    return [str(x) for x in v]


def spec_from_op(op: str, args: Sequence[str], in_types: Sequence[str],
                 out_type: str, description: str = '') -> str:
    """spec テキストが与えられないときの決定的な口語化 (実行しない・推測しない)。"""
    if description and description.strip():
        return description.strip()
    args_s = ', '.join(f'{a}: {t}' for a, t in zip(args, in_types)) or \
        ', '.join(f'a{i}: {t}' for i, t in enumerate(in_types))
    sig = f'({args_s}) -> {out_type}'
    return f'implement a function {op} with signature {sig}'


def validate_form(form: Mapping[str, object]) -> FormInput:
    """固定スキーマを検証して FormInput にする。不正なら ValueError で理由を列挙。"""
    if not isinstance(form, Mapping):
        raise ValueError(f'form must be a mapping, got {type(form).__name__}')
    errs: List[str] = []
    op = str(form.get('op') or '').strip()
    if not op:
        errs.append('op is required')
    elif not _OP_TOK.match(op):
        errs.append(f'op must match [a-z][a-z0-9_]*: {op!r}')
    mode = str(form.get('mode') or 'AUTO').strip().upper() or 'AUTO'
    if mode not in MODES:
        errs.append(f'mode must be one of {MODES}: {mode!r}')
    in_types = _as_list(form.get('in_types') or form.get('input_types'))
    args = _as_list(form.get('args') or form.get('arguments'))
    if args and in_types and len(args) != len(in_types):
        errs.append(f'args/in_types length mismatch: {len(args)} != {len(in_types)}')
    tests = form.get('tests') or []
    if not isinstance(tests, (list, tuple)):
        errs.append('tests must be a list')
    else:
        for i, t in enumerate(tests):
            if not isinstance(t, Mapping) or 'call' not in t or 'expected' not in t:
                errs.append(f'tests[{i}] must be a mapping with call/expected')
                break
    if errs:
        raise ValueError('invalid form: ' + '; '.join(errs))
    return FormInput(op=op, args=args, in_types=in_types,
                     out_type=str(form.get('out_type') or form.get('output_type') or 'unknown'),
                     mode=mode, constraints=_as_list(form.get('constraints')),
                     spec=str(form.get('spec') or ''), io=str(form.get('io') or ''),
                     tests=list(tests),
                     extra={k: v for k, v in form.items()
                            if k not in ('op', 'args', 'arguments', 'in_types', 'input_types',
                                         'out_type', 'output_type', 'mode', 'constraints',
                                         'spec', 'io', 'tests')})


def to_spec(form: Mapping[str, object]) -> str:
    """{spec, manual, constraints} のうち spec を得る。"""
    f = validate_form(form)
    return f.spec or spec_from_op(f.op, f.args, f.in_types, f.out_type,
                                  str(f.extra.get('description') or ''))


def to_manual(form: Mapping[str, object]) -> str:
    """engine.solve(manual=...) に渡す値。既定 'AUTO' (旧互換)。"""
    return validate_form(form).mode


def to_constraints(form: Mapping[str, object]) -> List[str]:
    return list(validate_form(form).constraints)


def adapt(form: Mapping[str, object]) -> Dict[str, object]:
    """固定形式入力 -> engine へ渡す辞書。

    出力: {'spec', 'manual', 'constraints', 'io', 'tests', 'mode', 'op',
            'args', 'in_types', 'out_type', 'task_name'}
    """
    f = validate_form(form)
    spec = f.spec or spec_from_op(f.op, f.args, f.in_types, f.out_type,
                                  str(f.extra.get('description') or ''))
    if not spec.strip():
        raise ValueError('spec is empty and could not be derived from op/types')
    return {'spec': spec,
            'manual': f.mode,
            'constraints': list(f.constraints),
            'io': f.io,
            'tests': [dict(t) for t in f.tests],
            'mode': f.mode,
            'task_name': str(f.extra.get('task_name') or f.op),
            'op': f.op, 'args': list(f.args), 'in_types': list(f.in_types),
            'out_type': f.out_type}


def validate_against_catalog(form: Mapping[str, object],
                             catalog: Mapping[str, dict]) -> Dict[str, object]:
    """カタログ (v3/catalog.json) と突き合わせた型・ arity 検査。読むだけ・実行しない。

    戻り値: {'ok': bool, 'issues': [...], 'entry': catalog entry or None}
    """
    f = validate_form(form)
    issues: List[str] = []
    e = catalog.get(f.op)
    if e is None:
        issues.append(f'op not in catalog: {f.op}')
        return {'ok': False, 'issues': issues, 'entry': None}
    exp_in = list(e.get('input_types') or [])
    if f.in_types and exp_in and len(f.in_types) != len(exp_in):
        issues.append(f'arity mismatch: form={len(f.in_types)} catalog={len(exp_in)}')
    exp_out = str(e.get('output_type') or 'unknown')
    if f.out_type not in ('unknown', 'mixed') and exp_out not in ('unknown', 'mixed') \
            and f.out_type != exp_out:
        issues.append(f'out_type mismatch: form={f.out_type} catalog={exp_out}')
    return {'ok': not issues, 'issues': issues, 'entry': e}


if __name__ == '__main__':      # pragma: no cover - 人手確認用
    import json
    print(json.dumps(adapt({'op': 'chunk', 'args': ['arr', 'n'],
                            'in_types': ['array<number>', 'number'],
                            'out_type': 'array<array<number>>', 'mode': 'PLAN',
                            'constraints': ['pure function']}),
                     ensure_ascii=False, indent=1))
