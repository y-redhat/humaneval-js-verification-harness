# v3/next_modules/sampling_policy.py — V3 段階予算・温度分散スケーリング（疎結合・フラグ切替）
#   対象: v3/engine.py:15-19 (SAMPLE_LIMIT / DEPTH_LIMIT / N_BY_MODE / T_BY_MODE)
#         v3/engine.py:403-419 (solve() のサンプル消化ループ)
# 設計原則: enabled=False のとき **engine.py:17-18 と同一の値** を返す（旧互換 = 既定）。
#   効果の有無は事前断定しない。有効化は呼び出元が明示的に enabled=True を渡すだけ。
# 依存: 標準ライブラリのみ。engine.py / planner.py には import しない（並行学習を妨げない）。
"""Sampling policy for the V3 inference engine.

Usage (call sites stay untouched until INTEGRATION_SPEC.md is applied)::

    from next_modules.sampling_policy import SamplingPolicy
    pol = SamplingPolicy()                 # 既定: 旧互換 (enabled=False)
    pol.n_for('PLAN', consumed=5)          # -> engine.py と同じ 5
    pol = SamplingPolicy(enabled=True)     # 段階予算 (11 + 10 + 9 = 30)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

__all__ = [
    'LEGACY_N_BY_MODE', 'LEGACY_T_BY_MODE', 'LEGACY_SAMPLE_LIMIT', 'LEGACY_DEPTH_LIMIT',
    'STAGES', 'STAGE_BUDGET', 'STAGE_TEMP_DELTA', 'SamplingPolicy', 'Budget',
    'legacy_values_from_engine_source', 'MODES',
]

MODES: Tuple[str, ...] = ('FAST', 'PLAN', 'DEEP')

# ---- engine.py:17-18 / :15-16 と逐次一致する既定値 (旧互換) ----
LEGACY_N_BY_MODE: Dict[str, int] = {'FAST': 1, 'PLAN': 5, 'DEEP': 5}
LEGACY_T_BY_MODE: Dict[str, float] = {'FAST': 0.0, 'PLAN': 0.8, 'DEEP': 1.0}
LEGACY_SAMPLE_LIMIT = 30      # engine.py:15
LEGACY_DEPTH_LIMIT = 2        # engine.py:16

# ---- V3 段階予算 (sample_limit=30 を 3 段階に分割: 初期 11 + 低確信再生成 10 + 再計画 9) ----
STAGES: Tuple[str, ...] = ('initial', 'regen_lowconf', 'replan')
STAGE_BUDGET: Dict[str, int] = {'initial': 11, 'regen_lowconf': 10, 'replan': 9}
# 有効時のみ適用される温度加算 (PLAN/DEEP のみ。FAST=貪欲は常に base のまま)
STAGE_TEMP_DELTA: Dict[str, float] = {'initial': 0.0, 'regen_lowconf': 0.1, 'replan': 0.2}
TEMP_MIN, TEMP_MAX = 0.0, 1.5


def legacy_values_from_engine_source(path=None) -> Dict[str, object]:
    """engine.py の実ソースから定数を再抽出する（import せず・重い依存を読まない）。

    ユニットテストが「enabled=False == engine.py:17-18 と同一値」を
    実物ソースに対して検証するためのヘルパー。失敗時は例外を送出する。
    """
    p = Path(path) if path else Path(__file__).resolve().parent.parent / 'engine.py'
    src = p.read_text(encoding='utf-8')
    out: Dict[str, object] = {}
    m = re.search(r'^N_BY_MODE\s*=\s*(\{.*?\})', src, re.M)
    if not m:
        raise ValueError(f'N_BY_MODE not found in {p}')
    out['N_BY_MODE'] = eval(m.group(1), {'__builtins__': {}}, {})   # noqa: S307 - 単純なリテラルのみ
    m = re.search(r'^T_BY_MODE\s*=\s*(\{.*?\})', src, re.M)
    if not m:
        raise ValueError(f'T_BY_MODE not found in {p}')
    out['T_BY_MODE'] = eval(m.group(1), {'__builtins__': {}}, {})   # noqa: S307
    m = re.search(r'^SAMPLE_LIMIT\s*=\s*(\d+)', src, re.M)
    out['SAMPLE_LIMIT'] = int(m.group(1)) if m else None
    m = re.search(r'^DEPTH_LIMIT\s*=\s*(\d+)', src, re.M)
    out['DEPTH_LIMIT'] = int(m.group(1)) if m else None
    return out


@dataclass
class Budget:
    """残りサンプル数の会計。engine.py:403 の `total_samples < SAMPLE_LIMIT` 相当。"""
    limit: int = LEGACY_SAMPLE_LIMIT
    used: int = 0

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)

    def take(self, n: int) -> int:
        """n 件まで消化し、実際に取れた件数を返す（limit を超えない）。"""
        granted = max(0, min(int(n), self.remaining))
        self.used += granted
        return granted

    def reset(self) -> None:
        self.used = 0


@dataclass(frozen=True)
class SamplingPolicy:
    """温度分散スケジュール + 段階予算 + 再計画ガード。

    enabled=False (既定): 旧互換。N_BY_MODE / T_BY_MODE / SAMPLE_LIMIT / DEPTH_LIMIT が
      engine.py:15-18 の値そのものになり、段階区切りは機能しない（全段が共通 30 プール）。
    enabled=True: 初期 11 / 低確信再生成 10 / 再計画 9 の段階予算と depth<=2 の再計画ガード。
    """
    enabled: bool = False
    sample_limit: int = LEGACY_SAMPLE_LIMIT
    depth_limit: int = LEGACY_DEPTH_LIMIT
    n_by_mode: Mapping[str, int] = field(default_factory=lambda: dict(LEGACY_N_BY_MODE))
    t_by_mode: Mapping[str, float] = field(default_factory=lambda: dict(LEGACY_T_BY_MODE))
    stage_budget: Mapping[str, int] = field(default_factory=lambda: dict(STAGE_BUDGET))
    stage_temp_delta: Mapping[str, float] = field(default_factory=lambda: dict(STAGE_TEMP_DELTA))

    # ---------- 旧互換アクセス ---------- temperature / n (engine.py:17-18 同一値) ----------
    def temperature(self, mode: str, stage: str = 'initial') -> float:
        """mode の温度。enabled=False なら stage に依らず engine.py:18 の値。"""
        base = float(self.t_by_mode.get(mode, 0.0))
        if not self.enabled or mode == 'FAST':
            return base                      # FAST は常に貪欲 (旧互換を維持)
        d = float(self.stage_temp_delta.get(stage, 0.0))
        return max(TEMP_MIN, min(TEMP_MAX, base + d))

    def variance(self, mode: str, stage: str = 'initial') -> float:
        """温度分散スケジュールの分散スケール。

        torch.softmax(logits / temperature) の temperature をそのまま分散ノブとして
        返す (旧互換: temperature と同値)。temperature=0 は分散 0 (貪欲)。
        """
        return self.temperature(mode, stage)

    def schedule(self) -> Dict[str, Dict[str, float]]:
        """FAST/PLAN/DEEP の温度分散スケジュール (旧互換時は既定 3 段の表)。"""
        stages = STAGES if self.enabled else ('initial',)
        return {m: {s: self.temperature(m, s) for s in stages} for m in MODES}

    # ---------- 段階予算 ----------
    def stage_allowance(self, stage: str) -> int:
        """段階ごとに使える上限。

        旧互換 (enabled=False): どの段階も共通プール sample_limit 全体 (engine.py と同一)。
        有効時: STAGE_BUDGET の分割 (11/10/9)。
        """
        if not self.enabled:
            return self.sample_limit
        if stage not in self.stage_budget:
            raise KeyError(f'unknown stage: {stage!r} (expected one of {tuple(self.stage_budget)})')
        return int(self.stage_budget[stage])

    def n_for(self, mode: str, consumed: int = 0, stage: str = 'initial', depth: int = 0) -> int:
        """今回の mode で生成してよい件数。

        旧互換: min(N_BY_MODE[mode], SAMPLE_LIMIT - consumed)  == engine.py:407。
        有効時: 段階枠と残り予算の小さい方 (再計画ガードは allow_replan 側)。
        """
        base = int(self.n_by_mode.get(mode, 1))
        if not self.enabled:
            return max(0, min(base, self.sample_limit - consumed))
        cap = min(self.stage_allowance(stage), self.sample_limit - consumed)
        if stage == 'replan' and not self.allow_replan(depth):
            cap = 0
        return max(0, min(base, cap))

    def allow_stage(self, stage: str, depth: int = 0) -> bool:
        """その段階に入れるか。旧互換時は depth 判定なしで常に True (engine の while 条件のみ)。"""
        if stage not in self.stage_budget:
            raise KeyError(f'unknown stage: {stage!r}')
        if not self.enabled:
            return True
        if stage == 'replan':
            return self.allow_replan(depth)
        return self.stage_allowance(stage) > 0

    def allow_replan(self, depth: int) -> bool:
        """DEPTH_LIMIT=2 の再計画ガード (engine.py:16)。旧互換でも depth_limit は同じ 2。"""
        return int(depth) < int(self.depth_limit)

    def budget(self) -> Budget:
        return Budget(limit=self.sample_limit)

    def temperature_variance_schedule(self) -> Dict[str, Dict[str, Dict[str, float]]]:
        """{mode: {stage: {'temperature': t, 'variance': v}}} — A/B でそのまま比較表にできる。"""
        return {m: {s: {'temperature': self.temperature(m, s), 'variance': self.variance(m, s)}
                    for s in (STAGES if self.enabled else ('initial',))}
                for m in MODES}

    def as_dict(self) -> Dict[str, object]:
        return {'enabled': self.enabled, 'sample_limit': self.sample_limit,
                'depth_limit': self.depth_limit, 'n_by_mode': dict(self.n_by_mode),
                't_by_mode': dict(self.t_by_mode), 'stage_budget': dict(self.stage_budget),
                'schedule': self.schedule()}


def legacy_policy(**overrides) -> SamplingPolicy:
    """enabled=False の旧互換ポリシー (engine.py:15-18 と同一)。"""
    return SamplingPolicy(enabled=False, **overrides)


def v3_policy(**overrides) -> SamplingPolicy:
    """enabled=True の段階予算ポリシー。"""
    return SamplingPolicy(enabled=True, **overrides)


if __name__ == '__main__':      # pragma: no cover - 人手確認用
    import json
    print(json.dumps({'legacy': legacy_policy().as_dict(),
                      'v3': v3_policy().as_dict(),
                      'engine_source': legacy_values_from_engine_source()},
                     ensure_ascii=False, indent=1))
