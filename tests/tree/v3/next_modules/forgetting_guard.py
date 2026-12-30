# v3/next_modules/forgetting_guard.py — 追加学習時の忘却対策フック (既定はゼロ罰則)
#   既存リプレイ: v3/colab_planner.py:76-77 (--replay) と :108-113 (replay 混入)
#   3 モード: replay_only / ewc / houdini_stub
# 設計原則: 既定 (mode='replay_only', ewc_lambda=0.0) では **罰則 0.0** を返す。
#   旧互換 = 既定。効果の有無は事前断定せず、フラグで 1 つずつ A/B する。
"""Catastrophic-forgetting guards to be appended to the existing replay hook.

Usage (colab_planner.py の学習ループに足すだけ)::

    from next_modules.forgetting_guard import ForgettingGuard
    g = ForgettingGuard(mode='replay_only', replay_ratio=0.2)   # 既定 = 旧互換
    train_use = g.mix(train_use, tr_all)          # colab_planner.py:108-113 と同一
    loss = base_loss + g.penalty(model)           # 既定は +0.0
"""
from __future__ import annotations

import random
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = ['MODES', 'DEFAULT_MODE', 'DEFAULT_REPLAY_RATIO', 'REPLAY_SEED',
           'ForgettingGuard', 'replay_rows', 'ewc_penalty', 'houdini_stub',
           'WARNINGS', 'pop_warnings']

MODES: Tuple[str, ...] = ('replay_only', 'ewc', 'houdini_stub')
DEFAULT_MODE = 'replay_only'
DEFAULT_REPLAY_RATIO = 0.2      # colab_planner.py:76 の既定値
REPLAY_SEED = 42                # colab_planner.py:111 の seed

# A5: 値変換失敗を**黙って 0.0 にしない**（返り値は従来どおり 0.0 のまま＝後方互換）。
#     失敗理由をここに記録し、as_dict() / pop_warnings() から可視化する。
WARNINGS: List[str] = []
_MAX_WARNINGS = 100


def _warn(msg: str) -> None:
    if len(WARNINGS) < _MAX_WARNINGS and msg not in WARNINGS:
        WARNINGS.append(msg)


def pop_warnings() -> List[str]:
    """溜まった警告を取り出す（取り出し後はクリア）。"""
    out = list(WARNINGS)
    WARNINGS.clear()
    return out


def replay_rows(all_rows: Sequence[object], ratio: float = DEFAULT_REPLAY_RATIO,
                seed: int = REPLAY_SEED) -> List[object]:
    """colab_planner.py:109-113 と **同一の結果** を返すリプレイ抽出。

        _r.seed(42); replay_rows = _r.sample(tr_all, int(len(tr_all) * a.replay))
    """
    if ratio <= 0 or not all_rows:
        return []
    k = int(len(all_rows) * ratio)
    if k <= 0:
        return []
    rng = random.Random(seed)
    return list(rng.sample(list(all_rows), k))


class ForgettingGuard:
    """追加学習ループに差し込む正規化フック。

    mode:
      replay_only  : 既存のリプレイ混入のみ (罰則 0.0) — 既定・旧互換
      ewc          : Elastic Weight Consolidation。ewc_lambda=0.0 (既定) なら罰則 0.0
      houdini_stub : Houdini(剪定)系正規化のスタブ。既定は 0.0 を返すだけ
    """

    def __init__(self, mode: str = DEFAULT_MODE, replay_ratio: float = DEFAULT_REPLAY_RATIO,
                 seed: int = REPLAY_SEED, ewc_lambda: float = 0.0,
                 fisher: Optional[Mapping[str, object]] = None,
                 anchor: Optional[Mapping[str, object]] = None,
                 importance: Optional[Mapping[str, float]] = None,
                 houdini: Optional[Callable[..., float]] = None,
                 enabled: bool = True):
        if mode not in MODES:
            raise ValueError(f'unknown mode: {mode!r} (expected one of {MODES})')
        if not 0.0 <= float(replay_ratio) <= 1.0:
            raise ValueError(f'replay_ratio must be in [0,1]: {replay_ratio!r}')
        self.mode = mode
        self.replay_ratio = float(replay_ratio)
        self.seed = int(seed)
        self.ewc_lambda = float(ewc_lambda)
        self.fisher = dict(fisher or {})
        self.anchor = dict(anchor or {})
        self.importance = dict(importance or {})
        self.houdini = houdini
        self.enabled = bool(enabled)
        self.stats: Dict[str, float] = {'penalty': 0.0, 'replayed': 0, 'calls': 0}

    # ---------- リプレイ (colab_planner.py:108-113 と同一) ----------
    def replay(self, all_rows: Sequence[object]) -> List[object]:
        rows = replay_rows(all_rows, self.replay_ratio, self.seed)
        self.stats['replayed'] = len(rows)
        return rows

    def mix(self, train_use: Sequence[object], all_rows: Sequence[object]) -> List[object]:
        """colab_planner.py:108-113 の `train_use = train_use + replay_rows` と同一。"""
        return list(train_use) + self.replay(all_rows)

    # ---------- 罰則 (既定 0.0) ----------
    def penalty(self, model=None, params: Optional[Mapping[str, object]] = None) -> float:
        """追加学習の loss に足す罰則項。既定設定では必ず 0.0。"""
        self.stats['calls'] += 1
        if not self.enabled or self.mode == 'replay_only':
            val = 0.0
        elif self.mode == 'ewc':
            val = ewc_penalty(params if params is not None else _params_of(model),
                              self.fisher, self.anchor, self.ewc_lambda, self.importance)
        elif self.mode == 'houdini_stub':
            val = houdini_stub(model, params, self.houdini)
        else:                                    # pragma: no cover - ctor で弾いている
            val = 0.0
        self.stats['penalty'] = float(val)
        return float(val)

    def hook(self, base_loss: float, model=None, params=None) -> float:
        """loss = base + penalty。penalty が 0.0 のときは base をそのまま返す。"""
        p = self.penalty(model, params)
        if p == 0.0:
            return float(base_loss)
        return float(base_loss) + p

    def as_dict(self) -> Dict[str, object]:
        return {'mode': self.mode, 'enabled': self.enabled,
                'replay_ratio': self.replay_ratio, 'seed': self.seed,
                'ewc_lambda': self.ewc_lambda,
                'n_fisher': len(self.fisher), 'n_anchor': len(self.anchor),
                'warnings': list(WARNINGS),          # A5: 変換失敗の可視化（返り値は不変）
                'stats': dict(self.stats)}


def _params_of(model) -> Dict[str, float]:
    """torch モデルから named_parameters() を取り出す (torch は import しない)。"""
    if model is None:
        return {}
    named = getattr(model, 'named_parameters', None)
    if callable(named):
        return {k: v for k, v in named()}
    if isinstance(model, Mapping):
        return dict(model)
    return {}


def ewc_penalty(params: Optional[Mapping[str, object]],
                fisher: Mapping[str, object],
                anchor: Mapping[str, object],
                ewc_lambda: float = 0.0,
                importance: Optional[Mapping[str, float]] = None) -> float:
    """EWC 罰則: λ/2 * Σ_i F_i (θ_i - θ*_i)^2。

    既定 λ=0.0 → 0.0。Fisher/anchor が空でも 0.0。
    torch を直接触らず、値が float なら素朴に、tensor なら .item() を試す。
    """
    if ewc_lambda == 0.0 or not fisher or not anchor or not params:
        return 0.0
    total = 0.0
    for name, f in fisher.items():
        if name not in anchor or name not in params:
            continue
        imp = 1.0 if not importance else float(importance.get(name, 1.0))
        if imp == 0.0:
            continue
        d = _sub(params[name], anchor[name])
        total += _asfloat(f) * _dot(d, d)
    return 0.5 * float(ewc_lambda) * float(total)


def houdini_stub(model=None, params: Optional[Mapping[str, object]] = None,
                 fn: Optional[Callable[..., float]] = None) -> float:
    """Houdini(剪定)系正規化のスタブ。

    既定 fn=None → 0.0 (実装を入れ替えるまで効果なし)。fn を渡せばその値を返す。
    """
    if fn is None:
        return 0.0
    return float(fn(model, params))


def _sub(a, b):
    if hasattr(a, 'sub') and callable(a.sub):
        return a.sub(b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return [x - y for x, y in zip(a, b)]
    return float(a) - float(b)


def _dot(a, b) -> float:
    if isinstance(a, list) and isinstance(b, list):
        return float(sum(x * y for x, y in zip(a, b)))
    if hasattr(a, 'mul') and callable(a.mul) and hasattr(a, 'sum'):
        try:
            return float(a.mul(b).sum())
        except Exception as e:                      # A5: 黙らせず理由を記録（挙動は不変）
            _warn(f'dot_mul_failed: {type(e).__name__}: {e}')
    return float(a) * float(b)


def _asfloat(v) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    item = getattr(v, 'item', None)
    if callable(item):
        try:
            return float(item())
        except Exception as e:                      # A5: 0.0 返しは維持・理由を記録
            _warn(f'asfloat_item_failed: {type(e).__name__}: {e} -> 0.0')
            return 0.0
    try:
        return float(v)
    except Exception as e:
        _warn(f'asfloat_failed: {type(v).__name__}: {e} -> 0.0')
        return 0.0


if __name__ == '__main__':      # pragma: no cover - 人手確認用
    import json
    g = ForgettingGuard()
    print(json.dumps({'default': g.as_dict(), 'default_penalty': g.penalty()},
                     ensure_ascii=False, indent=1))
