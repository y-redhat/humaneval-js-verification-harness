# v3/next_modules/harness/usage.py — ⑤ 統一 UsageTracker（全経路の呼び出しを 1 インスタンスで集計）
#
# 役割: base / FIX / fork / verificationAgent / advisor など**すべての経路**の呼び出しを
#       1 つのトラッカーに積み、役割（role）別に集計できるようにする。
#       「3B + advisor(7B) が 7B 直呼びより本当に得か」の損益分岐を測るための共通台帳。
# 記録フィールド: model_tag, role, prompt_tokens, cached_tokens, completion_tokens,
#                 prompt_eval_ms, gen_ms, wall_ms, est_usd_proxy
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional

__all__ = ['UsageRecord', 'UsageTracker']

USAGE_FIELDS = ('model_tag', 'role', 'prompt_tokens', 'cached_tokens', 'completion_tokens',
                'prompt_eval_ms', 'gen_ms', 'wall_ms', 'est_usd_proxy')


@dataclass
class UsageRecord:
    model_tag: str = ''
    role: str = 'gen'                 # gen / fix / verify / advisor / fork
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    prompt_eval_ms: float = 0.0
    gen_ms: float = 0.0
    wall_ms: float = 0.0
    est_usd_proxy: Optional[float] = None


class UsageTracker:
    """1 インスタンスで全経路の使用量を集計する（スレッド非対応・単一ワーカー前提）。"""

    def __init__(self) -> None:
        self.records: List[UsageRecord] = []
        self._t0 = time.time()

    # ---- 記録 ---------------------------------------------------------
    def add(self, *, model_tag: str = '', role: str = 'gen',
            prompt_tokens: int = 0, cached_tokens: int = 0, completion_tokens: int = 0,
            prompt_eval_ms: float = 0.0, gen_ms: float = 0.0, wall_ms: float = 0.0,
            est_usd_proxy: Optional[float] = None) -> Dict[str, Any]:
        rec = UsageRecord(model_tag=str(model_tag), role=str(role),
                          prompt_tokens=int(prompt_tokens or 0),
                          cached_tokens=int(cached_tokens or 0),
                          completion_tokens=int(completion_tokens or 0),
                          prompt_eval_ms=float(prompt_eval_ms or 0.0),
                          gen_ms=float(gen_ms or 0.0),
                          wall_ms=float(wall_ms or 0.0),
                          est_usd_proxy=(None if est_usd_proxy is None
                                         else float(est_usd_proxy)))
        self.records.append(rec)
        return asdict(rec)

    def add_from_llama(self, *, model_tag: str, role: str, usage: Dict[str, Any],
                       timings: Optional[Dict[str, Any]] = None,
                       wall_ms: float = 0.0) -> Dict[str, Any]:
        """llama-server 応答の usage / timings から 1 レコードを作る。"""
        u = usage or {}
        t = timings or {}
        cached = 0
        try:
            cached = int((u.get('prompt_tokens_details') or {}).get('cached_tokens') or 0)
        except Exception:
            cached = 0
        # llama.cpp timings: cache_n / prompt_n / prompt_ms / predicted_ms
        cached = cached or int(t.get('cache_n') or 0)
        prompt_eval_ms = float(t.get('prompt_ms') or 0.0)
        gen_ms = float(t.get('predicted_ms') or 0.0)
        return self.add(model_tag=model_tag, role=role,
                        prompt_tokens=int(u.get('prompt_tokens') or 0),
                        cached_tokens=cached,
                        completion_tokens=int(u.get('completion_tokens') or 0),
                        prompt_eval_ms=prompt_eval_ms, gen_ms=gen_ms, wall_ms=wall_ms)

    # ---- 集計 ---------------------------------------------------------
    def rows(self) -> List[Dict[str, Any]]:
        return [asdict(r) for r in self.records]

    def totals(self) -> Dict[str, Any]:
        def s(k: str) -> float:
            return sum(float(getattr(r, k) or 0) for r in self.records)
        return {'n_calls': len(self.records),
                'prompt_tokens': int(s('prompt_tokens')),
                'cached_tokens': int(s('cached_tokens')),
                'completion_tokens': int(s('completion_tokens')),
                'prompt_eval_ms': round(s('prompt_eval_ms'), 2),
                'gen_ms': round(s('gen_ms'), 2),
                'wall_ms': round(s('wall_ms'), 2)}

    def by_role(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for r in self.records:
            d = out.setdefault(r.role, {'n_calls': 0, 'prompt_tokens': 0,
                                        'cached_tokens': 0, 'completion_tokens': 0,
                                        'wall_ms': 0.0})
            d['n_calls'] += 1
            d['prompt_tokens'] += r.prompt_tokens
            d['cached_tokens'] += r.cached_tokens
            d['completion_tokens'] += r.completion_tokens
            d['wall_ms'] += r.wall_ms
        return out

    def by_model(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for r in self.records:
            d = out.setdefault(r.model_tag or '?', {'n_calls': 0, 'prompt_tokens': 0,
                                                     'completion_tokens': 0, 'wall_ms': 0.0})
            d['n_calls'] += 1
            d['prompt_tokens'] += r.prompt_tokens
            d['completion_tokens'] += r.completion_tokens
            d['wall_ms'] += r.wall_ms
        return out

    def to_jsonl(self, path: str) -> str:
        with open(path, 'w', encoding='utf-8') as f:
            for r in self.rows():
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        return path
