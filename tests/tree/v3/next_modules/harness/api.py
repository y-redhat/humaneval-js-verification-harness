# v3/next_modules/harness/api.py — 薄いファサード: HarnessEngine / run / run_batch / seed_list（Step 2）
# LLD §6.1（Python API: HarnessConfig.from_profile -> HarnessEngine(cfg).run / run_batch）と 1 対 1。
# C-1-2 決裁: seed_list は平均 ± SD を JSON 出力（決定的・`hash()` 不使用）。
from __future__ import annotations

import statistics
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .config import ConfigError, HarnessConfig
from .core import HarnessCore, RunOutcome, RunRequest
from .ports import Adapters
from .telemetry import Telemetry

__all__ = ['HarnessEngine', 'run', 'run_batch', 'run_seed_list', 'seed_list_of', 'mean_sd']


def mean_sd(values: Sequence[float]) -> Tuple[float, float]:
    """平均 ± SD（標本 SD・n=1 は 0.0）。"""
    vals = [float(v) for v in values]
    if not vals:
        raise ConfigError('mean_sd requires at least one value')
    mean = statistics.fmean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return round(mean, 6), round(sd, 6)


def seed_list_of(cfg: HarnessConfig) -> Tuple[int, ...]:
    """実行するシード列（`seed_list` が空なら `seed` 1 件 = C-1-2 決裁）。"""
    return tuple(cfg.seed_list) if cfg.seed_list else (cfg.seed,)


class HarnessEngine:
    """`HarnessEngine(cfg)` — 注入 Adapters / ToolRegistry / Telemetry / endpoint で1 問ずつ実行する。

    `endpoint`（`EndpointConfig`・57 キーの外側）を与えると telemetry に endpoint メタを刻印する。
    """

    def __init__(self, cfg: HarnessConfig, adapters: Optional[Adapters] = None,
                 tools: Any = None, telemetry: Optional[Telemetry] = None,
                 endpoint: Any = None) -> None:
        if adapters is None:
            from .adapters import MockAdapters           # 既定 = モック（v1 完結）
            adapters = MockAdapters()
        self.cfg = cfg
        self.adapters = adapters
        self.tools = tools
        self.endpoint = endpoint
        self.telemetry = telemetry or Telemetry(cfg, endpoint=endpoint)
        self.core = HarnessCore(cfg, adapters, tools)

    def run(self, req: RunRequest) -> RunOutcome:
        set_request = getattr(self.adapters, 'set_request', None)
        if callable(set_request):                   # tests / expects をアダプタへ（プロトコル不変）
            set_request(req)
        outcome = self.core.run(req)
        self.telemetry.write_sidecar()                  # Gate G3（hash ごとに1回）
        return outcome

    def run_batch(self, requests: Sequence[RunRequest]) -> List[RunOutcome]:
        return [self.run(r) for r in requests]


def run(cfg: HarnessConfig, req: RunRequest, *, adapters: Optional[Adapters] = None,
        tools: Any = None, endpoint: Any = None) -> RunOutcome:
    """LLD §6.1 のワンショット API。"""
    return HarnessEngine(cfg, adapters=adapters, tools=tools, endpoint=endpoint).run(req)


def run_batch(cfg: HarnessConfig, requests: Sequence[RunRequest], *,
              adapters: Optional[Adapters] = None, tools: Any = None,
              endpoint: Any = None) -> List[RunOutcome]:
    return HarnessEngine(cfg, adapters=adapters, tools=tools,
                         endpoint=endpoint).run_batch(requests)


def run_seed_list(cfg: HarnessConfig, spec: str, *,
                  seeds: Optional[Sequence[int]] = None,
                  item_id: str = 'seed_item',
                  adapters_factory: Optional[Callable[[], Adapters]] = None,
                  tests: Sequence[Any] = (), expects: Any = None,
                  endpoint: Any = None) -> Dict[str, Any]:
    """複数シード実行 → **平均 ± SD の JSON 互換 dict**（C-1-2 決裁・決定的）。

    各シードは ``seed`` を差し替えた設定で独立実行（config_hash はシード込みで変わる）。
    `adapters_factory` を毎回新規生成するためアダプタ状態もシード間でリークしない。
    """
    seed_values = tuple(seeds) if seeds is not None else seed_list_of(cfg)
    if not seed_values:
        raise ConfigError('seed_list must not be empty when seeds given')
    rows: List[Dict[str, Any]] = []
    ok_flags: List[float] = []
    for s in seed_values:
        cfg_i = HarnessConfig(
            {**cfg.as_dict(), 'seed': int(s)}, cfg.profile,
            overridden_keys=cfg.overridden_keys, env={},
            supervisor_injected=cfg.supervisor_mode == 'intervene',
        )
        adapters_i = adapters_factory() if adapters_factory else None
        outcome = run(cfg_i, RunRequest(item_id=item_id, spec=spec,
                                        tests=tuple(tests), expects=expects),
                      adapters=adapters_i, endpoint=endpoint)
        ok = 1.0 if outcome.status == 'SOLVED' else 0.0
        ok_flags.append(ok)
        rows.append({'seed': int(s), 'status': outcome.status, 'ok': ok,
                     'config_hash': cfg_i.config_hash,
                     'budget': dict(outcome.budget)})
    mean, sd = mean_sd(ok_flags)
    return {
        'seeds': list(seed_values),
        'runs': rows,
        'ok_mean': mean,
        'ok_sd': sd,
        'n': len(seed_values),
        'profile': cfg.profile,
        'config_hash_base': cfg.config_hash,
    }
