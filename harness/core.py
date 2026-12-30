# v3/next_modules/harness/core.py — 極薄コア: 15 状態 SM・BudgetExceeded 境界・A-6 クラスタキー（Step 1）
# LLD §3（RunState / BudgetTracker / BudgetExceeded / status 6 値）・§4（15 状態）・§5.1（SHA-256 決定シード）
# ・§5.2（クラスタリング）と 1 対 1。外部呼出は注入された Adapters / ToolRegistry 経由のみ（Ports & Adapters）。
# 方針: 標準ライブラリのみ・既存 v3/*.py に依存しない（engine.py はテストがソース文字列で照合）。
"""Thin harness core: 15-state state machine with injected adapters."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .ports import Adapters, BudgetExceeded, BudgetTracker, RunState

__all__ = [
    'STATES', 'TERMINAL_STATE', 'STATUS_VALUES',
    'CLUSTER_OK', 'CLUSTER_VALUE_PREFIX', 'CLUSTER_ERR_PREFIX',
    'cluster_key', 'derive_seed',
    'RunRequest', 'RunOutcome', 'HarnessAbort', 'HarnessCore',
]

# --------------------------------------------------------------------- 15 状態（LLD §4）
STATES: Tuple[str, ...] = (
    'INIT', 'INPUT_NORM', 'ROUTE', 'DICT_LOOKUP', 'PLAN', 'GEN', 'POST_STRIP',
    'EXEC_VERIFY', 'REF_RESOLVE', 'FIX_LOOP', 'VOTE', 'TWO_AXIS_CHECK',
    'TOP_DOWN_RECURSE', 'SUPERVISE', 'RECORD',
)
TERMINAL_STATE = 'DONE'

# status 全 6 値（LLD §3）
STATUS_VALUES: Tuple[str, ...] = (
    'SOLVED', 'REJECT', 'UNSOLVED', 'BUDGET_EXHAUSTED', 'UNVERIFIED', 'ABORT',
)

# --------------------------------------------------------------------- A-6 クラスタキー定数
# LLD §5.2 ↔ 既存 engine.py:74-79 に齟齬が出ないよう定数化（✅ 最終決裁 2・A-6）。
# 判定順も engine と同一: ok → values → error。
CLUSTER_OK = 'OK'
CLUSTER_VALUE_PREFIX = 'V:'
CLUSTER_ERR_PREFIX = 'ERR:'
_VALUE_MD5_LEN = 10          # engine.py:79 と同一（md5 hex 先頭 10 文字）


def cluster_key(res: Mapping[str, Any], cluster_by_value: bool = False) -> str:
    """1 実行結果のクラスタキー（`engine.py:74-79` と 1 対 1・A-6 決裁どおり）。

    - `ok=True`: `cluster_by_value=False`（既存互換）→ ``OK`` 一括。
      `cluster_by_value=True` → 成功も ``V:md5(json.dumps(values))[:10]`` で分離（LLD §5.2）。
    - 失敗側は 2 フラグで不変: ``V:``+md5（values あり）/ ``ERR:``+error（values なし）。
      md5 対象は ``json.dumps(values)``（sort_keys なし・engine と同一バイト）。
    """
    if res.get('ok'):
        if not cluster_by_value:
            return CLUSTER_OK
        return CLUSTER_VALUE_PREFIX + hashlib.md5(
            json.dumps(res.get('values')).encode('utf-8')).hexdigest()[:_VALUE_MD5_LEN]
    if res.get('values'):
        return CLUSTER_VALUE_PREFIX + hashlib.md5(
            json.dumps(res['values']).encode('utf-8')).hexdigest()[:_VALUE_MD5_LEN]
    return CLUSTER_ERR_PREFIX + (res.get('error') or '')


def derive_seed(seed: int, seed_offset: int, item_id: str,
                stage_idx: int, sample_idx: int, depth: int) -> int:
    """LLD §5.1 決定シード: SHA-256(`f"{seed+seed_offset}|{item_id}|{stage_idx}|{sample_idx}|{depth}"`)
    先頭 8 バイト（Python `hash()` 不使用・C-1-2 決裁どおり）。"""
    payload = f'{seed + seed_offset}|{item_id}|{stage_idx}|{sample_idx}|{depth}'
    digest = hashlib.sha256(payload.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'big')


# --------------------------------------------------------------------- 入出力
@dataclass(frozen=True)
class RunRequest:
    """1 問の実行依頼。`tests` / `expects` は検証アダプタ（Step 2）が受け取る。"""
    item_id: str
    spec: str
    tests: Tuple[Any, ...] = ()
    expects: Any = None


@dataclass(frozen=True)
class RunOutcome:
    """1 問の結果（JSONL 行の土台。`profile` / `config_hash` 刻印 = ✅ 最終決裁 4）。"""
    status: str
    item_id: str
    states_visited: Tuple[str, ...]
    budget: Dict[str, int]
    budget_exhausted_during_search: bool
    cluster_sizes: Dict[str, int]
    vote_info: Dict[str, Any]
    n_candidates: int
    profile: str
    config_hash: str
    warnings: Tuple[str, ...]
    supervisor_intervened: bool

    def as_dict(self) -> Dict[str, Any]:
        return {
            'status': self.status,
            'item_id': self.item_id,
            'profile': self.profile,
            'config_hash': self.config_hash,
            'states_visited': list(self.states_visited),
            'budget': dict(self.budget),
            'budget_exhausted_during_search': self.budget_exhausted_during_search,
            'cluster_sizes': dict(self.cluster_sizes),
            'vote_info': dict(self.vote_info),
            'n_candidates': self.n_candidates,
            'warnings': list(self.warnings),
            'supervisor_intervened': self.supervisor_intervened,
        }


class HarnessAbort(Exception):
    """致命例外・supervisor abort・ユーザー中断 → status=ABORT（LLD §3）。"""


_UNBOUNDED = 10 ** 9


# --------------------------------------------------------------------- core
class HarnessCore:
    """15 状態 SM。外部へは注入 ``adapters``（および任意 ``tools``）経由のみ触れる。

    - ``BudgetExceeded`` は**ステップ境界でのみ**捕捉し、即 ``VOTE`` へ遷移
      （アダプタ内部で握りつぶさない。LLD §3 の統一ルール）。
    - 閾値を満たす通過クラスタあり → ``SOLVED``（``budget_exhausted_during_search=True``）、
      無ければ ``BUDGET_EXHAUSTED``（データを捨てない）。
    """

    def __init__(self, cfg: Any, adapters: Adapters, tools: Any = None) -> None:
        self.cfg = cfg
        self.adapters = adapters
        self.tools = tools

    # -- public ---------------------------------------------------------
    def run(self, req: RunRequest) -> RunOutcome:
        cfg, ad = self.cfg, self.adapters
        tracker = BudgetTracker(
            sample_limit=cfg.sample_limit if cfg.enforce_limits else _UNBOUNDED,
            depth_limit=cfg.depth_limit,
            fix_max_retries=cfg.fix_max_retries,
            helper_gen_max=cfg.helper_gen_max,
            helper_gen_depth=cfg.helper_gen_depth,
            supervisor_max_calls=cfg.supervisor_max_calls,
        )
        st = RunState(state='INIT', item_id=req.item_id,
                      mode_requested=cfg.mode, mode_current=cfg.mode)
        trace: List[str] = ['INIT']
        ctx: Dict[str, Any] = {
            'text': '', 'results': [], 'status': None, 'vote_info': {},
            'clusters': {}, 'budget_exhausted': False, 'no_expects': False,
            'stage_idx': 0, 'warnings': list(cfg.warnings),
        }

        while True:
            try:
                nxt, st = self._dispatch(st, ctx, tracker, req)
            except BudgetExceeded:
                # LLD §3: ステップ境界でのみ捕捉 → 即 VOTE（例外は再発しない）
                ctx['budget_exhausted'] = True
                nxt = 'VOTE'
            except HarnessAbort:
                ctx['status'] = 'ABORT'
                nxt = 'RECORD'
            if nxt is None:
                break
            st = st.to(nxt)
            trace.append(nxt)

        status = ctx['status'] or 'UNSOLVED'
        outcome = RunOutcome(
            status=status,
            item_id=req.item_id,
            states_visited=tuple(trace),
            budget=tracker.snapshot(),
            budget_exhausted_during_search=bool(ctx['budget_exhausted']),
            cluster_sizes={k: len(v) for k, v in ctx['clusters'].items()},
            vote_info=dict(ctx['vote_info']),
            n_candidates=len(st.candidates),
            profile=cfg.profile,
            config_hash=cfg.config_hash,
            warnings=tuple(ctx['warnings']),
            supervisor_intervened=st.supervisor_intervened,
        )
        ad.record(outcome.as_dict(), cfg)      # RECORD は core 側で1 回だけ呼ぶ
        return outcome

    # -- state handlers -------------------------------------------------
    def _dispatch(self, st: RunState, ctx: Dict[str, Any],
                  tracker: BudgetTracker, req: RunRequest) -> Tuple[Optional[str], RunState]:
        cfg, ad = self.cfg, self.adapters
        s = st.state

        if s == 'INIT':
            tracker.set_depth(st.depth)
            return 'INPUT_NORM', st

        if s == 'INPUT_NORM':
            ctx['text'] = ad.normalize_input(req.spec, cfg)
            return 'ROUTE', st

        if s == 'ROUTE':
            branch = ad.route(ctx['text'], cfg)
            if branch == 'reject':                     # 早期 REJECT を維持（§9.1 運用前提）
                ctx['status'] = 'REJECT'
                return 'RECORD', st
            return {'dict': 'DICT_LOOKUP', 'plan': 'PLAN', 'gen': 'GEN'}[branch], st

        if s == 'DICT_LOOKUP':
            branch = ad.dict_lookup(ctx['text'], cfg, self.tools)
            return {'plan': 'PLAN', 'gen': 'GEN'}[branch], st

        if s == 'PLAN':
            tracker.planner_calls += 1                 # LLD §4: planner_calls 計測
            branch = ad.plan(ctx['text'], cfg, tracker)
            if branch == 'reject':
                ctx['status'] = 'REJECT'
                return 'RECORD', st
            return 'GEN', st

        if s == 'GEN':
            k = ad.gen_count(st, cfg, tracker)
            tracker.consume_samples(k)                 # 消費前検査 → 超過は BudgetExceeded
            new_cands = []
            for i in range(k):
                rng_seed = derive_seed(cfg.seed, cfg.seed_offset, req.item_id,
                                       ctx['stage_idx'], i, st.depth)
                new_cands.append(ad.generate_one(ctx['text'], st, cfg, rng_seed))
            return 'POST_STRIP', st.to(candidates=st.candidates + tuple(new_cands))

        if s == 'POST_STRIP':
            if (cfg.strip_tags and cfg.backend == 'stage4'
                    and cfg.task_format in ('GEN', 'FIX', 'PSEUDO')):
                text, removed, used_fn = ad.strip(ctx['text'], cfg)
                ctx['text'] = text
                st = st.to(strip_removed=st.strip_removed or removed,
                           strip_used_fn_fallback=st.strip_used_fn_fallback or used_fn)
            return 'EXEC_VERIFY', st

        if s == 'EXEC_VERIFY':
            results, verdict = ad.verify(st, cfg, tracker)
            tracker.exec_calls += len(results)         # LLD §4: exec_calls 計測
            ctx['results'] = list(results)
            if verdict == 'no_expects':
                ctx['no_expects'] = True               # UNVERIFIED 判定に使う（LLD §3）
                return 'VOTE', st
            return {'ref_error': 'REF_RESOLVE', 'fail': 'FIX_LOOP',
                    'pass': 'VOTE'}[verdict], st

        if s == 'REF_RESOLVE':
            target = ad.ref_resolve(st, cfg, tracker)
            return {'exec_verify': 'EXEC_VERIFY', 'fix_loop': 'FIX_LOOP',
                    'vote': 'VOTE'}[target], st

        if s == 'FIX_LOOP':
            tracker.consume_fix()                      # 上限時 = BudgetExceeded → VOTE
            ctx['stage_idx'] += 1
            return 'POST_STRIP', st

        if s == 'VOTE':
            clusters, info = self._vote(ctx['results'], cfg)
            ctx['clusters'] = clusters
            ctx['vote_info'] = info
            if ctx['status'] is None:
                if info.get('pass_cluster') is not None:
                    ctx['status'] = 'SOLVED'           # 通過クラスタ（OK 優先 = engine decide 同一）
                elif ctx['budget_exhausted']:
                    ctx['status'] = 'BUDGET_EXHAUSTED'
                elif ctx['no_expects']:
                    ctx['status'] = 'UNVERIFIED'
                else:
                    ctx['status'] = 'UNSOLVED'
            # 予算枯渇後は再計画しない（直RECORD）
            return ('RECORD' if ctx['budget_exhausted'] else 'TWO_AXIS_CHECK'), st

        if s == 'TWO_AXIS_CHECK':
            if ctx['status'] == 'SOLVED':
                return 'RECORD', st
            target = ad.two_axis(st, cfg, ctx['vote_info'])
            if target in ('plan', 'recurse'):
                ctx['status'] = None             # 再検索 → 次の VOTE で status を再計算
            return {'plan': 'PLAN', 'recurse': 'TOP_DOWN_RECURSE',
                    'supervise': 'SUPERVISE', 'record': 'RECORD'}[target], st

        if s == 'TOP_DOWN_RECURSE':
            if st.depth >= cfg.depth_limit:            # 再帰上限（engine DEPTH_LIMIT=2 と同一）
                return 'RECORD', st
            st = st.to(depth=st.depth + 1)
            tracker.set_depth(st.depth)
            ctx['stage_idx'] += 1
            return 'GEN', st

        if s == 'SUPERVISE':
            if cfg.supervisor_mode == 'off':
                return 'RECORD', st
            tracker.consume_supervisor()               # 上限時 = BudgetExceeded → VOTE
            target, intervened, warns = ad.supervise(st, cfg, tracker)
            ctx['warnings'].extend(warns)
            return (target or 'RECORD'), st.to(
                supervisor_intervened=st.supervisor_intervened or intervened)

        if s == 'RECORD':
            return None, st                            # 取り出しは run() 側

        raise HarnessAbort(f'unknown state {s!r}')

    # -- vote（LLD §5.2 の骨子・詳細診断は mechanisms = Step 2）-----------
    @staticmethod
    def _vote(results: Sequence[Mapping[str, Any]], cfg: Any) -> Tuple[Dict[str, list], Dict[str, Any]]:
        buckets: Dict[str, list] = {}
        for r in results:
            buckets.setdefault(cluster_key(r, cluster_by_value=cfg.cluster_by_value), []).append(dict(r))
        total = len(results)
        ranked = sorted(buckets.items(), key=lambda kv: -len(kv[1]))
        info: Dict[str, Any] = {
            'n_clusters': len(buckets),
            'total': total,
            'cluster_sizes': [len(v) for _, v in ranked[:3]],
            'support': round(len(ranked[0][1]) / max(1, total), 3) if ranked else 0.0,
            'why': 'no_candidate' if not ranked else 'no_pass_cluster',
        }
        # 通過クラスタ: ok を含むクラスタ（cluster_by_value=False なら engine と同一で 'OK'）
        pass_key = next((k for k, mem in ranked if any(m.get('ok') for m in mem)), None)
        if pass_key is not None:
            info['why'] = 'verified_pass'
            info['pass_cluster'] = pass_key
            info['pass_size'] = len(buckets[pass_key])
        return buckets, info
