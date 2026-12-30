# v3/next_modules/harness/telemetry.py — JSONL トレース・resolved_config サイドカー・perf・feedback（Step 2）
# LLD §6.2（1 行スキーマ必須全項目・feedback_dump 書込ゲート Gate G2/G3）と 1 対 1。
# ✅ 最終決裁 4: `profile` を全 JSONL 行と resolved_config.json に刻印する。
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Set

from .config import ConfigError, HarnessConfig

__all__ = [
    'TRACE_FIELDS', 'Telemetry', 'feedback_gate', 'unknown_bucket_of',
    'measure_perf', 'peak_ram_mb', 'scrub_secrets',
]

# LLD §6.2 の固定スキーマ（順不同・全項目保持）＋ profile（最終決裁 4）
# ＋新方針の endpoint メタ（生値なし: origin / env 名 / seed_echo 注記）。
TRACE_FIELDS: Sequence[str] = (
    'item_id', 'eval_set', 'eval_set_alias_from', 'unknown_bucket', 'config_hash',
    'profile', 'overridden_keys', 'seed', 'effective_seed', 'backend', 'engine',
    'mode_requested', 'mode_final', 'task_format', 'status', 'ok', 'no_expects',
    'budget_exhausted_during_search', 'unknown_label', 'strip_removed',
    'strip_used_fn_fallback', 'cluster_diag', 'vote_support', 'budget', 'tools_invoked',
    'audit_warnings', 'supervisor_mode', 'supervisor_intervened', 'perf', 'code_sha',
    'saved_to_feedback',
    'endpoint', 'api_key_env', 'allow_remote_api', 'seed_echo', 'nondeterministic',
    # Section 1 観測（A7/継続生成の受け皿・欠落時は None/0/False）
    'finish_reason', 'truncated', 'continued_rounds', 'n_ctx_budget_clipped',
)

FEEDBACK_DUMP = 'feedback_dump.jsonl'
FEEDBACK_ASSISTED = 'feedback_assisted.jsonl'

_UNBOUNDED = 10 ** 9


# --------------------------------------------------------------------- perf
def peak_ram_mb() -> float:
    """プロセスピーク RAM (MB)。resource が無い環境（Windows 等）は 0.0（推測しない）。"""
    try:
        import resource                                   # type: ignore
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux = KB / macOS = bytes。Windows は resource 不在でここに来ない。
        return round(rss / 1024.0, 1) if rss < 10 ** 7 else round(rss / (1024.0 ** 2), 1)
    except Exception:
        return 0.0


def measure_perf(t0: float, n_tokens: int = 0, now: Optional[float] = None) -> Dict[str, Any]:
    """`sec/item`・`tok/s`・`peak_ram_mb`（HLD §9.1 の3 指標と同じ名前）。"""
    t1 = time.time() if now is None else now
    sec = max(0.0, t1 - t0)
    return {
        'sec_item': round(sec, 4),
        'tok_s': round(n_tokens / sec, 3) if sec > 0 and n_tokens else 0.0,
        'peak_ram_mb': peak_ram_mb(),
    }


# --------------------------------------------------------------------- secrets 除去
def scrub_secrets(text: Any, secrets: Iterable[Optional[str]]) -> str:
    """ログ / JSONL へ出る文字列から **API キー生値**を除去する（多重防御）。

    `EndpointConfig` はキーを環境変数名でしか受け取らないが、万一呼び出し側が
    生値を混ぜても `resolved_config.json` / トレースには残さない。
    """
    out = str(text)
    for s in secrets:
        if s:
            out = out.replace(str(s), '***')
    return re.sub(r'Bearer\s+\S+', 'Bearer ***', out)


# --------------------------------------------------------------------- 未知バケット
def unknown_bucket_of(eval_set: Optional[str], ref3_symbols: Iterable[str] = ()) -> Optional[str]:
    """`unknown_bucket`: main12 / ref3 を常時タグ付け（LLD §6.2）。unknown 系以外は None。"""
    if not eval_set or not str(eval_set).startswith('unknown'):
        return None
    return 'ref3' if tuple(ref3_symbols) else 'main12'


# --------------------------------------------------------------------- feedback ゲート
def feedback_gate(row: Mapping[str, Any], eval_hashes: Optional[Set[str]]) -> Optional[str]:
    """feedback 書込ゲート（LLD §6.2 Gate G2/G3）。

    - ``ok==True`` ∧ ``no_expects==False`` ∧ **eval_hashes 不一致** ∧
      ``supervisor_intervened==False`` → `feedback_dump.jsonl`
    - 介入あり（supervisor_intervened）→ **別ファイル `feedback_assisted.jsonl` へ分離**
    - それ以外（不通過 / no_expects / eval 由来）→ 書かない（None）
    """
    if not row.get('ok') or row.get('no_expects'):
        return None
    if eval_hashes and str(row.get('code_sha', '')) in eval_hashes:
        return None                                  # eval_hashes 一致 = 評価データ由来
    if row.get('supervisor_intervened'):
        return FEEDBACK_ASSISTED
    return FEEDBACK_DUMP


# --------------------------------------------------------------------- Telemetry
class Telemetry:
    """JSONL トレース＋サイドカー＋feedback の書き出し（呼び出し側が書込先を保証）。

    - `trace_out` が None なら書かない（行の構築はできる）。
    - `resolved_config.json` サイドカーは **config_hash ごとに 1 回**（Gate G3）。
    """

    def __init__(self, cfg: HarnessConfig, *, eval_hashes_path: Optional[str] = None,
                 endpoint: Any = None) -> None:
        self.cfg = cfg
        self.endpoint = endpoint                     # EndpointConfig（新方針・任意）
        self._secret = endpoint.api_key() if endpoint is not None else None
        self._sidecars: Set[str] = set()
        self.eval_hashes: Set[str] = set()
        if eval_hashes_path or cfg.eval_hashes_path:
            from helper_resolver import load_eval_hashes       # 共用ローダ
            self.eval_hashes = set(load_eval_hashes(
                eval_hashes_path or cfg.eval_hashes_path))

    # -- 行の構築 -------------------------------------------------------
    def row_from_outcome(self, outcome: Mapping[str, Any], *,
                         seed: Optional[int] = None, effective_seed: Optional[int] = None,
                         mode_final: Optional[str] = None, ok: Optional[bool] = None,
                         code_sha: Optional[str] = None, perf: Optional[Dict[str, Any]] = None,
                         unknown_bucket: Optional[str] = None,
                         unknown_label: Optional[str] = None,
                         tools_invoked: Sequence[str] = (),
                         audit_warnings: Sequence[str] = (),
                         saved_to_feedback: bool = False) -> Dict[str, Any]:
        """LLD §6.2 の固定スキーマ1行（必須全項目を必ず埋める）。

        `unknown_bucket` 省略時は `eval_set` から自動判定（unknown 系のみ main12/ref3）。
        """
        cfg = self.cfg
        vote = outcome.get('vote_info') or {}
        if unknown_bucket is None:
            unknown_bucket = unknown_bucket_of(cfg.eval_set)
        row: Dict[str, Any] = {
            'item_id': outcome.get('item_id'),
            'eval_set': cfg.eval_set,
            'eval_set_alias_from': cfg.eval_set_alias_from,
            'unknown_bucket': unknown_bucket,
            'config_hash': cfg.config_hash,
            'profile': cfg.profile,                  # ✅ 最終決裁 4: 刻印
            'overridden_keys': list(cfg.overridden_keys),
            'seed': cfg.seed if seed is None else seed,
            'effective_seed': effective_seed,
            'backend': cfg.backend,
            'engine': cfg.engine,
            'mode_requested': outcome.get('mode_requested', cfg.mode),
            'mode_final': mode_final or outcome.get('mode_final', cfg.mode),
            'task_format': cfg.task_format,
            'status': outcome.get('status'),
            'ok': (outcome.get('status') == 'SOLVED') if ok is None else bool(ok),
            'no_expects': bool(outcome.get('no_expects', False)),
            'budget_exhausted_during_search': bool(
                outcome.get('budget_exhausted_during_search', False)),
            'unknown_label': unknown_label,
            'strip_removed': bool(outcome.get('strip_removed', False)),
            'strip_used_fn_fallback': bool(outcome.get('strip_used_fn_fallback', False)),
            'cluster_diag': vote.get('why'),
            'vote_support': vote.get('support'),
            'budget': dict(outcome.get('budget') or {}),
            'tools_invoked': list(tools_invoked),
            'audit_warnings': list(audit_warnings) or list(outcome.get('warnings') or []),
            'supervisor_mode': cfg.supervisor_mode,
            'supervisor_intervened': bool(outcome.get('supervisor_intervened', False)),
            'perf': dict(perf or {'sec_item': 0.0, 'tok_s': 0.0, 'peak_ram_mb': 0.0}),
            'code_sha': code_sha,
            'saved_to_feedback': bool(saved_to_feedback),
            # --- 新方針の endpoint メタ（origin と env 名のみ・API キー生値は出さない）---
            'endpoint': self.endpoint.origin() if self.endpoint is not None else None,
            'api_key_env': getattr(self.endpoint, 'api_key_env', None),
            'allow_remote_api': bool(getattr(self.endpoint, 'allow_remote_api', False)),
            # seed echo が無ければ「非対応」と断定せず注記する（None = 計測していない）
            'seed_echo': outcome.get('seed_echo'),
            'nondeterministic': outcome.get('nondeterministic'),
            # Section 1 観測: 生成メタ（欠落時は None/0/False・捏造しない）
            'finish_reason': outcome.get('finish_reason'),
            'truncated': bool(outcome.get('truncated', False)),
            'continued_rounds': int(outcome.get('continued_rounds') or 0),
            'n_ctx_budget_clipped': bool(outcome.get('n_ctx_budget_clipped', False)),
        }
        for k in TRACE_FIELDS:                        # 固定スキーマの欠落を即検出
            if k not in row:
                raise ConfigError(f'trace row missing required field {k!r}')
        return row

    def write_trace(self, row: Mapping[str, Any]) -> Optional[str]:
        """1 問 1 行 JSONL（`cfg.trace_out`）。未指定なら書かない。"""
        if not self.cfg.trace_out:
            return None
        path = Path(self.cfg.trace_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        line = scrub_secrets(json.dumps(dict(row), ensure_ascii=False, sort_keys=True),
                             (self._secret,))
        with open(path, 'a', encoding='utf-8') as fh:
            fh.write(line + '\n')
        return str(path)

    def write_sidecar(self) -> Optional[str]:
        """Gate G3: `<config_hash>.resolved_config.json` を trace_out と同じ場所に 1 回だけ。

        `EndpointConfig` は 57 キーの**外側**なので `config_hash` には入れない
        （既存 hash / Step 1 テスト不変）。サイドカーには `endpoint`（`redacted()`・
        **API キー生値なし**）だけを追記する。
        """
        if not self.cfg.trace_out:
            return None
        if self.cfg.config_hash in self._sidecars:
            return None
        out_dir = Path(self.cfg.trace_out).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f'{self.cfg.config_hash}.resolved_config.json'
        doc = self.cfg.resolved_dict()
        if self.endpoint is not None:
            doc['endpoint'] = self.endpoint.redacted()
            # ④ modelCapabilities: 実効ケイパビリティ（3 層解決後）を刻印（config_hash 対象外）
            try:
                from .capabilities import resolve_capabilities
                model_name = getattr(self.endpoint, 'model', None)
                if model_name:
                    caps, cwarns = resolve_capabilities(str(model_name))
                    doc['capabilities_resolved'] = caps
                    doc['capabilities_warnings'] = list(cwarns)
            except Exception as e:      # 刻印失敗は黙殺せず警告として残す
                doc['capabilities_warnings'] = [f'capabilities_resolve_failed: {e!r}']
        path.write_text(scrub_secrets(
            json.dumps(doc, sort_keys=True, ensure_ascii=False, indent=2),
            (self._secret,)), encoding='utf-8')
        self._sidecars.add(self.cfg.config_hash)
        return str(path)

    def dump_feedback(self, row: Mapping[str, Any], *,
                      feedback_dir: Optional[str] = None) -> Optional[str]:
        """feedback ゲートを通過した行だけ対象ファイルへ（介入ありは assisted へ分離）。"""
        target = feedback_gate(row, self.eval_hashes)
        if target is None:
            return None
        base = feedback_dir or (
            str(Path(self.cfg.feedback_dump_path).parent)
            if self.cfg.feedback_dump_path else None)
        if base is None:
            return None
        path = Path(base) / target
        path.parent.mkdir(parents=True, exist_ok=True)
        line = scrub_secrets(json.dumps(dict(row), ensure_ascii=False, sort_keys=True),
                             (self._secret,))
        with open(path, 'a', encoding='utf-8') as fh:
            fh.write(line + '\n')
        return str(path)


def code_sha_of(code: str) -> str:
    """候補コードの SHA-256（eval_hashes 照合用・feedback_gate の入力）。"""
    return hashlib.sha256(str(code).encode('utf-8')).hexdigest()
