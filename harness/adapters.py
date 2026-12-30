# v3/next_modules/harness/adapters.py — Adapters 実装（モック＋実接続インターフェース）（Step 2）
# LLD §1/§3（core は注入インターフェース経由のみ外部へ触れる）・§4（D2 strip タスクゲート）・
# HARNESS_HLD §4（cap_fallback 1 義 = import 前 env PLANNER_CAP_DICT=off・実機訂正 2026-12-27）。
# 方針: 標準ライブラリのみ。**planner / torch / node を import・起動しない**（v1 はモック完結）。
#        実接続は RealConnection の契約を満たす注入時のみ（サブプロセス分離を推奨）。
# 新方針（2026-12-27 転換）: 主役 = `OpenAICompatAdapter`（任意のローカルモデル・urllib.request のみ）
#        ＋ `GenericAdapters`（汎用推論エンジン側アダプタ）＋ `JsRunnerVerifier`（汎用 VerifierPort）。
#        おまけ（既定 OFF）= `LegacyJsSolverAdapter`（旧 JS モデル・ToolRegistry/MCP 経由のみ）。
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .config import ConfigError, EndpointConfig
from .core import derive_seed
from .mechanisms import sampling
from .mechanisms.loops import inject_retry_gate
from .ports import BudgetTracker, RunState, ToolResult

__all__ = [
    'MockAdapters', 'RealConnection', 'STRIP_TASKS',
    'OUTPUT_PARSERS', 'apply_output_parser',
    'EndpointError', 'OpenAICompatAdapter', 'urllib_transport',
    'GenericAdapters', 'JsRunnerVerifier', 'LegacyJsSolverAdapter',
]

# D2 タスクゲート（INTEGRATION_SPEC §7a D2・LLD §4 POST_STRIP）: これらだけ思考除去対象
STRIP_TASKS: Tuple[str, ...] = ('GEN', 'FIX', 'PSEUDO')

# 閉じタグ（RealConnection.strip の used_fn_fallback 判定用・旧実装 _CLOSE と同一）
_TAG_CLOSE_RE = re.compile(r'</(?:PLAN|RATIONALE)>')


# ==================================================================== 実接続契約
class RealConnection:
    """実接続インターフェースの契約集（v1 では**接続しない**・単体テストはモック）。

    - **cap_fallback（✅ 実機訂正 2026-12-27）**: `planner.load_cap_dict('off')` は
      `'off'` をファイルパスとして解釈し `FileNotFoundError`（`planner.py:59-71`）。
      **正 = planner の import 前に env `PLANNER_CAP_DICT=off` を設定**（import 時
      `planner.py:94` の `load_cap_dict()` が読む）。既 import 済みプロセスでは
      env 設定＋**引数なし** `planner.load_cap_dict()` で call-time 有効化可
      （path 引数は絶対に渡さない）。planner import は torch/sentencepiece/tok.model
      読込の重い処理のため **v1 ハーネスは import しない**／実接続はサブプロセス分離推奨。
    - **cap_fallback=True** → wrapper 未実装のため `ConfigError("NotImplementedInV1")`
      （config.py で起動時に拒否済み・本クラスでも防衛的に拒否）。
    """

    CAP_ENV: Dict[str, str] = {'PLANNER_CAP_DICT': 'off'}

    @classmethod
    def planner_import_env(cls, cfg: Any) -> Dict[str, str]:
        """planner を import する**前に**子プロセスへ渡すべき env（v1 の 1 義の手段）。"""
        if bool(cfg.get('cap_fallback', False)):
            raise ConfigError(
                'NotImplementedInV1: cap_fallback=True (wrapper path); set env '
                'PLANNER_CAP_DICT=off before importing planner instead '
                "(load_cap_dict('off') raises FileNotFoundError)")
        return dict(cls.CAP_ENV)

    @staticmethod
    def strip(text: str, cfg: Any, strip_fn: Optional[Callable[..., Any]] = None
              ) -> Tuple[str, bool, bool]:
        """D2 タスクゲートつき strip（LLD §4 POST_STRIP・INTEGRATION_SPEC §7a D2）。

        戻り値は ``(stripped, removed, used_fn_fallback)``:

        - ``task`` が GEN/FIX/PSEUDO のときだけ除去関数を呼ぶ（PLAN/FIXR は思考が本体 = no-op）。
        - ``strip_fn`` 未注入（v1 モック）→ no-op（原文返し・推測補完しない）。
        - **3 番目 = ``used_fn_fallback``（LLD §4 の ``fallback_to_fn`` 経路が実際に使われたか）**。
          旧実装（`strip_leading_thought_tags_ex`）は ``(text, removed)`` の 2 要素しか返さないため、
          「**閉じタグが欠落していて**、かつ除去が起きた」＝ `function` 以降を採る fallback 経路に
          到達したときだけ ``True``（それ以外は ``False``）。3 番目に ``removed`` を流用しない。
        """
        task = str(cfg.get('task_format', 'GEN'))
        if task not in STRIP_TASKS or strip_fn is None:
            return text, False, False
        fallback_to_fn = bool(cfg.get('strip_fallback_to_fn', True))
        out = strip_fn(text, task=task, fallback_to_fn=fallback_to_fn)
        if isinstance(out, tuple):                # _ex 互換: (text, removed)
            stripped, removed = str(out[0]), bool(out[1])
        else:
            stripped, removed = str(out), str(out) != text
        # 閉じタグ欠落（</PLAN>|</RATIONALE> 無し）＋除去成功 = fallback 経路到達
        used_fn_fallback = bool(removed) and fallback_to_fn and not _TAG_CLOSE_RE.search(text)
        return stripped, removed, used_fn_fallback

    @staticmethod
    def runner_shim_of(cfg: Any) -> bool:
        """`runner_shim` を**明示的に**引き渡す（env 依存にしない = ✅ 決裁 runner_shim=True）。"""
        return bool(cfg.get('runner_shim', True))


# ==================================================================== モックアダプタ
class MockAdapters:
    """Adapters プロトコルのモック実装（Step 2: 機構レイヤを使って単体テストを完結させる）。

    挿入可能なコールバック: ``verifier(candidates, tests, ctx) -> (results, verdict)``。
    ``ctx`` には **`runner_shim` / `expects_strict` / `backend` を明示渡し**する
    （実接続時に env 依存で暗黙化させない）。
    """

    def __init__(self, *, route: str = 'gen', gen_counts: Optional[Sequence[int]] = None,
                 dict_branch: str = 'gen', plan_branch: str = 'gen',
                 verifier: Optional[Callable[..., Any]] = None,
                 verify_seq: Optional[Sequence[Tuple[list, str]]] = None,
                 two_axis_seq: Sequence[str] = ('record',), ref_target: str = 'vote',
                 sup_target: Optional[str] = None, sup_intervened: bool = False,
                 sup_warns: Sequence[str] = (), strip_fn: Optional[Callable[..., Any]] = None,
                 stage_idx: int = 0, tests: Sequence[Any] = (),
                 expects: Any = None) -> None:
        self.route_branch = route
        self.gen_counts = list(gen_counts) if gen_counts else [1]
        self.dict_branch = dict_branch
        self.plan_branch = plan_branch
        self.verifier = verifier
        self.verify_seq = list(verify_seq) if verify_seq else [
            ([{'ok': True, 'values': ['x']}], 'pass')]
        self.two_axis_seq = list(two_axis_seq) or ['record']
        self.ref_target = ref_target
        self.sup_target = sup_target
        self.sup_intervened = sup_intervened
        self.sup_warns = list(sup_warns)
        self.strip_fn = strip_fn
        self.stage_idx = stage_idx
        self.tests = list(tests)                    # RunRequest.tests（core は渡さない）
        self.expects = expects
        self.outcomes: List[dict] = []
        self.gen_seeds: List[int] = []
        self.verify_ctxs: List[dict] = []
        self.planner_calls = 0
        self._gen_calls = 0
        self._verify_calls = 0
        self._two_calls = 0

    def set_request(self, req: Any) -> None:
        """`HarnessEngine.run()` から呼ぶ（core の verify プロトコルは Step 1 と同一のまま）。"""
        self.tests = list(getattr(req, 'tests', ()) or ())
        self.expects = getattr(req, 'expects', None)

    # -- LLD §1 Adapters プロトコル -------------------------------------
    def normalize_input(self, spec: str, cfg: Any) -> str:
        return str(spec).strip()

    def route(self, text: str, cfg: Any) -> str:
        return self.route_branch

    def dict_lookup(self, text: str, cfg: Any, tools: Any) -> str:
        return self.dict_branch

    def plan(self, text: str, cfg: Any, tracker: BudgetTracker) -> str:
        self.planner_calls += 1
        return self.plan_branch

    def gen_count(self, state: RunState, cfg: Any, tracker: BudgetTracker) -> int:
        """mechanisms.sampling.n_for で決定（legacy = engine と同一のフラット 30）。"""
        k_sched = self.gen_counts[min(self._gen_calls, len(self.gen_counts) - 1)]
        self._gen_calls += 1
        mode = cfg.mode if cfg.mode in sampling.N_BY_MODE else 'DEEP'
        n = sampling.n_for(
            mode,
            schedule=cfg.budget_schedule,
            stage_idx=self.stage_idx,
            stage_consumed=0,
            total_consumed=tracker.samples_used,
            enforce_limits=cfg.enforce_limits,
            sample_limit=cfg.sample_limit,
        )
        return min(k_sched, n) if n > 0 else k_sched

    def generate_one(self, text: str, state: RunState, cfg: Any,
                     rng_seed: Optional[int]) -> Dict[str, Any]:
        self.gen_seeds.append(rng_seed)
        return {'code': f'cand{len(self.gen_seeds)}', 'rng_seed': rng_seed,
                'first_lp': -1.0, 'mean_lp': -1.0, 'min_lp': -1.0, 'n_tokens': 8}

    def strip(self, text: str, cfg: Any) -> Tuple[str, bool, bool]:
        return RealConnection.strip(text, cfg, self.strip_fn)

    def verify(self, state: RunState, cfg: Any, tracker: BudgetTracker
               ) -> Tuple[List[Dict[str, Any]], str]:
        ctx = {
            'runner_shim': RealConnection.runner_shim_of(cfg),   # 明示渡し（env 非依存）
            'expects_strict': bool(cfg.get('expects_strict', False)),
            'backend': cfg.backend,
        }
        self.verify_ctxs.append(ctx)
        if self.verifier is not None:
            results, verdict = self.verifier(list(state.candidates), list(self.tests), ctx)
            return [dict(r) for r in results], verdict
        results, verdict = self.verify_seq[
            min(self._verify_calls, len(self.verify_seq) - 1)]
        self._verify_calls += 1
        return [dict(r) for r in results], verdict

    def ref_resolve(self, state: RunState, cfg: Any, tracker: BudgetTracker) -> str:
        return self.ref_target

    def two_axis(self, state: RunState, cfg: Any, vote_info: Dict[str, Any]) -> str:
        target = self.two_axis_seq[min(self._two_calls, len(self.two_axis_seq) - 1)]
        self._two_calls += 1
        return target

    def supervise(self, state: RunState, cfg: Any, tracker: BudgetTracker
                  ) -> Tuple[Optional[str], bool, List[str]]:
        if not tracker.can_supervise():
            return None, False, []
        return self.sup_target, self.sup_intervened, list(self.sup_warns)

    def record(self, outcome: Dict[str, Any], cfg: Any) -> None:
        self.outcomes.append(dict(outcome))

    # -- 補助（テスト用） ------------------------------------------------
    def inject_retry_suggests(self, first_lp: float, cfg: Any) -> bool:
        """inject_retry 単一ゲートの先読み（mechanisms.loops を経由）。"""
        return inject_retry_gate(cfg, first_lp)


# ==================================================================== 出力パーサ（出力側のみ）
OUTPUT_PARSERS: Tuple[str, ...] = ('none', 'markdown_code', 'strip_thought', 'first_line')

_FENCE_RE = re.compile(r'```[A-Za-z0-9_+-]*\r?\n(.*?)```', re.S)
_LEAD_TAG_RE = re.compile(r'^\s*<(PLAN|RATIONALE|THINK|REASONING)>(.*?)</\1>\s*', re.S)


def apply_output_parser(text: str, parser: Optional[str] = 'none') -> str:
    """モデル**生成出力**にだけ適用する出力パーサ（config の `output_parser` 相当）。

    ⚠️ **入力プロンプトには絶対に流さない**: `core.POST_STRIP` が持つ `ctx['text']`（入力本文）や
    `RealConnection.strip` に入れると本文そのものが削られてしまう。適用点は
    ``GenericAdapters.generate_one`` / ``OpenAICompatAdapter._to_sample`` の**生成結果だけ**。
    """
    name = parser or 'none'
    if name not in OUTPUT_PARSERS:
        raise ConfigError(f'unknown output_parser {name!r} '
                          f'(valid: {", ".join(OUTPUT_PARSERS)})')
    if name == 'none':
        return text
    if name == 'markdown_code':
        blocks = _FENCE_RE.findall(text or '')
        return blocks[-1].strip('\n') if blocks else (text or '')
    if name == 'strip_thought':
        out = text or ''
        while True:
            m = _LEAD_TAG_RE.match(out)
            if not m:
                return out
            out = out[m.end():]              # 先頭の思考ブロックごと除去（残り本文を返す）
    # first_line
    for line in (text or '').splitlines():
        if line.strip():
            return line.strip()
    return ''


# ==================================================================== 実接続（OpenAI 互換）
class EndpointError(Exception):
    """OpenAI 互換 HTTP の失敗。メッセージは `_scrub()` 済み＝**API キーを含まない**。"""


def urllib_transport(url: str, payload: Mapping[str, Any], headers: Mapping[str, str],
                     timeout_s: float) -> Dict[str, Any]:
    """既定 transport: 標準ライブラリ `urllib.request` のみ（torch 不要・新方針の前提）。"""
    body = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(url, data=body, headers=dict(headers), method='POST')
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        raise EndpointError(f'HTTP {exc.code} from {url} ({exc.reason})')
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise EndpointError(f'cannot reach {url}: {exc}')
    try:
        doc = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EndpointError(f'non-JSON response from {url}: {exc}')
    if not isinstance(doc, dict):
        raise EndpointError(f'JSON response from {url} is not an object')
    return doc


class OpenAICompatAdapter:
    """OpenAI 互換 `/v1/chat/completions` クライアント（新方針の主役・`urllib.request` のみ）。

    契約:
    - 外部ホストは ``EndpointConfig.validate()`` で**構築時に**拒否
      （``allow_remote_api=True`` 明示時のみ。既定は localhost / 127.0.0.1 / ::1）。
    - API キーは ``api_key_env`` が指す**環境変数名**からだけ取得する。生値はログ・例外・
      ``resolved_config.json`` に出さない（出力は ``redacted()`` と `_scrub()` 経由のみ）。
    - サンプルは**直列**に送る（CPU 実測運用前提・並列非推奨＝基本 1 ワーカー）。
    - seed はリクエストに入れるが、サーバが echo を返さないこともある →
      ``seed_echo=False`` / ``nondeterministic=True`` を**注記**する
      （「サーバは seed 非対応」とは断定しない）。
    """

    def __init__(self, endpoint: EndpointConfig,
                 transport: Optional[Callable[..., Any]] = None,
                 env: Optional[Mapping[str, str]] = None,
                 output_parser: str = 'none') -> None:
        self.endpoint = endpoint.validate()            # 遠隔先はここで fail-fast
        self.transport = transport or urllib_transport
        self.env = dict(os.environ if env is None else env)
        if output_parser not in OUTPUT_PARSERS:
            raise ConfigError(f'unknown output_parser {output_parser!r} '
                              f'(valid: {", ".join(OUTPUT_PARSERS)})')
        self.output_parser = output_parser
        self.last_meta: Dict[str, Any] = {}

    # -- secrets（生値はここから外へ出さない） ---------------------------
    @property
    def api_key(self) -> Optional[str]:
        return self.endpoint.api_key(self.env)

    def _scrub(self, text: Any) -> str:
        out = str(text)
        key = self.api_key
        if key:
            out = out.replace(key, '***')
        return re.sub(r'Bearer\s+\S+', 'Bearer ***', out)

    @property
    def headers(self) -> Dict[str, str]:
        h = {'Content-Type': 'application/json', 'Accept': 'application/json'}
        key = self.api_key
        if key:
            h['Authorization'] = f'Bearer {key}'
        return h

    def redacted(self) -> Dict[str, Any]:
        """ログ / telemetry 用（`api_key_set` の bool のみ・生値なし）。"""
        return self.endpoint.redacted(self.env)

    # -- 決定シード（直列・C-1-2 / LLD §5.1） ---------------------------
    def seeds_for(self, item_id: str, n: int, *, seed: int = 42, seed_offset: int = 0,
                  stage_idx: int = 0, depth: int = 0) -> List[int]:
        """`core.derive_seed` を **sample_idx = 0..n-1 の順**で直列に並べたシード列。"""
        return [derive_seed(seed, seed_offset, item_id, stage_idx, i, depth)
                for i in range(int(n))]

    # -- chat completions ----------------------------------------------
    def chat(self, messages: Sequence[Mapping[str, Any]], *, temperature: float = 0.0,
             rng_seed: Optional[int] = None, max_tokens: Optional[int] = None
             ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            'messages': [dict(m) for m in messages],
            'temperature': float(temperature),
        }
        if self.endpoint.model:
            payload['model'] = self.endpoint.model
        if rng_seed is not None:
            payload['seed'] = int(rng_seed)
        mt = self.endpoint.max_tokens if max_tokens is None else max_tokens
        if mt:
            payload['max_tokens'] = int(mt)
        url = self.endpoint.url_for('/chat/completions')
        try:
            doc = self.transport(url, payload, self.headers, float(self.endpoint.timeout_s))
        except EndpointError as exc:
            raise EndpointError(self._scrub(str(exc))) from None
        except Exception as exc:                       # noqa: BLE001 — 例外も必ず scrub
            raise EndpointError(self._scrub(f'{type(exc).__name__}: {exc}')) from None
        if not isinstance(doc, dict):
            raise EndpointError(f'transport must return a dict, got {type(doc).__name__}')
        return doc

    def _to_sample(self, doc: Mapping[str, Any], rng_seed: Optional[int]) -> Dict[str, Any]:
        choices = doc.get('choices') or []
        text = ''
        if choices:
            ch = dict(choices[0] or {})
            msg = ch.get('message')
            msg = dict(msg) if isinstance(msg, Mapping) else {}
            text = str(msg.get('content') if msg.get('content') is not None
                       else (ch.get('text') or ''))
        usage = doc.get('usage')
        usage = dict(usage) if isinstance(usage, Mapping) else {}
        # A7: finish_reason を読む（旧: 一切読まない → length 切れが不可視だった）
        finish = ch.get('finish_reason') if choices else None
        truncated = bool(finish == 'length')
        # code_fence_closed: 生テキストの ``` が対で閉じているか（欠落でも本文は保持・観測のみ）
        n_fence = text.count('```')
        code_fence_closed = bool(n_fence >= 2 and n_fence % 2 == 0)
        code = apply_output_parser(text, self.output_parser)   # ← 出力側だけ（入力は触らない）
        echo = doc.get('seed')
        seed_echo = False
        if echo is not None and rng_seed is not None:
            try:
                seed_echo = int(echo) == int(rng_seed)
            except (TypeError, ValueError):
                seed_echo = False
        self.last_meta = {'seed_echo': seed_echo,
                          'nondeterministic': not seed_echo,
                          'finish_reason': finish,
                          'truncated': truncated,
                          'code_fence_closed': code_fence_closed,
                          'endpoint': self.endpoint.origin()}
        return {
            'code': code,
            'raw': text,
            'rng_seed': rng_seed,
            # logprobs を要求しないサーバでは取得不可 → None（0 等で捏造しない）
            'first_lp': None, 'mean_lp': None, 'min_lp': None,
            'n_tokens': int(usage.get('completion_tokens') or usage.get('total_tokens') or 0),
            'seed_echo': seed_echo,
            'nondeterministic': not seed_echo,   # echo が無い = 注記のみ（非対応とは断定しない）
            # 追加（後方互換: 既存キーは不変）。`truncated=True` は length 切れの観測。
            'finish_reason': finish,
            'truncated': truncated,
            'prompt_tokens': int(usage.get('prompt_tokens') or 0),
            # ``` が対で閉じているか（欠落でも本文は保持・観測のみ）
            'code_fence_closed': code_fence_closed,
        }

    def generate(self, prompt: str, *, rng_seed: Optional[int] = None,
                 temperature: float = 0.0, max_tokens: Optional[int] = None) -> Dict[str, Any]:
        """1 サンプル生成（直列）。"""
        messages = [{'role': 'user', 'content': str(prompt)}]
        doc = self.chat(messages, temperature=temperature, rng_seed=rng_seed,
                        max_tokens=max_tokens)
        return self._to_sample(doc, rng_seed)

    def generate_n(self, prompt: str, *, n: int = 1, item_id: str = 'item',
                   seed: int = 42, seed_offset: int = 0, stage_idx: int = 0,
                   depth: int = 0, temperature: float = 0.0,
                   greedy_anchor: bool = False,
                   max_tokens: Optional[int] = None) -> List[Dict[str, Any]]:
        """k 件を**直列**で生成（並列非推奨・基本 1 ワーカー運用が妥当）。"""
        seeds = self.seeds_for(item_id, n, seed=seed, seed_offset=seed_offset,
                               stage_idx=stage_idx, depth=depth)
        # greedy_anchor=True: slot 0 = T=0.0（アンカー）, slot 1..n-1 = temperature
        plan = sampling.sample_plan(n, temperature, greedy_anchor=greedy_anchor)
        out: List[Dict[str, Any]] = []
        for s, slot in zip(seeds, plan):
            sample = self.generate(prompt, rng_seed=s, temperature=slot['temperature'],
                                   max_tokens=max_tokens)
            sample['is_anchor'] = bool(slot['is_anchor'])
            out.append(sample)
        return out


# ==================================================================== 汎用アダプタ（新方針の主役）
class GenericAdapters(MockAdapters):
    """新方針の主役アダプタ: 任意のローカルモデル（OpenAI 互換）＋注入 ``VerifierPort``。

    - ``generator``: ``callable(prompt, *, rng_seed, temperature) -> str | Mapping``
      （``OpenAICompatAdapter.generate`` と互換・未注入ならモック相当）。
    - **出力パーサは生成結果にだけ適用**する（入力 prompt / ``RealConnection.strip`` には流さない）。
    - ``set_request(req)`` で ``tests`` / ``expects`` を受け、注入 verifier へ渡す
      （core の verify プロトコルは Step 1 と同一のまま）。
    """

    def __init__(self, *, generator: Optional[Callable[..., Any]] = None,
                 output_parser: str = 'none', **kw: Any) -> None:
        super().__init__(**kw)
        if output_parser not in OUTPUT_PARSERS:
            raise ConfigError(f'unknown output_parser {output_parser!r} '
                              f'(valid: {", ".join(OUTPUT_PARSERS)})')
        self.generator = generator
        self.output_parser = output_parser

    def generate_one(self, text: str, state: RunState, cfg: Any,
                     rng_seed: Optional[int]) -> Dict[str, Any]:
        if self.generator is None:
            return super().generate_one(text, state, cfg, rng_seed)   # gen_seeds は親が1回だけ
        self.gen_seeds.append(rng_seed)
        mode = cfg.mode if cfg.mode in sampling.N_BY_MODE else 'DEEP'
        temperature = sampling.temp_for(mode, temp_policy=cfg.temp_policy,
                                        budget_schedule=cfg.budget_schedule,
                                        stage_idx=self.stage_idx)
        out = self.generator(text, rng_seed=rng_seed, temperature=temperature)
        if isinstance(out, Mapping):
            row = dict(out)
            raw = str(row.get('code', ''))
        else:
            row, raw = {}, str(out)
        row['code'] = apply_output_parser(raw, self.output_parser)   # ← 出力側だけ
        row.setdefault('first_lp', None)
        row.setdefault('mean_lp', None)
        row.setdefault('min_lp', None)
        row.setdefault('n_tokens', 0)
        row.setdefault('is_anchor', False)      # generator が返した is_anchor を透過（既定 False）
        row['rng_seed'] = rng_seed
        return row


# ==================================================================== 汎用 VerifierPort
class JsRunnerVerifier:
    """汎用 ``VerifierPort``（LLD §3）: **注入した runner だけ**で検証する。

    v1 は runner を注入しない＝**実行しない**（subprocess / os.system / node 起動なし）。
    core の ``verify``（``__call__`` = ``(candidates, tests, ctx) -> (results, verdict)``）と
    MCP の ``harness_verify_js``（``verify_one(code, tests) -> dict``）が同じ実体を共有する。

    verdict: ``pass`` / ``fail`` / ``ref_error`` / ``no_expects``
    （``no_expects`` = tests が無い＝UNVERIFIED、LLD §3）。
    """

    NOT_INJECTED = ('verifier not injected (v1: no subprocess; inject a VerifierPort '
                    'to enable harness_verify_js)')

    def __init__(self, runner: Optional[Callable[..., Any]] = None,
                 *, expects_strict: bool = False) -> None:
        self.runner = runner
        self.expects_strict = bool(expects_strict)

    def verify_one(self, code: str, tests: Any = None) -> Dict[str, Any]:
        """1 個体の検証（MCP `harness_verify_js` の実体）。未注入なら実行しない。"""
        if self.runner is None:
            return {'ok': False, 'error': self.NOT_INJECTED}
        if tests is None:
            t: Any = {}
        elif isinstance(tests, Mapping):
            t = dict(tests)                      # MCP 経由: tests は dict
        else:
            t = list(tests)                      # core 経由: tests は系列のまま
        out = self.runner(str(code), t)
        if not isinstance(out, Mapping):
            raise ConfigError(f'verifier runner must return a mapping, got {type(out).__name__}')
        return dict(out)

    def __call__(self, candidates: Sequence[Any], tests: Sequence[Any],
                 ctx: Optional[Mapping[str, Any]] = None
                 ) -> Tuple[List[Dict[str, Any]], str]:
        if not tests and not (ctx or {}).get('expects'):
            return [], 'no_expects'
        results: List[Dict[str, Any]] = []
        for c in candidates:
            code = c.get('code') if isinstance(c, Mapping) else str(c)
            results.append(self.verify_one(code, tests))
        if not results:
            return [], 'no_expects'
        if any(bool(r.get('ok')) for r in results):
            return results, 'pass'
        if all('ReferenceError' in str(r.get('error') or '') for r in results):
            return results, 'ref_error'
        return results, 'fail'


# ==================================================================== おまけ: 旧 JS モデル
class LegacyJsSolverAdapter:
    """旧超小型 JS モデル＋旧 JS 推論エンジン（新方針のおまけ・**既定 OFF**）。

    - **Python 側 ToolRegistry / MCP ツール ``legacy_js_solve`` 経由でだけ**呼ぶ。
      ``Adapters`` プロトコルを実装しない＝**メインモデルへ tool_calls JSON を強制しない**。
    - **非 JS タスクはスキップ**（呼び出し自体をしない）。
    - **env 契約**: planner を import する**前に** ``PLANNER_CAP_DICT=off``
      （`planner.load_cap_dict('off')` は `'off'` をパスとして解釈し `FileNotFoundError`）。
      v1 は planner を import しない（サブプロセス分離前提＝子プロセス env に渡す）。
    - env ``mcp_locked_nokb=1`` のときは遮断（no-KB 評価では追加モデル経路も閉じる）。
    """

    ENABLE_ENV = 'LEGACY_JS_SOLVE'                 # '1'/'true'/'on' で ON（既定 = OFF）
    LOCK_ENV = 'mcp_locked_nokb'
    CAP_ENV: Dict[str, str] = {'PLANNER_CAP_DICT': 'off'}   # RealConnection.CAP_ENV と同一
    JS_HINTS = ('javascript', 'ecmascript', 'node.js', 'nodejs', '.js',
                'console.log', 'function(', '=>', 'const ', 'let ', 'var ')
    _JS_RE = re.compile(r'\bjavascript\b|\becmascript\b|\bnode\.?js\b|\bjs\b|\.js\b|'
                        r'=>|console\.(?:log|error)|\bfunction\s*\(|\bconst\b|\blet\b|\bvar\b',
                        re.I)

    def __init__(self, solver: Optional[Callable[..., Any]] = None,
                 env: Optional[Mapping[str, str]] = None,
                 enabled: Optional[bool] = None) -> None:
        self.solver = solver
        self.env = dict(os.environ if env is None else env)
        self.enabled = (self._truthy(self.env.get(self.ENABLE_ENV))
                        if enabled is None else bool(enabled))

    @staticmethod
    def _truthy(v: Any) -> bool:
        return str(v or '').strip().lower() in ('1', 'true', 'on', 'yes')

    # -- 契約 -----------------------------------------------------------
    @property
    def locked(self) -> bool:
        return str(self.env.get(self.LOCK_ENV, '0')) == '1'

    def solver_env(self) -> Dict[str, str]:
        """子プロセスへ渡す env（**import 前**に `PLANNER_CAP_DICT=off` が入っている保証）。"""
        out = dict(self.env)
        out.update(self.CAP_ENV)
        return out

    @classmethod
    def is_js_task(cls, spec: Any, lang: Any = None) -> bool:
        """JS タスク判定。`lang` が明示されていればそれに従う（非 JS はスキップ）。"""
        if lang:
            return str(lang).strip().lower().split('-')[0] in ('js', 'javascript', 'node')
        return bool(cls._JS_RE.search(str(spec or '')))

    # -- 実行 -----------------------------------------------------------
    def solve(self, spec: Any, *, cfg: Any = None, lang: Any = None) -> Dict[str, Any]:
        if self.locked:
            return {'ok': False, 'error':
                    f'legacy_js_solve blocked by env {self.LOCK_ENV}=1 (no-KB lock)'}
        if not self.enabled:
            return {'ok': False, 'error':
                    f'legacy_js_solve disabled (default OFF; set env {self.ENABLE_ENV}=1 '
                    'or construct with enabled=True)'}
        if not self.is_js_task(spec, lang):
            return {'ok': False, 'skipped': True, 'reason': 'non_js_task',
                    'error': 'not a JS task (legacy_js_solve skips non-JS specs)'}
        if self.solver is None:
            return {'ok': False, 'error': 'legacy solver not injected '
                                          '(moe_stage4/planner path is optional)'}
        env = self.solver_env()
        if env.get('PLANNER_CAP_DICT') != 'off':        # 防衛: 契約が壊れていたら即停止
            raise ConfigError('PLANNER_CAP_DICT=off must be set BEFORE importing planner')
        out = self.solver(str(spec), env=env, cfg=cfg)
        if not isinstance(out, Mapping):
            raise ConfigError(f'legacy solver must return a mapping, got {type(out).__name__}')
        return dict(out)

    def invoke(self, args: Mapping[str, Any], ctx: Mapping[str, Any]) -> ToolResult:
        """ToolRegistry 呼び出し口（leak 判定は registry 側が先に走る）。"""
        d = self.solve(args.get('spec', ''), cfg=args.get('cfg') or ctx.get('cfg'),
                       lang=args.get('lang'))
        return ToolResult(ok=bool(d.get('ok')), data=dict(d),
                          error=None if d.get('ok') else str(d.get('error') or d.get('reason')))
