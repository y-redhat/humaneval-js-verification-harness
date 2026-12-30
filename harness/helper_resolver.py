# v3/next_modules/helper_resolver.py — helper_alias_dict ロード時 fail-closed 検証＋5 段階解決（Step 2）
# LLD §5.3（エイリアス辞書ルール）・§2.4（fail-fast）＋ HELPER_ALIAS_SPEC.md §4（実行時5段階）と 1 対 1。
# 決裁 4（2026-12-27）: jsonschema 外部依存を追加せず、標準ライブラリのみの構造バリデータを
#   本ファイルに組み込む。schema は helper_alias_dict.schema.json（Draft 2020-12・提示どおり）。
# fail-closed: 未解決・複数候補・遮断命中はすべて「解決しない」。サイレント変換禁止。
from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
if str(HERE) not in sys.path:                      # harness.config はパッケージ import前提
    sys.path.insert(0, str(HERE))

from harness.config import ConfigError             # noqa: E402

__all__ = [
    'ResolverError', 'ResolveResult',
    'UNKNOWN_HOLDOUT_12', 'HOLD3_TARGETS', 'SSOT_HOLDOUT_15',
    'JS_BUILTINS', 'RUNTIME_HELPERS',
    'validate_structure', 'load_eval_hashes',
    'camel_to_snake', 'HelperAliasDict',
]

DEFAULT_SCHEMA_PATH = HERE / 'helper_alias_dict.schema.json'
DEFAULT_CATALOG_PATH = V3 / 'catalog.json'

# --------------------------------------------------------------- SSOT（holdout 15 tid）
# build_patterns.py:9-10 の UNKNOWN_HOLDOUT 12 件（実測）＋ hold3 3 件 = 15。
UNKNOWN_HOLDOUT_12: Tuple[str, ...] = (
    'chunk_array', 'count_char', 'gcd', 'pick_keys', 'is_sorted', 'parse_csv',
    'sort_by_length', 'average', 'max_squares', 'avg_pos', 'vowels_joined', 'sum_to_n_sq',
)
HOLD3_TARGETS: Tuple[str, ...] = ('sha256_hex', 'get_query_param', 'buffer_to_hex')
SSOT_HOLDOUT_15: Tuple[str, ...] = UNKNOWN_HOLDOUT_12 + HOLD3_TARGETS

# 正本（stage 5 の一意存在検査）
JS_BUILTINS: Tuple[str, ...] = (
    'parseInt', 'parseFloat', 'isNaN', 'isFinite', 'encodeURIComponent', 'decodeURIComponent',
    'JSON', 'Math', 'Object', 'Array', 'String', 'Number', 'Boolean', 'Date', 'RegExp',
    'map', 'filter', 'reduce', 'forEach', 'includes', 'indexOf', 'slice', 'splice',
    'sort', 'reverse', 'join', 'split', 'trim', 'padStart', 'padEnd', 'startsWith', 'endsWith',
)
RUNTIME_HELPERS: Tuple[str, ...] = ()              # v1: 既存ランタイム helper は未登録


class ResolverError(ConfigError):
    """helper_alias_dict のロード時 fail-closed 違反（ConfigError の派生＝起動即停止）。"""


@dataclass(frozen=True)
class ResolveResult:
    """実行時5段階の結果（`resolved=False` は変換しない＝fail-closed）。"""

    resolved: bool
    target: Optional[str]
    stage: str      # blocked_raw / canonical / generic / blocked_transform / allowlist_miss / no_rule / ok
    reason: str


# --------------------------------------------------------------- stdlib 構造バリデータ
# Draft 2020-12 のうち本スキーマが使う断片のみを実装（jsonschema 外部依存なし・決裁 4）。
# 対応キーワード: type / const / enum / pattern / minLength / maxLength / minimum /
#                minItems / uniqueItems / required / additionalProperties(false) / properties / items
def _type_ok(value: Any, t: str) -> bool:
    if t == 'object':
        return isinstance(value, dict)
    if t == 'array':
        return isinstance(value, list)
    if t == 'string':
        return isinstance(value, str)
    if t == 'integer':
        return isinstance(value, int) and not isinstance(value, bool)
    if t == 'number':
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == 'boolean':
        return isinstance(value, bool)
    if t == 'null':
        return value is None
    return True


def validate_structure(doc: Any, schema: Mapping[str, Any], path: str = '$') -> List[str]:
    """スキーマ準拠検査。違反リストを返す（空 = VALID）。"""
    errs: List[str] = []
    if 'const' in schema and doc != schema['const']:
        errs.append(f'{path}: const {schema["const"]!r} != {doc!r}')
    if 'enum' in schema and doc not in schema['enum']:
        errs.append(f'{path}: {doc!r} not in enum {schema["enum"]}')
    if 'type' in schema:
        ts = schema['type'] if isinstance(schema['type'], list) else [schema['type']]
        if not any(_type_ok(doc, t) for t in ts):
            errs.append(f'{path}: type {ts} mismatch for {doc!r}')
            return errs
    if isinstance(doc, str):
        if 'pattern' in schema and not re.search(schema['pattern'], doc):
            errs.append(f'{path}: {doc!r} does not match {schema["pattern"]!r}')
        if 'minLength' in schema and len(doc) < schema['minLength']:
            errs.append(f'{path}: minLength {schema["minLength"]} > {len(doc)}')
        if 'maxLength' in schema and len(doc) > schema['maxLength']:
            errs.append(f'{path}: maxLength {schema["maxLength"]} < {len(doc)}')
    if isinstance(doc, int) and not isinstance(doc, bool):
        if 'minimum' in schema and doc < schema['minimum']:
            errs.append(f'{path}: minimum {schema["minimum"]} > {doc}')
    if isinstance(doc, list):
        if 'minItems' in schema and len(doc) < schema['minItems']:
            errs.append(f'{path}: minItems {schema["minItems"]} > {len(doc)}')
        if schema.get('uniqueItems'):
            seen = [json.dumps(x, sort_keys=True, ensure_ascii=False) for x in doc]
            if len(seen) != len(set(seen)):
                errs.append(f'{path}: uniqueItems violated')
        if 'items' in schema:
            for i, x in enumerate(doc):
                errs.extend(validate_structure(x, schema['items'], f'{path}[{i}]'))
    if isinstance(doc, dict):
        props = schema.get('properties', {})
        for r in schema.get('required', []):
            if r not in doc:
                errs.append(f'{path}: missing required {r!r}')
        if schema.get('additionalProperties') is False:
            for k in doc:
                if k not in props:
                    errs.append(f'{path}: additionalProperties forbidden: {k!r}')
        for k, v in doc.items():
            if k in props:
                errs.extend(validate_structure(v, props[k], f'{path}.{k}'))
    return errs


# --------------------------------------------------------------- eval_hashes 共用ローダ
def load_eval_hashes(path: str) -> frozenset:
    """`eval_hashes`（1,616 件）ファイルを読む。JSON list / {"hashes":[...]} / JSONL に対応。

    読めなければ ConfigError（LLD §2.4-6: feedback / Web キャッシュ保存時は必須）。
    """
    try:
        raw = Path(path).read_text(encoding='utf-8')
    except OSError as exc:
        raise ConfigError(f'eval_hashes_path not readable: {path!r} ({exc})')
    hashes: List[str] = []
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError:
        doc = None
    if isinstance(doc, list):
        hashes = [str(x) for x in doc]
    elif isinstance(doc, dict) and isinstance(doc.get('hashes'), list):
        hashes = [str(x) for x in doc['hashes']]
    else:                                          # JSONL フォールバック
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            hashes.append(str(obj.get('hash', obj)) if isinstance(obj, dict) else str(obj))
    if not hashes:
        raise ConfigError(f'eval_hashes empty or unparsable: {path!r}')
    return frozenset(hashes)


# --------------------------------------------------------------- camelCase -> snake_case
_CAMEL_RE = re.compile(r'(?<!^)(?=[A-Z])')


def camel_to_snake(symbol: str) -> str:
    """汎用規則 case_camel_to_snake（`sha256Hex` -> `sha256_hex` / `pickKeys` -> `pick_keys`）。

    この変換だけでは holdout 完全一致に掛からない生シンボル（`sha256` / `toHex` 等）が
    すり抜けるため、**変換後にも exclusions 照合を強制する**（決裁どおり fail-closed）。
    """
    return _CAMEL_RE.sub('_', symbol).lower()


# --------------------------------------------------------------- ロード時検証＋解決
class HelperAliasDict:
    """helper_alias_dict の検証済みビュー＋実行時 5 段階解決（HELPER_ALIAS_SPEC §4）。"""

    def __init__(self, doc: Dict[str, Any], catalog_ids: frozenset,
                 eval_hashes: Optional[frozenset] = None) -> None:
        self.doc = doc
        self.catalog_ids = catalog_ids
        self.eval_hashes = eval_hashes
        self.exclusions = doc['exclusions']
        self.leak_policy = doc['leak_policy']
        self.holdout_targets: Tuple[str, ...] = tuple(self.exclusions['holdout_targets'])
        self.ref3_targets: Tuple[str, ...] = tuple(self.exclusions['unknown_ref3_targets'])
        self._blocked_raw = {e['raw_symbol']: e for e in self.exclusions['blocked_raw_symbols']}
        self._canonical = {e['raw_symbol']: e for e in doc['canonical_mappings']}
        self._generic = [r for r in doc['generic_rules'] if r.get('enabled')]

    # -- ロード --------------------------------------------------------
    @classmethod
    def load(cls, dict_path: str,
             *,
             schema_path: str = str(DEFAULT_SCHEMA_PATH),
             catalog_path: str = str(DEFAULT_CATALOG_PATH),
             fact_sheet_path: Optional[str] = None,
             eval_hashes_path: Optional[str] = None) -> 'HelperAliasDict':
        """ロード時 fail-closed 検証（失敗はすべて ConfigError 派生 = ResolverError）。"""
        # 1. JSON 読込
        try:
            doc = json.loads(Path(dict_path).read_text(encoding='utf-8'))
        except OSError as exc:
            raise ResolverError(f'alias dict not readable: {dict_path!r} ({exc})')
        except json.JSONDecodeError as exc:
            raise ResolverError(f'alias dict not valid JSON: {dict_path!r} ({exc})')
        # 2. 標準ライブラリ構造検査（schema 準拠）
        try:
            schema = json.loads(Path(schema_path).read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            raise ResolverError(f'schema not readable: {schema_path!r} ({exc})')
        errs = validate_structure(doc, schema)
        if errs:
            raise ResolverError(
                'alias dict fails structural validation: ' + '; '.join(errs[:5]))
        # 3. `substring_keys` 等の誤爆フィールド混入 = 即拒否（blocked_fact_sheet_fields）
        # schema の additionalProperties:false で dict 本体の混入は既に拒否されるが、
        # exclusions 配下などに紛れ込んだ場合の二重ゲートとしても明示スキャンする。
        listed = set(doc.get('exclusions', {}).get('blocked_fact_sheet_fields', []))
        for field_name in sorted(listed | {'substring_keys'}):
            hits = _find_key(doc, field_name)
            if hits:
                raise ResolverError(
                    f'blocked fact sheet field {field_name!r} found at {hits[0]} '
                    '(substring/eval-derived fields must never enter the alias dict)')
        # 4. eval_hashes 照合（require_eval_hashes_check）
        eval_hashes: Optional[frozenset] = None
        status = doc['status']
        if eval_hashes_path:
            eval_hashes = load_eval_hashes(eval_hashes_path)
            expected = doc['leak_policy'].get('eval_hashes_count')
            if doc['leak_policy'].get('require_eval_hashes_check') and expected is not None:
                if len(eval_hashes) != expected:
                    raise ResolverError(
                        f'eval_hashes count mismatch: file has {len(eval_hashes)}, '
                        f'schema expects {expected}')
            _assert_no_eval_leak(doc, eval_hashes)
        elif status == 'active':
            raise ResolverError('eval_hashes_path is required for status="active"')
        # 5. holdout SSOT マージ（merge_ssot_holdout_at_load: 15 tid をロード時に強制統合）
        if doc['leak_policy'].get('merge_ssot_holdout_at_load'):
            merged = list(doc['exclusions']['holdout_targets'])
            for tid in SSOT_HOLDOUT_15:
                if tid not in merged:
                    merged.append(tid)
            doc['exclusions']['holdout_targets'] = merged
        # 6. catalog 実在検査（stage 5 の正本）
        catalog_ids = _load_catalog_ids(catalog_path)
        # 7. active 時: フル SHA-256 一致＋verified_against_source＋allowlist 実在
        if status == 'active':
            cls._validate_active(doc, catalog_ids, fact_sheet_path, eval_hashes)
        return cls(doc, catalog_ids, eval_hashes)

    @staticmethod
    def _validate_active(doc: Mapping[str, Any], catalog_ids: frozenset,
                         fact_sheet_path: Optional[str],
                         eval_hashes: Optional[frozenset]) -> None:
        fs = doc['source_fact_sheet']
        sha = fs.get('fact_sheet_sha256')
        if not isinstance(sha, str) or not re.fullmatch(r'[0-9a-f]{64}', sha):
            raise ResolverError(
                'status="active" requires source_fact_sheet.fact_sheet_sha256 (full 64-hex)')
        path = fact_sheet_path or fs.get('path')
        try:
            actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError as exc:
            raise ResolverError(f'fact sheet not readable for sha256 check: {path!r} ({exc})')
        if actual != sha:
            raise ResolverError(
                f'fact sheet sha256 mismatch: expected {sha}, got {actual} (v5 fact sheet changed)')
        for entry in doc['canonical_mappings']:
            if not entry.get('verified_against_source'):
                raise ResolverError(
                    f'active dict requires verified_against_source=true: {entry["raw_symbol"]!r}')
            if not _allowlist_hit(entry['canonical_target'], catalog_ids):
                raise ResolverError(
                    f'canonical target not in allowlist: {entry["canonical_target"]!r}')
        if eval_hashes is None:
            raise ResolverError('status="active" requires eval_hashes_path')

    # -- グローバル遮断（profile / eval_set・G2 前段） -------------------
    def blocked_reason(self, profile: str, eval_set: Optional[str]) -> Optional[str]:
        """丸ごと遮断の判定（G1/G2 と独立した辞書側 fail-closed）。"""
        if profile in self.leak_policy.get('blocked_in_profiles', []):
            return f'profile={profile} blocks alias_dict'
        if eval_set in self.leak_policy.get('blocked_in_eval_sets', []):
            return f'eval_set={eval_set} blocks alias_dict'
        return None

    # -- 実行時 5 段階（HELPER_ALIAS_SPEC §4） ---------------------------
    def resolve(self, raw_symbol: str, scope: str = 'prod_only') -> ResolveResult:
        # ① 生側 blocked_raw_symbols 一致 → 即遮断
        entry = self._blocked_raw.get(raw_symbol)
        if entry is not None:
            return ResolveResult(False, None, 'blocked_raw',
                                 f'blocked_raw_symbols[{entry["reason"]}]')
        # ② canonical_mappings 完全一致（scope 許可分のみ）
        cand = None
        canon = self._canonical.get(raw_symbol)
        if canon is not None and scope in canon.get('allowed_eval_scopes', []):
            cand = canon['canonical_target']
        # ③ enabled generic_rules（min_symbol_length / exclude_patterns 検査）
        if cand is None:
            cand = self._apply_generic(raw_symbol)
            if cand is None:
                return ResolveResult(False, None, 'no_rule',
                                     'no enabled generic rule matched')
        # ④ 変換後 candidate の holdout / ref3 即遮断（すり抜け防止の要）
        if cand in self.holdout_targets:
            return ResolveResult(False, None, 'blocked_transform',
                                 f'candidate {cand!r} in holdout_targets')
        if cand in self.ref3_targets:
            return ResolveResult(False, None, 'blocked_transform',
                                 f'candidate {cand!r} in unknown_ref3_targets')
        # ⑤ 正本（catalog / JS 標準 / runtime helper）に一意実在するときだけ解決
        hits = _allowlist_sources(cand, self.catalog_ids)
        if len(hits) != 1:
            return ResolveResult(False, None, 'allowlist_miss',
                                 f'candidate {cand!r} allowlist hits={hits}')
        return ResolveResult(True, cand, 'ok', f'via {hits[0]}')

    def _apply_generic(self, raw: str) -> Optional[str]:
        candidates: List[str] = []
        for rule in self._generic:
            if len(raw) < rule.get('min_symbol_length', 2):
                continue
            pats = rule.get('exclude_patterns') or []
            if any(re.search(p, raw) for p in pats):
                continue
            cand = _apply_rule(rule, raw)
            if cand and cand != raw:          # 変換が起きた候補だけを採る（no-op は不問）
                candidates.append(cand)
        uniq = list(dict.fromkeys(candidates))
        if len(uniq) != 1:
            # 0 候補 = no_rule / 2 候補以上 = require_unique_match 違反 → 解決しない
            return None
        return uniq[0]


# --------------------------------------------------------------- 補助関数
def _apply_rule(rule: Mapping[str, Any], raw: str) -> Optional[str]:
    rt = rule['rule_type']
    if rt == 'case_camel_to_snake':
        return camel_to_snake(raw)
    if rt == 'case_fold_lower':
        return raw.lower()
    if rt == 'strip_leading_underscore':
        return raw.lstrip('_')
    cfg = rule.get('pattern_config') or {}
    if rt == 'strip_safe_prefix':
        out = raw
        for p in cfg.get('prefixes', []):
            if out.startswith(p) and len(out) > len(p):
                out = out[len(p):]
        return out
    if rt == 'strip_safe_suffix':
        out = raw
        for s in cfg.get('suffixes', []):
            if out.endswith(s) and len(out) > len(s):
                out = out[:len(out) - len(s)]
        return out
    return None


def _find_key(node: Any, key: str, path: str = '$') -> List[str]:
    hits: List[str] = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key:
                hits.append(f'{path}.{k}')
            hits.extend(_find_key(v, key, f'{path}.{k}'))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            hits.extend(_find_key(v, key, f'{path}[{i}]'))
    return hits


def _assert_no_eval_leak(doc: Any, eval_hashes: frozenset, path: str = '$') -> None:
    """期待値・正解コードの混入検査: 文字列リーフが eval_hashes と一致していれば拒否。"""
    if isinstance(doc, str):
        if hashlib.sha256(doc.encode('utf-8')).hexdigest() in eval_hashes:
            raise ResolverError(f'eval hash leak: string at {path} matches eval_hashes')
    elif isinstance(doc, dict):
        for k, v in doc.items():
            _assert_no_eval_leak(v, eval_hashes, f'{path}.{k}')
    elif isinstance(doc, list):
        for i, v in enumerate(doc):
            _assert_no_eval_leak(v, eval_hashes, f'{path}[{i}]')


def _load_catalog_ids(catalog_path: str) -> frozenset:
    try:
        cat = json.loads(Path(catalog_path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return frozenset()                        # catalog 不在 = 正本空（解決不可側に倒す）
    if isinstance(cat, dict):
        return frozenset(str(k) for k in cat.keys())
    ids = set()
    for e in cat:
        if isinstance(e, dict):
            ids.add(str(e.get('id') or e.get('name') or e.get('primitive') or ''))
    return frozenset(ids)


def _allowlist_sources(target: str, catalog_ids: frozenset) -> List[str]:
    hits = []
    if target in catalog_ids:
        hits.append('catalog')
    if target in JS_BUILTINS:
        hits.append('js_builtin')
    if target in RUNTIME_HELPERS:
        hits.append('runtime_helper')
    return hits


def _allowlist_hit(target: str, catalog_ids: frozenset) -> bool:
    return len(_allowlist_sources(target, catalog_ids)) >= 1
