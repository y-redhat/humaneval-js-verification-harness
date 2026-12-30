# v3/next_modules/web_rag.py — Web RAG 圧縮スキーマ＋ローカルキャッシュ＋eval_hashes 除外（Step 2）
# LLD §5.3（Web RAG 圧縮スキーマ・キャッシュ保存時の eval_hashes 不一致必須検証）・
# §2.4-6（use_web=True は eval_hashes_path 必須）・§7（v1 はローカルキャッシュ/モックのみ）と 1 対 1。
# 方針: 標準ライブラリのみ。**v1 は実 Web 通信を一切しない**（外部プロバイダ注入時のみ拡張可）。
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:                      # harness.config はパッケージ import 前提
    sys.path.insert(0, str(HERE))

from harness.config import ConfigError             # noqa: E402

__all__ = [
    'JS_EXAMPLE_MAX_LINES', 'SPEC_LINES_WARN', 'WEB_ENTRY_KEYS', 'WebRagError',
    'WebCacheBlocked', 'load_eval_hashes', 'compress_page',
    'compress_page_with_warnings', 'page_warnings', 'legacy_compress',
    'entry_content_hash', 'save_cache_entry', 'load_cache', 'MockWebProvider',
]

# LLD §5.3: {"name","sig","spec","js_example","source_url","fetched_at","verified"}
# 注: 旧仕様の `js_example`<=15行 / `spec`<=2行 の**切り捨ては撤廃**した。
#     本定数は「長大とみなす閾値（警告用）」であり上限ではない（Section 2）。
JS_EXAMPLE_MAX_LINES = 15
SPEC_LINES_WARN = 2
WEB_ENTRY_KEYS: Tuple[str, ...] = (
    'name', 'sig', 'spec', 'js_example', 'source_url', 'fetched_at', 'verified',
)


class WebRagError(ConfigError):
    """圧縮スキーマ違反（fail-closed: 部分的保存・黙殺禁止）。"""


class WebCacheBlocked(WebRagError):
    """キャッシュ保存が eval_hashes（1,616 件）と一致 = 評価データ由来と判定して拒否。"""


# eval_hashes 共用ローダ（**単一定義は helper_resolver.load_eval_hashes**・本ファイルは import 先）
from helper_resolver import load_eval_hashes  # noqa: E402  (next_modules 相互 import)


def page_warnings(page: Mapping[str, Any]) -> Dict[str, Any]:
    """長大時の**警告フラグ**（切り捨てはしない）。

    7 キーの ``entry`` には混ぜない（``entry_content_hash`` の canonical 集合を
    ``WEB_ENTRY_KEYS`` から変えないため）。呼び出し側のログ／telemetry に載せる。
    """
    spec_n = len(str(page.get('spec') or '').splitlines())
    js_n = len(str(page.get('js_example') or '').splitlines())
    return {'spec_lines': spec_n, 'js_example_lines': js_n,
            'long_content': bool(spec_n > SPEC_LINES_WARN or js_n > JS_EXAMPLE_MAX_LINES),
            'truncated': False}


def compress_page(page: Mapping[str, Any]) -> Dict[str, Any]:
    """ページを圧縮スキーマへ正規化する（**全文保持・切り捨てなし**）。

    - 必須 7 キーのみ保持（余剰キー = フルテキスト等は破棄）。
    - `js_example` / `spec` は**全行を保持**する（旧: 15 行 / 2 行上限で破棄していた）。
      長大時の警告は :func:`page_warnings` を参照（``truncated`` は常に False）。
    """
    missing = [k for k in WEB_ENTRY_KEYS if k not in page]
    if missing:
        raise WebRagError(f'web page missing keys: {", ".join(missing)}')
    spec_lines = str(page['spec']).splitlines()          # 全行（旧 [:2] 撤廃）
    js_lines = str(page['js_example']).splitlines()      # 全行（旧 [:JS_EXAMPLE_MAX_LINES] 撤廃）
    entry = {
        'name': str(page['name']),
        'sig': str(page['sig']),
        'spec': '\n'.join(spec_lines),
        'js_example': '\n'.join(js_lines),
        'source_url': str(page['source_url']),
        'fetched_at': str(page['fetched_at']),
        'verified': bool(page['verified']),
    }
    for k, v in entry.items():
        if not isinstance(v, (str, bool)):
            raise WebRagError(f'web entry field {k} has wrong type: {type(v).__name__}')
    return entry


def compress_page_with_warnings(page: Mapping[str, Any]
                                ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """``(entry, warnings)``。entry は 7 キーのまま、警告は別に返す。"""
    return compress_page(page), page_warnings(page)


def legacy_compress(page: Mapping[str, Any]) -> Dict[str, Any]:
    """**旧仕様**（spec 2 行 / js_example 15 行に切り捨てた形）を再現する。

    eval_hashes（1,616 件）は旧圧縮フォームで計算されているため、全量保持に変えても
    リーク遮断が弱まらないように、保存時に新旧両フォームのハッシュを照合する。
    """
    spec_lines = str(page['spec']).splitlines()[:SPEC_LINES_WARN]
    js_lines = str(page['js_example']).splitlines()[:JS_EXAMPLE_MAX_LINES]
    return {'name': str(page['name']), 'sig': str(page['sig']),
            'spec': '\n'.join(spec_lines), 'js_example': '\n'.join(js_lines),
            'source_url': str(page['source_url']),
            'fetched_at': str(page['fetched_at']),
            'verified': bool(page['verified'])}


def entry_content_hash(entry: Mapping[str, Any]) -> str:
    """エントリ内容の SHA-256（eval_hashes 照合用・canonical JSON バイト）。"""
    blob = json.dumps({k: entry[k] for k in WEB_ENTRY_KEYS},
                      sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


def save_cache_entry(cache_path: str, entry: Mapping[str, Any],
                     eval_hashes: Optional[Iterable[str]] = None) -> str:
    """キャッシュへ 1 エントリを保存する（Gate G2/G3: eval_hashes 一致なら書込拒否）。

    LLD §5.3: キャッシュ保存時は **eval_hashes（1,616 件）不一致を必須検証**。
    一致 = 期待値・正解コード由来とみなし ``WebCacheBlocked``（部分書き込みしない）。
    """
    # 常に正規化する（旧: 7 キー完全一致時は compress_page を素通し＝型検査をバイパスしていた）
    norm = compress_page(entry)
    if eval_hashes is not None:
        eh = frozenset(eval_hashes)
        # 全量保持に変えてもリーク遮断が弱まらないよう、**新旧両フォーム**で照合する。
        # 旧フォーム = eval_hashes が計算された「2行/15行に圧縮した形」。
        if entry_content_hash(norm) in eh or entry_content_hash(legacy_compress(entry)) in eh:
            raise WebCacheBlocked(
                'cache write refused: content matches eval_hashes (eval-derived data)')
    cache = load_cache(cache_path)
    cache[norm['source_url']] = norm
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(cache_path) + '.tmp')
    tmp.write_text(json.dumps(cache, sort_keys=True, ensure_ascii=False, indent=2),
                   encoding='utf-8')
    tmp.replace(cache_path)                        # 原子的書換（部分保存しない）
    return cache_path


def load_cache(cache_path: str) -> Dict[str, Dict[str, Any]]:
    """ローカルキャッシュを読む（不在 = 空。壊れている = ConfigError）。"""
    p = Path(cache_path)
    if not p.exists():
        return {}
    try:
        doc = json.loads(p.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise WebRagError(f'web cache corrupt: {cache_path!r} ({exc})')
    if not isinstance(doc, dict):
        raise WebRagError(f'web cache must be an object: {cache_path!r}')
    return doc


@dataclass
class MockWebProvider:
    """WebProviderPort の v1 実装: ローカルキャッシュのみ・**実通信ゼロ**。

    キャッシュ未命中は ``{'ok': False, 'error': 'not_cached'}`` を返す（フェッチしない）。
    外部プロバイダ（実 HTTP）を注入する経路は将来のプラグイン分離（v1 では未接続）。
    """

    cache_path: str
    eval_hashes: frozenset = frozenset()

    def fetch(self, url: str) -> Dict[str, Any]:
        entry = load_cache(self.cache_path).get(url)
        if entry is None:
            return {'ok': False, 'error': 'not_cached'}     # v1: オフライン・再試行なし
        return {'ok': True, 'entry': dict(entry)}

    def store(self, page: Mapping[str, Any]) -> str:
        """圧縮＋除外ガードを経てキャッシュへ（save_cache_entry と同一ゲート）。"""
        return save_cache_entry(self.cache_path, page, self.eval_hashes)
