"""推論・評価用の共通ポストプロセス: Stage4 MoE が GEN/FIX 出力に前置する
<PLAN>...</PLAN> / <RATIONALE>...</RATIONALE> ブロックを除去する。

背景（2026-12-27 Stage4 実測）:
  Stage4 後のモデルはタスク条件付けが壊れ、GEN/FIX の出力先頭に思考ブロックを
  無条件に前置する。生成コード本体は正しく、検証器が全文を new Function に渡すため
  `SyntaxError: Unexpected token '<'` で全滅していた（comp .000 / fix .000）。
  失敗ログの再検証で、本 strip のみで comp .870 / rw_hold .980 / fix_seen .985 /
  fix_unseen .737 と Stage3 水準以上へ回復することを確認済み
  （v5/main_v2_output/strip_check/strip_report.json）。

使い方（評価側）:
    from strip_leading_thought_tags import strip_leading_thought_tags
    text = strip_leading_thought_tags(raw_text, task='GEN')   # task: GEN/FIX/PSEUDO/PLAN/FIXR/''

用意している関数:
    strip_leading_thought_tags(text, task=None) -> str
        先頭の <PLAN>..</PLAN> / <RATIONALE>..</RATIONALE> ブロックを除去した
        「コード本体」を返す。task が GEN/FIX/PSEUDO（または None）のときだけ
        除去する。PLAN / FIXR は「思考が本体」なので触らない（触っても no-op）。
    strip_leading_thought_tags_ex(text, task=None) -> (text, removed: bool)
    has_thought_tags(text) -> bool
"""
from __future__ import annotations

import re

THOUGHT_TAGS = ('PLAN', 'RATIONALE')
_OPEN = re.compile(r'^\s*<(PLAN|RATIONALE)>')
_CLOSE = re.compile(r'</(?:PLAN|RATIONALE)>\s*')
_FUNC = re.compile(r'(?:async\s+)?function\s')
_TAG_PRESENT = re.compile(r'</?(?:PLAN|RATIONALE)>|<EOS>')

#: strip を適用してよいタスク（コードが期待されるタスク）
STRIP_TASKS = ('GEN', 'FIX', 'PSEUDO')


def has_thought_tags(text: str) -> bool:
    """思考タグ（<PLAN> / <RATIONALE>）または <EOS> が残っているか。"""
    return bool(_TAG_PRESENT.search(text or ''))


def strip_leading_thought_tags_ex(text: str, task: str | None = None):
    """戻り値 (stripped_text, removed)。

    * `task` が GEN / FIX / PSEUDO または None → 先頭の思考ブロックを除去。
    * `task` が PLAN / FIXR → 思考が本体なので何もしない（'Code 部は利用側で split 済み'）。
    * 先頭が <PLAN> / <RATIONALE> で始まらない → そのまま返す（removed=False）。
    * 閉じタグ欠落 → 最初の `function` / `async function` 以降をコードとみなす。
    """
    src = (text or '').strip()
    if not src:
        return src, False
    if task and task.upper() not in STRIP_TASKS:
        return src, False
    if not _OPEN.match(src):
        return src, False

    m = _CLOSE.search(src)
    if m:
        return src[m.end():].strip(), True

    # 閉じタグ欠落: コード開始位置を推定
    m2 = _FUNC.search(src)
    if m2:
        return src[m2.start():].strip(), True
    return src, False


def strip_leading_thought_tags(text: str, task: str | None = None) -> str:
    """先頭の <PLAN>..</PLAN> / <RATIONALE>..</RATIONALE> ブロックを除去した本文を返す。"""
    return strip_leading_thought_tags_ex(text, task=task)[0]


# --- 自己テスト: `python strip_leading_thought_tags.py` ---
if __name__ == '__main__':
    cases = [
        ('<PLAN>1. x*2. 2. sum.</PLAN> function f(a){return a;}', 'GEN',
         'function f(a){return a;}', True),
        ('<RATIONALE>the reduce call is missing its initial value.</RATIONALE> function g(){return 1;}', 'FIX',
         'function g(){return 1;}', True),
        ('<PLAN>1. a. 2. b. function h(){return 2;}', 'GEN', 'function h(){return 2;}', True),
        ('function k(){return 3;}', 'GEN', 'function k(){return 3;}', False),
        ('   function m(){return 4;}  ', 'GEN', 'function m(){return 4;}', False),
        ('1. path.from(s). 2. len.</PLAN> function n(){return 5;}', 'PLAN',
         '1. path.from(s). 2. len.</PLAN> function n(){return 5;}', False),
        ('<PLAN>1. a.</PLAN> function p(){return 6;}', 'PLAN',
         '<PLAN>1. a.</PLAN> function p(){return 6;}', False),
        ('', 'GEN', '', False),
        ('<PLAN>残骸のみ、コードなし', 'GEN', '<PLAN>残骸のみ、コードなし', False),
    ]
    bad = 0
    for src, task, want, want_removed in cases:
        got, removed = strip_leading_thought_tags_ex(src, task=task)
        ok = (got == want and removed == want_removed)
        bad += (not ok)
        print(('OK  ' if ok else 'FAIL'), repr(src[:40]), '->', repr(got[:40]), 'removed=', removed)
    print('self-test', 'ALL OK' if bad == 0 else f'{bad} FAILED')
