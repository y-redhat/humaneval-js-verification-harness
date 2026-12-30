"""Phase 2（事後採点・独立プロセス） — 隠しテストで全候補を採点する。

これが隠しテストを読む唯一のスクリプト。Phase 1 とは別プロセス・別引数で実行する。
  - 入力: phase1 の生 JSONL（--phase1）、tests_hidden_full161.jsonl（--hidden）
  - 採点: 隠しテストから (call, expected) を judge_extract.js で抽出し、
          diag/runner.js（読取専用）で実行 → PASS / SyntaxError / ReferenceError /
          TypeError / AssertionFail / Timeout / Other
  - 出力: phase2_scores_<tag>_seed<S>.jsonl
"""
from __future__ import annotations
import argparse, json, re, subprocess, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER = HERE / 'diag_runner.js'          # diag/runner.js のコピー（読取専用で利用）
JUDGE_EXTRACT = HERE / 'judge_extract.js'


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def hidden_calls(task_id, fn_name, tests_text):
    """隠しテストから (calls, expects, warning) を抽出。

    抽出に失敗しても**黙って空で返さず** warning を返す（Section 2: 切り捨ての非破壊化）。
    """
    stub = f"function {fn_name}(){{}}"
    inp = json.dumps({'code': stub, 'fn': fn_name, 'tests': tests_text}, ensure_ascii=False)
    p = subprocess.run(['node', str(JUDGE_EXTRACT)], input=inp, capture_output=True,
                       text=True, timeout=120, encoding='utf-8')
    if p.returncode != 0:
        return [], [], (f'judge_extract_failed: {task_id} rc={p.returncode} '
                        f'stderr={(p.stderr or "")[:500]}')
    try:
        d = json.loads(p.stdout)
    except Exception as e:
        return [], [], f'judge_extract_bad_json: {task_id} {e!r}'
    calls, expects = d.get('calls', []), d.get('expects', [])
    warn = None
    if len(calls) != len(expects):
        warn = (f'judge_extract_len_mismatch: {task_id} '
                f'calls={len(calls)} expects={len(expects)}')
    return calls, expects, warn


def score_code(code, calls, expects):
    if not code:
        return False, 'Empty'
    case = {'id': 0, 'code': code, 'calls': calls, 'expects': expects}
    try:
        p = subprocess.run(['node', str(RUNNER)], input=json.dumps({'cases': [case]}),
                           capture_output=True, text=True, timeout=120,
                           encoding='utf-8', errors='replace')
    except subprocess.TimeoutExpired:
        return False, 'Timeout'
    if p.returncode != 0:
        return False, 'RunnerCrash'
    out = json.loads(p.stdout)[0]
    if out.get('ok'):
        return True, None
    if out.get('fail'):
        return False, 'AssertionFail'
    err = out.get('error') or ''
    for k in ('SyntaxError', 'ReferenceError', 'TypeError'):
        if k in err:
            return False, k
    if re.search(r'time.?out|RangeError', err, re.I):
        return False, 'Timeout'
    return False, 'Other'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase1', required=True)
    ap.add_argument('--hidden', default='tests_hidden_full161.jsonl')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    items = {json.loads(l)['task_id']: json.loads(l)
             for l in open(HERE / 'items_full161.jsonl', encoding='utf-8') if l.strip()}
    hidden = {json.loads(l)['task_id']: json.loads(l)['tests']
              for l in open(HERE / a.hidden, encoding='utf-8') if l.strip()}

    done = set()
    outp = Path(a.out)
    if outp.exists():
        for l in open(outp, encoding='utf-8'):
            if l.strip():
                try: done.add(json.loads(l)['task_id'])
                except Exception: pass

    rows = [json.loads(l) for l in open(a.phase1, encoding='utf-8') if l.strip()]
    # 'slots' 無しの行は**黙って捨てず**件数と ID を警告として残す（Section 2）。
    no_slots = [r.get('task_id') for r in rows if 'slots' not in r]
    rows = [r for r in rows if r['task_id'] not in done and 'slots' in r]
    audit = []
    if no_slots:
        audit.append({'kind': 'rows_without_slots_dropped', 'n': len(no_slots),
                      'task_ids': no_slots})
    log(f'phase2: {len(rows)} items to score (already {len(done)}, '
        f'no_slots={len(no_slots)})')

    with open(outp, 'a', encoding='utf-8') as f:
        for k, r in enumerate(rows):
            tid = r['task_id']
            fn = r['fn_name']
            calls, expects, cw = hidden_calls(tid, fn, hidden[tid])
            if cw:
                audit.append({'kind': 'hidden_calls', 'task_id': tid, 'warning': cw})
            scores = {}
            for c in r['slots']:
                ok, cls = score_code(c.get('code') or '', calls, expects)
                scores[str(c['slot'])] = {'pass': bool(ok), 'class': cls,
                                          'n_hidden': len(calls),
                                          'is_anchor': c.get('is_anchor', False),
                                          'finish_reason': c.get('finish_reason'),
                                          'truncated': c.get('truncated', False),
                                          'continued_rounds': c.get('continued_rounds', 0)}
            for c in (r.get('fix') or {}).get('attempts', []):
                ok, cls = score_code(c.get('code') or '', calls, expects)
                scores[str(c['slot'])] = {'pass': bool(ok), 'class': cls,
                                          'n_hidden': len(calls), 'is_anchor': False,
                                          'finish_reason': c.get('finish_reason'),
                                          'truncated': c.get('truncated', False),
                                          'continued_rounds': c.get('continued_rounds', 0)}
            row = {'task_id': tid, 'n_hidden': len(calls), 'scores': scores,
                   'task_flags': r.get('task_flags') or [],
                   'config_hash': r.get('config_hash'),
                   'err_mode': r.get('err_mode'),
                   'n_public_io': r.get('n_public_io'),
                   'audit_warnings': r.get('audit_warnings') or []}
            if not calls:
                row['audit_warnings'] = list(row['audit_warnings']) + [
                    f'no_hidden_calls: {tid} (UNVERIFIED, excluded from denominators)']
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
            if (k + 1) % 20 == 0:
                log(f'  {k+1}/{len(rows)}')
    if audit:
        (outp.parent / (outp.stem + '.audit.json')).write_text(
            json.dumps({'audit_warnings': audit}, ensure_ascii=False, indent=1),
            encoding='utf-8')
        log(f'audit_warnings={len(audit)} -> {outp.stem}.audit.json')
    log('DONE ->', outp)


if __name__ == '__main__':
    main()
