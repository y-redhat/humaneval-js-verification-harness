#!/usr/bin/env python3
"""Validate data_clean1 output files against acceptance criteria (§7).

Exit code 0 = all checks pass, 1 = any check fails.

When run WITHOUT arguments, validates data_clean1_fix.jsonl + data_clean1_aug.jsonl.
When run with --against-ORIGINAL, validates against frozen planner_mix.jsonl
(negative test -- should FAIL on original, PASS on clean).
"""
import json, re, hashlib, sys, collections, argparse
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

HERE = Path(__file__).parent.parent          # v3/
DATA_DIR = HERE / 'data_clean1'
PLANNER_MIX = HERE / 'planner_mix.jsonl'
PRIM_CAPS_PATH = DATA_DIR / 'primitive_capabilities.json'

# ── Load primitive capabilities dictionary ────────────────────────────
def load_prim_caps():
    """Load the explicit capabilities dictionary."""
    d = load_json(PRIM_CAPS_PATH)
    # Skip metadata keys
    return {k: v for k, v in d.items() if not k.startswith('_')}

FILE_IO_WHITELIST = {
    'read_text_file', 'file_exists', 'file_size_bytes',
    'count_file_lines', 'count_chars'
}

CAP_RULES_KEYWORDS = [
    ('file_io', ('file', 'read_text', 'write', 'file_exists', 'file_size', 'directory', 'line')),
    ('path_ops', ('path', 'dirname', 'basename', 'extname', 'join_path', 'absolute', 'relative', 'parse')),
    ('url_ops', ('url', 'hostname', 'query param', 'protocol', 'href', 'pathname')),
    ('crypto_hash', ('hash', 'md5', 'sha256', 'sha512', 'hmac', 'digest', 'base64', 'hex', 'buffer')),
    ('arithmetic', ('sum of', 'add', 'subtract', 'multiply', 'divide', 'modulo', 'power', 'square', 'average',
                    'mean', 'product', 'factorial', 'fibonacci', 'max', 'min', 'abs', 'round', 'clamp', 'sign')),
    ('filtering', ('filter', 'keep only', 'even', 'positive', 'negative', 'unique')),
    ('mapping', ('map', 'each element', 'double', 'square every', 'transform')),
    ('aggregation', ('sum', 'reduce', 'total', 'aggregate', 'max', 'min', 'product')),
    ('counting', ('count', 'how many', 'number of', 'length', 'size')),
    ('string_ops', ('string', 'character', 'uppercase', 'lowercase', 'case', 'vowel', 'digit', 'word', 'palindrome')),
    ('splitting', ('split', 'separate', 'divide into parts', 'csv')),
    ('joining', ('join', 'concatenate', 'combine strings', 'merge')),
    ('comparison', ('compare', 'greater', 'less', 'sorted', 'ascending', 'descending', 'order')),
    ('sorting', ('sort', 'order by', 'ascending', 'descending')),
    ('iteration', ('loop', 'iterate', 'repeat', 'each', 'every')),
    ('range_slicing', ('slice', 'subarray', 'range', 'first n', 'last n', 'chunk', 'every other')),
    ('collection', ('collect', 'array', 'list', 'gather')),
    ('key_enumeration', ('key', 'keys of', 'object')),
    ('object_ops', ('object', 'property', 'invert', 'omit', 'clone', 'merge objects')),
    ('normalization', ('trim', 'normalize', 'clamp', 'canonical')),
    ('searching', ('find', 'index', 'search', 'contains', 'lookup', 'first')),
    ('pattern_matching', ('palindrome', 'anagram', 'prime', 'leap', 'fizzbuzz')),
]

DOUBLE_PREAMBLE_RE = re.compile(
    r'(?:^|,)\s*(?:write\s+a\s+function|implement\s+a\s+function|make\s+a\s+function|create\s+a\s+function)'
    r'(?:\s+to\s+|\s+that\s+can\s*|\s+please\s+|\s+can\s+you\s+)',
    re.IGNORECASE
)

REQUEST_WORDS_IN_SPEC = re.compile(
    r'(?:^|\s)(?:help\s+me|please\b|can\s+you|could\s+you|i\s+need|would\s+you)[,\s]',
    re.IGNORECASE
)


def compute_hash_key(row):
    """Compute hash key for split assignment (same as load_splits)."""
    expr = row.get('composition_expr', '') or ''
    if expr:
        return int(hashlib.md5(expr.encode()).hexdigest(), 16) % 10
    else:
        return int(hashlib.md5(row['spec'].encode()).hexdigest(), 16) % 10

catalog = None  # lazy-loaded

def get_catalog():
    global catalog
    if catalog is None:
        cat_path = HERE / 'catalog.json'
        with open(cat_path, encoding='utf-8') as f:
            catalog = json.load(f)
    return catalog

# ── Helper ─────────────────────────────────────────────────────────────
def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)

def load_rows(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows

def normalize_spec(s):
    return re.sub(r'\s+', ' ', s.strip().lower())

results = {}   # name -> {'pass': bool, 'detail': str}
failures = []

def check(name, condition, detail=""):
    results[name] = {'pass': condition, 'detail': detail}
    if not condition:
        failures.append((name, detail))
        print(f"  FAIL: {name}" + (f" -- {detail}" if detail else ""))
    else:
        print(f"  PASS: {name}")

# ── Validators ─────────────────────────────────────────────────────────

def validate_file_io_false_positive(rows, prim_caps, name="file_io_non_whitelist"):
    """Check: no row has file_io in its <PLAN> capabilities without a whitelist primitive."""
    errors = 0
    for idx, r in enumerate(rows):
        prims = r.get('primitives', [])
        tgt = r.get('target', '') or ''
        m = re.search(r'required_capabilities:\s*(.*?)\s*selected_primitives:', tgt)
        if not m:
            continue
        caps = [c.strip() for c in m.group(1).split(',') if c.strip()]
        if 'file_io' in caps and not any(p in FILE_IO_WHITELIST for p in prims):
            errors += 1
            if errors <= 5:
                print(f"    file_io without whitelist prim at row {idx}: prims={prims}")
    check(name, errors == 0, f"{errors} rows with unjustified file_io capability")
    return errors

def validate_unregistered_prims(rows, prim_caps, name="unregistered_prim"):
    """All primitives referenced must be in the explicit dictionary."""
    errors = 0
    for idx, r in enumerate(rows):
        prims = r.get('primitives', [])
        for p in prims:
            if p not in prim_caps:
                errors += 1
                if errors <= 5:
                    print(f"    unregistered prim: '{p}' in row {idx} task={r.get('task')}")
    
    check(name, errors == 0, f"{errors} unregistered primitives found")
    return errors

def validate_selected_prims_ast_match(rows, name="selected_prims_ast_consistency"):
    """For think tasks: selected_primitives must match AST-extracted prims from composition_expr."""
    errors = 0
    cat = get_catalog()
    cat_ids = set(cat.keys())
    
    for idx, r in enumerate(rows):
        if r.get('task') != 'think':
            continue
        expr = r.get('composition_expr', '') or ''
        if not expr or expr == 'none':
            continue
        
        # Extract AST primitives (catalog tokens only; JS builtins excluded)
        cat_ids = set(get_catalog().keys())
        ast_prims = {t for t in re.findall(r'[a-z][a-z0-9_]*(?=\()', expr) if t in cat_ids}
        
        # Get declared primitives
        sel = r.get('selected_primitives', '') or r.get('primitives', [])
        if isinstance(sel, list):
            decl_prims = set(sel)
        elif isinstance(sel, str):
            decl_prims = {p.strip() for p in sel.split(',') if p.strip()}
        else:
            continue
        
        if decl_prims != ast_prims:
            errors += 1
            if errors <= 5:
                print(f"    mismatch at row {idx}: AST={ast_prims}, declared={decl_prims}")
    
    check(name, errors == 0, f"{errors} rows where selected_primitives ≠ AST extraction")
    return errors

_PREAMBLES = [
    'write a function to ', 'implement a function to ', 'make a function that can ',
    'create a function to ', 'build a function to ', 'i need code to ',
    'give me a function to ', 'define a function that can ',
    'please write a function that can ', 'code a function to ',
]
_SECOND = ['i need', 'i want', 'help me', 'please', 'can you', 'could you',
           'would you', 'try to', 'is it possible', 'a function', 'that can',
           'that will', 'write a function', 'implement a function',
           'make a function', 'create a function', 'build a function',
           'define a function', 'code a function', 'code that can',
           'create code', 'give me', 'we need']


def has_double_preamble(spec):
    low = spec.strip().lower()
    for prefix in _PREAMBLES:
        if low.startswith(prefix):
            rest = low[len(prefix):].lstrip()
            if any(rest.startswith(ap) for ap in _SECOND):
                return True
    return False


def validate_double_preamble(rows, name="no_double_preamble"):
    """No spec should contain double preambles like 'write a function to i need to...'."""
    errors = 0
    for idx, r in enumerate(rows):
        spec = r.get('spec', '')
        if has_double_preamble(spec):
            errors += 1
            if errors <= 5:
                print(f"    double preamble at row {idx}: '{spec[:80]}...'")
    
    check(name, errors == 0, f"{errors} specs with double preambles found")
    return errors

def validate_think_request_contamination(rows, name="no_think_request_words"):
    """Think task specs and targets should NOT contain request phrases."""
    errors = 0
    for idx, r in enumerate(rows):
        if r.get('task') != 'think':
            continue
        spec = r.get('spec', '').lower()
        target = (r.get('target', '') or '').lower()
        
        # Check for "help me ...", "please compute...", "can you ..." in parenthetical THINK text
        if re.search(r'\(help\s+me\s+[^\)]*\)', target):
            errors += 1
        elif re.search(r'\(please\s+\w+[^\)]*\)', target):
            errors += 1
        elif re.search(r'\(can\s+you\s+[^\)]*\)', target):
            errors += 1
    
    check(name, errors == 0, f"{errors} think rows with request words in <THINK> blocks")
    return errors

def validate_merge_sorted_sorted_output(rows, name="merge_sorted_output_sorted"):
    """All merge_sorted outputs must be non-decreasing arrays."""
    errors = 0
    for idx, r in enumerate(rows):
        prims = r.get('primitives', [])
        if 'merge_sorted' not in prims:
            continue
        io_str = r.get('io', '') or ''
        parts = io_str.split('; ')
        for part in parts:
            m = re.search(r'=>\s*(\[.*?\])$', part.strip())
            if m:
                try:
                    arr = json.loads(m.group(1))
                    if isinstance(arr, list) and len(arr) > 1:
                        for i in range(len(arr)-1):
                            if not (arr[i] <= arr[i+1]):
                                errors += 1
                                break
                except Exception:
                    pass
    
    check(name, errors == 0, f"{errors} merge_sorted outputs that are NOT sorted")
    return errors

def validate_no_degenerate_io(rows, name="no_degenerate_io_examples"):
    """Transform/predicate single-primitive rows must not carry no-op or constant io."""
    DEGEN_PRIMS = {'to_lower', 'swap_case', 'has_query_param'}
    errors = 0
    for r in rows:
        prims = r.get('primitives') or []
        if len(prims) != 1 or prims[0] not in DEGEN_PRIMS:
            continue
        io = r.get('io', '') or ''
        parts = [p.strip() for p in io.split(' ; ') if ' => ' in p]
        if not parts:
            continue
        exs, parsed_ok = [], True
        for p in parts:
            call, val = p.rsplit(' => ', 1)
            m = re.match(r'^[A-Za-z_$][\w$]*\((.*)\)$', call.strip(), re.S)
            if not m:
                parsed_ok = False
                break
            try:
                args = json.loads('[' + m.group(1) + ']')
                v = json.loads(val.strip())
            except Exception:
                parsed_ok = False
                break
            exs.append((args, v))
        if not parsed_ok or not exs:
            continue
        keys = [json.dumps(a, ensure_ascii=False, sort_keys=True) for a, _v in exs]
        bad = len(set(keys)) < len(keys)
        if not bad and prims[0] in ('to_lower', 'swap_case'):
            bad = any(a and isinstance(a[0], str) and isinstance(v, str) and a[0] == v
                      for a, v in exs)
        if not bad and prims[0] == 'has_query_param':
            bad = len({json.dumps(v, ensure_ascii=False, sort_keys=True) for _a, v in exs}) <= 1
        if bad:
            errors += 1
    check(name, errors == 0, f"{errors} single-primitive rows with degenerate (no-op/constant/duplicate) io")
    return errors

def validate_aug_io_consistent(aug_path, aug_io_path, name="aug_io_consistency"):
    """data_clean1_aug_io.jsonl must keep the same rows/order as aug, only io enriched;
    val rows byte-identical to aug."""
    if not Path(aug_io_path).exists():
        print('  SKIP: aug_io_consistency (no data_clean1_aug_io.jsonl)')
        return 0
    a = load_rows(aug_path)
    b = load_rows(aug_io_path)
    errors = 0
    if len(a) != len(b):
        errors += 1
    else:
        for ra, rb in zip(a, b):
            if ra.get('spec') != rb.get('spec') or ra.get('task') != rb.get('task'):
                errors += 1
                break
            if compute_hash_key(ra) == 0 and json.dumps(ra, sort_keys=True) != json.dumps(rb, sort_keys=True):
                errors += 1
                break
            io_a, io_b = ra.get('io', '') or '', rb.get('io', '') or ''
            if io_a and not io_b.startswith(io_a):
                errors += 1
                break
    check(name, errors == 0, f"rows aug={len(a)} aug_io={len(b)}, mismatches={errors}")
    return errors

def validate_no_env_paths(rows, name="no_environment_paths"):
    """No io/target should contain environment-dependent paths."""
    env_patterns = ['/content/', '/home/', '/tmp/', '/Users/']
    errors = 0
    for idx, r in enumerate(rows):
        combined = ((r.get('io', '') or '') + ' ' + (r.get('target', '') or '')).lower()
        for pat in env_patterns:
            if pat.lower() in combined:
                errors += 1
                if errors <= 3:
                    print(f"    env path at row {idx}: '{pat}' found")
    
    check(name, errors == 0, f"{errors} env-path-contaminated rows found")
    return errors

def validate_no_buggy_null(rows, name="no_buggy_null_outputs"):
    """Non-intentional null outputs should be regenerated."""
    # Intentional nulls: safe_json_parse returning null for invalid JSON, etc.
    intentional_prims = {'safe_json_parse'}
    errors = 0
    for idx, r in enumerate(rows):
        io_str = r.get('io', '') or ''
        if 'null' in io_str:
            prims = r.get('primitives', [])
            # Intentional: safe_json_parse
            if any(p in intentional_prims for p in prims):
                continue
            # Check for degenerate patterns
            if 'zip_sum' in prims:
                errors += 1
            elif 'sum_min_max' in prims:
                errors += 1
    
    check(name, errors == 0, f"{errors} buggy null outputs remaining")
    return errors

def validate_no_empty_io_for_nonreject(rows, name="nonreject_no_empty_io"):
    """Only reject tasks should have empty io."""
    errors = 0
    for idx, r in enumerate(rows):
        if r.get('task') != 'reject':
            io = r.get('io', '') or ''
            if io == '':
                errors += 1
                if errors <= 5:
                    print(f"    empty io in non-reject row {idx} task={r.get('task')}")
    
    check(name, errors == 0, f"{errors} non-reject rows with empty io")
    return errors

def validate_normalized_dedup(rows, name="normalized_unique"):
    """Normalized (spec, task, target) tuples must be unique."""
    seen = set()
    dups = 0
    for idx, r in enumerate(rows):
        norm = (normalize_spec(r.get('spec', '')), r.get('task', ''),
                r.get('target', '') or '', r.get('io', '') or '')
        if norm in seen:
            dups += 1
        else:
            seen.add(norm)
    
    check(name, dups == 0, f"{dups} normalized duplicates found")
    return dups

def validate_val_identical(fix_path, aug_path, name="val_fix_aug_identical"):
    """Val split of fix and aug must be identical (1-row diff)."""
    fix_rows = load_rows(fix_path)
    aug_rows = load_rows(aug_path)
    
    def get_val(rows):
        val = []
        for r in rows:
            expr = r.get('composition_expr', '') or ''
            if expr:
                h = int(hashlib.md5(expr.encode()).hexdigest(), 16) % 10
            else:
                h = int(hashlib.md5(r['spec'].encode()).hexdigest(), 16) % 10
            if h == 0:
                val.append(r)
        return val
    
    fix_val = get_val(fix_rows)
    aug_val = get_val(aug_rows)
    
    # Compare by spec hash + task
    def key_fn(r):
        return (normalize_spec(r['spec']), r.get('task', ''), 
                (r.get('target', '') or ''))
    
    fix_keys = set(key_fn(r) for r in fix_val)
    aug_keys = set(key_fn(r) for r in aug_val)
    
    missing = fix_keys - aug_keys
    extra = aug_keys - fix_keys
    
    check(name, len(missing) == 0 and len(extra) == 0,
          f"missing={len(missing)}, extra={len(extra)} (fix_val={len(fix_val)}, aug_val={len(aug_val)})")
    return len(missing), len(extra)

def validate_hash_leak_prevention(fixed_rows, aug_train, aug_val, name="no_hash_leak_to_val"):
    """Augmented rows must not hash into val bucket."""
    val_hashes = set()
    for r in aug_val:
        expr = r.get('composition_expr', '') or ''
        if expr:
            h = int(hashlib.md5(expr.encode()).hexdigest(), 16) % 10
            val_hashes.add(('expr', expr))
        else:
            h = int(hashlib.md5(r['spec'].encode()).hexdigest(), 16) % 10
            val_hashes.add(('spec', normalize_spec(r['spec'])))
    
    violations = 0
    for r in aug_train:
        expr = r.get('composition_expr', '') or ''
        if expr:
            key = ('expr', expr)
        else:
            key = ('spec', normalize_spec(r['spec']))
        if key in val_hashes:
            violations += 1
    
    check(name, violations == 0, f"{violations} augmented train rows leaking to val")
    return violations

def validate_reject_ratio(deduped_rows, aug_combined, name="reject_ratio_within_2pt"):
    """Reject ratio must be within ±2pt of fix baseline."""
    def ratio(rows):
        rej = sum(1 for r in rows if r.get('task') == 'reject')
        total = len(rows)
        return rej / total if total > 0 else 0
    
    ratio_fix = ratio(deduped_rows)
    ratio_aug = ratio(aug_combined)
    drift = abs(ratio_fix - ratio_aug) * 100  # percentage points
    
    check(name, drift <= 2.0,
          f"ratio: fix={ratio_fix:.4f}, aug={ratio_aug:.4f}, drift={drift:.2f}pt (limit: 2pt)")
    return drift

def validate_all_prims_covered(train_rows, min_known=60, name="all_prims_have_minimum_coverage"):
    """All catalog primitives must meet minimum coverage thresholds."""
    cat = get_catalog()
    known_cnt = collections.Counter()
    why_cnt = collections.Counter()
    for r in train_rows:
        if r.get('task') == 'known':
            for p in r.get('primitives', []):
                known_cnt[p] += 1
        elif r.get('task') == 'why':
            for p in r.get('primitives', []):
                why_cnt[p] += 1
    all_cat_prims = set(cat.keys())
    below_known = [(p, known_cnt.get(p, 0)) for p in all_cat_prims
                   if known_cnt.get(p, 0) < min_known]
    covered = len(all_cat_prims) - len(below_known)
    check(name, len(below_known) == 0,
          f"{covered}/{len(all_cat_prims)} prims >= {min_known} known; below: {below_known[:10]}")
    return len(below_known)

def validate_no_eval_set_contamination(fixed_rows, aug_combined, name="no_eval_contamination"):
    """Specs must not overlap with known eval set identifiers."""
    # Simple check: no spec contains eval set keywords like "comprehensive", "wiring_test", etc.
    suspicious = ['eval_', 'test_case_', 'ground_truth_', 'gold_label_']
    violations = 0
    for r in fixed_rows + aug_combined:
        spec = r.get('spec', '').lower()
        for kw in suspicious:
            if kw in spec:
                violations += 1
                break
    
    check(name, violations == 0, f"{violations} rows with eval contamination keywords")
    return violations

# ── Negative test mode ─────────────────────────────────────────────────
def run_negative_test():
    """Run against ORIGINAL planner_mix.jsonl -- all checks should FAIL."""
    print("=" * 60)
    print("NEGATIVE TEST: Running validators against ORIGINAL planner_mix.jsonl")
    print("(expected: all checks fail -- proving validator catches bugs)")
    print("=" * 60)
    
    rows = load_rows(PLANNER_MIX)
    prim_caps = load_prim_caps()
    
    print("\n--- Running Phase 1 validators on ORIGINAL ---\n")
    
    validate_file_io_false_positive(rows, prim_caps)
    validate_unregistered_prims(rows, prim_caps)
    validate_selected_prims_ast_match(rows)
    validate_double_preamble(rows)
    validate_think_request_contamination(rows)
    validate_merge_sorted_sorted_output(rows)
    validate_no_env_paths(rows)
    validate_no_buggy_null(rows)
    validate_no_empty_io_for_nonreject(rows)
    validate_no_degenerate_io(rows)
    validate_normalized_dedup(rows)
    
    print(f"\n{'!' * 40}")
    print(f"Negative test result: {len(failures)} checks FAILED out of {len(results)}")
    print(f"(This is expected -- original has known bugs.)")
    print(f"{'!' * 40}\n")

# ── Main ───────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description='Validate data_clean1 outputs')
parser.add_argument('--against-original', action='store_true', help='Run negative test on planner_mix.jsonl')
parser.add_argument('--eval-hashes', default=None, help='JSON hash list from admin eval set')
args = parser.parse_args()

print(f"\ndata_clean1 Validator")
print(f"Results file: {DATA_DIR}/validation_report.json")
print("-" * 40)

if args.against_original:
    run_negative_test()
    # exit 1 whenever the validator finds failures (negative test proves the validator catches bugs)
    exit_code = 1 if failures else 0
else:
    # Positive test: validate clean files
    fix_path = DATA_DIR / 'data_clean1_fix.jsonl'
    aug_path = DATA_DIR / 'data_clean1_aug.jsonl'
    
    if not fix_path.exists():
        print(f"ERROR: {fix_path} not found. Run build_data_clean1.py first.")
        sys.exit(1)
    
    rows_fix = load_rows(fix_path)
    prim_caps = load_prim_caps()
    
    print(f"\nValidating {fix_path.name} ({len(rows_fix)} rows)...")
    print(f"Primitive capabilities: {len(prim_caps)} entries\n")
    
    # Phase 1 checks
    print("=== Phase 1 Checks ===")
    validate_file_io_false_positive(rows_fix, prim_caps)
    validate_unregistered_prims(rows_fix, prim_caps)
    validate_selected_prims_ast_match(rows_fix)
    validate_double_preamble(rows_fix)
    validate_think_request_contamination(rows_fix)
    validate_merge_sorted_sorted_output(rows_fix)
    validate_no_env_paths(rows_fix)
    validate_no_buggy_null(rows_fix)
    validate_no_empty_io_for_nonreject(rows_fix)
    validate_no_degenerate_io(rows_fix)
    validate_normalized_dedup(rows_fix)
    
    if aug_path.exists():
        rows_aug = load_rows(aug_path)
        aug_train = [r for r in rows_aug if compute_hash_key(r) != 0]
        aug_val = [r for r in rows_aug if compute_hash_key(r) == 0]
        
        print("\n=== Phase 2 Checks ===")
        if args.eval_hashes:
            import hashlib as _h
            _hs=json.load(open(args.eval_hashes,encoding='utf-8'))
            _hs=sum(_hs.values(),[]) if isinstance(_hs,dict) else _hs
            _set=set(_hs); _ns=_ne=0
            for _r in rows_fix+rows_aug:
                if _r.get('spec') and _h.sha256(normalize_spec(_r['spec']).encode()).hexdigest() in _set: _ns+=1
                if _r.get('composition_expr') and _h.sha256(normalize_spec(_r['composition_expr']).encode()).hexdigest() in _set: _ne+=1
            check('eval_hash_overlap', _ns==0 and _ne==0, f'spec={_ns}, expr={_ne}')
        else:
            print('  SKIP: eval_hash_overlap (no --eval-hashes list)')
        validate_val_identical(fix_path, aug_path)
        validate_hash_leak_prevention(rows_fix, aug_train, aug_val)
        validate_reject_ratio(rows_fix, rows_aug)
        mk = 10
        try:
            mk = load_json(DATA_DIR / 'manifest.json').get('params', {}).get('min_known') or 10
        except Exception:
            pass
        validate_all_prims_covered(aug_train + aug_val, mk)
        validate_no_eval_set_contamination(rows_fix, rows_aug)
        validate_aug_io_consistent(aug_path, DATA_DIR / 'data_clean1_aug_io.jsonl')
    
    print(f"\n{'=' * 40}")
    print(f"Validation complete:")
    print(f"  Passed: {sum(1 for v in results.values() if v['pass'])}/{len(results)}")
    print(f"  Failed: {len(failures)}/{len(results)}")
    
    if failures:
        print(f"\nFailed checks:")
        for name, detail in failures:
            print(f"  ❌ {name}: {detail}")
        exit_code = 1
    else:
        print("\n✅ All checks PASSED!")
        exit_code = 0

# Save report
save_path = DATA_DIR / ('validation_report_negative.json' if args.against_original else 'validation_report.json')
with open(save_path, 'w', encoding='utf-8') as f:
    json.dump({
        'exit_code': exit_code,
        'checks': {k: v for k, v in results.items()},
        'failures': failures,
        'n_checks': len(results),
        'n_passed': sum(1 for v in results.values() if v['pass']),
        'n_failed': len(failures),
    }, f, ensure_ascii=False, indent=2)
    f.write('\n')

sys.exit(exit_code)

import sys

