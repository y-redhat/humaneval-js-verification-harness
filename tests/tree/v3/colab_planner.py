# v3/colab_planner.py — Phase 8/11: プランナー学習グリッド（Colab用。ローカルでは学習しない）
# 計画書§18.4/§19の要求:
#   ・モデル規模 1〜3M / 5M / 10M の比較
#   ・学習データ 500 / 1,000 / 2,000 / 5,000 件の比較（データ量の妥当性を実測）
# 実機ではなくGoogle Colabで実行する前提。成果物(planner_*.pt, *_report.json)をDriveへ保存する。
#
# 使い方 (Colab):
#   !python v3/colab_planner.py --bundle /content/v3bundle --out /content/drive/MyDrive/codeassist_v3 \
#       --sizes 5M,10M,1M --data-sizes 0,500,1000,2000 --epochs 12
#   --data-sizes 0 は「全件(4,606件)」を意味する。
import json, sys, time, argparse
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))


def preflight(bundle: Path):
    """Colabで即死した理由を大きく出すためのプリフライトチェック"""
    problems = []
    required = ['catalog.json', 'tok.model', 'planner_mix.jsonl', 'planner_eval_rw.jsonl',
                'planner_eval_comp.jsonl', 'planner_eval_comp_holdout.jsonl',
                'planner.py', 'retrieval.py', 'config.py']
    for f in required:
        if not (bundle / f).exists():
            problems.append(f'bundleに {f} が無い (アップロード漏れの可能性)')
    try:
        import sentencepiece  # noqa
        print('sentencepiece: OK')
    except Exception as e:
        problems.append(f'sentencepiece が無い: {e} → !pip -q install sentencepiece を実行')
    try:
        import torch
        print(f'torch {torch.__version__} | cuda: {torch.cuda.is_available()}')
        if not torch.cuda.is_available():
            print('⚠ CUDA無し: CPUのまま動く (ランタイム→ハードウェアアクセラレータ→GPU)')
    except Exception as e:
        problems.append(f'torch が無い: {e}')
    if problems:
        print('\n========== プリフライト失敗 ==========', flush=True)
        for pr in problems:
            print(' ✗ ' + pr, flush=True)
        print('======================================', flush=True)
        raise SystemExit(1)
    print(f'preflight OK: {bundle}', flush=True)


def load_bundle(bundle: Path):
    """Colabへ持ち込んだ小さなバンドル(catalog/学習データ/tokenizer)を使う"""
    global BUNDLE
    BUNDLE = Path(bundle)
    preflight(BUNDLE)
    import config
    config.ART = BUNDLE            # tok.model などをバンドル側へ向ける
    # Stage3は学習グリッドでは使わない (§18.5実測: 字句検索を採用) ためimportしない。
    # planner/retrieval が config 経由でバンドルの tok.model を参照する。
    import planner, retrieval
    planner.ART = BUNDLE
    retrieval.ART = BUNDLE
    return BUNDLE


def subset(rows, n):
    return rows if n <= 0 or n >= len(rows) else rows[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', default='/content/v3bundle')
    ap.add_argument('--out', default='/content/drive/MyDrive/codeassist_v3')
    ap.add_argument('--sizes', default='1M,5M,10M')
    ap.add_argument('--data-sizes', default='0,500,1000,2000')
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--eval-limit', type=int, default=100,
                    help='グリッド中の評価サンプル数/セット (最終構成のみ --eval-limit 0 でフル評価)')
    ap.add_argument('--replay', type=float, default=0.2,
                    help='追加学習時の旧データリプレイ比率 (§13.5 忘却対策, setup.py Stage4と同方式)')
    ap.add_argument('--dropout', type=float, default=0.0,
                    help='planner dropout (過学習対策。推奨 0.1)')
    ap.add_argument('--label-smoothing', type=float, default=0.0)
    ap.add_argument('--lr', type=float, default=None, help='学習率上書き (既定 1e-3)')
    ap.add_argument('--definitions', action='store_true',
                    help='DEFINITIONSブロックを学習入力に含める (E3/外挿学習)。推論側は engine(define_injection=True) と対')
    ap.add_argument('--tag-suffix', default='',
                    help='出力名の接尾辞 (例: _r3)。同一条件の上書き事故を防ぐ: planner_5M_nall_r3.pt')
    ap.add_argument('--incremental', action='store_true',
                    help='追加学習モード (Phase 10)。指定時のみリプレイが効く')
    a = ap.parse_args()
    if not Path(a.bundle).exists():
        raise SystemExit(f'バンドルが見つからない: {a.bundle}\n'
                         f'Driveの MyDrive/v3bundle を /content/v3bundle にコピーしてください:\n'
                         f'  import shutil; shutil.copytree("/content/drive/MyDrive/v3bundle", "/content/v3bundle")')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    load_bundle(Path(a.bundle))

    import planner as P
    # 学習データを一度だけ読み込み、以後はサイズを変えて使い回す
    cat = json.load(open(Path(a.bundle) / 'catalog.json', encoding='utf-8'))
    ids, E, texts = P.build_index_cache(Path(a.bundle))
    tr_all, va, evs = P.load_splits(cat, ids, texts, definitions=a.definitions)

    results = []
    for ds in [int(x) for x in a.data_sizes.split(',')]:
        for size in a.sizes.split(','):
            # §13.5 忘却対策: --incremental 時のみリプレイを混ぜる (初期学習では恒等)。
            # 追加学習フェーズ(Phase 10)で engine の成功ケースを new_rows として渡し、
            # 旧データを replay 比率で混ぜて catastrophic forgetting を防ぐ。
            train_use = subset(tr_all, ds)
            if a.incremental and a.replay > 0:
                import random as _r
                _r.seed(42)
                replay_rows = _r.sample(tr_all, int(len(tr_all) * a.replay))
                train_use = train_use + replay_rows
                print(f'replay: +{len(replay_rows)} rows (ratio {a.replay})', flush=True)
            tag = f'{size}_n{ds if ds > 0 else "all"}' + (a.tag_suffix or '')
            print(f'=== train {tag} (epochs={a.epochs}) ===', flush=True)
            t0 = time.time()
            _lr = a.lr if a.lr else 1e-3
            r = P.train(size=size, epochs=a.epochs, train_rows=train_use, val_rows=va,
                        eval_sets=evs, tag=tag, eval_limit=(a.eval_limit or None),
                        lr=_lr, dropout=a.dropout, label_smoothing=a.label_smoothing)
            r['train_sec'] = round(time.time() - t0, 1)
            r['data_size'] = ds if ds > 0 else len(tr_all)
            results.append(r)
            # 逐次Driveへ退避（Colab切断対策。grid_reportも毎回更新）
            (out / f'planner_{tag}.pt').write_bytes((HERE / f'planner_{tag}.pt').read_bytes())
            (out / f'planner_{tag}_report.json').write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding='utf-8')
            _summary = {'generation': __import__('config').GENERATION,
                        'results': results,
                        'note': 'モデル規模×学習データ量の比較（計画書§18.4）。中断対応: 各run後に更新'}
            (out / 'planner_grid_report.json').write_text(json.dumps(_summary, ensure_ascii=False, indent=1), encoding='utf-8')
            print(f'saved {tag} -> {out}', flush=True)

    summary = {'generation': __import__('config').GENERATION, 'results': results,
               'note': 'モデル規模×学習データ量の比較（計画書§18.4）'}
    (out / 'planner_grid_report.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    # 比較表
    print('\n=== summary (exact_match) ===')
    print(f'{"size":>6} {"n":>6} {"params":>10} {"reword":>8} {"comp":>8} {"holdout":>8} {"sec":>7}')
    for r in results:
        e = r['eval']
        print(f'{r["size"]:>6} {r["data_size"]:>6} {r["params"]/1e6:>9.2f}M '
              f'{e["reword"]["exact_match"]:>8.3f} {((e.get("composition") or e.get("composition_seen") or {}).get("exact_match", 0)):>8.3f} '
              f'{e["composition_holdout"]["exact_match"]:>8.3f} {r["train_sec"]:>7.0f}')


if __name__ == '__main__':
    main()
