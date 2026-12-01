"""Robustness sweep: 24 OOS runs (6 windows x 4 feature variants). TDA once per window, variants in parallel.
Results: data/processed/oos_sweep/<name>.npy (+ .log). Restores the config window's features at the end.
Run from the repo root:  python -m scripts.robustness_sweep [--threads 4]"""
import argparse, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

OUT = 'data/processed/oos_sweep'
FEATS = [('lpnorm', None), ('landscape', None), ('landscape', 10), ('landscape', 5)]


def features(w=None):  # w=None uses the config window
    for mod in (['src.topology.tda_pipeline', *(['--window', str(w)] if w else [])], ['src.topology.lp_norm_features']):
        subprocess.run([sys.executable, '-m', *mod], check=True, capture_output=True)


def oos(feat, pca, w, threads):
    name = f"{OUT}/oos_{feat}{f'_pca{pca}' if pca else ''}_w{w}"
    cmd = [sys.executable, '-m', 'src.evaluation.oos_evaluation', '--features', feat, '--out', name + '.npy']
    env = {**os.environ, **{k: str(threads) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS')}}
    with open(name + '.log', 'w') as log:
        ok = subprocess.run(cmd + (['--pca', str(pca)] if pca else []), stdout=log, stderr=log, env=env).returncode == 0
    print(f"  {time.strftime('%H:%M:%S')} {name}: {'ok' if ok else 'FAILED, see .log'}", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--windows', type=int, nargs='+', default=[250, 100, 150, 200, 300, 400])
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    for w in args.windows:  # in sequence: each window overwrites the shared feature files
        print(f"{time.strftime('%H:%M:%S')} window {w}: TDA features", flush=True)
        features(w)
        with ThreadPoolExecutor(len(FEATS)) as pool:
            list(pool.map(lambda fp: oos(*fp, w, args.threads), FEATS))
    features()  # back to the config window; quick thanks to the diagram cache
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Feature files restored to the config window.")
