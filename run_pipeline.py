"""Runs the MSCTHESIS pipeline in order. Run from the repo root.
    python run_pipeline.py            all stages (~10 min)
    python run_pipeline.py 8 11-12    selected stages
    python run_pipeline.py --list     show stage numbers"""
import subprocess, sys, time

STAGES = [
    ('src.volatility.garch', []),
    ('src.topology.tda_pipeline', []),            # config window (250)
    ('src.topology.lp_norm_features', []),
    ('src.models.dcc_baseline', []),
    ('src.models.dcc_adcc', []),
    ('src.models.dcc_topo', []),                  # also refreshes the cached real_ll
    ('src.models.dcc_topo_reg', []),              # lambda search, grid capped at 4000
    ('src.models.permutation_test', ['--fresh']),
    ('src.models.permutation_test', ['--reg']),
    ('src.evaluation.stats_tests', []),
    ('src.evaluation.oos_evaluation', []),
    ('scripts.make_figures', []),
    ('scripts.robustness_sweep', []),             # last: restores the config window itself
]


def pick(args):  # "3", "9-11" -> stage numbers
    ids = set()
    for a in args:
        lo, _, hi = a.partition('-')
        ids.update(range(int(lo), int(hi or lo) + 1))
    return sorted(ids)


if __name__ == '__main__':
    if '--list' in sys.argv:
        sys.exit('\n'.join(f'{i:>2}. {m} {" ".join(a)}' for i, (m, a) in enumerate(STAGES, 1)))
    for i in pick(sys.argv[1:]) or range(1, len(STAGES) + 1):
        m, a = STAGES[i - 1]
        print(f'\n[{i}/{len(STAGES)}] {m} {" ".join(a)}', flush=True); t = time.time()
        subprocess.run([sys.executable, '-m', m, *a], check=True)  # stops at the first failure
        print(f'    done in {time.time() - t:.0f} s')
