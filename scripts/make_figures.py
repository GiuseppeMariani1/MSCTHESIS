"""Thesis figures from the saved results in data/processed. Nothing is re-fitted.
Run from the repo root:  python -m scripts.make_figures
Writes one 200 dpi PNG per figure to figures/. Figure 10 needs ripser."""
import os, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap

DATA, OUT = 'data/processed', 'figures'
NAVY, CRIMSON, STEEL, GOLD, SLATE, PAPER = '#13293d', '#9e2a2b', '#2471a3', '#b8860b', '#5d6d7e', '#fbfaf7'
CRISES = [('2007-08-01', '2009-03-31'), ('2011-08-01', '2011-12-31'),
          ('2020-02-15', '2020-04-30'), ('2022-01-01', '2022-10-31')]
WINDOW, EMBED_DIM = 250, 5

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
    'figure.facecolor': PAPER, 'axes.facecolor': PAPER, 'savefig.facecolor': PAPER,
    'axes.edgecolor': SLATE, 'axes.labelcolor': NAVY, 'axes.titleweight': 'bold',
    'axes.titlesize': 13, 'axes.labelsize': 11, 'axes.grid': True,
    'grid.color': SLATE, 'grid.alpha': 0.15, 'grid.linewidth': 0.5,
    'xtick.color': NAVY, 'ytick.color': NAVY, 'text.color': NAVY,
    'legend.facecolor': 'white', 'legend.edgecolor': SLATE, 'legend.framealpha': 0.9,
})


def load(name):
    return np.load(os.path.join(DATA, name), allow_pickle=True).item()


def save(fig, name, pad=0.1):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches='tight', pad_inches=pad)
    plt.close(fig)
    print(f'  wrote {OUT}/{name}')


def style_3d(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor('white'); axis.pane.set_edgecolor(SLATE); axis.pane.set_alpha(0.6)
        axis._axinfo['grid']['color'] = (0.7, 0.7, 0.7, 0.25)
        axis.line.set_color(SLATE)
    ax.grid(False)


def calm_and_turbulent_clouds():
    """Takens embeddings of the lowest- and highest-volatility 250-day windows."""
    lr = pd.read_parquet(os.path.join(DATA, 'log_returns.parquet'))
    vol = lr.rolling(WINDOW).std().mean(axis=1)

    def embed(end):
        v = lr.loc[:end].iloc[-WINDOW:].values
        return np.array([v[i:i + EMBED_DIM].ravel() for i in range(len(v) - EMBED_DIM + 1)])
    return (vol.idxmin(), embed(vol.idxmin())), (vol.idxmax(), embed(vol.idxmax()))


def fig_ab_paths():  # produced by the model run; copied so every figure lives in figures/
    shutil.copy(os.path.join(DATA, 'a_b_timevariation.png'), os.path.join(OUT, '01_a_b_timevariation.png'))
    print(f'  wrote {OUT}/01_a_b_timevariation.png')


def fig_garch_sigma():
    sigma = pd.read_parquet(os.path.join(DATA, 'garch_sigma.parquet'))
    fig, axes = plt.subplots(len(sigma.columns), 1, figsize=(9, 10), sharex=True)
    for ax, col in zip(axes, sigma.columns):
        for s, e in CRISES:
            ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color=GOLD, alpha=0.12, zorder=0)
        ax.plot(sigma.index, sigma[col], linewidth=0.9, color=NAVY, zorder=2)
        ax.fill_between(sigma.index, 0, sigma[col], color=STEEL, alpha=0.12, zorder=1)
        ax.set_ylabel(col, rotation=0, ha='right', va='center', fontweight='bold')
        ax.margins(x=0); ax.set_ylim(bottom=0)
    axes[0].set_title('Fitted GARCH(1,1) conditional volatility $\\sigma_t$ by asset', pad=14)
    fig.tight_layout()
    save(fig, '02_garch_sigma.png')


def fig_encoder_weights():
    d = load('dcc_topo_lpnorm_results.npy')
    feats = list(d['feature_columns'])
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, w, title in zip(axes, (np.array(d['w_a']), np.array(d['w_b'])),
                            ('$w_a$ (shock sensitivity)', '$w_b$ (persistence)')):
        order = np.argsort(np.abs(w)); vals = w[order]; pos = np.arange(len(w))
        ax.barh(pos - 0.06, vals, height=0.62, color=SLATE, alpha=0.15, zorder=1)
        ax.barh(pos, vals, height=0.62, color=[CRIMSON if v < 0 else STEEL for v in vals],
                zorder=2, edgecolor='white', linewidth=0.6)
        for p, v in zip(pos, vals):
            ax.text(v + (0.012 if v >= 0 else -0.012), p, f'{v:+.3f}', va='center',
                    ha='left' if v >= 0 else 'right', fontsize=8)
        ax.axvline(0, color=NAVY, linewidth=1.0, zorder=3)
        ax.set_title(title)
        ax.set_yticks(pos); ax.set_yticklabels([feats[i] for i in order], fontsize=9)
        ax.set_ylim(-0.6, len(w) - 0.4)
        pad = np.abs(vals).max() * 0.35
        ax.set_xlim(vals.min() - pad, vals.max() + pad)
        ax.grid(axis='y', visible=False)
    fig.suptitle('Fitted encoder weights, 9-feature lpnorm representation', fontsize=14, y=1.02)
    fig.tight_layout()
    save(fig, '03_encoder_weights.png')


def fig_ridge_path():
    d = load('dcc_topo_reg_results.npy')
    lr = d['lambda_results']
    rows = sorted(lr['lambda_l2'])
    lambdas = [lr['lambda_l2'][r] for r in rows]
    selected = d.get('lambda_l2', max(lambdas))
    fig, ax1 = plt.subplots(figsize=(8, 5.5))
    ax2 = ax1.twinx(); ax2.grid(False)
    for ax, key, marker, colour, label in [(ax1, 'll_train', 'o-', CRIMSON, 'train $\\ell$'),
                                           (ax2, 'll_test', 's-', STEEL, 'held-out $\\ell$')]:
        ax.plot(lambdas, [lr[key][r] for r in rows], marker, color=colour, linewidth=1.8, markersize=7,
                markeredgecolor='white', markeredgewidth=0.8, zorder=3)
        ax.set_ylabel(label, color=colour, fontweight='bold'); ax.tick_params(axis='y', colors=colour)
    ax1.set_xscale('log'); ax1.set_xlabel('$\\lambda$ (log scale)')
    ax1.axvline(selected, color=GOLD, linestyle='--', linewidth=1.3, zorder=1)
    ax1.text(selected, ax1.get_ylim()[1], f'  selected $\\lambda$={selected:,.0f}',
             color=GOLD, fontsize=9, va='top', fontweight='bold')
    ax1.set_title('Ridge grid search: train vs. held-out log-likelihood', pad=14)
    fig.tight_layout()
    save(fig, '04_ridge_path.png')


def fig_residual_acf():
    z = pd.read_parquet(os.path.join(DATA, 'garch_residuals.parquet'))
    R = np.array(load('dcc_baseline_results.npy')['R_seq'])
    T, N, _ = R.shape
    vals, vecs = np.linalg.eigh(R)  # batched over t
    R_inv_sqrt = vecs @ (np.clip(vals, 1e-10, None)[..., None] ** -0.5 * vecs.transpose(0, 2, 1))
    e = np.einsum('tij,tj->ti', R_inv_sqrt, z.values[-T:])
    band = 1.96 / np.sqrt(T)
    fig, axes = plt.subplots(1, N, figsize=(3.1 * N, 3.6), sharey=True)
    for ax, x, col in zip(axes, (e ** 2).T, z.columns):
        x = x - x.mean()
        acf = np.array([1.0] + [x[:-k] @ x[k:] / (x @ x) for k in range(1, 16)])
        ax.bar(range(16), acf, width=0.6, zorder=2,
               color=[CRIMSON if k and abs(v) > band else STEEL for k, v in enumerate(acf)])
        ax.axhspan(-band, band, color=SLATE, alpha=0.12, zorder=1)
        ax.axhline(0, color=NAVY, linewidth=0.8)
        ax.set_title(col, fontsize=11); ax.set_xlabel('lag')
    axes[0].set_ylabel('autocorrelation')
    fig.suptitle('ACF of squared DCC-standardised residuals, baseline model', y=1.03)
    fig.tight_layout()
    save(fig, '05_residual_diagnostics.png')


def fig_permutation():
    for fname, out, label in [('permutation_test_lpnorm_results.npy', '06a_permutation_unregularised.png', 'unregularised'),
                              ('permutation_test_lpnorm_reg_results.npy', '06b_permutation_regularised.png', 'regularised')]:
        d = load(fname)
        perms, real_ll = np.array(d['permuted_lls']), d['real_ll']
        lam = f", $\\lambda$={d['lambda_l2']:,.0f}" if 'lambda_l2' in d else ''
        fig, ax = plt.subplots(figsize=(8, 5))
        counts, _, patches = ax.hist(perms, bins=max(8, len(perms) // 6), edgecolor='white',
                                     linewidth=0.8, alpha=0.85, zorder=2)
        for c, p in zip(counts, patches):
            p.set_facecolor(plt.cm.Blues(0.35 + 0.5 * c / counts.max()))
        ax.axvline(real_ll, color=CRIMSON, linewidth=2.2, zorder=3)
        ax.annotate(f'real $\\ell$ = {real_ll:.2f}', xy=(real_ll, counts.max()), xytext=(8, 0),
                    textcoords='offset points', color=CRIMSON, fontweight='bold', va='center')
        ax.set_title(f'Permutation test, {label} (n={len(perms)}{lam})', pad=14)
        ax.set_xlabel('log-likelihood, shuffled feature ordering'); ax.set_ylabel('count')
        fig.tight_layout()
        save(fig, out)


def fig_landscape_surface():
    land = pd.read_parquet(os.path.join(DATA, 'tda_features_landscape.parquet'))
    cols = sorted((c for c in land.columns if c.startswith('lh1_k0_g')), key=lambda c: int(c.split('_g')[1]))
    Z, t_idx = land[cols].values[::5], land.index[::5]
    Tm, Gm = np.meshgrid(np.arange(len(t_idx)), np.arange(len(cols)), indexing='ij')
    cmap = LinearSegmentedColormap.from_list('land', ['#0b3d63', STEEL, '#e8b34d', CRIMSON])
    rgb = LightSource(azdeg=315, altdeg=55).shade(Z, cmap=cmap, vert_exag=2.5, blend_mode='soft')
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection='3d'); ax.set_position([0.03, 0.05, 0.78, 0.85])
    ax.plot_surface(Tm, Gm, Z, facecolors=rgb, rstride=1, cstride=1, linewidth=0, shade=False, zorder=2)
    floor = Z.min() - 0.02
    ax.contourf(Tm, Gm, Z, zdir='z', offset=floor, cmap=cmap, alpha=0.35, levels=14, zorder=1)
    ax.set_zlim(floor, Z.max() * 1.05)
    ticks = np.linspace(0, len(t_idx) - 1, 6).astype(int)
    ax.set_xticks(ticks); ax.set_xticklabels([str(t_idx[i].date())[:7] for i in ticks], rotation=20)
    ax.set_ylabel('landscape grid point'); ax.set_zlabel('$\\lambda_1(t)$, $H_1$', labelpad=6)
    ax.set_title('$H_1$ persistence landscape (level 1) over time', pad=6)
    ax.view_init(elev=32, azim=-55); style_3d(ax)
    save(fig, '07_landscape_surface.png', pad=0.5)


def fig_point_cloud():
    (calm_end, calm), (turb_end, turb) = calm_and_turbulent_clouds()
    pooled = np.vstack([calm, turb]); pooled -= pooled.mean(axis=0)
    proj = pooled @ np.linalg.svd(pooled, full_matrices=False)[2][:3].T
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d'); ax.set_position([0.05, 0.05, 0.78, 0.85])
    floor = proj[:, 2].min() - 0.02
    for pts, colour, label in [(proj[:len(calm)], STEEL, f'calm window (ends {calm_end.date()})'),
                               (proj[len(calm):], CRIMSON, f'turbulent window (ends {turb_end.date()})')]:
        ax.scatter(pts[:, 0], pts[:, 1], floor, color=colour, s=8, alpha=0.10, zorder=1)
        ax.scatter(*pts.T, color=colour, s=16, alpha=0.75, edgecolor='white', linewidth=0.2, label=label, zorder=3)
    ax.set_zlim(floor, proj[:, 2].max())
    ax.set_xlabel('PC1'); ax.set_ylabel('PC2'); ax.set_zlabel('PC3', labelpad=6)
    ax.set_title('Takens-embedded return point cloud, PCA-projected\n'
                 f'(3D projection of the $\\mathbb{{R}}^{{{calm.shape[1]}}}$ embedding)', pad=6)
    ax.view_init(elev=22, azim=-50); style_3d(ax); ax.legend(loc='upper left', fontsize=9)
    save(fig, '08_pointcloud_calm_vs_crisis.png', pad=0.5)


def fig_vr_schematic():  # synthetic points, for defining VR_eps(X) in Section 3.3
    rng = np.random.RandomState(7)
    ang = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    ring = np.column_stack([np.cos(ang), np.sin(ang)]) * 3 + rng.normal(scale=0.18, size=(14, 2))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, eps, label in zip(axes, (0.9, 1.55, 2.9), ('small $\\varepsilon$: isolated points',
                              'medium $\\varepsilon$: loop forms', 'large $\\varepsilon$: loop fills in')):
        for p in ring:
            ax.add_patch(plt.Circle(p, eps / 2, color=STEEL, alpha=0.10, zorder=1))
        for i in range(14):
            for j in range(i + 1, 14):
                if np.linalg.norm(ring[i] - ring[j]) <= eps:
                    ax.plot(*ring[[i, j]].T, color=NAVY, linewidth=1.0, alpha=0.7, zorder=2)
        if eps == 2.9:
            ax.fill(*ring.T, color=GOLD, alpha=0.25, zorder=0)
        ax.scatter(*ring.T, color=CRIMSON, s=28, zorder=3, edgecolor='white', linewidth=0.5)
        ax.set_title(label, fontsize=11)
        ax.set_xlim(-4.5, 4.5); ax.set_ylim(-4.5, 4.5); ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    fig.suptitle('Vietoris-Rips filtration $VR_\\varepsilon(X)$, schematic on synthetic points', fontsize=12, y=1.03)
    fig.tight_layout()
    save(fig, '09_vr_filtration_schematic.png')


def fig_persistence_diagram():
    from ripser import ripser
    (calm_end, calm), (turb_end, turb) = calm_and_turbulent_clouds()
    dgms = [ripser(x, maxdim=1)['dgms'][1] for x in (calm, turb)]  # H1, as in Section 3.3
    finite = np.concatenate([d[np.isfinite(d).all(1)] for d in dgms])
    lim = finite.max() * 1.1 if len(finite) else 1.0
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot([0, lim], [0, lim], color=SLATE, linewidth=1, linestyle='--', zorder=1)
    ax.fill_between([0, lim], [0, lim], color=SLATE, alpha=0.06, zorder=0)
    for d, colour, label, z in [(dgms[0], STEEL, f'calm window (ends {calm_end.date()})', 2),
                                (dgms[1], CRIMSON, f'turbulent window (ends {turb_end.date()})', 3)]:
        ax.scatter(*d.T, color=colour, s=45, alpha=0.8, edgecolor='white', linewidth=0.5, label=label, zorder=z)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect('equal')
    ax.set_xlabel('birth'); ax.set_ylabel('death')
    ax.set_title('$H_1$ persistence diagram, calm vs. turbulent window')
    ax.legend(loc='lower right', fontsize=9)
    fig.tight_layout()
    save(fig, '10_persistence_diagram.png')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    figs = [fig_ab_paths, fig_garch_sigma, fig_encoder_weights, fig_ridge_path, fig_residual_acf,
            fig_permutation, fig_landscape_surface, fig_point_cloud, fig_vr_schematic, fig_persistence_diagram]
    failed = []
    for i, f in enumerate(figs, 1):
        print(f'[{i}/{len(figs)}] {f.__name__}')
        try:
            f()
        except Exception as e:
            failed.append(f'{f.__name__}: {e!r}'); print(f'  FAILED: {e!r}')
    if failed:
        raise SystemExit('Failed figures:\n  ' + '\n  '.join(failed))
