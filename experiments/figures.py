"""Figures of the paper, drawn from the .npz files, results/summary.json and the stored samples (vector PDF)."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twingsd import Degradation, frc, trusted_gsd, band_edges, gsd_map, above_lr_nyquist
from twingsd.twin import luma, ring_centers
from twingsd.local import band_images
from experiments.common import read_hr
from experiments.summarize import gsd

RC = {'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 8,
      'axes.titlesize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
      'axes.spines.right': False, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'lines.linewidth': 1.2,
      'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.dpi': 400}
BLUE, ORANGE, GREEN, GREY = '#1B4F8A', '#C8501E', '#2E7D5B', '#6B6B6B'
LABEL = {'ucm_bic': 'UCMerced, ResShift-B', 'rss_bic': 'RSSCN7, ResShift-B', 'ucm_real': 'UCMerced, ResShift-R'}
STYLE = {'ucm_bic': (BLUE, 'o'), 'ucm_real': (ORANGE, 's'), 'rss_bic': (GREEN, '^')}

def sample_set(f, folder, H, size=256):
    hr = read_hr(f, H.scale, size); y = H.degrade(hr, quantize=True)
    g = np.stack([H.project(x, y) for x in np.load(Path(folder)/(Path(f).stem + '.npy')).astype(float)])
    return hr, y, g

def show(ax, x, box=None, **k):
    if box: x = x[:, box[0]:box[1], box[2]:box[3]]
    ax.imshow(np.clip(x, 0, 255).transpose(1, 2, 0).astype(np.uint8), interpolation='nearest', **k); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)

def fig_concept(f, folder, kappa, box, px, out, scale=4):
    H = Degradation(scale); hr, y, g = sample_set(f, folder, H); G, t = luma(g), luma(hr)
    R, F = np.clip(frc(G[0], G[1], 32), 1e-9, 1), frc(G[2], t, 32); x = ring_centers(32)/(0.5/scale)
    fig = plt.figure(figsize=(3.45, 3.2)); gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.95], hspace=.42, wspace=.05, left=.115, right=.98, top=.95, bottom=.11)
    b4 = tuple(v//scale for v in box)
    for i, (im, bx, ti) in enumerate(((y, b4, 'LR input'), (g[0], box, 'seed 1'), (g[1], box, 'seed 2'), (hr, box, 'HR (not used)'))):
        ax = fig.add_subplot(gs[0, i]); show(ax, im, bx); ax.set_title(ti, pad=2)
    ax = fig.add_subplot(gs[1, :])
    pr = R**kappa
    ax.plot(x, np.sqrt(R), color=GREY, ls=':', label='upper bound $\\sqrt{R}$')
    ax.plot(x, R, color=ORANGE, ls='--', label='twin correlation $R$')
    ax.plot(x, pr, color=BLUE, lw=1.8, label=f'estimate $R^{{\\kappa}}$, $\\kappa={kappa:.2f}$')
    ax.plot(x, F, color='k', lw=.9, marker='o', ms=2.2, label='measured with HR')
    ax.axhline(.5, color=GREY, lw=.5)
    a, b = trusted_gsd(pr, px), trusted_gsd(F, px)
    for v, c in ((a, BLUE), (b, 'k')):
        q = px*scale/v; ax.plot([q, q], [0, .5], color=c, lw=.8, ls='-'); ax.plot(q, .5, 'v', color=c, ms=4)
    ax.set_xlim(.5, 4); ax.set_ylim(0, 1.03); ax.set_xlabel('spatial frequency / LR Nyquist frequency'); ax.set_ylabel('ring correlation')
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncols=2, handlelength=2.2, borderaxespad=0, columnspacing=1.2)
    (xa, ca), (xb, cb) = sorted(((px*scale/a, (a, BLUE)), (px*scale/b, (b, 'k'))))
    ax.text(xa - .04, .05, f'{ca[0]:.2f} m', color=ca[1], fontsize=7, ha='right'); ax.text(xb + .04, .05, f'{cb[0]:.2f} m', color=cb[1], fontsize=7, ha='left')
    ax.text(.55, .515, '$\\tau=0.5$', fontsize=7, color=GREY, ha='left')
    fig.savefig(out); return fig, dict(estimated=a, measured=b)

def fig_law(D, S, out):
    names = [n for n in LABEL if n in D]
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.35), gridspec_kw=dict(width_ratios=[1.05, 1.05, .9], wspace=.33, left=.058, right=.995, top=.93, bottom=.165))
    r = np.linspace(1e-3, 1, 200)
    for n in names:
        d = D[n]; m = above_lr_nyquist(d['R'].shape[1], int(d['scale'])); c, mk = STYLE[n]
        ax[0].plot(d['R'][:, m].ravel(), d['F'][:, m].ravel(), mk, ms=1.3, mew=0, alpha=.35, color=c, rasterized=True)
        ax[0].plot(r, r**S[n]['kappa_hr'], color=c, lw=1.6)
    ax[0].plot(r, np.sqrt(r), color='k', lw=1, ls=':'); ax[0].plot(r, r, color='k', lw=1, ls='--')
    ax[0].text(.17, .60, 'bound $\\sqrt{R}$', rotation=40, fontsize=7); ax[0].text(.27, .33, 'calibrated $R$', rotation=42, fontsize=7)
    ax[0].set(xlim=(0, 1.01), ylim=(-.15, 1.02), xlabel='twin correlation $R$ (seeds 1, 2)', ylabel='correlation with HR $F$ (seed 3)')
    lo, hi = 1, 1
    for n in names:
        d = D[n]; c, mk = STYLE[n]; s = int(d['scale'])
        me, pr = gsd(d['F']), gsd(np.clip(d['R'], 1e-9, 1)**S[n]['kappa_wald'])
        ax[1].plot(me, pr, mk, ms=2.8, mew=.3, mec='w', color=c, alpha=.85, label=LABEL[n]); hi = max(hi, me.max(), pr.max())
    ax[1].plot([1, hi], [1, hi], color=GREY, lw=.8); ax[1].set(xlabel='measured GSD / nominal GSD', ylabel='trusted GSD / nominal GSD', xlim=(.93, hi*1.03), ylim=(.93, hi*1.03))
    ax[1].legend(loc='lower right', handletextpad=.2, borderaxespad=0)
    for i, n in enumerate(names):
        c, mk = STYLE[n]
        for k, (key, dy, fc) in enumerate((('kappa_hr', .13, c), ('kappa_wald', -.13, 'w'))):
            v, q = S[n][key], S[n][key + '_ci']
            ax[2].plot(q, [-i + dy]*2, color=c, lw=1.2); ax[2].plot(v, -i + dy, mk, color=c, mfc=fc, ms=5)
    ax[2].axvline(1, color='k', lw=1, ls='--'); ax[2].axvline(.5, color='k', lw=1, ls=':')
    ax[2].text(1.03, .62, 'calibrated', fontsize=7); ax[2].set_yticks([-i for i in range(len(names))]); ax[2].set_yticklabels([LABEL[n].replace(', ', '\n') for n in names])
    ax[2].plot([], [], 'o', color=GREY, ms=5, label='fitted with HR'); ax[2].plot([], [], 'o', color=GREY, mfc='w', ms=5, label='fitted on LR only')
    ax[2].legend(loc='lower center', bbox_to_anchor=(.45, .985), ncols=2, handletextpad=.1, columnspacing=.8, borderaxespad=0); ax[2].set(xlabel='overconfidence exponent $\\kappa$', ylim=(-len(names) + .5, .85)); ax[2].set_xlim(.3, None)
    for i, q in enumerate(ax): q.text(-.02 if i < 2 else -.38, 1.03, f'({"abc"[i]})', transform=q.transAxes, fontweight='bold', ha='right')
    fig.savefig(out); return fig

def fig_maps(items, px, out, scale=4, win=32, n_bands=6):
    """items: (file, folder, kappa)"""
    H = Degradation(scale); edges = band_edges(scale, n_bands); lab = ('SR product (seed 1)', 'HR (validation)', 'seed standard deviation', 'trusted GSD (twins)', 'measured GSD (HR)')
    fig, ax = plt.subplots(len(items), 5, figsize=(7.16, 1.31*len(items) + .2), gridspec_kw=dict(wspace=.03, hspace=.03, left=.002, right=.915, top=1 - .16/(1.31*len(items) + .2), bottom=.01))
    box = lambda z: uniform_filter(z, size=(0, win, win), mode='reflect'); levels = px*0.5/edges[::-1]
    cmap = plt.get_cmap('viridis_r', len(levels)); norm = matplotlib.colors.BoundaryNorm(np.arange(len(levels) + 1) - .5, len(levels))
    for r, (f, folder, kappa) in enumerate(items):
        hr, y, g = sample_set(f, folder, H); G, t = luma(g), luma(hr); B, T = band_images(G[:3], edges), band_images(t, edges)
        e = [box(B[:, i]**2) for i in range(3)]
        R = np.clip(box(B[:, 0]*B[:, 1])/np.sqrt(e[0]*e[1]), 0, 1)**kappa; F = box(B[:, 2]*T)/np.sqrt(e[2]*box(T**2))
        show(ax[r, 0], g[0]); show(ax[r, 1], hr)
        sd = np.abs(G[0] - G[1])/np.sqrt(2); ax[r, 2].imshow(uniform_filter(sd, 5), cmap='gray_r', vmin=0, vmax=np.percentile(sd, 98))
        for c, z in ((3, R), (4, F)):
            m = gsd_map(z, edges, px); im = ax[r, c].imshow(np.argmin(np.abs(m[..., None] - levels), -1), cmap=cmap, norm=norm, interpolation='nearest')
        for a in ax[r]:
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values(): s.set_visible(False)
    for a, l in zip(ax[0], lab): a.set_title(l, pad=2)
    cax = fig.add_axes([.925, .04, .012, .86]); cb = fig.colorbar(im, cax=cax, ticks=range(len(levels))); cb.ax.set_yticklabels([f'{v:.2f}' for v in levels]); cb.set_label('GSD (m)', labelpad=1); cb.outline.set_linewidth(.4)
    fig.savefig(out); return fig

def fig_auc(S, out, scale=4):
    names = [n for n in LABEL if n in S]; nb = len(S[names[0]]['local']['auc_band']['twin']); e = band_edges(scale, nb)/(0.5/scale); x = (e[1:] + e[:-1])/2
    fig, ax = plt.subplots(figsize=(3.45, 2.2), gridspec_kw=dict(left=.115, right=.98, top=.98, bottom=.17))
    dash = {'ucm_bic': '-', 'ucm_real': '--', 'rss_bic': ':'}; keys = (('twin', BLUE, 'twin correlation (ours)'), ('band_energy', GREEN, 'band energy'), ('seed_std', ORANGE, 'seed standard deviation'))
    for key, c, l in keys:
        for n in names:
            q = np.array([np.nan if v is None else v for v in S[n]['local']['auc_band'][key]], float)
            ax.plot(x, q, dash[n], color=c, lw=1.3, marker=STYLE[n][1], ms=3.2, mew=0)
    ax.axhline(.5, color=GREY, lw=.8); ax.text(3.97, .49, 'chance', fontsize=7, va='top', ha='right', color=GREY)
    ax.set(xlabel='spatial frequency / LR Nyquist frequency', ylabel='AUC, unreliable detail', ylim=(.2, 1.0), xlim=(1, 4)); ax.set_yticks([.4, .6, .8, 1.0])
    h = [ax.plot([], [], '-', color=c, lw=2, label=l)[0] for _, c, l in keys] + [ax.plot([], [], dash[n], color=GREY, marker=STYLE[n][1], ms=3.2, mew=0, lw=1.1, label=LABEL[n])[0] for n in names]
    ax.legend(handles=h, loc='lower center', ncols=2, borderaxespad=.1, handlelength=2.2, labelspacing=.3, columnspacing=1.2)
    fig.savefig(out); return fig

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--list', required=True, help='UCMerced list with full paths'); p.add_argument('--samples', required=True, help='folder ucm_bic')
    p.add_argument('--results', default='results'); p.add_argument('--out', required=True); a = p.parse_args()
    plt.rcParams.update(RC); r, o = Path(a.results), Path(a.out); o.mkdir(parents=True, exist_ok=True)
    S = json.load(open(r/'summary.json')); D = {n: dict(np.load(r/f'{n}.npz')) for n in S}; k = S['ucm_bic']['kappa_wald']
    path = {Path(l.strip()).stem: l.strip() for l in open(a.list) if l.strip()}
    v = fig_concept(path['harbor58'], a.samples, k, (192, 256, 160, 224), .3, o/'fig1_concept.pdf')[1]
    json.dump({n: float(x) for n, x in v.items()}, open(r/'fig1_values.json', 'w'))
    fig_law(D, S, o/'fig2_law.pdf'); fig_maps([(path[n], a.samples, k) for n in ('airplane54', 'harbor58', 'agricultural08')], .3, o/'fig3_maps.pdf')
    fig_auc(S, o/'fig4_auc.pdf'); print('figures ->', o)

if __name__ == '__main__':
    main()
