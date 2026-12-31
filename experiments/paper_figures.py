"""Final figures 2 and 4 and Table I of the paper, with ResShift and StableSR-Turbo, from the five .npz files.

Expects ucm_bic, rss_bic, ucm_real, aid_stablesr and ucm_stablesr (.npz) in --results; writes summary_all.json there.
kappa_C is fitted with HR images on one data set and used on the other data set of the same generator.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
import matplotlib.pyplot as plt
from twingsd import band_edges, above_lr_nyquist
from experiments import summarize
from experiments.summarize import gsd

RC = {'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 8,
      'axes.titlesize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
      'axes.spines.right': False, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'lines.linewidth': 1.2,
      'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.dpi': 400}
BLUE, ORANGE, GREEN, GREY = '#1B4F8A', '#D0601F', '#2A9D7F', '#6B6B6B'
CONF = {'ucm_bic': ('ResShift-B', 'UCMerced', BLUE, 'o'), 'rss_bic': ('ResShift-B', 'RSSCN7', BLUE, '^'), 'ucm_real': ('ResShift-R', 'UCMerced', ORANGE, 'D'),
        'aid_stablesr': ('StableSR', 'AID', GREEN, 's'), 'ucm_stablesr': ('StableSR', 'UCMerced', GREEN, 'o')}
OTHER = {'ucm_bic': 'rss_bic', 'rss_bic': 'ucm_bic', 'aid_stablesr': 'ucm_stablesr', 'ucm_stablesr': 'aid_stablesr'}
name = lambda n: f'{CONF[n][0]}, {CONF[n][1]}'

def fig_law(D, S, out):
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.5), gridspec_kw=dict(width_ratios=[1.05, 1.05, .9], wspace=.36, left=.055, right=.995, top=.925, bottom=.155))
    r = np.linspace(1e-3, 1, 200); done = set()
    for n, (g, d, c, mk) in CONF.items():
        q = D[n]; m = above_lr_nyquist(q['R'].shape[1], int(q['scale']))
        ax[0].plot(q['R'][:, m].ravel(), q['F'][:, m].ravel(), mk, ms=1.2, mew=0, alpha=.25, color=c, rasterized=True)
    for n, (g, d, c, mk) in CONF.items():
        ax[0].plot(r, r**S[n]['kappa_hr'], color=c, lw=1.5, ls='-' if d == 'UCMerced' else '--')
        if g not in done: ax[0].plot([], [], color=c, lw=1.5, label=g); done.add(g)
    ax[0].plot(r, np.sqrt(r), color='k', lw=1, ls=':'); ax[0].plot(r, r, color='k', lw=.8, ls=(0, (6, 2)))
    ax[0].text(.17, .60, 'bound $\\sqrt{R}$', rotation=40, fontsize=7); ax[0].text(.40, .475, 'calibrated $R$', rotation=42, fontsize=7)
    ax[0].legend(loc='upper left', bbox_to_anchor=(-.01, 1.02), handlelength=1.3, borderaxespad=0, labelspacing=.25)
    ax[0].set(xlim=(0, 1.01), ylim=(-.15, 1.02), xlabel='twin correlation $R$ (seeds 1, 2)', ylabel='correlation with HR $F$ (seed 3)')
    hi = 1
    for n, o in OTHER.items():
        g, d, c, mk = CONF[n]; me, pr = gsd(D[n]['F']), gsd(np.clip(D[n]['R'], 1e-9, 1)**S[o]['kappa_hr']); hi = max(hi, me.max(), pr.max())
        ax[1].plot(me, pr, mk, ms=3, mew=.35 if d != 'UCMerced' else .3, mec='w', color=c, alpha=.85, label=name(n))
    ax[1].plot([1, hi], [1, hi], color=GREY, lw=.8); ax[1].set(xlabel='measured GSD / nominal GSD', ylabel='trusted GSD / nominal GSD', xlim=(.95, hi*1.03), ylim=(.95, hi*1.13))
    ax[1].legend(loc='upper left', bbox_to_anchor=(-.01, 1.02), handletextpad=.1, borderaxespad=0, labelspacing=.25)
    for i, n in enumerate(CONF):
        g, d, c, mk = CONF[n]
        for key, dy, fc in (('kappa_hr', .15, c), ('kappa_wald', -.15, 'w')):
            v, q = S[n][key], S[n][key + '_ci']; ax[2].plot(q, [-i + dy]*2, color=c, lw=1.2); ax[2].plot(v, -i + dy, mk, color=c, mfc=fc, ms=4.5)
    ax[2].axvline(1, color='k', lw=.8, ls=(0, (6, 2))); ax[2].text(1.08, .56, 'calibrated', fontsize=7, va='center')
    ax[2].set_yticks([-i for i in range(5)]); ax[2].set_yticklabels([name(n).replace(', ', '\n') for n in CONF]); ax[2].set(xlabel='overconfidence exponent $\\kappa$', ylim=(-4.5, .75), xlim=(.5, 6.5))
    ax[2].plot([], [], 'o', color=GREY, ms=4.5, label='fitted with HR'); ax[2].plot([], [], 'o', color=GREY, mfc='w', ms=4.5, label='fitted on LR only')
    ax[2].legend(loc='lower center', bbox_to_anchor=(.42, .985), ncols=2, handletextpad=.1, columnspacing=.8, borderaxespad=0)
    for i, q in enumerate(ax): q.text(-.02 if i < 2 else -.42, 1.03, f'({"abc"[i]})', transform=q.transAxes, fontweight='bold', ha='right')
    fig.savefig(out); return fig

def fig_auc(S, out, scale=4):
    nb = 6; e = band_edges(scale, nb)/(0.5/scale); x = (e[1:] + e[:-1])/2
    fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.9), sharey=True, gridspec_kw=dict(left=.12, right=.985, top=.92, bottom=.365, wspace=.08))
    keys = (('twin', '#1B4F8A', '-', 'twin correlation (ours)'), ('band_energy', '#8A8A8A', '--', 'band energy'), ('seed_std', '#D0601F', ':', 'seed std. deviation'))
    for a, pair, t in ((ax[0], ('ucm_bic', 'rss_bic'), 'ResShift-B'), (ax[1], ('ucm_stablesr', 'aid_stablesr'), 'StableSR')):
        for key, c, ls, _ in keys:
            for n, mfc in zip(pair, (c, 'w')):
                q = np.array([np.nan if v is None else v for v in S[n]['local']['auc_band'][key]], float); a.plot(x, q, ls, color=c, lw=1.2, marker='o', mfc=mfc, ms=3.4, mew=.8)
        a.axhline(.5, color='k', lw=.6); a.set(xlim=(1, 4), ylim=(.42, 1)); a.set_title(t, pad=3); a.set_yticks([.5, .6, .7, .8, .9, 1.0])
    ax[0].set_ylabel('AUC, unreliable detail'); fig.text(.55, .195, 'spatial frequency / LR Nyquist frequency', ha='center', fontsize=8)
    h = [plt.Line2D([], [], color=c, ls=ls, lw=1.4, label=l) for _, c, ls, l in keys] + [plt.Line2D([], [], ls='', marker='o', color='k', mfc=m, ms=3.4, label=l) for m, l in (('k', 'UCMerced'), ('w', 'RSSCN7 or AID'))]
    fig.legend(handles=h, loc='lower center', ncols=3, borderaxespad=.1, handlelength=1.8, labelspacing=.25, columnspacing=1, handletextpad=.4)
    fig.savefig(out); return fig

def table(D, S):
    R = [('A single image', None), ('Spectral sharpness', 'sharpness'),
         ('Two seeds, no HR image at all', None), ('Seed standard deviation~\\cite{donike2025ldsr}', 'seed_std'), ('Bound $\\sqrt R$', 'bound'), ('Twins, $\\kappa=1$', 'calibrated'), ('Twins, $\\kappa_{\\mathrm W}$ (fitted on LR only)', 'wald'),
         ('HR images of the other data set', None), ('Median GSD of the other set', 'median_other'), ('\\textbf{Twins, $\\kappa_{\\mathrm C}$ (calibrated once)}', 'transfer'),
         ('HR images of the same data set (reference)', None), ('Median GSD of the same set', 'constant_median_hr'), ('Twins, $\\kappa$ fitted in place', 'hr')]
    for n in CONF:
        if n in OTHER:
            me = gsd(D[n]['F']); S[n]['gsd']['median_other'] = dict(mape=float(100*np.mean(np.abs(np.median(gsd(D[OTHER[n]]['F']))/me - 1))))
    L = ['\\begin{tabular}{@{}l' + 'cc'*5 + '@{}}', '\\toprule', ' & \\multicolumn{4}{c}{ResShift-B} & \\multicolumn{2}{c}{ResShift-R} & \\multicolumn{4}{c}{StableSR-Turbo}\\\\',
         '\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-11}', ' & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{CONF[n][1]}}}' for n in CONF) + '\\\\', 'Indicator' + ' & $\\rho_{\\mathrm s}$ & MAPE'*5 + '\\\\', '\\midrule']
    for lab, k in R:
        if k is None: L.append(f'\\multicolumn{{11}}{{@{{}}l}}{{\\textit{{{lab}}}}}\\\\'); continue
        b = '\\mathbf' if k == 'transfer' else ''; c = []
        for n in CONF:
            d = S[n]['gsd'].get(k, {}); c += [f"${b}{{{d['spearman']:.2f}}}$" if 'spearman' in d else '--', f"${b}{{{d['mape']:.1f}}}$" if 'mape' in d else '--']
        L.append(f'\\quad {lab} & ' + ' & '.join(c) + '\\\\')
    return '\n'.join(L + ['\\bottomrule', '\\end{tabular}']) + '\n'

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('--results', default='results'); p.add_argument('--out', required=True)
    a = p.parse_args(argv); r, o = Path(a.results), Path(a.out); (o/'figures').mkdir(parents=True, exist_ok=True); (o/'tables').mkdir(exist_ok=True)
    S = summarize.main([str(r/f'{n}.npz') for n in CONF] + ['--out', str(r/'summary_all.json')]); D = {n: dict(np.load(r/f'{n}.npz')) for n in CONF}
    with plt.rc_context(RC):
        figs = fig_law(D, S, o/'figures'/'fig2_law.pdf'), fig_auc(S, o/'figures'/'fig4_auc.pdf')
    (o/'tables'/'tab_gsd.tex').write_text(table(D, S)); json.dump(S, open(r/'summary_all.json', 'w'), indent=1); return S, figs

if __name__ == '__main__':
    matplotlib.use('Agg'); main()
