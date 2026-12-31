"""LaTeX tables of the paper from results/summary.json and results/fusion_*.csv."""
import argparse, json
from pathlib import Path
import pandas as pd

CONF = [('ucm_bic', 'UCMerced, B'), ('rss_bic', 'RSSCN7, B'), ('ucm_real', 'UCMerced, R')]
ROWS = [('A single image', None), ('High-frequency energy', 'hf_energy'), ('Spectral sharpness', 'sharpness'),
        ('Two seeds', None), ('Seed std. deviation~\\cite{donike2025ldsr}', 'seed_std'), ('Bound $\\sqrt R$', 'bound'),
        ('Twins, $\\kappa=1$', 'calibrated'), ('\\textbf{Twins, $\\kappa_{\\mathrm W}$ (LR only)}', 'wald'),
        ('HR images used for calibration', None), ('Twins, $\\kappa$ of other set', 'transfer'),
        ('Twins, $\\kappa$ of same set', 'hr'), ('Median measured GSD', 'constant_median_hr')]

def gsd_table(S):
    conf = [c for c in CONF if c[0] in S]
    L = ['\\begin{tabular}{@{}l' + 'cc'*len(conf) + '@{}}', '\\toprule',
         ' & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{n}}}' for _, n in conf) + '\\\\',
         ''.join(f'\\cmidrule(lr){{{2 + 2*i}-{3 + 2*i}}}' for i in range(len(conf))),
         'Indicator' + ' & $\\rho_{\\mathrm s}$ & MAPE'*len(conf) + '\\\\', '\\midrule']
    for lab, k in ROWS:
        if k is None:
            L.append(f'\\multicolumn{{{1 + 2*len(conf)}}}{{@{{}}l}}{{\\textit{{{lab}}}}}\\\\'); continue
        cells = []
        for c, _ in conf:
            d = S[c]['gsd'].get(k, {}); b = '\\mathbf' if k == 'wald' else ''
            cells += [f"${b}{{{d['spearman']:.2f}}}$" if 'spearman' in d else '--', f"${b}{{{d['mape']:.1f}}}$" if 'mape' in d else '--']
        L.append(f'\\quad {lab} & ' + ' & '.join(cells) + '\\\\')
    return '\n'.join(L + ['\\bottomrule', '\\end{tabular}'])

def fusion_table(files):
    T = {n: pd.read_csv(f).groupby(['branch', 'method'])[['PSNR_Y', 'SSIM_Y']].mean() for n, f in files}
    R = [('Mean of $K=4$ outputs', ('generative', 'mean of K')), None, ('Projected bicubic $\\bx_{\\mathrm r}$', ('bicubic', 'regression')),
         ('\\quad + one weight, fitted with HR', ('bicubic', 'scalar weight (HR)')), ('\\quad + gains (\\ref{eq:gain}), $\\kappa=1$, no HR', ('bicubic', 'ring gain, kappa=1')),
         ('\\quad + gains (\\ref{eq:gain}), $\\kappa_{\\mathrm W}$, no HR', ('bicubic', 'ring gain, kappa')),
         ('\\quad + ring oracle, HR', ('bicubic', 'ring gain, HR oracle')), None, ('SwinIR~\\cite{liang2021swinir} $\\bx_{\\mathrm r}$', ('network', 'regression')),
         ('\\quad + one weight, fitted with HR', ('network', 'scalar weight (HR)')), ('\\quad + gains (\\ref{eq:gain}), $\\kappa=1$, no HR', ('network', 'ring gain, kappa=1')),
         ('\\quad + gains (\\ref{eq:gain}), $\\kappa_{\\mathrm W}$, no HR', ('network', 'ring gain, kappa')), ('\\quad + ring oracle, HR', ('network', 'ring gain, HR oracle'))]
    L = ['\\begin{tabular}{@{}l' + 'cc'*len(files) + '@{}}', '\\toprule', ' & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{n}}}' for n, _ in files) + '\\\\',
         ''.join(f'\\cmidrule(lr){{{2 + 2*i}-{3 + 2*i}}}' for i in range(len(files))), 'Estimate' + ' & PSNR & SSIM'*len(files) + '\\\\', '\\midrule']
    for r in R:
        if r is None: L.append('\\addlinespace[2pt]'); continue
        L.append(r[0] + ' & ' + ' & '.join(f"{T[n].loc[r[1], 'PSNR_Y']:.2f} & {T[n].loc[r[1], 'SSIM_Y']:.3f}" for n, _ in files) + '\\\\')
    return '\n'.join(L + ['\\bottomrule', '\\end{tabular}'])

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--results', default='results'); p.add_argument('--out', required=True); a = p.parse_args()
    o = Path(a.out); o.mkdir(parents=True, exist_ok=True); r = Path(a.results)
    (o/'tab_gsd.tex').write_text(gsd_table(json.load(open(r/'summary.json'))) + '\n')
    (o/'tab_fusion.tex').write_text(fusion_table([('UCMerced', r/'fusion_ucm.csv'), ('RSSCN7', r/'fusion_rss.csv')]) + '\n')
