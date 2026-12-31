"""Turn the .npz files of evaluate.py into the numbers of the paper (results/summary.json) with bootstrap intervals."""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twingsd import fit_kappa, above_lr_nyquist, trusted_gsd

def auc(score, positive):
    r = rankdata(score); n1, n0 = positive.sum(), (~positive).sum()
    return float((r[positive].sum() - n1*(n1 + 1)/2)/(n1*n0))

def gsd(curves, tau=0.5):
    """Relative GSD: 1 is the nominal GSD of the SR grid, `scale` the GSD of the LR input."""
    return np.array([trusted_gsd(c, 1.0, tau) for c in curves])

def analyse(D, kappa_other=None, B=1000, tau=0.5, seed=0, min_blocks=50):
    s = int(D['scale']); m, mr = above_lr_nyquist(D['R'].shape[1], s), above_lr_nyquist(D['r_R'].shape[1], s)
    R, F, rR, rF = np.clip(D['R'], 1e-9, 1), D['F'], np.clip(D['r_R'], 1e-9, 1), D['r_F']; n = len(R)
    k_hr, k_wald = fit_kappa(R, F, m), fit_kappa(rR, rF, mr)
    rng = np.random.default_rng(seed); bs = [rng.integers(0, n, n) for _ in range(B)]
    ci = lambda f: [float(v) for v in np.percentile([f(i) for i in bs], [2.5, 97.5])]
    meas = gsd(F, tau); out = dict(n=n, tau=tau, kappa_hr=k_hr, kappa_wald=k_wald, kappa_hr_ci=ci(lambda i: fit_kappa(R[i], F[i], m)),
                                   kappa_wald_ci=ci(lambda i: fit_kappa(rR[i], rF[i], mr)))
    out['bound_violations'] = float((F[:, m] > np.sqrt(R[:, m])).mean()); out['pairs'] = int(m.sum()*n)
    out['bound_worst_margin'] = float((F[:, m] - np.sqrt(R[:, m])).max())
    A, V = np.maximum(D['full_A'], 0), D['full_V']                    # both sides averaged over all seeds, closer to the expectation
    allF, allB = D['full_S']/np.sqrt(np.maximum((A + V)*D['full_E'], 1e-12)), np.sqrt(A/np.maximum(A + V, 1e-12))
    out['bound_violations_all_seeds'] = float((allF[:, m] > allB[:, m]).mean()); out['bound_worst_margin_all_seeds'] = float((allF - allB)[:, m].max())
    var = ((F[:, m] - F[:, m].mean())**2).sum()
    rmse = lambda P: float(np.sqrt(((F - P)[:, m]**2).mean())); r2 = lambda P: float(1 - ((F - P)[:, m]**2).sum()/var)
    out['law'] = {k: dict(rmse=rmse(P), r2=r2(P)) for k, P in dict(hr=R**k_hr, wald=R**k_wald, calibrated=R, mean_curve_hr=np.repeat(F.mean(0)[None], n, 0)).items()}
    out['measured_gsd'] = dict(median=float(np.median(meas)), q=[float(v) for v in np.percentile(meas, [5, 25, 75, 95])], min=float(meas.min()), max=float(meas.max()))
    preds = dict(bound=R**0.5, calibrated=R, wald=R**k_wald, hr=R**k_hr)
    if kappa_other is not None:
        preds['transfer'] = R**kappa_other
    out['gsd'] = {}
    for k, P in preds.items():
        v = gsd(P, tau)
        out['gsd'][k] = dict(spearman=float(spearmanr(v, meas)[0]), mape=float(100*np.mean(np.abs(v/meas - 1))), bias=float(100*np.mean(v/meas - 1)),
                             spearman_ci=ci(lambda i, v=v: spearmanr(v[i], meas[i])[0]), mape_ci=ci(lambda i, v=v: 100*np.mean(np.abs(v[i]/meas[i] - 1))))
    c = np.median(meas); out['gsd']['constant_median_hr'] = dict(mape=float(100*np.mean(np.abs(c/meas - 1))))
    for k, x in dict(sharpness=0.5/D['sharp'], hf_energy=-D['hf'], seed_std=D['sd']).items():
        out['gsd'][k] = dict(spearman=float(spearmanr(x, meas)[0]), spearman_ci=ci(lambda i, x=x: spearmanr(x[i], meas[i])[0]))
    out['gsd']['sharpness']['mape'] = float(100*np.mean(np.abs(0.5/D['sharp']/meas - 1)))
    out['gsd']['sharpness']['median'] = float(np.median(0.5/D['sharp']))
    lR, lF, lP, lsd = D['loc_R'], D['loc_F'], D['loc_P'], D['loc_sd']; bad = lF < tau
    ind = dict(twin=-lR, seed_std=lsd, band_energy=-lP)
    out['local'] = dict(blocks=int(bad.size), unreliable=float(bad.mean()), auc={}, auc_band={})
    for k, x in ind.items():
        out['local']['auc'][k] = auc(x.ravel(), bad.ravel())
        out['local']['auc_band'][k] = [auc(x[:, b].ravel(), bad[:, b].ravel()) if min(bad[:, b].sum(), (~bad[:, b]).sum()) >= min_blocks else None
                                       for b in range(x.shape[1])]
    out['local']['reliable_blocks_per_band'] = [int(v) for v in (~bad).sum((0, 2, 3))]
    out['local']['auc_ci'] = {k: [float(v) for v in np.percentile([auc(x[i].ravel(), bad[i].ravel()) for i in bs[:200]], [2.5, 97.5])] for k, x in ind.items()}
    out['local']['spearman_std_vs_rms_error'] = float(spearmanr(lsd[:, 0].ravel(), D['loc_err'][:, 0].ravel())[0])
    out['twin_psnr'] = float(10*np.log10(255**2/D['twin_mse']).mean()); out['true_psnr'] = float(10*np.log10(255**2/D['true_mse']).mean())
    out['tau_sweep'] = {}
    for t in (0.3, 0.5, 0.7):
        me = gsd(F, t); v = gsd(R**k_wald, t)
        out['tau_sweep'][str(t)] = dict(spearman=float(spearmanr(v, me)[0]), mape=float(100*np.mean(np.abs(v/me - 1))))
    return out

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('npz', nargs='+'); p.add_argument('--out', default='results/summary.json'); p.add_argument('--bootstrap', type=int, default=1000)
    a = p.parse_args(argv)
    D = {Path(f).stem: dict(np.load(f, allow_pickle=False)) for f in a.npz}
    k = {n: fit_kappa(np.clip(d['R'], 1e-9, 1), d['F'], above_lr_nyquist(d['R'].shape[1], int(d['scale']))) for n, d in D.items()}
    S = {}
    for n, d in D.items():
        gen = n.split('_', 1)[1]; other = [k[o] for o in D if o != n and o.split('_', 1)[1] == gen]   # same generator, other data set
        S[n] = analyse(d, float(np.mean(other)) if other else None, a.bootstrap)
    json.dump(S, open(a.out, 'w'), indent=1); return S

if __name__ == '__main__':
    main()
