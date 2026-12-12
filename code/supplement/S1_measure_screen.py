"""Supplementary S1: screen of connectivity, graph, haemodynamic and amplitude measures for an annual
rhythm (Kirby, primary cosinor model), and the SIMON screen (Table S2).

Measures per session
- mean connectivity: mean Fisher z over all region pairs (CC200, Power 272)
- global efficiency, clustering coefficient: binary graphs at 5-20 % density, averaged (CC200, Power 272)
- modularity: Newman's Q of the Power network partition on the binary graphs (Power 272)
- system segregation: (mean within-network z - mean between-network z) / mean within-network z,
  positive correlations only (Chan et al., 2014) (Power 272)
- haemodynamic response height, time to peak and full width at half maximum: whole-brain means of the
  region-wise estimates from the blind deconvolution (Power 272 regions)
- directed connectivity: mean absolute off-diagonal coefficient of a first-order vector autoregressive
  model of the mean time series of the Power networks
- ALFF and fALFF: non-deconvolved A424 series; amplitude in 0.01-0.08 Hz, and its ratio to 0-0.25 Hz,
  averaged over regions; regional ALFF and fALFF patterns summarised by their first principal component
False-discovery rate (Benjamini-Hochberg) over all tests of the screen, for parametric and shift p.
Writes results/measures_per_session_kirby.csv (used by S5).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
import config as C  # noqa: E402
from S2_robustness_extra import a424_series  # noqa: E402


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def power_networks():
    net = sio.loadmat(C.PP272_NETWORKS)
    ids = net['pp272_netID'].ravel().astype(int)
    return ids


def modularity(A, labels):
    m2 = A.sum()
    k = A.sum(1)
    same = labels[:, None] == labels[None, :]
    return ((A - np.outer(k, k) / m2) * same).sum() / m2


def segregation(Cm, labels):
    Z = np.arctanh(np.clip(Cm, -0.999999, 0.999999))
    Z[Z < 0] = 0
    iu = np.triu_indices(len(labels), 1)
    same = labels[iu[0]] == labels[iu[1]]
    w, b = Z[iu][same].mean(), Z[iu][~same].mean()
    return (w - b) / w


def var1_directed(ts, labels):
    nets = [l for l in np.unique(labels) if l != 14]                         # exclude 'Uncertain'
    X = np.column_stack([ts[:, labels == l].mean(1) for l in nets])
    X = (X - X.mean(0)) / X.std(0)
    B = np.linalg.lstsq(X[:-1], X[1:], rcond=None)[0]
    return np.abs(B[~np.eye(len(nets), dtype=bool)]).mean()


def alff(ts, tr=2.0):
    x = ts - ts.mean(0)
    f = np.fft.rfftfreq(len(x), tr)
    amp = np.abs(np.fft.rfft(x, axis=0)) / len(x)
    low = (f >= 0.01) & (f <= 0.08)
    tot = (f > 0) & (f <= 0.25)
    a = amp[low].sum(0)
    return a, a / amp[tot].sum(0)


def hrf_params(path):
    """Whole-brain mean (over Power 272 regions) of the blind-deconvolution HRF estimates per run:
    columns height (RH), time to peak (TTP), full width at half maximum (FWHM)."""
    M = sio.loadmat(path)
    return np.column_stack([np.nanmean(M[k], 0) for k in ('RH_pp272', 'TTP_pp272', 'FWHM_pp272')])


def simon_runs_to_days(H, ph):
    """SIMON HRF files hold one column per run (folders data/ses-*, sorted); average the runs of each scan day."""
    runs = sorted(os.path.basename(d) for d in glob.glob(os.path.join(C.SIMON_CONF, 'ses-*')))
    assert len(runs) == len(H), (len(runs), len(H))
    num = np.array([int(''.join(ch for ch in r.replace('ses-', '') if ch.isdigit())) for r in runs])
    out = []
    for sess in ph['Session']:
        ids = [int(x) for x in sess.replace('ses-', '').split('-')]
        out.append(H[np.isin(num, ids)].mean(0))
    return np.array(out)


def kirby_measures(m, keep):
    ids = power_networks()
    ge = pd.read_csv(K.out('ge_per_session_kirby.csv'))
    gm = pd.read_csv(K.out('graph_measures_kirby.csv'))
    out = pd.DataFrame({'date': ge.date,
                        'Mean connectivity, CC200': gm.meanconn_CC200, 'Mean connectivity, Power 272': gm.meanconn_Power272,
                        'Global efficiency, CC200': ge.GE_CC200, 'Global efficiency, Power 272': ge.GE_Power272,
                        'Clustering coefficient, CC200': gm.clust_CC200, 'Clustering coefficient, Power 272': gm.clust_Power272})
    ts = K.kirby_ts('Power272', keep)
    mod, seg, dirc, wn = [], [], [], []
    nets = [l for l in np.unique(ids) if l not in (6, 14)]
    for s in range(ts.shape[2]):
        Cm, _ = K.corr(ts[:, :, s])
        mod.append(np.mean([modularity(K.binarise(Cm, d), ids) for d in K.DENSITIES]))
        seg.append(segregation(Cm, ids))
        dirc.append(var1_directed(ts[:, :, s], ids))
        Z = np.arctanh(np.clip(Cm, -0.999999, 0.999999))
        wn.append([Z[np.ix_(ids == l, ids == l)][np.triu_indices((ids == l).sum(), 1)].mean() for l in nets])
    out['Modularity (Power networks)'] = mod
    out['System segregation'] = seg
    hp = hrf_params(os.path.join(C.DATA_ROOT, 'Kirby_data', '_FINAL', 'HRF_parameters_all_pp272.mat'))[keep]
    out['Haemodynamic response height'] = hp[:, 0]
    out['Haemodynamic time to peak'] = hp[:, 1]
    out['Haemodynamic response width'] = hp[:, 2]
    out['Directed connectivity'] = dirc
    A = a424_series(ge.date.values)
    af = np.array([alff(A[s]) for s in range(len(A))])               # sessions x 2 x regions
    out['ALFF'] = af[:, 0].mean(1)
    out['fALFF'] = af[:, 1].mean(1)
    out['Regional ALFF, component 1'] = PCA(1).fit_transform(K.z(af[:, 0]) if False else (af[:, 0] - af[:, 0].mean(0)) / af[:, 0].std(0))[:, 0]
    out['Regional fALFF, component 1'] = PCA(1).fit_transform((af[:, 1] - af[:, 1].mean(0)) / af[:, 1].std(0))[:, 0]
    net = sio.loadmat(C.PP272_NETWORKS)
    names = {}
    for k, i in enumerate(net['pp272_netID'].ravel()):
        nm = net['pp272_netName'][k, 1]
        names[int(i)] = str(np.ravel(nm)[0]) if np.size(nm) else str(i)
    wn = np.array(wn)
    for j, l in enumerate(nets):
        out[f'Within-network connectivity: {names[int(l)]}'] = wn[:, j]
    return out


def main():
    mot, keep, m = K.kirby_sessions()
    N = K.kirby_nuisance(m)
    doy = m.date.dt.dayofyear.values
    meas = kirby_measures(m, keep)
    meas.to_csv(K.out('measures_per_session_kirby.csv'), index=False)
    screen = [c for c in meas.columns if c != 'date' and not c.startswith('Within-network')]
    rows = []
    for c in screen:
        r = K.cosinor(meas[c].values, N, doy)
        rows.append(dict(measure=c, r_meanFD=np.corrcoef(meas[c], m['Mean FD'])[0, 1], **r))
    R = pd.DataFrame(rows)
    R['q_parametric'] = bh(R.p)
    R['q_shift'] = bh(R.shift_p)
    R.to_csv(K.out('S1_measure_screen_kirby.csv'), index=False)
    pd.set_option('display.width', 250)
    print(R[['measure', 'F', 'p', 'shift_p', 'peak', 'eta2', 'r_meanFD', 'q_parametric', 'q_shift']].to_string(
        index=False, float_format=lambda x: '%.3g' % x))
    # yearly peaks of haemodynamic time to peak
    blocks = K.kirby_blocks(m)
    for y in (2010, 2011, 2012):
        i = blocks == y
        print('time to peak, block %d: peak %s' % (y, K.cosinor(meas['Haemodynamic time to peak'].values[i], N[i][:, [0, 3, 4, 5]],
                                                                 doy[i], shift_null=False)['peak']))
    # SIMON screen (Power 272)
    ph = K.simon_sessions()
    sge = pd.read_csv(K.out('ge_per_session_simon.csv'))
    NS = K.simon_nuisance(ph, sge.empty_Power272)
    sdoy = ph.date.dt.dayofyear.values
    cells = K.simon_cells('Power272')
    mc, cc = [], []
    for c in cells:
        Cm, _ = K.corr(c)
        iu = np.triu_indices(Cm.shape[0], 1)
        mc.append(np.arctanh(np.clip(Cm[iu], -0.999999, 0.999999)).mean())
        cc.append(np.mean([K.clustering_from_adj(K.binarise(Cm, d)) for d in K.DENSITIES]))
    hs = simon_runs_to_days(hrf_params(os.path.join(C.DATA_ROOT, 'SIMON_data', '_FINAL', 'HRF_parameters_all_pp272.mat')), ph)
    srows = []
    for lab, v in (('Mean connectivity', mc), ('Clustering coefficient', cc), ('Haemodynamic time to peak', hs[:, 1]),
                   ('Haemodynamic response height', hs[:, 0]), ('Haemodynamic response width', hs[:, 2])):
        srows.append(dict(measure=lab, **K.cosinor(np.asarray(v), NS, sdoy, shift_null=False)))
    S = pd.DataFrame(srows)
    S.to_csv(K.out('S1_measure_screen_simon.csv'), index=False)
    print(S[['measure', 'F', 'p', 'peak', 'eta2']].to_string(index=False, float_format=lambda x: '%.3g' % x))
    print('SIMON mean connectivity by manufacturer:', pd.Series(mc).groupby(ph.manufacturer.values).mean().round(2).to_dict())
    tr = ph['TR'].values
    print('SIMON r(time to peak, TR) = %.2f; mean FD annual p = %.2f'
          % (np.corrcoef(hs[:, 1], tr)[0, 1], K.cosinor(ph.mean_FD.values, np.delete(NS, [2], 1), sdoy, shift_null=False)['p']))


if __name__ == '__main__':
    main()
