"""Robustness of the Kirby result (Sections 3.1-3.3; Supplementary Table S1 graph rows).

- annual rhythm of head motion (mean FD, max FD, DVARS) with time trend and weekday only
- low-motion subsets (lower half of mean FD; mean FD < 0.2 mm)
- signal-quality covariates (tSNR, grand-mean intensity, signal amplitude) and mean connectivity
- each edge density separately
- mean connectivity and clustering coefficient
Needs results/ge_per_session_kirby.csv from 01_global_efficiency_cosinor.py.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
import config as C  # noqa: E402


def main():
    mot, keep, m = K.kirby_sessions()
    ge = pd.read_csv(K.out('ge_per_session_kirby.csv'))
    assert (ge.date.values == m.date.dt.strftime('%Y-%m-%d').values).all()
    N = K.kirby_nuisance(m)
    N0 = K.kirby_nuisance(m, motion=False)
    doy = m.date.dt.dayofyear.values
    rows = []

    def add(name, atlas, y, Nm, idx=None, shift=True):
        if idx is None:
            idx = np.ones(len(y), bool)
        r = K.cosinor(np.asarray(y)[idx], Nm[idx], doy[idx], shift_null=shift)
        rows.append(dict(analysis=name, atlas=atlas, n=int(idx.sum()), **r))
        return r

    # descriptive
    y = ge.GE_CC200.values
    r = K.cosinor(y, N, doy, shift_null=False)
    trough = (r['peak_doy'] + K.YEAR / 2) % K.YEAR
    print('GE CC200: mean %.3f, SD %.4f, amplitude %.4f = %.2f SD, peak-to-trough %.1f%% of mean, trough %s'
          % (y.mean(), y.std(ddof=1), r['amplitude'], r['amplitude'] / y.std(ddof=1), 200 * r['amplitude'] / y.mean(),
             (pd.Timestamp('2011-01-01') + pd.Timedelta(days=trough - 1)).strftime('%d %b')))
    print('r(GE CC200, mean FD) = %.2f' % np.corrcoef(y, m['Mean FD'])[0, 1])

    # head motion rhythm
    for col, lab in (('Mean FD', 'mean FD'), ('Max FD', 'max FD'), ('DVARS_BET', 'DVARS')):
        add('Motion rhythm: ' + lab, '-', m[col].values, N0)

    # low-motion subsets (primary model within the subset)
    fd = m['Mean FD'].values
    for atlas in ('CC200', 'Power272'):
        g = ge['GE_' + atlas].values
        add('Lower half of mean FD', atlas, g, N, fd <= np.median(fd))
        add('Mean FD < 0.2 mm', atlas, g, N, fd < 0.2)

    # signal quality and mean connectivity
    qc = pd.read_csv(C.KIRBY_QC)
    qc = qc.set_index('date').loc[ge.date]
    Q = np.column_stack([K.z(qc['median_voxel_tSNR']), K.z(qc['grand_mean_in_mask']),
                         K.z(qc['A424_median_parcel_IQR_gm10000'])])
    print('r(GE CC200, tSNR) = %.2f' % np.corrcoef(y, qc['median_voxel_tSNR'])[0, 1])
    meanconn = {}
    clust = {}
    perdens = {}
    for atlas in ('CC200', 'Power272'):
        ts = K.kirby_ts(atlas, keep)
        mc, cc, pdens = [], [], []
        for s in range(ts.shape[2]):
            Cm, _ = K.corr(ts[:, :, s])
            iu = np.triu_indices(Cm.shape[0], 1)
            mc.append(np.arctanh(np.clip(Cm[iu], -0.999999, 0.999999)).mean())
            cc.append(np.mean([K.clustering_from_adj(K.binarise(Cm, d)) for d in K.DENSITIES]))
            pdens.append([K.efficiency_from_adj(K.binarise(Cm, d)) for d in K.DENSITIES])
        meanconn[atlas], clust[atlas], perdens[atlas] = np.array(mc), np.array(cc), np.array(pdens)
        g = ge['GE_' + atlas].values
        NQ = np.column_stack([N, Q])
        add('+ tSNR, grand mean, signal amplitude', atlas, g, NQ)
        add('+ signal quality + mean connectivity', atlas, g, np.column_stack([NQ, K.z(meanconn[atlas])]), shift=False)
        for j, d in enumerate(K.DENSITIES):
            add('Density %d%% only' % round(100 * d), atlas, perdens[atlas][:, j], N, shift=False)
        add('Mean connectivity (Fisher z)', atlas, meanconn[atlas], N)
        add('Clustering coefficient', atlas, clust[atlas], N)
        print('%s: r(mean connectivity, mean FD) = %.2f, r(clustering, mean FD) = %.2f'
              % (atlas, np.corrcoef(meanconn[atlas], fd)[0, 1], np.corrcoef(clust[atlas], fd)[0, 1]))
    pd.DataFrame({'date': ge.date, 'meanconn_CC200': meanconn['CC200'], 'meanconn_Power272': meanconn['Power272'],
                  'clust_CC200': clust['CC200'], 'clust_Power272': clust['Power272']}).to_csv(
        K.out('graph_measures_kirby.csv'), index=False)
    R = pd.DataFrame(rows)
    R.to_csv(K.out('robustness_kirby.csv'), index=False)
    pd.set_option('display.width', 250)
    print(R[['analysis', 'atlas', 'n', 'F', 'df2', 'p', 'shift_p', 'peak', 'eta2']].to_string(
        index=False, float_format=lambda x: '%.4g' % x))


if __name__ == '__main__':
    main()
