"""Main result (Table 1, Sections 3.1, 3.3 year blocks, 3.4 pooling).

Global efficiency per session (Pearson correlation, binarised at 5/10/15/20 % density, unweighted
global efficiency averaged over densities), then the cosinor model with a circular-shift null.
Writes results/ge_per_session_kirby.csv, results/ge_per_session_simon.csv, results/table1_cosinor.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402

ATLASES = ('CC200', 'Power272')


def kirby():
    mot, keep, m = K.kirby_sessions()
    N = K.kirby_nuisance(m)
    doy = m.date.dt.dayofyear.values
    tab = pd.DataFrame({'date': m.date.dt.strftime('%Y-%m-%d'), 'mean_FD': m['Mean FD'],
                        'max_FD': m['Max FD'], 'DVARS': m['DVARS_BET']})
    rows = []
    for atlas in ATLASES:
        ts = K.kirby_ts(atlas, keep)
        ge = np.array([K.global_efficiency(ts[:, :, s])[0] for s in range(len(m))])
        tab['GE_' + atlas] = ge
        r = K.cosinor(ge, N, doy)
        r['peak_95CI'] = '%s to %s' % K.bootstrap_peak(ge, N, doy)
        rows.append(dict(dataset='Kirby', atlas=atlas, model='Primary', n=len(m), **r))
        rows.append(dict(dataset='Kirby', atlas=atlas, model='No motion covariates', n=len(m),
                         **K.cosinor(ge, K.kirby_nuisance(m, motion=False), doy, shift_null=False)))
        blocks = K.kirby_blocks(m)
        for y, lab in ((2010, 'Dec 2009-2010 only'), (2011, '2011 only'), (2012, '2012 only')):
            i = blocks == y
            rows.append(dict(dataset='Kirby', atlas=atlas, model=lab, n=int(i.sum()),
                             **K.cosinor(ge[i], N[i][:, [0, 3, 4, 5]], doy[i], shift_null=False)))
    tab.to_csv(K.out('ge_per_session_kirby.csv'), index=False)
    print('Kirby GE CC200 mean %.3f SD %.4f; r(CC200, Power272) = %.2f'
          % (tab.GE_CC200.mean(), tab.GE_CC200.std(), np.corrcoef(tab.GE_CC200, tab.GE_Power272)[0, 1]))
    return tab, N, doy, rows


def simon():
    ph = K.simon_sessions()
    doy = ph.date.dt.dayofyear.values
    tab = pd.DataFrame({'date': ph.date.dt.strftime('%Y-%m-%d'), 'session': ph['Session'],
                        'manufacturer': ph['manufacturer'], 'model': ph['man_model_name'],
                        'mean_FD': ph['mean_FD'], 'volumes': ph['No. of timepoints']})
    rows, Ns = [], {}
    for atlas in ATLASES:
        cells = K.simon_cells(atlas)
        g = [K.global_efficiency(c) for c in cells]
        tab['GE_' + atlas] = [x[0] for x in g]
        tab['empty_' + atlas] = [x[1] for x in g]
        tab['GEkeepempty_' + atlas] = [K.global_efficiency(c, keep_empty=True)[0] for c in cells]
        N1 = K.simon_nuisance(ph, tab['empty_' + atlas])
        Ns[atlas] = N1
        rows.append(dict(dataset='SIMON', atlas=atlas, model='Primary', n=len(ph),
                         **K.cosinor(tab['GE_' + atlas].values, N1, doy)))
        rows.append(dict(dataset='SIMON', atlas=atlas, model='Scanner model as fixed effect', n=len(ph),
                         **K.cosinor(tab['GE_' + atlas].values, K.simon_nuisance(ph, None, model=True), doy,
                                     shift_null=False)))
        rows.append(dict(dataset='SIMON', atlas=atlas, model='Empty regions kept as isolated nodes (Suppl. S2)',
                         n=len(ph), **K.cosinor(tab['GEkeepempty_' + atlas].values, N1, doy)))
    tab.to_csv(K.out('ge_per_session_simon.csv'), index=False)
    return tab, Ns, doy, rows


def pooled(kt, NK, dk, stab, NS, ds):
    rows = []
    for atlas in ATLASES:
        y = np.concatenate([K.z(kt['GE_' + atlas]), K.z(stab['GE_' + atlas])])
        nk, ns = len(kt), len(stab)
        N = np.zeros((nk + ns, NK.shape[1] + NS[atlas].shape[1]))
        N[:nk, :NK.shape[1]] = NK
        N[nk:, NK.shape[1]:] = NS[atlas]
        doy = np.concatenate([dk, ds])
        rows.append(dict(dataset='Pooled', atlas=atlas, model='Common annual term', n=nk + ns,
                         **K.cosinor(y, N, doy)))
        S = K.annual(doy)
        isS = np.r_[np.zeros(nk), np.ones(ns)][:, None]
        F, df, _ = K._F(y, np.column_stack([N, S]), S * isS)
        rows.append(dict(dataset='Pooled', atlas=atlas, model='Dataset x annual interaction', n=nk + ns,
                         F=F, df1=2, df2=df, p=K.st.f.sf(F, 2, df)))
    return rows


if __name__ == '__main__':
    kt, NK, dk, r1 = kirby()
    stab, NS, ds, r2 = simon()
    r3 = pooled(kt, NK, dk, stab, NS, ds)
    R = pd.DataFrame(r1 + r2 + r3)
    R.to_csv(K.out('table1_cosinor.csv'), index=False)
    pd.set_option('display.width', 250)
    print(R[['dataset', 'atlas', 'model', 'n', 'F', 'df2', 'p', 'shift_p', 'peak', 'eta2', 'amplitude',
             'peak_95CI']].to_string(index=False, float_format=lambda x: '%.4g' % x))
