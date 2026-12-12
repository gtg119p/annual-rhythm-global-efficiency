"""Figures 1-3 of the main text and Figure S1 of the supplement, from the result files of scripts 01-05
and supplement/S3. Page width 7.2 in; text 7-9 pt. Writes results/figure1.png ... figureS1.png."""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cross_decomposition import PLSRegression  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
import environment as E  # noqa: E402

NAVY, ORANGE, GREEN, LIGHT, GREY = '#1F3864', '#C55A11', '#548235', '#8FAACC', '#9E9E9E'
YEAR_COLORS = ['#1F3864', '#C55A11', '#548235', '#7B3294']
MAN_MARK = {'Siemens': 'o', 'Philips': 's', 'GE': '^'}
MONTHS = [1, 60, 121, 182, 244, 305]
MONTH_LAB = ['Jan', 'Mar', 'May', 'Jul', 'Sep', 'Nov']


def style():
    plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
                         'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 400,
                         'savefig.bbox': 'tight', 'axes.titlelocation': 'left'})


def letter(ax, s, dx=-0.22):
    ax.text(dx, 1.04, s, transform=ax.transAxes, fontweight='bold', fontsize=10, va='bottom')


def curve(ax, y, N, doy, color):
    S = K.annual(doy)
    b = np.linalg.lstsq(np.column_stack([N, S]), y, rcond=None)[0]
    adj = y - N @ b[:N.shape[1]] + (N @ b[:N.shape[1]]).mean()
    d = np.arange(1, 366)
    ax.plot(d, (N @ b[:N.shape[1]]).mean() + K.annual(d) @ b[-2:], color=color, lw=1.8, zorder=3)
    return adj


def figure1():
    mot, keep, m = K.kirby_sessions()
    N = K.kirby_nuisance(m)
    N0 = K.kirby_nuisance(m, motion=False)
    doy = m.date.dt.dayofyear.values
    ge = pd.read_csv(K.out('ge_per_session_kirby.csv'))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    ax = axs[0]
    adj = curve(ax, ge.GE_CC200.values, N, doy, 'k')
    blocks = K.kirby_blocks(m)
    for j, (b, lab) in enumerate(zip((2010, 2011, 2012, 2013), ('2009–10', '2011', '2012', '2013'))):
        i = blocks == b
        ax.scatter(doy[i], adj[i], s=7, color=YEAR_COLORS[j], alpha=0.75, lw=0, label=lab)
    ax.set_title('Kirby (n = %d)' % len(m))
    ax.set_ylabel('Global efficiency')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, handletextpad=0.2, columnspacing=0.6)
    ph = K.simon_sessions()
    sge = pd.read_csv(K.out('ge_per_session_simon.csv'))
    NS = K.simon_nuisance(ph, sge.empty_CC200)
    sdoy = ph.date.dt.dayofyear.values
    ax = axs[1]
    adj = curve(ax, sge.GE_CC200.values, NS, sdoy, 'k')
    for man, mk in MAN_MARK.items():
        i = ph.manufacturer.values == man
        ax.scatter(sdoy[i], adj[i], s=12, marker=mk, facecolor='none', edgecolor=ORANGE, lw=0.8, label=man)
    ax.set_title('SIMON (n = %d)' % len(ph))
    ax.set_ylabel('Global efficiency')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, handletextpad=0.1, columnspacing=0.6)
    ax = axs[2]
    adj = curve(ax, m['Mean FD'].values, N0, doy, NAVY)
    ax.scatter(doy, adj, s=7, color=GREY, lw=0)
    ax.set_title('Kirby head motion')
    ax.set_ylabel('Mean FD (mm)')
    for a, s in zip(axs, 'abc'):
        a.set_xticks(MONTHS)
        a.set_xticklabels(MONTH_LAB)
        a.set_xlim(-5, 371)
        a.margins(y=0.06)
        letter(a, s)
    fig.tight_layout(w_pad=2.5)
    return fig


def figure2():
    prof = pd.read_csv(K.out('environment_lag_profile.csv'))
    T = pd.read_csv(K.out('table2_environment_prediction.csv')).set_index('predictor')
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax = axs[0]
    for v, c, lab in (('daylength', NAVY, 'Day length'), ('temp', ORANGE, 'Temperature'), ('sun', GREEN, 'Sunlight')):
        ax.plot(prof.lag, prof[v], color=c, lw=1.6, label=lab)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xlabel('Days before the scan')
    ax.set_ylabel('Correlation with GE')
    ax.set_title('Lagged environment and global efficiency')
    ax.legend(loc='lower center')
    ax = axs[1]
    names = ['calendar', 'daylength', 'temp', 'sun']
    labs = ['Calendar', 'Day length', 'Temp.', 'Sunlight']
    x = np.arange(4)
    ax.bar(x - 0.2, T.loc[names, 'kirby_r'], 0.38, color=NAVY, label='Kirby, held-out year')
    ax.bar(x + 0.2, T.loc[names, 'simon_r'], 0.38, color=LIGHT, label='SIMON, trained on Kirby')
    ax.set_xticks(x)
    ax.set_xticklabels(labs)
    ax.set_ylabel('Out-of-sample r')
    ax.set_title('Prediction of global efficiency')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2)
    for a, s in zip(axs, 'ab'):
        letter(a, s)
    fig.tight_layout(w_pad=2)
    return fig


def figure3():
    mot, keep, m = K.kirby_sessions()
    X = E.latent_block(E.site_daily('baltimore'), m.date)
    Z = (X - X.mean()) / X.std()
    N0 = K.kirby_nuisance(m)
    Ed = np.array([K.fisher_edges(K.kirby_ts('CC200', keep)[:, :, s]) for s in range(len(m))])
    Y = Ed - N0 @ np.linalg.lstsq(N0, Ed, rcond=None)[0]
    Y = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    W = PLSRegression(2, scale=False).fit(Z.values, Y).x_weights_
    W = pd.DataFrame(W, index=X.columns, columns=['c1', 'c2'])
    # orient each component so that its environmental score peaks in its own season (positive at peak)
    L = pd.read_csv(K.out('latent_environment.csv'))
    xs, ys = np.load(K.out('pls_heldout_scores_CC200.npy'))
    mids = [0 if a == b else (a + b) / 2 for a, b in E.WINDOWS]
    fig = plt.figure(figsize=(7.0, 2.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 0.9, 1.0])
    ax = fig.add_subplot(gs[0])
    for v, c, lab in (('temp', ORANGE, 'Temperature'), ('sun', GREEN, 'Sunlight')):
        cols = [f'{v}_{a}_{b}' for a, b in E.WINDOWS]
        ax.plot(mids, W.loc[cols, 'c2'], color=c, lw=1.6, marker='o', ms=3, label=f'{lab}, 2nd')
        ax.plot(mids, W.loc[cols, 'c1'], color=c, lw=1.0, ls='--', alpha=0.6, label=f'{lab}, 1st')
    ax.plot([0], [W.loc['daylength', 'c2']], 's', color=NAVY, ms=4, label='Day length now, 2nd')
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xlabel('Days before the scan')
    ax.set_ylabel('Weight')
    ax.set_title('Environment side')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=2, handlelength=1.6, columnspacing=0.8)
    ax = fig.add_subplot(gs[1])
    rr = {a: [L.loc[L.model == f'PLS component {c} ({a})', 'kirby_r'].item() for c in (1, 2)] for a in ('CC200', 'Power272')}
    x = np.arange(2)
    ax.bar(x - 0.2, [rr['CC200'][0], rr['Power272'][0]], 0.38, color=GREY, label='1st comp.')
    ax.bar(x + 0.2, [rr['CC200'][1], rr['Power272'][1]], 0.38, color=NAVY, label='2nd comp.')
    ax.set_xticks(x)
    ax.set_xticklabels(['CC200', 'Power'])
    ax.set_ylabel('Held-out r')
    ax.set_title('Coupling')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=1)
    ax3 = fig.add_subplot(gs[2])
    ax3.scatter(xs[:, 1], ys[:, 1], s=6, color=NAVY, alpha=0.6, lw=0)
    ax3.set_xlabel('Environment score')
    ax3.set_ylabel('Brain score')
    ax3.set_title('2nd component, held out')
    for a, s, dx in zip(fig.axes, 'abc', (-0.14, -0.3, -0.25)):
        letter(a, s, dx)
    fig.tight_layout(w_pad=2.0)
    return fig


def figureS1():
    comp = pd.read_csv(K.out('S3_gp_components_kirby_cc200.csv'))
    doy = pd.to_datetime(comp.date).dt.dayofyear.values
    H = pd.read_csv(K.out('heldout_edge_pattern.csv')).set_index('atlas')
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    ax = axs[0]
    o = np.argsort(doy)
    ax.plot(doy[o], comp.annual.values[o], color=NAVY, lw=1.6, label='Annual')
    ax.scatter(doy, comp.motion, s=5, color=GREY, lw=0, label='Motion')
    ax.set_xticks(MONTHS)
    ax.set_xticklabels(MONTH_LAB)
    ax.set_ylabel('Component (SD units)')
    ax.set_title('Gaussian process (Kirby)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax = axs[1]
    x = np.arange(4)
    for j, (atlas, c) in enumerate((('CC200', NAVY), ('Power272', LIGHT))):
        v = H.loc[atlas, ['block_2010', 'block_2011', 'block_2012', 'block_2013']].values.astype(float)
        nb = np.load(K.out(f'heldout_null_blocks_{atlas}.npy'))
        lo, hi = np.percentile(nb, [2.5, 97.5], axis=0)
        ax.bar(x + (j - 0.5) * 0.38, v, 0.38, color=c, label=atlas.replace('Power272', 'Power 272'))
        ax.vlines(x + (j - 0.5) * 0.38, lo, hi, color='k', lw=0.8)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(['2009–10', '2011', '2012', '2013'])
    ax.set_ylabel('Agreement (r)')
    ax.set_title('Held-out year pattern')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax = axs[2]
    T1 = pd.read_csv(K.out('table1_cosinor.csv'))
    rows = [('Kirby CC200', T1.query("dataset=='Kirby' and atlas=='CC200' and model=='Primary'")),
            ('Kirby Power', T1.query("dataset=='Kirby' and atlas=='Power272' and model=='Primary'")),
            ('Kirby no motion', T1.query("dataset=='Kirby' and atlas=='CC200' and model=='No motion covariates'")),
            ('SIMON CC200', T1.query("dataset=='SIMON' and atlas=='CC200' and model=='Primary'")),
            ('SIMON Power', T1.query("dataset=='SIMON' and atlas=='Power272' and model=='Primary'")),
            ('Pooled CC200', T1.query("dataset=='Pooled' and atlas=='CC200' and model=='Common annual term'")),
            ('Pooled Power', T1.query("dataset=='Pooled' and atlas=='Power272' and model=='Common annual term'"))]
    ax.axvspan(274, 334, color='#EEEEEE', zorder=0)
    for k, (lab, r) in enumerate(rows):
        d, p = r.peak_doy.item(), r.p.item()
        ax.plot(d, k, 'o', ms=5, color=NAVY, mfc=NAVY if p < 0.05 else 'white')
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(200, 365)
    ax.set_xticks([213, 244, 274, 305, 335])
    ax.set_xticklabels(['Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    ax.set_title('Peak date of GE')
    for a, s in zip(axs, 'abc'):
        letter(a, s)
    fig.tight_layout(w_pad=1.2)
    return fig


def main():
    style()
    for name, f in (('figure1', figure1), ('figure2', figure2), ('figure3', figure3), ('figureS1', figureS1)):
        fig = f()
        fig.savefig(K.out(name + '.png'))
        plt.close(fig)
        print('saved', name)


if __name__ == '__main__':
    main()
