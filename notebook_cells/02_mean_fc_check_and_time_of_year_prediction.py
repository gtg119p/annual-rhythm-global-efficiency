# Original analysis cells, copied verbatim from the analysis notebook, in the order they were run.
# They ran in one persistent Python session: later cells use variables set by earlier cells,
# and paths are those of the original analysis machine. "[Bash]" cells were shell commands.

# %% [Python] Independent check of the students' primary endpoint: annual cosinor on mean whole-brain CC200 connectivity
import numpy as np, pandas as pd, scipy.io as sio, scipy.stats as st, os
TS='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/ROI time series data/ts_cc200_all.mat'
MOT='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/mail/motion.csv'
print(os.path.exists(TS), os.path.exists(MOT))
ts=sio.loadmat(TS)['ts_cc200_all']            # 200 x 190 x 156
mot=pd.read_csv(MOT); mot['date']=pd.to_datetime(mot['Date'],format='%d-%m-%Y')
assert ts.shape==(200,190,156) and len(mot)==156 and mot.date.is_monotonic_increasing
iu=np.triu_indices(190,1)
Z=np.empty((156,iu[0].size))
for s in range(156):
    r=np.corrcoef(ts[:,:,s].T); Z[s]=np.arctanh(r[iu])
y_all=Z.mean(1)
print('edges',Z.shape[1],'mean Fisher z all156: mean %.6f sd %.6f'%(y_all.mean(),y_all.std(ddof=1)))
np.save(os.environ.get('CS_WORKDIR','.')+'/.cache_Z.npy',Z) if False else None

def design(m,dow=True,quad=True):
    t=(m.date-m.date.min()).dt.days.values/365.25
    tc=(t-t.mean())
    cols={'c':np.ones(len(m)),'t':tc}
    if quad: cols['t2']=tc**2-(tc**2).mean()
    for k in ['Mean FD','Max FD','DVARS_BET']: cols[k]=(m[k].values-m[k].mean())/m[k].std()
    if dow:
        d=m.date.dt.dayofweek.values
        for k in sorted(set(d))[1:]: cols['dow%d'%k]=(d==k).astype(float)
    N=np.column_stack(list(cols.values()))
    doy=m.date.dt.dayofyear.values
    S=np.column_stack([np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25)])
    return N,S,doy

def Fstat(y,N,S):
    X=np.column_stack([N,S]);
    r0=y-N@np.linalg.lstsq(N,y,rcond=None)[0]; b=np.linalg.lstsq(X,y,rcond=None)[0]; r1=y-X@b
    df=len(y)-X.shape[1]; F=((r0@r0-r1@r1)/2)/((r1@r1)/df)
    return F,df,b[-2:],r1

def run(mask,label,dow=True,quad=True):
    m=mot[mask].reset_index(drop=True); y=y_all[mask]
    N,S,doy=design(m,dow,quad); F,df,ab,res=Fstat(y,N,S)
    p=st.f.sf(F,2,df); n=len(y)
    Fn=np.array([Fstat(y,N,np.roll(S,k,axis=0))[0] for k in range(1,n)])
    pperm=(1+(Fn>=F).sum())/n
    amp=np.hypot(*ab); peak=(np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25
    r1=np.corrcoef(res[:-1],res[1:])[0,1]
    eta=F*2/(F*2+df)
    print(f'{label}: n={n} F(2,{df})={F:.3f} p_param={p:.4f} p_circshift={pperm:.4f} amp={amp:.5f} peakDOY={peak:.0f} ({(pd.Timestamp("2011-01-01")+pd.Timedelta(days=peak-1)).strftime("%d %b")}) partial_eta2={eta:.4f} resid_sd={res.std(ddof=N.shape[1]+2):.5f} resid_lag1={r1:.3f}')
    return res

keep=(mot['Mean FD']<=0.5).values
print('excluded:',mot.loc[~keep,'Date'].tolist())
print('y (154): mean %.6f sd %.6f'%(y_all[keep].mean(),y_all[keep].std(ddof=1)))
run(keep,'154, full nuisance (t,t2,FD,maxFD,DVARS,dow)')
run(keep,'154, no day-of-week',dow=False)
run(keep,'154, linear time only, no dow',dow=False,quad=False)
run(np.ones(156,bool),'156, full nuisance')
# raw association: y vs sin/cos without motion
m=mot[keep].reset_index(drop=True); N,S,doy=design(m)
F,df,ab,res=Fstat(y_all[keep],N[:,:1],S); print('154, cosinor only (no nuisance): F=%.3f p=%.4f amp=%.5f'%(F,st.f.sf(F,2,df),np.hypot(*ab)))
print('corr(y, meanFD)=%.3f  corr(y, DVARS)=%.3f corr(y,time)=%.3f'%(np.corrcoef(y_all[keep],m['Mean FD'])[0,1],np.corrcoef(y_all[keep],m['DVARS_BET'])[0,1],np.corrcoef(y_all[keep],N[:,1])[0,1]))
np.save('/root/claude-science-work/claude-042486f3/.cache/y_all.npy',y_all) if os.path.isdir('/root/claude-science-work/claude-042486f3/.cache') else None

# %% [Python] Robustness of the annual effect (motion phase, per-year fits) and a check of the students' multivariate prediction against a shift null
import numpy as np, pandas as pd, scipy.stats as st
m=mot[keep].reset_index(drop=True); y=y_all[keep]; Zk=Z[keep]; n=len(m)
N,S,doy=design(m)
# ---- 1. phase of head motion and of mean FC
def cos_fit(v,Nn):
    F,df,ab,res=Fstat(v,Nn,S); pk=(np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25
    Fn=np.array([Fstat(v,Nn,np.roll(S,k,axis=0))[0] for k in range(1,n)])
    return F,df,st.f.sf(F,2,df),(1+(Fn>=F).sum())/n,np.hypot(*ab),pk
d2s=lambda pk:(pd.Timestamp("2011-01-01")+pd.Timedelta(days=pk-1)).strftime("%d %b")
tcols=N[:,:3]  # intercept, t, t2
for k in ['Mean FD','Max FD','DVARS_BET']:
    F,df,p,pp,a,pk=cos_fit(m[k].values,tcols); print(f'{k}: F(2,{df})={F:.2f} p={p:.2g} p_shift={pp:.3f} amp={a:.4f} peak {d2s(pk)}')
# day length (NOAA-style approximation, lat 39.2904)
def daylen(d,lat=39.2904):
    g=2*np.pi/365*(d-1); dec=0.006918-0.399912*np.cos(g)+0.070257*np.sin(g)-0.006758*np.cos(2*g)+0.000907*np.sin(2*g)-0.002697*np.cos(3*g)+0.00148*np.sin(3*g)
    ha=np.arccos(np.cos(np.radians(90.833))/(np.cos(np.radians(lat))*np.cos(dec))-np.tan(np.radians(lat))*np.tan(dec)); return 2*np.degrees(ha)/15
dl=daylen(doy); print('day length range %.2f-%.2f h; r(dl,meanFD)=%.3f'%(dl.min(),dl.max(),np.corrcoef(dl,m['Mean FD'])[0,1]))
X=np.column_stack([N,dl-dl.mean()]); b=np.linalg.lstsq(X,y,rcond=None)[0]; r=y-X@b; se=np.sqrt(r@r/(n-X.shape[1])*np.linalg.inv(X.T@X)[-1,-1]); t=b[-1]/se
print('day length as single predictor (full nuisance): slope=%.3e per h, t=%.2f, p=%.4f'%(b[-1],t,2*st.t.sf(abs(t),n-X.shape[1])))
# ---- 2. per-year fits (cosinor + mean FD, DVARS), calendar years with full cycle
for yr in [2010,2011,2012]:
    ix=(m.date.dt.year==yr).values; Ny=np.column_stack([np.ones(ix.sum()),N[ix][:,3],N[ix][:,5]]); Sy=S[ix]
    Xy=np.column_stack([Ny,Sy]); by=np.linalg.lstsq(Xy,y[ix],rcond=None)[0]; r1=y[ix]-Xy@by; r0=y[ix]-Ny@np.linalg.lstsq(Ny,y[ix],rcond=None)[0]
    df=ix.sum()-5; F=((r0@r0-r1@r1)/2)/(r1@r1/df); pk=(np.arctan2(by[-2],by[-1])*365.25/(2*np.pi))%365.25
    print(f'{yr}: n={ix.sum()} F(2,{df})={F:.2f} p={st.f.sf(F,2,df):.3f} amp={np.hypot(by[-2],by[-1]):.5f} peak {d2s(pk)}')
# leave-one-year-out stability of the pooled estimate
for yr in [2010,2011,2012,2013]:
    ix=(m.date.dt.year!=yr).values; F,df,ab,res=Fstat(y[ix],N[ix],S[ix]); pk=(np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25
    print(f'without {yr}: n={ix.sum()} F={F:.2f} p={st.f.sf(F,2,df):.3f} amp={np.hypot(*ab):.5f} peak {d2s(pk)}')
# analytic 80% detection amplitude for the parametric F test
from scipy.optimize import brentq
df=n-N.shape[1]-2; fc=st.f.isf(0.05,2,df); lam=brentq(lambda L: st.ncf.sf(fc,2,df,L)-0.8,1,40); sd=0.00448
ss=np.linalg.eigvalsh((S-N@np.linalg.lstsq(N,S,rcond=None)[0]).T@(S-N@np.linalg.lstsq(N,S,rcond=None)[0]))
print('lambda80=%.2f; A80 parametric = %.5f to %.5f (phase-dependent); observed 0.00140'%(lam,sd*np.sqrt(lam/ss.max()),sd*np.sqrt(lam/ss.min())))
# ---- 3. multivariate prediction, leave-one-block-out, shift null
blk=np.where(m.date.dt.year<=2010,0,m.date.dt.year-2010).values; print('block sizes',np.bincount(blk))
C=np.column_stack([np.ones(n),m['Mean FD'],m['Max FD'],m['DVARS_BET'],N[:,1]])
alphas=np.array([1e2,1e3,1e4,1e5,1e6])
def prep(resid):
    out=[]
    for b in range(4):
        tr=blk!=b; te=~tr; Xtr=Zk[tr]; Xte=Zk[te]
        if resid:
            B=np.linalg.lstsq(C[tr],Xtr,rcond=None)[0]; Xtr=Xtr-C[tr]@B; Xte=Xte-C[te]@B
        mu=Xtr.mean(0); sdv=Xtr.std(0); Xtr=(Xtr-mu)/sdv; Xte=(Xte-mu)/sdv
        out.append((tr,te,Xtr@Xtr.T,Xte@Xtr.T,blk[tr]))
    return out
def kr(K,Kte,ytr,a):
    mu=ytr.mean(0); return Kte@np.linalg.solve(K+a*np.eye(len(K)),ytr-mu)+mu
def predict(P,Y):
    Yh=np.zeros_like(Y)
    for tr,te,K,Kte,bt in P:
        ytr=Y[tr]; err=np.zeros(len(alphas))
        for ib in np.unique(bt):
            itr=bt!=ib; ite=~itr
            for j,a in enumerate(alphas): err[j]+=((kr(K[np.ix_(itr,itr)],K[np.ix_(ite,itr)],ytr[itr],a)-ytr[ite])**2).sum()
        Yh[te]=kr(K,Kte,ytr,alphas[err.argmin()])
    return Yh
ang=2*np.pi*doy/365.25; Yc=np.column_stack([np.sin(ang),np.cos(ang)])
def circ_err(Yh,a): d=np.abs(np.angle(np.exp(1j*(np.arctan2(Yh[:,0],Yh[:,1])-a)))); return np.median(d)*365.25/(2*np.pi)
def r2(yh,yt): return 1-((yt-yh)**2).sum()/((yt-yt.mean())**2).sum()
def motion_only(Y):
    Yh=np.zeros_like(Y,dtype=float)
    for b in range(4):
        tr=blk!=b; Yh[~tr]=C[~tr][:,:4]@np.linalg.lstsq(C[tr][:,:4],Y[tr],rcond=None)[0]
    return Yh
res={}
for name,P in [('edges',prep(False)),('edges, motion+time removed in fold',prep(True))]:
    ce=circ_err(predict(P,Yc),ang); yh=predict(P,dl[:,None])[:,0]; R=r2(yh,dl); rr=np.corrcoef(yh,dl)[0,1]
    nce=[];nr=[]
    for k in range(1,n):
        nce.append(circ_err(predict(P,np.roll(Yc,k,0)),np.roll(ang,k))); dk=np.roll(dl,k); nr.append(r2(predict(P,dk[:,None])[:,0],dk))
    nce=np.array(nce); nr=np.array(nr)
    print(f'{name}: DOY median circ error={ce:.1f} d (null median {np.median(nce):.1f}, p={(1+(nce<=ce).sum())/n:.3f}); photoperiod R2={R:.3f}, r={rr:.3f} (null median R2 {np.median(nr):.3f}, p={(1+(nr>=R).sum())/n:.3f})')
ce=circ_err(motion_only(Yc),ang); yh=motion_only(dl); print('motion only (mean FD, max FD, DVARS): DOY error=%.1f d; photoperiod R2=%.3f r=%.3f'%(ce,r2(yh,dl),np.corrcoef(yh,dl)[0,1]))

# %% [Python] Check of the students' multivariate prediction against a circular-shift null, with and without motion removed
yrs=m.date.dt.year.values
blk=np.where(yrs<=2010,0,yrs-2010); print('block sizes',np.bincount(blk))
C=np.column_stack([np.ones(n),m['Mean FD'].values,m['Max FD'].values,m['DVARS_BET'].values,N[:,1]])
alphas=np.array([1e2,1e3,1e4,1e5,1e6])
def prep(resid):
    out=[]
    for b in range(4):
        tr=blk!=b; te=~tr; Xtr=Zk[tr]; Xte=Zk[te]
        if resid:
            B=np.linalg.lstsq(C[tr],Xtr,rcond=None)[0]; Xtr=Xtr-C[tr]@B; Xte=Xte-C[te]@B
        mu=Xtr.mean(0); sdv=Xtr.std(0); Xtr=(Xtr-mu)/sdv; Xte=(Xte-mu)/sdv
        out.append((tr,te,Xtr@Xtr.T,Xte@Xtr.T,blk[tr]))
    return out
def kr(K,Kte,ytr,a):
    mu=ytr.mean(0); return Kte@np.linalg.solve(K+a*np.eye(len(K)),ytr-mu)+mu
def predict(P,Y):
    Yh=np.zeros_like(Y,dtype=float)
    for tr,te,K,Kte,bt in P:
        ytr=Y[tr]; err=np.zeros(len(alphas))
        for ib in np.unique(bt):
            itr=bt!=ib; ite=~itr
            for j,a in enumerate(alphas): err[j]+=((kr(K[np.ix_(itr,itr)],K[np.ix_(ite,itr)],ytr[itr],a)-ytr[ite])**2).sum()
        Yh[te]=kr(K,Kte,ytr,alphas[err.argmin()])
    return Yh
ang=2*np.pi*doy/365.25; Yc=np.column_stack([np.sin(ang),np.cos(ang)])
def circ_err(Yh,a): d=np.abs(np.angle(np.exp(1j*(np.arctan2(Yh[:,0],Yh[:,1])-a)))); return np.median(d)*365.25/(2*np.pi)
def r2(yh,yt): return 1-((yt-yh)**2).sum()/((yt-yt.mean())**2).sum()
def motion_only(Y):
    Yh=np.zeros_like(Y,dtype=float)
    for b in range(4):
        tr=blk!=b; Yh[~tr]=C[~tr][:,:4]@np.linalg.lstsq(C[tr][:,:4],Y[tr],rcond=None)[0]
    return Yh
for name,P in [('edges',prep(False)),('edges, motion+time removed in fold',prep(True))]:
    ce=circ_err(predict(P,Yc),ang); yh=predict(P,dl[:,None])[:,0]; R=r2(yh,dl); rr=np.corrcoef(yh,dl)[0,1]
    nce=[];nr=[]
    for k in range(1,n):
        nce.append(circ_err(predict(P,np.roll(Yc,k,0)),np.roll(ang,k))); dk=np.roll(dl,k); nr.append(r2(predict(P,dk[:,None])[:,0],dk))
    nce=np.array(nce); nr=np.array(nr)
    print(f'{name}: DOY median circ error={ce:.1f} d (null median {np.median(nce):.1f}, 5th pct {np.percentile(nce,5):.1f}, p={(1+(nce<=ce).sum())/n:.3f}); photoperiod R2={R:.3f}, r={rr:.3f} (null median R2 {np.median(nr):.3f}, 95th pct {np.percentile(nr,95):.3f}, p={(1+(nr>=R).sum())/n:.3f})')
mo=motion_only(Yc); ce=circ_err(mo,ang); yh=motion_only(dl); print('motion only (mean FD, max FD, DVARS): DOY error=%.1f d; photoperiod R2=%.3f r=%.3f'%(ce,r2(yh,dl),np.corrcoef(yh,dl)[0,1]))

# %% [Python] Read the amplitude scale of the lab A424 series for the scaling advice
q=pd.read_csv('/mnt/user-data/outputs/Kirby_MNI_denoised_4D/kirby_dwufunc_qc_table.csv'); print(q.columns.tolist())
c=[k for k in q.columns if 'IQR' in k][0]; print(c, q[c].describe().round(2).to_dict())
qd=pd.read_csv('/mnt/user-data/outputs/Kirby_MNI_denoised_4D/kirby_deconv_unfilt_qc_table.csv'); print(qd.columns.tolist()); print(qd[[k for k in qd.columns if 'scale' in k or 'IQR' in k]].describe().round(3))
z=np.load('/mnt/user-data/outputs/Kirby_MNI_denoised_4D/Kirby_A424_timeseries_gm10000_2011.npz'); print({k:z[k].shape for k in z.files}); import os; print(sum(os.path.getsize('/mnt/user-data/outputs/Kirby_MNI_denoised_4D/'+f) for f in os.listdir('/mnt/user-data/outputs/Kirby_MNI_denoised_4D') if f.endswith('.npz'))/1e6,'MB total npz')

# %% [Bash] Read the toolkit's parcel-ordering code
r'''
cd /tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/blm/BrainLM && python3 - <<'EOF'
import json
nb=json.load(open('toolkit/BrainLM_Tutorial.ipynb'))
for c in nb['cells']:
    s=''.join(c['source'])
    if 'reorder_idxs' in s or 'voxel_x_coords_list' in s: print(s[:1800]); print('-----')
EOF
head -3 toolkit/atlases/A424_Coordinates.dat
'''

