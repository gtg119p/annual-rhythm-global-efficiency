# Original analysis cells, copied verbatim from the analysis notebook, in the order they were run.
# They ran in one persistent Python session: later cells use variables set by earlier cells,
# and paths are those of the original analysis machine. "[Bash]" cells were shell commands.

# %% [Bash] Look at the lowest-agreement sessions and relation to motion
r'''
cd /root/.claude/projects/-home-claude/c440600a-b326-55e1-b576-52a0682283df/tool-results/; python3 -c "
import pandas as pd
d=pd.read_csv('mcp-Gmail-blob-1796483387350-0px2px.csv'); u=d[d.fsl_series=='unfiltered'].sort_values('median_r')
print(u[['date','median_r','pct_same_parcel_is_best_match']].head(6).to_string(index=False)); print(u.median_r.describe().round(3))
m=pd.read_csv('/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/mail/motion.csv'); m['date']=pd.to_datetime(m['Date'],format='%d-%m-%Y').dt.strftime('%Y%m%d').astype(int)
x=u.merge(m,on='date'); print('r(median_r, mean FD)=%.2f'%x[['median_r','Mean FD']].corr().iloc[0,1])
"
'''

# %% [Bash] Unpack the fine-tuning results and read before/after reconstruction
r'''
sleep 3; D=/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/ft_results; mkdir -p $D && cd $D && base64 -d /mnt/user-data/uploads/Box/PES_BrainLM_finetune/results_b64.txt > r.tgz && tar xzf r.tgz && ls out logs | head -40; python3 - <<'EOF'
import json,glob
for f in sorted(glob.glob('/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/ft_results/out/log_*.json')):
    L=json.load(open(f)); print(f.split('/')[-1], L['n_train'], L['n_val'], L['gpu'], 'before', {k:round(v,3) for k,v in L['val_before'].items()}, 'after', {k:round(v,3) for k,v in L['val_after'].items()}, 'epochs', len(L['history']))
EOF
'''

# %% [Python] Test fine-tuned BrainLM embeddings for the autumn global-efficiency signal after motion removal
import numpy as np, pandas as pd, scipy.stats as st, os, glob
R='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/ft_results/out'
mot=pd.read_csv('/mnt/user-data/outputs/GE_package/motion.csv'); mot['date']=pd.to_datetime(mot['Date'],format='%d-%m-%Y')
E={}
for f in glob.glob(R+'/emb_*.npz'):
    z=np.load(f,allow_pickle=True); k=os.path.basename(f)[4:-4]; E[k]=z
    assert (pd.to_datetime(z['dates']).values==mot.date.values).all()
keep=(mot['Mean FD']<=0.5).values; m=mot[keep].reset_index(drop=True); n=len(m)
gek=pd.read_csv('/mnt/user-data/outputs/GE_package/ge_per_session_kirby.csv'); assert (pd.to_datetime(gek.date).values==m.date.values).all()
z_=lambda v:(v-v.mean())/v.std(); d2s=lambda pk:(pd.Timestamp("2011-01-01")+pd.Timedelta(days=float(pk)-1)).strftime("%d %b")
t=(m.date-m.date.min()).dt.days.values/365.25; tc=t-t.mean(); doy=m.date.dt.dayofyear.values; dow=m.date.dt.dayofweek.values
N=np.column_stack([np.ones(n),tc,tc**2-(tc**2).mean(),z_(m['Mean FD'].values),z_(m['Max FD'].values),z_(m['DVARS_BET'].values)]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
S=np.column_stack([np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25)]); ang=2*np.pi*doy/365.25
def F2(y,Nn,Sx):
    X=np.column_stack([Nn,Sx]); r0=y-Nn@np.linalg.lstsq(Nn,y,rcond=None)[0]; b=np.linalg.lstsq(X,y,rcond=None)[0]; r1=y-X@b; df=len(y)-np.linalg.matrix_rank(X)
    return ((r0@r0-r1@r1)/Sx.shape[1])/((r1@r1)/df),df,b[-Sx.shape[1]:]
def cosinor(v):
    F,df,ab=F2(v,N,S); Fn=np.array([F2(v,N,np.roll(S,k,0))[0] for k in range(1,n)])
    return F,st.f.sf(F,2,df),(1+(Fn>=F).sum())/n,d2s((np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25),F*2/(F*2+df)
yrs=m.date.dt.year.values; blk=np.where(yrs<=2010,0,yrs-2010)
def kr(K,Kte,ytr,a): mu=ytr.mean(0); return Kte@np.linalg.solve(K+a*np.eye(len(K)),ytr-mu)+mu
def cv_predict(feat,Y,resid=True):
    """feat: dict block->(n x p) features (model that did not see that block), or a single array."""
    Y=Y.reshape(len(Y),-1).astype(float); Yh=np.zeros_like(Y)
    for b in range(4):
        Xf=feat[b] if isinstance(feat,dict) else feat
        p=Xf.shape[1]; alphas=np.logspace(-3,3,7)*p
        tr=blk!=b; te=~tr; Xtr,Xte,Ytr=Xf[tr].copy(),Xf[te].copy(),Y[tr].copy()
        if resid:
            B=np.linalg.lstsq(N[tr],Xtr,rcond=None)[0]; Xtr-=N[tr]@B; Xte-=N[te]@B
        mu,sd=Xtr.mean(0),Xtr.std(0)+1e-12; Xtr=(Xtr-mu)/sd; Xte=(Xte-mu)/sd; K=Xtr@Xtr.T; Kte=Xte@Xtr.T; bt=blk[tr]; err=np.zeros(len(alphas))
        for ib in np.unique(bt):
            i1=bt!=ib; i2=~i1
            for j,a in enumerate(alphas): err[j]+=((kr(K[np.ix_(i1,i1)],K[np.ix_(i2,i1)],Ytr[i1],a)-Ytr[i2])**2).sum()
        Yh[te]=kr(K,Kte,Ytr,alphas[err.argmin()])
    return Yh
def circ_err(Yh,a): d=np.abs(np.angle(np.exp(1j*(np.arctan2(Yh[:,0],Yh[:,1])-a)))); return np.median(d)*365.25/(2*np.pi)
ge=gek.GE_CC200.values; geR=ge-N@np.linalg.lstsq(N,ge,rcond=None)[0]
feats={}
for mdl in ('111M','650M'):
    for tok in ('cls','mean'):
        feats[f'{mdl} {tok}, held-out-year models']={b:E[f'{mdl}_fold{b}'][tok][keep] for b in range(4)}
        feats[f'{mdl} {tok}, all-session model']=E[f'{mdl}_fold-1'][tok][keep]
rows=[]; Yc=np.column_stack([np.sin(ang),np.cos(ang)])
for name,Xf in feats.items():
    fdh=cv_predict(Xf,m['Mean FD'].values,resid=False)[:,0]; r_fd=np.corrcoef(fdh,m['Mean FD'])[0,1]
    ce=circ_err(cv_predict(Xf,Yc),ang); nce=np.array([circ_err(cv_predict(Xf,np.roll(Yc,k,0)),np.roll(ang,k)) for k in range(1,n,4)]); p_ce=(1+(nce<=ce).sum())/(len(nce)+1)
    gh=cv_predict(Xf,geR)[:,0]; r_ge=np.corrcoef(gh,geR)[0,1]
    nr=np.array([np.corrcoef(cv_predict(Xf,np.roll(geR,k))[:,0],np.roll(geR,k))[0,1] for k in range(1,n,4)]); p_ge=(1+(nr>=r_ge).sum())/(len(nr)+1)
    F,p,ps,pk,eta=cosinor(gh)
    rows.append(dict(features=name,r_vs_meanFD=r_fd,DOY_error_days=ce,DOY_shift_p=p_ce,r_vs_GE=r_ge,GE_shift_p=p_ge,predGE_F=F,predGE_p=p,predGE_shift_p=ps,predGE_peak=pk,predGE_eta2=eta))
    print({k:(round(v,3) if isinstance(v,float) else v) for k,v in rows[-1].items()},flush=True)
T=pd.DataFrame(rows); T.to_csv('brainlm_finetuned_global_efficiency_test.csv',index=False)
print('reference GE CC200 cosinor:',cosinor(ge))

