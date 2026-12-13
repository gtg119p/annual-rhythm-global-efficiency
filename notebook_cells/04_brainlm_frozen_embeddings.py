# Original analysis cells, copied verbatim from the analysis notebook, in the order they were run.
# They ran in one persistent Python session: later cells use variables set by earlier cells,
# and paths are those of the original analysis machine. "[Bash]" cells were shell commands.

# %% [Python] Check whether the BrainLM weights on Hugging Face can be reached
import urllib.request, json
for u in ['https://huggingface.co/api/models/vandijklab/brainlm','https://huggingface.co/api/models/vandijklab/brainlm/tree/main']:
    try:
        r=urllib.request.urlopen(u,timeout=30); b=r.read(); print(u,r.status,len(b));
        d=json.loads(b);
        if isinstance(d,dict): print([s.get('rfilename') for s in d.get('siblings',[])]); print('license',d.get('cardData',{}).get('license'), 'gated',d.get('gated'))
        else: print([x.get('path') for x in d])
    except Exception as e: print(u,'ERR',type(e).__name__,str(e)[:300])

# %% [Bash] Download the BrainLM 111M and 650M model weights and configs from Hugging Face
r'''
D=/root/claude-science-work/claude-042486f3/.cache/brainlm; mkdir -p $D/vitmae_111M $D/vitmae_650M; cd $D; for m in vitmae_111M vitmae_650M; do for f in config.json pytorch_model.bin; do curl -sSL -o $m/$f "https://huggingface.co/vandijklab/brainlm/resolve/main/$m/$f" & done; done; wait; ls -la $D/*; cat vitmae_111M/config.json; cat vitmae_650M/config.json | head -40
'''

# %% [Python] Load BrainLM 111M, prepare Kirby A424 inputs, and choose the input scaling by masked-reconstruction accuracy
import sys, os, glob, time, numpy as np, pandas as pd, torch
torch.set_num_threads(os.cpu_count()); torch.manual_seed(0)
REPO='/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/blm/BrainLM'
W=os.environ['CS_WORKDIR']+'/.cache/brainlm'
sys.path.insert(0,REPO)
from transformers import ViTMAEConfig
from brainlm_mae.modeling_vit_mae_with_padding import ViTMAEForPreTraining
def load(name):
    cfg=ViTMAEConfig.from_pretrained(f'{W}/{name}')
    cfg.update({'mask_ratio':0.75,'timepoint_patching_size':20,'num_timepoints_per_voxel':200,'hidden_dropout_prob':0.0,'attention_probs_dropout_prob':0.0,'train_mode':'auto_encode'})
    mdl=ViTMAEForPreTraining.from_pretrained(f'{W}/{name}',config=cfg).float().eval(); return mdl
t0=time.time(); M111=load('vitmae_111M'); print('111M loaded, params %.1fM, %.0fs'%(sum(p.numel() for p in M111.parameters())/1e6,time.time()-t0))
# ---- Kirby A424 BOLD (lab CONN pipeline, grand mean 10,000, label order)
fs=sorted(glob.glob('/mnt/user-data/outputs/Kirby_MNI_denoised_4D/Kirby_A424_timeseries_gm10000_*.npz')); zz=[np.load(f) for f in fs]
dates=pd.to_datetime(np.concatenate([z['dates'] for z in zz])); X=np.concatenate([z['timeseries'] for z in zz]).astype(np.float32); labels=zz[0]['labels']
assert (labels==np.arange(1,425)).all() and X.shape==(156,200,424)
coords=np.loadtxt(REPO+'/toolkit/atlases/A424_Coordinates.dat'); assert coords.shape==(424,4) and (coords[:,0]==np.arange(1,425)).all()
order=np.array(sorted(range(424),key=lambda k: coords[k,2]))   # toolkit: Python sorted by Y (stable)
Xd=X-X.mean(1,keepdims=True)                                     # demean each parcel within session
nz=Xd.copy(); nz[nz==0]=np.nan
q1,med,q3=np.nanpercentile(nz.reshape(-1,424),[25,50,75],axis=0); IQRp=q3-q1
print('pooled per-parcel IQR (gm10000 units): median %.2f, range %.2f-%.2f'%(np.median(IQRp),IQRp.min(),IQRp.max()))
MAXV=5.6430855
def norm(variant):
    if variant=='A_pooled_robust': Y=(Xd-med)/IQRp                       # robust scaler fitted across all sessions, per parcel
    elif variant=='B_session_robust':
        mq=np.percentile(Xd,[25,50,75],axis=1); Y=(Xd-mq[1][:,None,:])/(mq[2]-mq[0])[:,None,:]
    elif variant=='C_raw_over_refIQR': Y=Xd/46.21158                     # demeaned gm10000 scaled by the reference median IQR only
    return (Y/MAXV).astype(np.float32)
def to_pix(Y):  # Y: sessions x 200 x 424 -> sessions x 3 x 424 x 200, parcels ordered by Y coordinate
    P=np.transpose(Y,(0,2,1))[:,order,:]; return torch.from_numpy(np.ascontiguousarray(P)).unsqueeze(1).repeat(1,3,1,1)
@torch.no_grad()
def recon_score(mdl,pix,seed=0):
    g=torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    out=mdl(pixel_values=pix); m=out.mask>0.5; tgt=pix.mean(1)
    pr=out.logits[m].numpy(); tr=tgt[m].numpy()
    return 1-((pr-tr)**2).sum()/((tr-tr.mean())**2).sum(), np.corrcoef(pr,tr)[0,1], out.loss.item()
test_idx=[0,40,80,120,150]
for v in ['A_pooled_robust','B_session_robust','C_raw_over_refIQR']:
    Y=norm(v); pix=to_pix(Y[test_idx]); s=[recon_score(M111,pix[i:i+1],seed=i) for i in range(len(test_idx))]
    print(f'{v}: |x|>1 frac {np.mean(np.abs(Y)>1):.4f}, input SD {Y.std():.3f} | masked-patch R2 {np.mean([a for a,_,_ in s]):.3f}, r {np.mean([b for _,b,_ in s]):.3f}, MSE {np.mean([c for _,_,c in s]):.4f}')
# control: same model on temporally shuffled input (destroys temporal structure; reconstruction should collapse)
Y=norm('A_pooled_robust')[test_idx]; rng=np.random.default_rng(0); Ys=Y[:,rng.permutation(200),:]
s=[recon_score(M111,to_pix(Ys)[i:i+1],seed=i) for i in range(len(test_idx))]; print(f'control, time-shuffled input: R2 {np.mean([a for a,_,_ in s]):.3f}, r {np.mean([b for _,b,_ in s]):.3f}')
Yp=norm('A_pooled_robust')[test_idx]; Yp=Yp[:,:,rng.permutation(424)]
s=[recon_score(M111,to_pix(Yp)[i:i+1],seed=i) for i in range(len(test_idx))]; print(f'control, parcel-shuffled input: R2 {np.mean([a for a,_,_ in s]):.3f}, r {np.mean([b for _,b,_ in s]):.3f}')

# %% [Python] Check BrainLM reconstruction against a simple baseline, at native and UK Biobank-like sampling rate, for 111M and 650M
from scipy.interpolate import CubicSpline
YA=norm('A_pooled_robust')
def baseline_score(mdl,pix,seed):
    # same random mask as the model draws; baseline = mean of the nearest unmasked parcels (in Y order) at the same timepoints
    torch.manual_seed(seed)
    with torch.no_grad(): out=mdl(pixel_values=pix)
    m=(out.mask[0]>0.5).numpy(); tgt=pix.mean(1)[0].numpy(); pred=np.full_like(tgt,np.nan)
    for i in range(424):
        for t in np.where(m[i])[0]:
            up=next((j for j in range(i-1,-1,-1) if not m[j,t]),None); dn=next((j for j in range(i+1,424) if not m[j,t]),None)
            v=[tgt[j,t] for j in (up,dn) if j is not None]; pred[i,t]=np.mean(v) if v else 0.0
    pr=pred[m]; tr=tgt[m]; return 1-((pr-tr)**2).sum()/((tr-tr.mean())**2).sum(), np.corrcoef(pr,tr)[0,1]
pix=to_pix(YA[test_idx]); b=[baseline_score(M111,pix[i:i+1],i) for i in range(len(test_idx))]
print('nearest-parcel baseline, native TR: R2 %.3f r %.3f'%(np.mean([x[0] for x in b]),np.mean([x[1] for x in b])))
# UK Biobank TR = 0.735 s: resample the first 147 s of each session to 200 samples
tt=np.arange(200)*2.0; tn=np.arange(200)*0.735
def resample(Y): return np.stack([CubicSpline(tt,Y[s],axis=0)(tn) for s in range(len(Y))]).astype(np.float32)
Yr=resample(YA[test_idx]); pixr=to_pix(Yr)
s=[recon_score(M111,pixr[i:i+1],seed=i) for i in range(len(test_idx))]; print('111M, resampled to 0.735 s: R2 %.3f r %.3f'%(np.mean([a for a,_,_ in s]),np.mean([c for _,c,_ in s])))
b=[baseline_score(M111,pixr[i:i+1],i) for i in range(len(test_idx))]; print('baseline, resampled: R2 %.3f r %.3f'%(np.mean([x[0] for x in b]),np.mean([x[1] for x in b])))
t0=time.time(); M650=load('vitmae_650M'); print('650M loaded %.1fM params, %.0fs'%(sum(p.numel() for p in M650.parameters())/1e6,time.time()-t0))
t0=time.time(); s=[recon_score(M650,pix[i:i+1],seed=i) for i in range(len(test_idx))]; print('650M native: R2 %.3f r %.3f (%.1fs per pass)'%(np.mean([a for a,_,_ in s]),np.mean([c for _,c,_ in s]),(time.time()-t0)/len(test_idx)))
s=[recon_score(M650,pixr[i:i+1],seed=i) for i in range(len(test_idx))]; print('650M resampled: R2 %.3f r %.3f'%(np.mean([a for a,_,_ in s]),np.mean([c for _,c,_ in s])))

# %% [Python] Extract frozen BrainLM embeddings (111M and 650M) for all 156 Kirby sessions
import torch.nn.functional as F
@torch.no_grad()
def embed(mdl,pix):
    mdl.config.mask_ratio=0.0; mdl.vit.config.mask_ratio=0.0; mdl.vit.embeddings.config.mask_ratio=0.0
    T=mdl.resize_target_size; ps=mdl.config.patch_size; h=(T-424)//2; w=(T-200)//2
    padded=F.pad(pix,(w,w,h,h),'constant',-1)
    out=mdl.vit(pixel_values=padded); hs=out.last_hidden_state; tok=hs[:,1:,:]
    tok=torch.gather(tok,1,out.ids_restore.unsqueeze(-1).repeat(1,1,tok.shape[-1]))   # undo the (no-op) shuffle
    n=T//ps; rows=np.arange(n); cols=np.arange(w//ps,(w+199)//ps+1)
    idx=torch.tensor((rows[:,None]*n+cols[None,:]).ravel())
    return hs[:,0,:].numpy(), tok[:,idx,:].mean(1).numpy()
def resample_windows(Y):   # three 147-s windows at 0.735 s covering the 400-s session
    outs=[]
    for start in (0.0,126.5,253.0):
        tn=start+np.arange(200)*0.735; outs.append(np.stack([CubicSpline(tt,Y[s],axis=0)(tn) for s in range(len(Y))]).astype(np.float32))
    return outs
E={}
for name,mdl in [('111M',M111),('650M',M650)]:
    t0=time.time(); cls=[];mean=[]
    for s in range(156):
        c,mn=embed(mdl,to_pix(YA[s:s+1])); cls.append(c[0]); mean.append(mn[0])
    E[f'{name}_native_cls']=np.array(cls); E[f'{name}_native_mean']=np.array(mean); print(name,'native done %.0fs'%(time.time()-t0))
t0=time.time(); W3=resample_windows(YA); cls=[];mean=[]
for s in range(156):
    cc=[];mm=[]
    for Wk in W3:
        c,mn=embed(M111,to_pix(Wk[s:s+1])); cc.append(c[0]); mm.append(mn[0])
    cls.append(np.mean(cc,0)); mean.append(np.mean(mm,0))
E['111M_resampled_cls']=np.array(cls); E['111M_resampled_mean']=np.array(mean); print('111M resampled done %.0fs'%(time.time()-t0))
np.savez(os.environ['CS_WORKDIR']+'/.cache/kirby_brainlm_embeddings.npz',dates=np.array(dates.strftime('%Y-%m-%d')),**E)
for k,v in E.items(): print(k,v.shape,'finite',np.isfinite(v).all(),'between-session SD (median over dims) %.4f'%np.median(v.std(0)))

# %% [Python] Test whether BrainLM embeddings carry the autumn global-efficiency signal after motion is removed, against connectivity baselines
import numpy as np, pandas as pd, scipy.io as sio, scipy.stats as st, os
from scipy.sparse.csgraph import shortest_path
C_=os.environ['CS_WORKDIR']+'/.cache/'
Ez=np.load(C_+'kirby_brainlm_embeddings.npz'); G=np.load(C_+'kirby_ge.npz')
mot=pd.read_csv('/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/mail/motion.csv'); mot['date']=pd.to_datetime(mot['Date'],format='%d-%m-%Y')
assert (pd.to_datetime(Ez['dates']).values==mot.date.values).all()
keep=(mot['Mean FD']<=0.5).values; m=mot[keep].reset_index(drop=True); n=len(m)
z_=lambda v:(v-v.mean())/v.std(); d2s=lambda pk:(pd.Timestamp("2011-01-01")+pd.Timedelta(days=float(pk)-1)).strftime("%d %b")
t=(m.date-m.date.min()).dt.days.values/365.25; tc=t-t.mean(); doy=m.date.dt.dayofyear.values; dow=m.date.dt.dayofweek.values
MOTC=np.column_stack([z_(m['Mean FD'].values),z_(m['Max FD'].values),z_(m['DVARS_BET'].values)])
N=np.column_stack([np.ones(n),tc,tc**2-(tc**2).mean(),MOTC]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
S=np.column_stack([np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25)]); ang=2*np.pi*doy/365.25
def F2(y,Nn,Sx):
    X=np.column_stack([Nn,Sx]); r0=y-Nn@np.linalg.lstsq(Nn,y,rcond=None)[0]; b=np.linalg.lstsq(X,y,rcond=None)[0]; r1=y-X@b; df=len(y)-np.linalg.matrix_rank(X)
    return ((r0@r0-r1@r1)/Sx.shape[1])/((r1@r1)/df),df,b[-Sx.shape[1]:]
def cosinor(v,Nn=N):
    F,df,ab=F2(v,Nn,S); Fn=np.array([F2(v,Nn,np.roll(S,k,0))[0] for k in range(1,n)])
    return F,st.f.sf(F,2,df),(1+(Fn>=F).sum())/n,d2s((np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25),F*2/(F*2+df)
ge=G['ge_cc']; ge_pp=G['ge_pp']; assert len(ge)==n
# ---- feature sets
ts_cc=sio.loadmat('/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/ROI time series data/ts_cc200_all.mat')['ts_cc200_all'][:,:,keep]
iu=np.triu_indices(190,1); Zcc=np.array([np.arctanh(np.corrcoef(ts_cc[:,:,s].T)[iu]) for s in range(n)])
feats={k:Ez[k][keep] for k in Ez.files if k!='dates'}; feats['CC200 edges (baseline)']=Zcc
# ---- blocked ridge (kernel form), inner CV over alpha, optional in-fold residualisation on covariates
yrs=m.date.dt.year.values; blk=np.where(yrs<=2010,0,yrs-2010)
def kr(K,Kte,ytr,a): mu=ytr.mean(0); return Kte@np.linalg.solve(K+a*np.eye(len(K)),ytr-mu)+mu
def cv_predict(Xf,Y,resid=True,Cv=N):
    Y=Y.reshape(len(Y),-1).astype(float); Yh=np.zeros_like(Y); p=Xf.shape[1]; alphas=np.logspace(-3,3,7)*p
    for b in range(4):
        tr=blk!=b; te=~tr; Xtr,Xte,Ytr=Xf[tr].copy(),Xf[te].copy(),Y[tr].copy()
        if resid:
            B=np.linalg.lstsq(Cv[tr],Xtr,rcond=None)[0]; Xtr-=Cv[tr]@B; Xte-=Cv[te]@B
        mu,sd=Xtr.mean(0),Xtr.std(0)+1e-12; Xtr=(Xtr-mu)/sd; Xte=(Xte-mu)/sd; K=Xtr@Xtr.T; Kte=Xte@Xtr.T; bt=blk[tr]; err=np.zeros(len(alphas))
        for ib in np.unique(bt):
            i1=bt!=ib; i2=~i1
            for j,a in enumerate(alphas): err[j]+=((kr(K[np.ix_(i1,i1)],K[np.ix_(i2,i1)],Ytr[i1],a)-Ytr[i2])**2).sum()
        Yh[te]=kr(K,Kte,Ytr,alphas[err.argmin()])
    return Yh
def circ_err(Yh,a): d=np.abs(np.angle(np.exp(1j*(np.arctan2(Yh[:,0],Yh[:,1])-a)))); return np.median(d)*365.25/(2*np.pi)
def r2(yh,y): return 1-((y-yh)**2).sum()/((y-y.mean())**2).sum()
geR=ge-N@np.linalg.lstsq(N,ge,rcond=None)[0]          # GE with time, motion and weekday removed (target)
rows=[]
for name,Xf in feats.items():
    # 1. motion content: predict mean FD from the raw features
    fdh=cv_predict(Xf,m['Mean FD'].values,resid=False)[:,0]; r_fd=np.corrcoef(fdh,m['Mean FD'])[0,1]
    # 2. season after motion removal: day of year from features residualised on time, motion, weekday
    Yc=np.column_stack([np.sin(ang),np.cos(ang)]); ce=circ_err(cv_predict(Xf,Yc),ang)
    nce=np.array([circ_err(cv_predict(Xf,np.roll(Yc,k,0)),np.roll(ang,k)) for k in range(1,n,4)])   # 39 shifts (every 4th) to bound run time
    p_ce=(1+(nce<=ce).sum())/(len(nce)+1)
    # 3. GE content after motion removal
    gh=cv_predict(Xf,geR)[:,0]; r_ge=np.corrcoef(gh,geR)[0,1]
    nr=np.array([np.corrcoef(cv_predict(Xf,np.roll(geR,k))[:,0],np.roll(geR,k))[0,1] for k in range(1,n,4)]); p_ge=(1+(nr>=r_ge).sum())/(len(nr)+1)
    # 4. annual rhythm of the embedding-predicted GE
    F,p,ps,pk,eta=cosinor(gh)
    rows.append(dict(features=name,dims=Xf.shape[1],r_predicted_vs_meanFD=r_fd,DOY_error_days=ce,DOY_shift_p=p_ce,r_predicted_vs_GE=r_ge,GE_shift_p=p_ge,predGE_annual_F=F,predGE_annual_p=p,predGE_shift_p=ps,predGE_peak=pk,predGE_eta2=eta))
    print(rows[-1],flush=True)
T=pd.DataFrame(rows); pd.set_option('display.width',250); pd.set_option('display.float_format',lambda x:'%.3f'%x)
print(T.to_string(index=False)); T.to_csv('brainlm_global_efficiency_test.csv',index=False)
print('reference: GE CC200 itself', cosinor(ge)); print('reference: GE Power272', cosinor(ge_pp))

# %% [Python] Test whether BrainLM embeddings carry the autumn global-efficiency signal after motion is removed, against connectivity baselines
import numpy as np, pandas as pd, scipy.io as sio, scipy.stats as st, os
C_=os.environ['CS_WORKDIR']+'/.cache/'
Ez=np.load(C_+'kirby_brainlm_embeddings.npz',allow_pickle=True); G=np.load(C_+'kirby_ge.npz',allow_pickle=True)
mot=pd.read_csv('/tmp/claude-0/-home-claude/c440600a-b326-55e1-b576-52a0682283df/scratchpad/mail/motion.csv'); mot['date']=pd.to_datetime(mot['Date'],format='%d-%m-%Y')
assert (pd.to_datetime(Ez['dates']).values==mot.date.values).all()
keep=(mot['Mean FD']<=0.5).values; m=mot[keep].reset_index(drop=True); n=len(m)
z_=lambda v:(v-v.mean())/v.std(); d2s=lambda pk:(pd.Timestamp("2011-01-01")+pd.Timedelta(days=float(pk)-1)).strftime("%d %b")
t=(m.date-m.date.min()).dt.days.values/365.25; tc=t-t.mean(); doy=m.date.dt.dayofyear.values; dow=m.date.dt.dayofweek.values
MOTC=np.column_stack([z_(m['Mean FD'].values),z_(m['Max FD'].values),z_(m['DVARS_BET'].values)])
N=np.column_stack([np.ones(n),tc,tc**2-(tc**2).mean(),MOTC]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
S=np.column_stack([np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25)]); ang=2*np.pi*doy/365.25
def F2(y,Nn,Sx):
    X=np.column_stack([Nn,Sx]); r0=y-Nn@np.linalg.lstsq(Nn,y,rcond=None)[0]; b=np.linalg.lstsq(X,y,rcond=None)[0]; r1=y-X@b; df=len(y)-np.linalg.matrix_rank(X)
    return ((r0@r0-r1@r1)/Sx.shape[1])/((r1@r1)/df),df,b[-Sx.shape[1]:]
def cosinor(v,Nn=N):
    F,df,ab=F2(v,Nn,S); Fn=np.array([F2(v,Nn,np.roll(S,k,0))[0] for k in range(1,n)])
    return F,st.f.sf(F,2,df),(1+(Fn>=F).sum())/n,d2s((np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25),F*2/(F*2+df)
ge=G['ge_cc']; ge_pp=G['ge_pp']; assert len(ge)==n
ts_cc=sio.loadmat('/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/ROI time series data/ts_cc200_all.mat')['ts_cc200_all'][:,:,keep]
iu=np.triu_indices(190,1); Zcc=np.array([np.arctanh(np.clip(np.corrcoef(ts_cc[:,:,s].T)[iu],-0.999,0.999)) for s in range(n)])
feats={k:Ez[k][keep] for k in Ez.files if k!='dates'}; feats['CC200 edges (baseline)']=Zcc
yrs=m.date.dt.year.values; blk=np.where(yrs<=2010,0,yrs-2010)
def kr(K,Kte,ytr,a): mu=ytr.mean(0); return Kte@np.linalg.solve(K+a*np.eye(len(K)),ytr-mu)+mu
def cv_predict(Xf,Y,resid=True,Cv=N):
    Y=Y.reshape(len(Y),-1).astype(float); Yh=np.zeros_like(Y); p=Xf.shape[1]; alphas=np.logspace(-3,3,7)*p
    for b in range(4):
        tr=blk!=b; te=~tr; Xtr,Xte,Ytr=Xf[tr].copy(),Xf[te].copy(),Y[tr].copy()
        if resid:
            B=np.linalg.lstsq(Cv[tr],Xtr,rcond=None)[0]; Xtr-=Cv[tr]@B; Xte-=Cv[te]@B
        mu,sd=Xtr.mean(0),Xtr.std(0)+1e-12; Xtr=(Xtr-mu)/sd; Xte=(Xte-mu)/sd; K=Xtr@Xtr.T; Kte=Xte@Xtr.T; bt=blk[tr]; err=np.zeros(len(alphas))
        for ib in np.unique(bt):
            i1=bt!=ib; i2=~i1
            for j,a in enumerate(alphas): err[j]+=((kr(K[np.ix_(i1,i1)],K[np.ix_(i2,i1)],Ytr[i1],a)-Ytr[i2])**2).sum()
        Yh[te]=kr(K,Kte,Ytr,alphas[err.argmin()])
    return Yh
def circ_err(Yh,a): d=np.abs(np.angle(np.exp(1j*(np.arctan2(Yh[:,0],Yh[:,1])-a)))); return np.median(d)*365.25/(2*np.pi)
geR=ge-N@np.linalg.lstsq(N,ge,rcond=None)[0]
rows=[]
for name,Xf in feats.items():
    fdh=cv_predict(Xf,m['Mean FD'].values,resid=False)[:,0]; r_fd=np.corrcoef(fdh,m['Mean FD'])[0,1]
    Yc=np.column_stack([np.sin(ang),np.cos(ang)]); ce=circ_err(cv_predict(Xf,Yc),ang)
    nce=np.array([circ_err(cv_predict(Xf,np.roll(Yc,k,0)),np.roll(ang,k)) for k in range(1,n,4)]); p_ce=(1+(nce<=ce).sum())/(len(nce)+1)
    gh=cv_predict(Xf,geR)[:,0]; r_ge=np.corrcoef(gh,geR)[0,1]
    nr=np.array([np.corrcoef(cv_predict(Xf,np.roll(geR,k))[:,0],np.roll(geR,k))[0,1] for k in range(1,n,4)]); p_ge=(1+(nr>=r_ge).sum())/(len(nr)+1)
    F,p,ps,pk,eta=cosinor(gh)
    rows.append(dict(features=name,dims=Xf.shape[1],r_predicted_vs_meanFD=r_fd,DOY_error_days=ce,DOY_shift_p=p_ce,r_predicted_vs_GE=r_ge,GE_shift_p=p_ge,predGE_annual_F=F,predGE_annual_p=p,predGE_shift_p=ps,predGE_peak=pk,predGE_eta2=eta))
    print({k:(round(v,3) if isinstance(v,float) else v) for k,v in rows[-1].items()},flush=True)
T=pd.DataFrame(rows); T.to_csv('brainlm_global_efficiency_test.csv',index=False)
print('reference GE CC200', cosinor(ge)); print('reference GE Power272', cosinor(ge_pp))

# %% [Python] Same-input baseline: A424 connectivity edges and global efficiency from the BOLD series BrainLM saw
import glob
from scipy.sparse.csgraph import shortest_path
f=sorted(glob.glob('/mnt/user-data/outputs/Kirby_MNI_denoised_4D/Kirby_A424_timeseries_gm10000_*.npz'))[0]; A=np.load(f,allow_pickle=True)
ad=pd.to_datetime(A['dates']); idx=[np.where(ad==d)[0][0] for d in m.date]; X=A['timeseries'][idx]          # n x 200 x 424
good=np.setdiff1d(np.arange(424),[93,405]); X=X[:,:,good]
iu2=np.triu_indices(len(good),1)
def gE(Cm,dens):
    c=Cm.copy(); np.fill_diagonal(c,-np.inf); v=c[iu2]; th=np.sort(v)[::-1][int(dens*len(v))-1]; Adj=(c>=th).astype(float)
    D=shortest_path(Adj,unweighted=True,directed=False); np.fill_diagonal(D,np.inf); return (1/D).sum()/(len(Adj)*(len(Adj)-1))
Za=[];geA=[]
for s in range(n):
    Cm=np.corrcoef(X[s].T); Za.append(np.arctanh(np.clip(Cm[iu2],-0.999,0.999))); geA.append(np.mean([gE(Cm,d) for d in (.05,.10,.15,.20)]))
Za=np.array(Za); geA=np.array(geA)
print('r(GE A424, GE CC200)=%.3f'%np.corrcoef(geA,ge)[0,1]); print('cosinor GE A424', cosinor(geA))
geAR=geA-N@np.linalg.lstsq(N,geA,rcond=None)[0]
out=[]
for name,Xf in [('A424 edges (same input as BrainLM)',Za),('111M_native_cls',feats['111M_native_cls']),('650M_native_mean',feats['650M_native_mean'])]:
    for tname,tgt in [('GE_CC200',geR),('GE_A424',geAR)]:
        gh=cv_predict(Xf,tgt)[:,0]; r=np.corrcoef(gh,tgt)[0,1]
        nr=np.array([np.corrcoef(cv_predict(Xf,np.roll(tgt,k))[:,0],np.roll(tgt,k))[0,1] for k in range(1,n,4)])
        F,p,ps,pk,eta=cosinor(gh); out.append(dict(features=name,target=tname,r=r,shift_p=(1+(nr>=r).sum())/(len(nr)+1),predGE_F=F,predGE_p=p,predGE_shift_p=ps,peak=pk,eta2=eta)); print(out[-1],flush=True)
fdh=cv_predict(Za,m['Mean FD'].values,resid=False)[:,0]; print('A424 edges -> mean FD r=%.3f'%np.corrcoef(fdh,m['Mean FD'])[0,1])
pd.DataFrame(out).to_csv('brainlm_vs_A424_baseline.csv',index=False)

# %% [Python] 
print(f, A.files, A['dates'][:3], A['timeseries'].shape)

# %% [Python] Same-input baseline: A424 connectivity edges and global efficiency from the BOLD series BrainLM saw
fs=sorted(glob.glob('/mnt/user-data/outputs/Kirby_MNI_denoised_4D/Kirby_A424_timeseries_gm10000_*.npz'))
ad=[];TS=[]
for f in fs:
    A=np.load(f,allow_pickle=True); ad+=list(A['dates']); TS.append(A['timeseries'])
ad=pd.to_datetime(ad); TS=np.concatenate(TS); idx=[np.where(ad==d)[0][0] for d in m.date]; X=TS[idx][:,:,good]
Za=[];geA=[]
for s in range(n):
    Cm=np.corrcoef(X[s].T); Za.append(np.arctanh(np.clip(Cm[iu2],-0.999,0.999))); geA.append(np.mean([gE(Cm,d) for d in (.05,.10,.15,.20)]))
Za=np.array(Za); geA=np.array(geA)
print('r(GE A424, GE CC200)=%.3f'%np.corrcoef(geA,ge)[0,1]); print('cosinor GE A424', cosinor(geA))
geAR=geA-N@np.linalg.lstsq(N,geA,rcond=None)[0]
out=[]
for name,Xf in [('A424 edges (same input as BrainLM)',Za),('111M_native_cls',feats['111M_native_cls']),('650M_native_mean',feats['650M_native_mean'])]:
    for tname,tgt in [('GE_CC200',geR),('GE_A424',geAR)]:
        gh=cv_predict(Xf,tgt)[:,0]; r=np.corrcoef(gh,tgt)[0,1]
        nr=np.array([np.corrcoef(cv_predict(Xf,np.roll(tgt,k))[:,0],np.roll(tgt,k))[0,1] for k in range(1,n,4)])
        F,p,ps,pk,eta=cosinor(gh); out.append(dict(features=name,target=tname,r=r,shift_p=(1+(nr>=r).sum())/(len(nr)+1),predGE_F=F,predGE_p=p,predGE_shift_p=ps,peak=pk,eta2=eta)); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in out[-1].items()},flush=True)
fdh=cv_predict(Za,m['Mean FD'].values,resid=False)[:,0]; print('A424 edges -> mean FD r=%.3f'%np.corrcoef(fdh,m['Mean FD'])[0,1])
pd.DataFrame(out).to_csv('brainlm_vs_A424_baseline.csv',index=False)

# %% [Python] Same-input baseline: A424 connectivity edges and global efficiency from the BOLD series BrainLM saw
from scipy.sparse.csgraph import shortest_path
good=np.setdiff1d(np.arange(424),[93,405]); iu2=np.triu_indices(len(good),1)
def gE(Cm,dens):
    c=Cm.copy(); np.fill_diagonal(c,-np.inf); v=c[iu2]; th=np.sort(v)[::-1][int(dens*len(v))-1]; Adj=(c>=th).astype(float)
    D=shortest_path(Adj,unweighted=True,directed=False); np.fill_diagonal(D,np.inf); return (1/D).sum()/(len(Adj)*(len(Adj)-1))
X=TS[idx][:,:,good]
Za=[];geA=[]
for s in range(n):
    Cm=np.corrcoef(X[s].T); Za.append(np.arctanh(np.clip(Cm[iu2],-0.999,0.999))); geA.append(np.mean([gE(Cm,d) for d in (.05,.10,.15,.20)]))
Za=np.array(Za); geA=np.array(geA)
print('r(GE A424, GE CC200)=%.3f'%np.corrcoef(geA,ge)[0,1]); print('cosinor GE A424', cosinor(geA))
geAR=geA-N@np.linalg.lstsq(N,geA,rcond=None)[0]
out=[]
for name,Xf in [('A424 edges (same input as BrainLM)',Za),('111M_native_cls',feats['111M_native_cls']),('650M_native_mean',feats['650M_native_mean'])]:
    for tname,tgt in [('GE_CC200',geR),('GE_A424',geAR)]:
        gh=cv_predict(Xf,tgt)[:,0]; r=np.corrcoef(gh,tgt)[0,1]
        nr=np.array([np.corrcoef(cv_predict(Xf,np.roll(tgt,k))[:,0],np.roll(tgt,k))[0,1] for k in range(1,n,4)])
        F,p,ps,pk,eta=cosinor(gh); out.append(dict(features=name,target=tname,r=r,shift_p=(1+(nr>=r).sum())/(len(nr)+1),predGE_F=F,predGE_p=p,predGE_shift_p=ps,peak=pk,eta2=eta)); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in out[-1].items()},flush=True)
fdh=cv_predict(Za,m['Mean FD'].values,resid=False)[:,0]; print('A424 edges -> mean FD r=%.3f'%np.corrcoef(fdh,m['Mean FD'])[0,1])
pd.DataFrame(out).to_csv('brainlm_vs_A424_baseline.csv',index=False)

# %% [Python] Same-input baseline: A424 connectivity edges and global efficiency from the BOLD series BrainLM saw
if not ('Za' in globals() and len(Za)==n and 'geA' in globals() and len(geA)==n):
    Za=[];geA=[]
    for s in range(n):
        Cm=np.corrcoef(X[s].T); Za.append(np.arctanh(np.clip(Cm[iu2],-0.999,0.999))); geA.append(np.mean([gE(Cm,d) for d in (.05,.10,.15,.20)]))
    Za=np.array(Za); geA=np.array(geA)
print('r(GE A424, GE CC200)=%.3f'%np.corrcoef(geA,ge)[0,1]); print('cosinor GE A424', cosinor(geA))
geAR=geA-N@np.linalg.lstsq(N,geA,rcond=None)[0]
out=[]
for name,Xf in [('A424 edges (same input as BrainLM)',Za),('111M_native_cls',feats['111M_native_cls']),('650M_native_mean',feats['650M_native_mean'])]:
    for tname,tgt in [('GE_CC200',geR),('GE_A424',geAR)]:
        gh=cv_predict(Xf,tgt)[:,0]; r=np.corrcoef(gh,tgt)[0,1]
        nr=np.array([np.corrcoef(cv_predict(Xf,np.roll(tgt,k))[:,0],np.roll(tgt,k))[0,1] for k in range(1,n,4)])
        F,p,ps,pk,eta=cosinor(gh); out.append(dict(features=name,target=tname,r=r,shift_p=(1+(nr>=r).sum())/(len(nr)+1),predGE_F=F,predGE_p=p,predGE_shift_p=ps,peak=pk,eta2=eta)); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in out[-1].items()},flush=True)
fdh=cv_predict(Za,m['Mean FD'].values,resid=False)[:,0]; print('A424 edges -> mean FD r=%.3f'%np.corrcoef(fdh,m['Mean FD'])[0,1])
pd.DataFrame(out).to_csv('brainlm_vs_A424_baseline.csv',index=False)

