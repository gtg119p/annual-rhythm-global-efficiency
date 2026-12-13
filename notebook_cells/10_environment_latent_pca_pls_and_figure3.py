# Original analysis cells, copied verbatim from the analysis notebook, in the order they were run.
# They ran in one persistent Python session: later cells use variables set by earlier cells,
# and paths are those of the original analysis machine. "[Bash]" cells were shell commands.

# %% [Python] Principal components of the lagged environment and principal-component regression of global efficiency
import numpy as np, pandas as pd, os, scipy.stats as st
C=os.environ['CS_WORKDIR']+'/.cache/'
if 'FK' not in globals():
    raise SystemExit('kernel lost')
W=[(0,0),(1,7),(8,28),(29,56),(57,84),(85,112),(113,140)]
envcols=['DL','dDL']+[f'{s}_{a}_{b}' for s in ('T','SOL','CLD') for (a,b) in W]
EK=FK[envcols].values; ES=FS[envcols].values
def stdz(A,ref=None): ref=A if ref is None else ref; return (A-ref.mean(0))/(ref.std(0)+1e-12)
# full-data PCA (Kirby) for description
Z=stdz(EK); U_,s_,Vt=np.linalg.svd(Z,full_matrices=False); ve=s_**2/np.sum(s_**2)
pcs=Z@Vt.T; calK=np.column_stack([np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25)])
print('variance explained by PCs 1-6:',np.round(ve[:6],3))
for k in range(5):
    b=np.linalg.lstsq(np.column_stack([np.ones(n),calK]),pcs[:,k],rcond=None)[0]; fit=np.column_stack([np.ones(n),calK])@b
    R2c=1-((pcs[:,k]-fit)**2).sum()/((pcs[:,k]-pcs[:,k].mean())**2).sum()
    pk=(pd.Timestamp('2011-01-01')+pd.Timedelta(days=float((np.arctan2(b[1],b[2])*365.25/(2*np.pi))%365.25)-1)).strftime('%d %b')
    top=np.argsort(-np.abs(Vt[k]))[:5]
    print(f'PC{k+1}: {ve[k]:.1%} of env variance; calendar R2 {R2c:.2f}, peak {pk}; r with GE target {np.corrcoef(pcs[:,k],yres)[0,1]:+.2f}; top loadings',[(envcols[j],round(Vt[k,j],2)) for j in top])
LOAD=pd.DataFrame(Vt[:5].T,index=envcols,columns=[f'PC{k+1}' for k in range(5)]); LOAD.to_csv('environment_pca_loadings_kirby.csv')
# PCR with year-block CV; number of PCs fixed (1..5) and chosen in inner folds
def pcr_cv(y,k=None):
    yh=np.zeros(n); ks=[]
    for b in range(4):
        tr=blk!=b; te=~tr
        B=np.linalg.lstsq(N[tr],y[tr],rcond=None)[0]; ytr=y[tr]-N[tr]@B
        Ztr=stdz(EK[tr]); Zte=stdz(EK[te],EK[tr]); _,_,V=np.linalg.svd(Ztr,full_matrices=False)
        def fitk(kk,Xa,ya,Xb):
            P=Xa@V[:kk].T; c=np.linalg.lstsq(np.column_stack([np.ones(len(ya)),P]),ya,rcond=None)[0]; return np.column_stack([np.ones(len(Xb)),Xb@V[:kk].T])@c
        if k is None:   # inner block CV over 1..6
            bt=blk[tr]; err=[]
            for kk in range(1,7):
                e=0
                for ib in np.unique(bt):
                    i1=bt!=ib; e+=((fitk(kk,Ztr[i1],ytr[i1],Ztr[~i1])-ytr[~i1])**2).sum()
                err.append(e)
            kk=int(np.argmin(err))+1
        else: kk=k
        ks.append(kk); yh[te]=fitk(kk,Ztr,ytr,Zte)
    return yh,ks
rows=[]
for k in [1,2,3,5,None]:
    yh,ks=pcr_cv(yK_raw,k); r,R2=score(yh,yres)
    nr=np.array([score(pcr_cv(np.roll(yK_raw,s),k)[0],np.roll(yres,s))[0] for s in range(1,n,4)]); p=(1+(nr>=r).sum())/(len(nr)+1)
    # transfer: fit on all Kirby, apply to SIMON standardized by its own statistics
    Zk=stdz(EK); _,_,V=np.linalg.svd(Zk,full_matrices=False); kk=k if k else int(np.round(np.median(ks)))
    c=np.linalg.lstsq(np.column_stack([np.ones(n),Zk@V[:kk].T]),yres,rcond=None)[0]
    yhS=np.column_stack([np.ones(len(ES)),stdz(ES)@V[:kk].T])@c; rS=np.corrcoef(yhS,ySres)[0,1]
    nS_=np.array([np.corrcoef(yhS,np.roll(ySres,s))[0,1] for s in range(1,len(ES))]); pS=(1+(nS_>=rS).sum())/len(ES)
    rows.append(dict(model=f'PCR, {k} PCs' if k else 'PCR, PCs chosen in inner folds',pcs_used=ks,kirby_heldout_r=r,kirby_R2=R2,kirby_shift_p=p,simon_transfer_r=rS,simon_shift_p=pS))
    print({kq:(round(v,3) if isinstance(v,float) else v) for kq,v in rows[-1].items()},flush=True)
pd.DataFrame(rows).to_csv('environment_pcr.csv',index=False)

# %% [Bash] Write a setup script that reloads all analysis inputs
r'''
cat > /root/claude-science-work/claude-042486f3/.cache/setup_env_analysis.py <<'EOF'
import numpy as np, pandas as pd, os, scipy.stats as st
C=os.environ['CS_WORKDIR']+'/.cache/'
z_=lambda v:(np.asarray(v,float)-np.mean(v))/np.std(v)
mot=pd.read_csv('/mnt/user-data/outputs/GE_package/motion.csv'); mot['date']=pd.to_datetime(mot['Date'],format='%d-%m-%Y')
keep=(mot['Mean FD']<=0.5).values; m=mot[keep].reset_index(drop=True); n=len(m)
gek=pd.read_csv('/mnt/user-data/outputs/GE_package/ge_per_session_kirby.csv')
t=(m.date-m.date.min()).dt.days.values/365.25; tc=t-t.mean(); dow=m.date.dt.dayofweek.values; doy=m.date.dt.dayofyear.values
N=np.column_stack([np.ones(n),tc,tc**2-(tc**2).mean(),z_(m['Mean FD']),z_(m['Max FD']),z_(m['DVARS_BET'])]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
yrs=m.date.dt.year.values; blk=np.where(yrs<=2010,0,yrs-2010)
yK_raw=gek.GE_CC200.values; yres=yK_raw-N@np.linalg.lstsq(N,yK_raw,rcond=None)[0]
sm=pd.read_csv('/mnt/user-data/outputs/GE_package/ge_per_session_simon.csv'); sm['date']=pd.to_datetime(sm['date']); nS=len(sm)
doyS=sm.date.dt.dayofyear.values; man=pd.get_dummies(sm.manufacturer,drop_first=True).values.astype(float); tS=(sm.date-sm.date.min()).dt.days.values/365.25
NS=np.column_stack([np.ones(nS),tS-tS.mean(),z_(sm.mean_FD),man,z_(np.log(sm.volumes.astype(float))),sm.empty_CC200.values])
yS=sm.GE_CC200.values; ySres=yS-NS@np.linalg.lstsq(NS,yS,rcond=None)[0]
FK=pd.read_csv(C+'env_features_kirby.csv'); FS=pd.read_csv(C+'env_features_simon.csv')
W=[(0,0),(1,7),(8,28),(29,56),(57,84),(85,112),(113,140)]
envcols=['DL','dDL']+[f'{s}_{a}_{b}' for s in ('T','SOL','CLD') for (a,b) in W]
EK=FK[envcols].values; ES=FS[envcols].values
def stdz(A,ref=None): ref=A if ref is None else ref; return (A-ref.mean(0))/(ref.std(0)+1e-12)
def score(yh,y): return np.corrcoef(yh,y)[0,1], 1-((y-yh)**2).sum()/((y-y.mean())**2).sum()
d2s=lambda pk:(pd.Timestamp("2011-01-01")+pd.Timedelta(days=float(pk)-1)).strftime("%d %b")
EOF
ls -la /root/claude-science-work/claude-042486f3/.cache/ | head
'''

# %% [Python] Principal components of the lagged environment and principal-component regression of global efficiency
exec(open(os.environ['CS_WORKDIR']+'/.cache/setup_env_analysis.py').read()) if 'os' in globals() else None
import os; exec(open(os.environ['CS_WORKDIR']+'/.cache/setup_env_analysis.py').read())
Z=stdz(EK); U_,s_,Vt=np.linalg.svd(Z,full_matrices=False); ve=s_**2/np.sum(s_**2); pcs=Z@Vt.T
calK=np.column_stack([np.ones(n),np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25)])
print('variance explained by PCs 1-6:',np.round(ve[:6],3))
desc=[]
for k in range(5):
    b=np.linalg.lstsq(calK,pcs[:,k],rcond=None)[0]; fit=calK@b; R2c=1-((pcs[:,k]-fit)**2).sum()/((pcs[:,k]-pcs[:,k].mean())**2).sum()
    pk=d2s((np.arctan2(b[1],b[2])*365.25/(2*np.pi))%365.25); top=np.argsort(-np.abs(Vt[k]))[:5]
    desc.append(dict(PC=k+1,env_variance=ve[k],calendar_R2=R2c,peak=pk,r_with_GE=np.corrcoef(pcs[:,k],yres)[0,1],top_loadings=[(envcols[j],round(Vt[k,j],2)) for j in top]))
    print(desc[-1])
pd.DataFrame(Vt[:5].T,index=envcols,columns=[f'PC{k+1}' for k in range(5)]).to_csv('environment_pca_loadings_kirby.csv')
def pcr_cv(y,k=None):
    yh=np.zeros(n); ks=[]
    for b in range(4):
        tr=blk!=b; te=~tr
        B=np.linalg.lstsq(N[tr],y[tr],rcond=None)[0]; ytr=y[tr]-N[tr]@B
        Ztr=stdz(EK[tr]); Zte=stdz(EK[te],EK[tr]); _,_,V=np.linalg.svd(Ztr,full_matrices=False)
        def fitk(kk,Xa,ya,Xb):
            c=np.linalg.lstsq(np.column_stack([np.ones(len(ya)),Xa@V[:kk].T]),ya,rcond=None)[0]; return np.column_stack([np.ones(len(Xb)),Xb@V[:kk].T])@c
        if k is None:
            bt=blk[tr]; err=[sum(((fitk(kk,Ztr[bt!=ib],ytr[bt!=ib],Ztr[bt==ib])-ytr[bt==ib])**2).sum() for ib in np.unique(bt)) for kk in range(1,7)]; kk=int(np.argmin(err))+1
        else: kk=k
        ks.append(kk); yh[te]=fitk(kk,Ztr,ytr,Zte)
    return yh,ks
rows=[]
for k in [1,2,3,5,None]:
    yh,ks=pcr_cv(yK_raw,k); r,R2=score(yh,yres)
    nr=np.array([score(pcr_cv(np.roll(yK_raw,s),k)[0],np.roll(yres,s))[0] for s in range(1,n,4)]); p=(1+(nr>=r).sum())/(len(nr)+1)
    Zk=stdz(EK); _,_,V=np.linalg.svd(Zk,full_matrices=False); kk=k if k else int(np.round(np.median(ks)))
    c=np.linalg.lstsq(np.column_stack([np.ones(n),Zk@V[:kk].T]),yres,rcond=None)[0]
    yhS=np.column_stack([np.ones(nS),stdz(ES)@V[:kk].T])@c; rS=np.corrcoef(yhS,ySres)[0,1]
    nS_=np.array([np.corrcoef(yhS,np.roll(ySres,s))[0,1] for s in range(1,nS)]); pS=(1+(nS_>=rS).sum())/nS
    rows.append(dict(model=f'PCR, {k} PCs' if k else 'PCR, PCs chosen in inner folds',pcs_used=ks,kirby_heldout_r=r,kirby_R2=R2,kirby_shift_p=p,simon_transfer_r=rS,simon_shift_p=pS))
    print({kq:(round(v,3) if isinstance(v,float) else v) for kq,v in rows[-1].items()},flush=True)
pd.DataFrame(rows).to_csv('environment_pcr.csv',index=False); pd.DataFrame(desc).to_csv('environment_pca_components.csv',index=False)

# %% [Python] Cross-validated PLS between the lagged environment and connectivity edges (Kirby, with transfer to SIMON)
import os; exec(open(os.environ['CS_WORKDIR']+'/.cache/setup_env_analysis.py').read())
import scipy.io as sio
TS='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/ROI time series data/'
def edges_k(ts):
    iu=np.triu_indices(ts.shape[1],1); return np.array([np.arctanh(np.clip(np.corrcoef(ts[:,:,s].T)[iu],-0.999,0.999)) for s in range(ts.shape[2])]),iu
cc=sio.loadmat(TS+'ts_cc200_all.mat')['ts_cc200_all'][:,:,keep]; Ycc,iucc=edges_k(cc)
pp=sio.loadmat(TS+'ts_pp272_all.mat')['ts_pp272_all'][:,:,keep]; Ypp,iupp=edges_k(pp)
cellsS=sio.loadmat('/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/SIMON_data/_FINAL/ROI time series data/ts_cc200_all_study1.mat')['ts_cc200_all_study1']
YS=np.full((nS,len(iucc[0])),np.nan)
for i in range(nS):
    x=np.asarray(cells[i,0] if False else cellsS[i,0],float); good=np.isfinite(x).all(0)&(x.std(0)>0)
    Cm=np.full((x.shape[1],)*2,np.nan); Cm[np.ix_(good,good)]=np.corrcoef(x[:,good].T); YS[i]=np.arctanh(np.clip(Cm[iucc],-0.999,0.999))
YS=np.where(np.isnan(YS),np.nanmean(YS,0),YS); print('edges',Ycc.shape,Ypp.shape,YS.shape)
np.save(C+'Ycc.npy',Ycc); np.save(C+'Ypp.npy',Ypp); np.save(C+'YS_cc.npy',YS)
mc=[3,4,5]+list(range(6,N.shape[1]))
def pls_cv(Y,shiftk=0,ncomp=2):
    Yr=np.roll(Y,shiftk,0) if shiftk else Y; Nr=np.roll(N,shiftk,0) if shiftk else N
    sx=np.zeros((n,ncomp)); sy=np.zeros((n,ncomp))
    # full-data reference direction for sign alignment
    for b in range(4):
        tr=blk!=b; te=~tr
        B=np.linalg.lstsq(Nr[tr],Yr[tr],rcond=None)[0]; Ytr=Yr[tr]-Nr[tr]@B
        Yte=Yr[te]-Nr[te][:,mc]@B[mc]; Yte=Yte-Yte.mean(0)
        Xtr=stdz(EK[tr]); Xte=stdz(EK[te],EK[tr])
        U,s,Vt=np.linalg.svd(Xtr.T@Ytr,full_matrices=False)
        for c in range(ncomp):
            u=U[:,c]; v=Vt[c]
            if u[envcols.index('T_113_140')]<0 and c==0: u,v=-u,-v      # sign convention (aligned again below)
            sx[te,c]=Xte@u; sy[te,c]=Yte@v
            sgn=np.sign(np.corrcoef(Xtr@u,Ytr@v)[0,1]); sy[te,c]*=sgn
    return sx,sy
res=[]; PLSOUT={}
for lab,Y in [('CC200 edges',Ycc),('Power 272 edges',Ypp)]:
    sx,sy=pls_cv(Y); r=[np.corrcoef(sx[:,c],sy[:,c])[0,1] for c in range(2)]
    null=np.array([[np.corrcoef(*[a[:,c] for a in pls_cv(Y,k)])[0,1] for c in range(2)] for k in range(1,n,4)])
    p=[(1+(null[:,c]>=r[c]).sum())/(len(null)+1) for c in range(2)]
    rg=[np.corrcoef(sy[:,c],yres)[0,1] for c in range(2)]
    res.append(dict(brain=lab,comp1_heldout_r=r[0],comp1_shift_p=p[0],comp2_heldout_r=r[1],comp2_shift_p=p[1],r_brainscore1_with_GE=rg[0],r_brainscore2_with_GE=rg[1]))
    PLSOUT[lab]=(sx,sy); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in res[-1].items()},flush=True)
pd.DataFrame(res).to_csv('pls_environment_edges_kirby.csv',index=False)

# %% [Python] Describe the PLS components (environment loadings, timing, network pattern) and transfer to SIMON
Z=stdz(EK); _,_,Vpc=np.linalg.svd(Z,full_matrices=False); PCs=Z@Vpc[:2].T
calK=np.column_stack([np.ones(n),np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25)])
NI=sio.loadmat(TS+'Atlases info/pp272_atlas/pp272_mni_mat_netID.mat'); netid=NI['pp272_netID'].ravel().astype(int)
nx=pd.read_excel(TS+'Atlases info/pp272_atlas/pp272_networkIDs.xlsx',header=None); nm=dict(zip(nx[0].astype(int),nx[3]))
desc=[]; full={}
for lab,Y in [('CC200 edges',Ycc),('Power 272 edges',Ypp)]:
    Yr=Y-N@np.linalg.lstsq(N,Y,rcond=None)[0]; U,s,Vt=np.linalg.svd(Z.T@Yr,full_matrices=False)
    cov_share=s**2/np.sum(s**2)
    for c in range(2):
        u,v=U[:,c],Vt[c]; sx=Z@u; sy=Yr@v
        if np.corrcoef(sy,yres)[0,1]<0: u,v,sx,sy=-u,-v,-sx,-sy
        b=np.linalg.lstsq(calK,sx,rcond=None)[0]; pk=d2s((np.arctan2(b[1],b[2])*365.25/(2*np.pi))%365.25)
        top=np.argsort(-np.abs(u))[:6]
        d=dict(brain=lab,comp=c+1,share_of_crosscov=cov_share[c],env_score_peak=pk,r_envscore_PC1=np.corrcoef(sx,PCs[:,0])[0,1],r_envscore_PC2=np.corrcoef(sx,PCs[:,1])[0,1],
               r_brainscore_GE=np.corrcoef(sy,yres)[0,1],r_brainscore_meanFD=np.corrcoef(Y@v,m['Mean FD'])[0,1],top_env_loadings=[(envcols[j],round(u[j],2)) for j in top])
        if lab=='Power 272 edges':
            i,j=iupp; within=netid[i]==netid[j]
            d['brain_weights_within_mean']=v[within].mean(); d['brain_weights_between_mean']=v[~within].mean()
            pairs=[]
            for a in sorted(set(netid)):
                for bb in sorted(set(netid)):
                    if bb<a: continue
                    sel=((netid[i]==a)&(netid[j]==bb))|((netid[i]==bb)&(netid[j]==a))
                    if sel.sum()>=20: pairs.append((f'{nm.get(a,a)} - {nm.get(bb,bb)}',v[sel].mean()))
            pairs=sorted(pairs,key=lambda x:x[1]); d['most_negative_pairs']=[(p_,round(w*1e3,2)) for p_,w in pairs[:3]]; d['most_positive_pairs']=[(p_,round(w*1e3,2)) for p_,w in pairs[-3:]]
        desc.append(d); full[(lab,c)]=(u,v); print(d,flush=True)
pd.DataFrame(desc).to_csv('pls_components_description.csv',index=False)
# transfer CC200 PLS to SIMON (fit on all Kirby; SIMON environment standardised on its own; SIMON edges with SIMON covariates removed)
YSr=YS-NS@np.linalg.lstsq(NS,YS,rcond=None)[0]; ZS=stdz(ES); tr=[]
for c in range(2):
    u,v=full[('CC200 edges',c)]; sx=ZS@u; sy=YSr@v; r=np.corrcoef(sx,sy)[0,1]
    nl=np.array([np.corrcoef(sx,np.roll(sy,k))[0,1] for k in range(1,nS)]); p=(1+(nl>=r).sum())/nS
    tr.append(dict(comp=c+1,simon_r=r,simon_shift_p=p,r_simon_brainscore_GE=np.corrcoef(sy,ySres)[0,1])); print(tr[-1])
pd.DataFrame(tr).to_csv('pls_transfer_simon.csv',index=False)

# %% [Python] Figure: environment-brain latent components (loadings, held-out coupling)
import glob as _glob, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g_ in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g_ + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded"); apply_figure_style = lambda **k: None; panel_letter = lambda *a, **k: None
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
apply_figure_style(sizes=(22,20,18)); plt.rcParams['savefig.bbox']='standard'
fig=plt.figure(figsize=(13.33,7.0)); a=fig.add_axes([0.08,0.30,0.40,0.58]); b=fig.add_axes([0.58,0.30,0.16,0.58]); c=fig.add_axes([0.83,0.30,0.15,0.58])
mids=[0,4,18,42,70,98,126]
u1,_=full[('CC200 edges',0)]; u2,_=full[('CC200 edges',1)]
for s,col,lab in [('T','#C26A00','Temperature'),('SOL','#6A8D2F','Sunlight')]:
    idx=[envcols.index(f'{s}_{a_}_{b_}') for (a_,b_) in W]
    a.plot(mids,u2[idx],'-o',color=col,lw=3,ms=8,label=lab+' (2nd comp.)'); a.plot(mids,u1[idx],'--',color=col,lw=2,alpha=0.6,label=lab+' (1st comp.)')
a.axhline(0,color='#BBBBBB',lw=1); a.set_xlabel('Days before the scan (window centre)'); a.set_ylabel('Environmental weight'); a.set_title('Environment side',loc='left')
a.scatter([0],[u2[envcols.index('DL')]],marker='s',s=120,color='#1F3864',zorder=4,label='Day length now (2nd comp.)')
a.legend(frameon=False,fontsize=16,loc='upper left',bbox_to_anchor=(-0.02,-0.2),ncol=2,columnspacing=1.0)
r1=[0.111,0.134]; r2=[0.284,0.212]; xx=np.arange(2)
b.bar(xx-0.19,r1,0.36,color='#B0B0B0',label='1st'); b.bar(xx+0.19,r2,0.36,color='#1F3864',label='2nd')
b.set_xticks(xx); b.set_xticklabels(['CC200','Power']); b.set_ylabel('Held-out r'); b.set_title('Coupling',loc='left'); b.set_ylim(0,0.32)
b.legend(frameon=False,fontsize=16,loc='upper left',bbox_to_anchor=(-0.05,-0.12),ncol=2,title=None)
sx,sy=PLSOUT['CC200 edges']; c.scatter(stdz(sx[:,1:2]).ravel(),stdz(sy[:,1:2]).ravel(),s=22,color='#1F3864',alpha=0.6,lw=0)
c.set_xlabel('Environment score'); c.set_ylabel('Brain score'); c.set_title('2nd comp.',loc='left')
panel_letter(a,'a',dx=-0.15); panel_letter(b,'b',dx=-0.6); panel_letter(c,'c',dx=-0.6)
fig.savefig('environment_brain_latent_figure.png')
# Methods:
# 1. Environment: day length, weekly change in day length, and temperature, sunlight and cloudiness averaged over 7 windows from the scan day to 140 days before (NASA POWER, Baltimore), standardised.
# 2. Brain: Kirby CC200 (or Power 272) Fisher-z edges with time trend, mean FD, max FD, DVARS and weekday removed using coefficients from training years.
# 3. PLS (SVD of the environment-by-edge cross-covariance) fitted on three year blocks; held-out year projected onto both sides.
# 4. a: environmental weights of the 1st (dashed) and 2nd (solid) components, full data. b: correlation of held-out environment and brain scores (CC200 2nd component shift p = 0.025). c: held-out scores, 2nd component, CC200.
found=render_check(fig,final_width_in=13.33,min_pt=16); print({k:v for k,v in found.items() if v} or 'nothing found'); plt.close(fig)

# %% [Python] Redraw the latent figure with labels inside the canvas
apply_figure_style(sizes=(22,20,18)); plt.rcParams['savefig.bbox']='standard'
fig=plt.figure(figsize=(13.33,7.2)); a=fig.add_axes([0.08,0.36,0.40,0.53]); b=fig.add_axes([0.57,0.36,0.14,0.53]); c=fig.add_axes([0.80,0.36,0.16,0.53])
for s,col,lab in [('T','#C26A00','Temperature'),('SOL','#6A8D2F','Sunlight')]:
    idx=[envcols.index(f'{s}_{a_}_{b_}') for (a_,b_) in W]
    a.plot(mids,u2[idx],'-o',color=col,lw=3,ms=8,label=lab+', 2nd'); a.plot(mids,u1[idx],'--',color=col,lw=2,alpha=0.6,label=lab+', 1st')
a.scatter([0],[u2[envcols.index('DL')]],marker='s',s=120,color='#1F3864',zorder=4,label='Day length now, 2nd')
a.axhline(0,color='#BBBBBB',lw=1); a.set_xlabel('Days before the scan'); a.set_ylabel('Environmental weight'); a.set_title('Environment side',loc='left')
a.legend(frameon=False,fontsize=18,loc='upper left',bbox_to_anchor=(-0.05,-0.2),ncol=3,columnspacing=0.8,handlelength=1.5)
b.bar(xx-0.19,r1,0.36,color='#B0B0B0',label='1st'); b.bar(xx+0.19,r2,0.36,color='#1F3864',label='2nd')
b.set_xticks(xx); b.set_xticklabels(['CC200','Power']); b.set_ylabel('Held-out r'); b.set_title('Coupling',loc='left'); b.set_ylim(0,0.32)
b.legend(frameon=False,fontsize=18,loc='upper left',bbox_to_anchor=(-0.1,-0.12),ncol=1)
c.scatter(stdz(sx[:,1:2]).ravel(),stdz(sy[:,1:2]).ravel(),s=22,color='#1F3864',alpha=0.6,lw=0)
c.set_xlabel('Env. score'); c.set_ylabel('Brain score'); c.set_title('2nd, held out',loc='left')
panel_letter(a,'a',dx=-0.15); panel_letter(b,'b',dx=-0.75); panel_letter(c,'c',dx=-0.6)
fig.savefig('environment_brain_latent_figure.png')
# Methods:
# 1. Environment: day length, weekly change in day length, and temperature, sunlight and cloudiness averaged over 7 windows from the scan day to 140 days before (NASA POWER, Baltimore), standardised.
# 2. Brain: Kirby CC200 (or Power 272) Fisher-z edges with time trend, mean FD, max FD, DVARS and weekday removed using coefficients from training years.
# 3. PLS (SVD of the environment-by-edge cross-covariance) fitted on three year blocks; held-out year projected onto both sides.
# 4. a: environmental weights of the 1st (dashed) and 2nd (solid) components, full data. b: correlation of held-out environment and brain scores (CC200 2nd component shift p = 0.025). c: held-out scores, 2nd component, CC200.
found=render_check(fig,final_width_in=13.33,min_pt=18); print({k:v for k,v in found.items() if v} or 'nothing found'); plt.close(fig)

# %% [Python] Fix legend overlap in the latent figure
apply_figure_style(sizes=(22,20,18)); plt.rcParams['savefig.bbox']='standard'
fig=plt.figure(figsize=(13.33,7.4)); a=fig.add_axes([0.08,0.40,0.40,0.50]); b=fig.add_axes([0.57,0.40,0.14,0.50]); c=fig.add_axes([0.80,0.40,0.16,0.50])
for s,col,lab in [('T','#C26A00','Temperature'),('SOL','#6A8D2F','Sunlight')]:
    idx=[envcols.index(f'{s}_{a_}_{b_}') for (a_,b_) in W]
    a.plot(mids,u2[idx],'-o',color=col,lw=3,ms=8,label=lab+', 2nd'); a.plot(mids,u1[idx],'--',color=col,lw=2,alpha=0.6,label=lab+', 1st')
a.scatter([0],[u2[envcols.index('DL')]],marker='s',s=120,color='#1F3864',zorder=4,label='Day length now, 2nd')
a.axhline(0,color='#BBBBBB',lw=1); a.set_xlabel('Days before the scan'); a.set_ylabel('Environmental weight'); a.set_title('Environment side',loc='left')
a.legend(frameon=False,fontsize=18,loc='upper left',bbox_to_anchor=(-0.05,-0.2),ncol=2,columnspacing=0.8,handlelength=1.5)
b.bar(xx-0.19,r1,0.36,color='#B0B0B0',label='1st comp.'); b.bar(xx+0.19,r2,0.36,color='#1F3864',label='2nd comp.')
b.set_xticks(xx); b.set_xticklabels(['CC200','Power']); b.set_ylabel('Held-out r'); b.set_title('Coupling',loc='left'); b.set_ylim(0,0.32)
b.legend(frameon=False,fontsize=18,loc='upper left',bbox_to_anchor=(0.0,-0.2),ncol=2,columnspacing=0.8)
c.scatter(stdz(sx[:,1:2]).ravel(),stdz(sy[:,1:2]).ravel(),s=22,color='#1F3864',alpha=0.6,lw=0)
c.set_xlabel('Env. score'); c.set_ylabel('Brain score'); c.set_title('2nd, held out',loc='left')
panel_letter(a,'a',dx=-0.15); panel_letter(b,'b',dx=-0.75); panel_letter(c,'c',dx=-0.6)
fig.savefig('environment_brain_latent_figure.png')
# Methods:
# 1. Environment: day length, weekly change in day length, and temperature, sunlight and cloudiness averaged over 7 windows from the scan day to 140 days before (NASA POWER, Baltimore), standardised.
# 2. Brain: Kirby CC200 (or Power 272) Fisher-z edges with time trend, mean FD, max FD, DVARS and weekday removed using coefficients from training years.
# 3. PLS (SVD of the environment-by-edge cross-covariance) fitted on three year blocks; held-out year projected onto both sides.
# 4. a: environmental weights of the 1st (dashed) and 2nd (solid) components, full data. b: correlation of held-out environment and brain scores (CC200 2nd component shift p = 0.025). c: held-out scores, 2nd component, CC200.
found=render_check(fig,final_width_in=13.33,min_pt=18); print({k:v for k,v in found.items() if v} or 'nothing found'); plt.close(fig)

