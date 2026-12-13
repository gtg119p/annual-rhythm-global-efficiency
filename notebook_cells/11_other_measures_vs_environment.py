# Original analysis cells, copied verbatim from the analysis notebook, in the order they were run.
# They ran in one persistent Python session: later cells use variables set by earlier cells,
# and paths are those of the original analysis machine. "[Bash]" cells were shell commands.

# %% [Python] Compute graph, connectivity, HRF and amplitude metrics for each Kirby session
import os; exec(open(os.environ['CS_WORKDIR']+'/.cache/setup_env_analysis.py').read())
import scipy.io as sio, glob
TS='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/ROI time series data/'
cc=sio.loadmat(TS+'ts_cc200_all.mat')['ts_cc200_all'][:,:,keep]; pp=sio.loadmat(TS+'ts_pp272_all.mat')['ts_pp272_all'][:,:,keep]
NI=sio.loadmat(TS+'Atlases info/pp272_atlas/pp272_mni_mat_netID.mat'); netid=NI['pp272_netID'].ravel().astype(int)
nx=pd.read_excel(TS+'Atlases info/pp272_atlas/pp272_networkIDs.xlsx',header=None); nm=dict(zip(nx[0].astype(int),nx[3]))
D=(0.05,0.10,0.15,0.20)
def binmats(Cm):
    k=Cm.shape[0]; iu=np.triu_indices(k,1); v=Cm[iu]; o=np.sort(v)[::-1]; out=[]
    for d in D:
        thr=o[int(round(d*len(v)))-1]; A=np.zeros((k,k)); A[iu]=(v>=thr); out.append(A+A.T)
    return out
def clustering(A):
    deg=A.sum(1); tri=np.einsum('ij,jk,ki->i',A,A,A)/2; den=deg*(deg-1)/2
    return np.mean(np.where(den>0,tri/np.where(den>0,den,1),0))
def modularity(Wm,lab):
    Wp=np.clip(Wm,0,None); np.fill_diagonal(Wp,0); k=Wp.sum(1); m2=Wp.sum()
    same=lab[:,None]==lab[None,:]; return ((Wp-np.outer(k,k)/m2)*same).sum()/m2
rows=[]
for s in range(n):
    r={}
    for lab,ts in [('CC200',cc[:,:,s]),('Power272',pp[:,:,s])]:
        Cm=np.corrcoef(ts.T); Zm=np.arctanh(np.clip(Cm,-0.999,0.999)); np.fill_diagonal(Zm,0); iu=np.triu_indices(Cm.shape[0],1)
        r[f'Mean FC, {lab}']=Zm[iu].mean()
        r[f'Clustering, {lab}']=np.mean([clustering(A) for A in binmats(Cm)])
    Cm=np.corrcoef(pp[:,:,s].T); Zm=np.arctanh(np.clip(Cm,-0.999,0.999)); np.fill_diagonal(Zm,np.nan)
    lab_=netid.copy(); sel=lab_!=14     # drop "Uncertain"
    Zs=Zm[np.ix_(sel,sel)]; ls=lab_[sel]; same=ls[:,None]==ls[None,:]; offd=~np.eye(sel.sum(),dtype=bool)
    w=np.nanmean(Zs[same&offd]); b=np.nanmean(Zs[~same]); r['System segregation, Power272']=(w-b)/w
    r['Modularity (Power networks), Power272']=modularity(np.nan_to_num(Zs),ls)
    for nid in (5,8,3,9,12,11,7,1):
        ii=np.where(netid==nid)[0]; sub=Zm[np.ix_(ii,ii)]; r[f'Within-network FC: {nm[nid]}']=np.nanmean(sub)
    rows.append(r)
MET=pd.DataFrame(rows)
MET['Global efficiency, CC200']=gek.GE_CC200.values; MET['Global efficiency, Power272']=gek.GE_Power272.values
H=sio.loadmat('/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/HRF_parameters_all_pp272.mat')
print({k:np.shape(v) for k,v in H.items() if not k.startswith('__')})

# %% [Python] Add HRF and amplitude metrics and save the per-session table
keep156=keep
for k,lab in [('RH_pp272','HRF response height'),('TTP_pp272','HRF time to peak'),('FWHM_pp272','HRF width (FWHM)')]:
    MET[lab]=np.nanmean(H[k][:,keep156],axis=0)
fs=sorted(glob.glob('/mnt/user-data/outputs/Kirby_MNI_denoised_4D/Kirby_A424_timeseries_gm10000_*.npz'))
ad=[];TSa=[]
for f in fs:
    A=np.load(f,allow_pickle=True); ad+=list(A['dates']); TSa.append(A['timeseries'])
ad=pd.to_datetime(ad); TSa=np.concatenate(TSa); idx=[np.where(ad==d)[0][0] for d in m.date]; X=TSa[idx][:,:,np.setdiff1d(np.arange(424),[93,405])].astype(float)
fr=np.fft.rfftfreq(200,d=2.0); band=(fr>=0.01)&(fr<=0.08); full=(fr>0)
amp=np.abs(np.fft.rfft(X-X.mean(1,keepdims=True),axis=1))
MET['ALFF (A424)']=amp[:,band,:].mean(1).mean(1); MET['fALFF (A424)']=(amp[:,band,:].sum(1)/amp[:,full,:].sum(1)).mean(1)
MET.insert(0,'date',m.date.dt.strftime('%Y-%m-%d').values); MET.to_csv('kirby_brain_metrics_per_session.csv',index=False)
print(MET.shape); print(MET.drop(columns='date').corrwith(m['Mean FD']).round(2).to_string())

# %% [Python] Correlate each motion-removed brain metric with the environmental components (shift null, FDR, held-out check)
Z=stdz(EK); _,sv,Vt=np.linalg.svd(Z,full_matrices=False); PCs=Z@Vt[:5].T
names=[c for c in MET.columns if c!='date']
def res(v): return v-N@np.linalg.lstsq(N,v,rcond=None)[0]
PCr=np.column_stack([res(PCs[:,k]) for k in range(5)])
rows=[]
for nmx in names:
    y=res(MET[nmx].values.astype(float))
    for k in range(5):
        r=np.corrcoef(y,PCr[:,k])[0,1]; nl=np.array([abs(np.corrcoef(np.roll(y,s),PCr[:,k])[0,1]) for s in range(1,n)]); ps=(1+(nl>=abs(r)).sum())/n
        rows.append(dict(metric=nmx,component=f'PC{k+1}',r=r,p=st.pearsonr(y,PCr[:,k])[1],shift_p=ps))
R=pd.DataFrame(rows)
def bh(p): p=np.asarray(p); o=np.argsort(p); q=np.empty_like(p); c=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]; q[o]=np.minimum(c,1); return q
R['q_shift']=bh(R.shift_p.values)
W_=R.pivot(index='metric',columns='component',values='r').reindex(names)
print(W_.round(2).to_string())
print('\nhits (shift p < 0.05):'); print(R[R.shift_p<0.05].sort_values('shift_p').round(4).to_string(index=False))
R.to_csv('metrics_vs_environment_components.csv',index=False); W_.to_csv('metrics_vs_environment_components_r_matrix.csv')

# %% [Python] Held-out-year prediction of each brain metric from environmental components 1-5 (fixed model, no selection)
def pcr5(y,k=5):
    yh=np.zeros(n)
    for b in range(4):
        tr=blk!=b; te=~tr
        B=np.linalg.lstsq(N[tr],y[tr],rcond=None)[0]; ytr=y[tr]-N[tr]@B
        Ztr=stdz(EK[tr]); Zte=stdz(EK[te],EK[tr]); _,_,V=np.linalg.svd(Ztr,full_matrices=False)
        c=np.linalg.lstsq(np.column_stack([np.ones(tr.sum()),Ztr@V[:k].T]),ytr,rcond=None)[0]; yh[te]=np.column_stack([np.ones(te.sum()),Zte@V[:k].T])@c
    return yh
rows=[]
for nmx in names:
    y=MET[nmx].values.astype(float); yr=res(y)
    for k in (2,5):
        yh=pcr5(y,k); r=np.corrcoef(yh,yr)[0,1]
        nl=np.array([np.corrcoef(pcr5(np.roll(y,s),k),np.roll(yr,s))[0,1] for s in range(1,n,4)]); p=(1+(nl>=r).sum())/(len(nl)+1)
        rows.append(dict(metric=nmx,PCs=k,heldout_r=r,shift_p=p))
P=pd.DataFrame(rows); P['q']=np.nan
for k in (2,5): sel=P.PCs==k; P.loc[sel,'q']=bh(P.loc[sel,'shift_p'].values)
print(P.pivot(index='metric',columns='PCs',values='heldout_r').reindex(names).round(2).join(P.pivot(index='metric',columns='PCs',values='shift_p').reindex(names).round(3),lsuffix='_r',rsuffix='_p').to_string())
P.to_csv('metrics_heldout_prediction_from_environment.csv',index=False)

