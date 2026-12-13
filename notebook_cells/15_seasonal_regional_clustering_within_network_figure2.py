# Original analysis cells, copied verbatim from the analysis notebook, in the order they were run (13 Dec 2026).
# Regional clustering and within-network connectivity across the year (Kirby): manuscript Figure 2 and Section 3.3.
# Each cell ran in a fresh Python session except the first; paths are those of the analysis machine.

# %% [Python] Compute regional clustering and within-network connectivity; reproduction checks; annual tests; four-window means
import numpy as np, pandas as pd, scipy.io as sio, scipy.stats as st, os
from scipy.sparse.csgraph import shortest_path
# ---------- setup copied from the original cell t028_04 (paths: posted package and staged data) ----------
R='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/'
PK='/home/claude/annual-rhythm-global-efficiency/ge_annual_rhythm/'
mot=pd.read_csv(PK+'motion.csv'); mot['date']=pd.to_datetime(mot['Date'],format='%d-%m-%Y'); keep=(mot['Mean FD']<=0.5).values
m=mot[keep].reset_index(drop=True); n=len(m)
t=(m.date-m.date.min()).dt.days.values/365.25; tc=t-t.mean(); doy=m.date.dt.dayofyear.values
z_=lambda v:(v-v.mean())/v.std()
dow=m.date.dt.dayofweek.values
N=np.column_stack([np.ones(n),tc,tc**2-(tc**2).mean(),z_(m['Mean FD'].values),z_(m['Max FD'].values),z_(m['DVARS_BET'].values)]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
S=np.column_stack([np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25)])
d2s=lambda pk:(pd.Timestamp("2011-01-01")+pd.Timedelta(days=float(pk)-1)).strftime("%d %b")
iu=lambda k:np.triu_indices(k,1)
dens=[0.05,0.10,0.15,0.20]
def graph(Rm,dens):   # t028_04 graph(), also returning the nodal clustering vector before it is averaged
    k=Rm.shape[0]; W=Rm.copy(); np.fill_diagonal(W,-np.inf); w=W[iu(k)]; thr=np.sort(w)[::-1][int(dens*w.size)-1]
    A=(W>=thr).astype(float); D=shortest_path(A,unweighted=True)
    with np.errstate(divide='ignore'): inv=1/D
    inv[~np.isfinite(inv)]=0; np.fill_diagonal(inv,0); ge=inv.sum()/(k*(k-1))
    deg=A.sum(1); tri=np.einsum('ij,jk,ki->i',A,A,A); ccn=np.where(deg>1,tri/np.maximum(deg*(deg-1),1),0)
    return ge,ccn.mean(),ccn
ts_cc=sio.loadmat(R+'Kirby_data/_FINAL/ROI time series data/ts_cc200_all.mat')['ts_cc200_all'][:,:,keep]
ts_pp=sio.loadmat(R+'Kirby_data/_FINAL/ROI time series data/ts_pp272_all.mat')['ts_pp272_all'][:,:,keep]
# ---------- network labels ----------
AI=R+'Kirby_data/_FINAL/ROI time series data/Atlases info/'
NI=sio.loadmat(AI+'pp272_atlas/pp272_mni_mat_netID.mat'); net_pp=NI['pp272_netID'].ravel().astype(int); xyz_pp=NI['pp272_mni'].astype(float)
CI=sio.loadmat('/mnt/user-data/uploads/CC200_Atlas_withNetwork-ID/cc200_ROIs_netID.mat'); net_cc=CI['cc200_netID'].ravel().astype(int); xyz_cc=CI['cc200_centroids'].astype(float)
ch=pd.read_excel(AI+'cc200_atlas/cc200_channels190.xlsx',header=1)
xyz_ch=ch.iloc[:,2:5].values.astype(float)
print('CC200 label file vs Kirby CC200 channel table: max centroid difference %.3f mm; names equal %s'%(np.abs(np.round(xyz_ch)-np.round(xyz_cc)).max(),
      all(str(a[0]).strip("' ")==str(b).strip("' ") for a,b in zip(CI['cc200_ROIname'].ravel(),ch.iloc[:,5]))))
nx=pd.read_excel(AI+'pp272_atlas/pp272_networkIDs.xlsx',header=None); netname=dict(zip(nx[0].astype(int),nx[3])); netcol=dict(zip(nx[0].astype(int),nx[2]))
print('CC200 regions per network:',{netname.get(k,k):int(v) for k,v in zip(*np.unique(net_cc,return_counts=True))})
print('Power 272 regions per network:',{netname.get(k,k):int(v) for k,v in zip(*np.unique(net_pp,return_counts=True))})
# ---------- per-session measures ----------
def session_measures(ts,net,clip):
    k=ts.shape[1]; nets=np.unique(net); ge=[];cl=[];ccn=[];blk=[]
    for s in range(n):
        Rm=np.corrcoef(ts[:,:,s].T); g=[graph(Rm,d) for d in dens]
        ge.append(np.mean([x[0] for x in g])); cl.append(np.mean([x[1] for x in g])); ccn.append(np.mean([x[2] for x in g],0))
        Z=np.arctanh(np.clip(Rm,-clip,clip)); np.fill_diagonal(Z,np.nan)
        blk.append(np.array([[np.nanmean(Z[np.ix_(net==a,net==b)]) for b in nets] for a in nets]))
    return np.array(ge),np.array(cl),np.array(ccn),np.array(blk),nets
GEc,CLc,CCNc,BLKc,nets_c=session_measures(ts_cc,net_cc,0.999999)
GEp,CLp,CCNp,BLKp,nets_p=session_measures(ts_pp,net_pp,0.999999)
# ---------- reproduction checks against the saved per-session values ----------
MET=pd.read_csv('/home/claude/replay/results/kirby_brain_metrics_per_session.csv'); kt=pd.read_csv(PK+'ge_per_session_kirby.csv')
for lab,a,b in [('GE CC200 vs package',GEc,kt.GE_CC200.values),('GE Power272 vs package',GEp,kt.GE_Power272.values),
                ('Clustering CC200 vs metrics file',CLc,MET['Clustering, CC200'].values),('Clustering Power272 vs metrics file',CLp,MET['Clustering, Power272'].values)]:
    print('check %-38s max abs diff %.2e'%(lab,np.abs(a-b).max()))
for k in [5,8]:
    i=list(nets_p).index(k); print('check within-network FC %s vs metrics file: max abs diff %.2e'%(netname[k],np.abs(BLKp[:,i,i]-MET['Within-network FC: '+netname[k]].values).max()))
# ---------- annual tests, vectorised over columns: same F and circular-shift null as t028_04 ----------
def F2m(Y,Nn,Sx):
    X=np.column_stack([Nn,Sx]); r0=Y-Nn@np.linalg.lstsq(Nn,Y,rcond=None)[0]; b=np.linalg.lstsq(X,Y,rcond=None)[0]; r1=Y-X@b; df=len(Y)-X.shape[1]
    return (((r0**2).sum(0)-(r1**2).sum(0))/2)/((r1**2).sum(0)/df),df,b[-2:]
def annual(Y):
    F,df,ab=F2m(Y,N,S); Fn=np.array([F2m(Y,N,np.roll(S,k,axis=0))[0] for k in range(1,n)])
    pk=(np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25
    return dict(F=F,df2=np.full(len(F),df),p=st.f.sf(F,2,df),p_shift=(1+(Fn>=F).sum(0))/n,peak=[d2s(x) for x in pk],peak_doy=pk,
                amp_over_sd=np.hypot(*ab)/Y.std(0,ddof=1),eta2=2*F/(2*F+df))
def bh(p):
    p=np.asarray(p); o=np.argsort(p); q=p[o]*len(p)/np.arange(1,len(p)+1); q=np.minimum.accumulate(q[::-1])[::-1]; out=np.empty_like(q); out[o]=np.minimum(q,1); return out
print('check session clustering CC200 (Table S1: F 4.04, p 0.0197, shift p 0.058, 05 May):',{k:(v[0] if k!='peak' else v[0]) for k,v in annual(CLc[:,None]).items() if k in('F','p','p_shift','peak')})
tabs=[]
for atlas,CCN,BLK,nets,net in [('CC200',CCNc,BLKc,nets_c,net_cc),('Power 272',CCNp,BLKp,nets_p,net_pp)]:
    W=np.column_stack([BLK[:,i,i] for i in range(len(nets))]); r=annual(W)
    T=pd.DataFrame(dict(atlas=atlas,measure='within-network connectivity',unit=[netname.get(k,str(k)) for k in nets],network=[netname.get(k,str(k)) for k in nets],n_regions=[int((net==k).sum()) for k in nets],**r)); T['q_family']=bh(T.p_shift); tabs.append(T)
    r=annual(CCN); T=pd.DataFrame(dict(atlas=atlas,measure='regional clustering',unit=[f'region {i+1}' for i in range(CCN.shape[1])],network=[netname.get(k,str(k)) for k in net],n_regions=1,**r)); T['q_family']=bh(T.p_shift); tabs.append(T)
TT=pd.concat(tabs,ignore_index=True); TT.drop(columns='peak_doy').to_csv('seasonal_network_tests.csv',index=False)
pd.set_option('display.width',220)
for atlas in ['CC200','Power 272']:
    W=TT[(TT.atlas==atlas)&(TT.measure=='within-network connectivity')].sort_values('p_shift')
    print('\n',atlas,'within-network connectivity'); print(W[['network','n_regions','F','p','p_shift','q_family','peak','eta2']].round(4).to_string(index=False))
    C=TT[(TT.atlas==atlas)&(TT.measure=='regional clustering')]
    print(atlas,'regional clustering: %d regions; shift p<0.05: %d; q<0.05: %d; min q %.3f; peak in Mar-Jun among p<0.05: %d of %d'%(len(C),(C.p_shift<0.05).sum(),(C.q_family<0.05).sum(),C.q_family.min(),
          ((C.p_shift<0.05)&C.peak_doy.between(60,181)).sum(),(C.p_shift<0.05).sum()))
# ---------- four windows: nuisance-adjusted session values (annual part kept), mean within +-45 days, minus the annual mean ----------
def adjust(Y):
    X=np.column_stack([N,S]); b=np.linalg.lstsq(X,Y,rcond=None)[0]; return Y-N[:,1:]@b[1:N.shape[1]]
centres={'6 Feb':pd.Timestamp('2011-02-06').dayofyear,'8 May':pd.Timestamp('2011-05-08').dayofyear,'7 Aug':pd.Timestamp('2011-08-07').dayofyear,'7 Nov':pd.Timestamp('2011-11-07').dayofyear}
def windows(Y):
    A=adjust(Y); out={}; cnt={}
    for lab,c in centres.items():
        dist=np.abs(((doy-c+182)%365)-182); w=dist<=45; out[lab]=A[w].mean(0)-A.mean(0); cnt[lab]=int(w.sum())
    return out,cnt
WIN={}
for atlas,CCN,BLK,GE in [('CC200',CCNc,BLKc,GEc),('Power 272',CCNp,BLKp,GEp)]:
    k=BLK.shape[1]; wc,cnt=windows(CCN); wb,_=windows(BLK.reshape(n,-1)); wg,_=windows(GE[:,None]); wcl,_=windows((CCN.mean(1))[:,None])
    WIN[atlas]=dict(clust=wc,block={l:v.reshape(k,k) for l,v in wb.items()},ge=wg,clmean=wcl,n=cnt)
    print('\n',atlas,'sessions per window',cnt)
    print('  GE change',{l:round(float(v[0]),4) for l,v in wg.items()},' mean regional clustering change',{l:round(float(v[0]),4) for l,v in wcl.items()})
    nets=nets_c if atlas=='CC200' else nets_p
    print('  within-network change by window:'); print(pd.DataFrame({l:np.diag(v) for l,v in WIN[atlas]['block'].items()},index=[netname.get(x,x) for x in nets]).round(4).to_string())
np.savez(os.environ['CS_WORKDIR']+'/.cache/seasonal_network_windows.npz',CCNc=CCNc,CCNp=CCNp,BLKc=BLKc,BLKp=BLKp,GEc=GEc,GEp=GEp,net_cc=net_cc,net_pp=net_pp,xyz_cc=xyz_cc,xyz_pp=xyz_pp,doy=doy,N=N,S=S)

# %% [Python] Check the CC200 label volume against the channel table; test yabplot rendering
import numpy as np, pandas as pd, nibabel as nib, os, matplotlib; matplotlib.use('Agg')
import yabplot as yab
AI='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/ROI time series data/Atlases info/'
img=nib.load(AI+'cc200_atlas/cc200_all_ROIs_combined_2mm.nii.gz'); L=np.asarray(img.dataobj).astype(int)
print('shape',L.shape,'affine diag',np.diag(img.affine)[:3],'origin',img.affine[:3,3],'labels',len(np.unique(L))-1)
ch=pd.read_excel(AI+'cc200_atlas/cc200_channels190.xlsx',header=1); lab=ch.iloc[:,6].astype(int).values; xyz=ch.iloc[:,2:5].values.astype(float)
d=[]
for v,c in zip(lab,xyz):
    ijk=np.argwhere(L==v); mni=nib.affines.apply_affine(img.affine,ijk).mean(0); d.append(np.linalg.norm(mni-c))
d=np.array(d); print('channel centroid vs label-volume centroid: median %.2f mm, max %.2f mm; labels missing from volume: %d'%(np.median(d),d.max(),sum((L==v).sum()==0 for v in lab)))
# quick render test
vol=np.zeros(L.shape,float); vol[np.isin(L,lab)]=1.0
nib.save(nib.Nifti1Image(vol,img.affine),os.environ['CS_WORKDIR']+'/.cache/test_vol.nii.gz')
lh,rh=yab.project_vol2surf(os.environ['CS_WORKDIR']+'/.cache/test_vol.nii.gz',bmesh='midthickness',interpolation='nearest')
print('surface coverage: lh %.2f rh %.2f'%(np.nanmean(lh>0),np.nanmean(rh>0)))
Lp,Rp=yab.data.get_surface_paths('midthickness','bmesh'); lm,rm=yab.load_vertexwise_mesh(Lp,Rp,np.where(lh>0,lh,np.nan),np.where(rh>0,rh,np.nan))
yab.plot_vertexwise(lm,rm,cmap='Reds',vminmax=[0,1],views=['left_lateral','left_medial'],export_path=os.environ['CS_WORKDIR']+'/.cache/test_render.png')
print('rendered')

# %% [Python] Find the correct CC200 label-to-channel mapping
import numpy as np, pandas as pd, nibabel as nib
AI='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/ROI time series data/Atlases info/'
ch=pd.read_excel(AI+'cc200_atlas/cc200_channels190.xlsx',header=1); print(ch.columns.tolist()); print(ch.head(3).to_string())
xyz=ch.iloc[:,2:5].values.astype(float)
for fn in [AI+'cc200_atlas/cc200_all_ROIs_combined_2mm.nii.gz','/mnt/user-data/uploads/CC200_Atlas_withNetwork-ID/cc200_91x109x91_gm.nii']:
    img=nib.load(fn); L=np.asarray(img.dataobj).astype(int); u=np.unique(L); u=u[u>0]
    cen={v:nib.affines.apply_affine(img.affine,np.argwhere(L==v)).mean(0) for v in u}
    print('\n',fn.split('/')[-1],'n labels',len(u),'range',u.min(),u.max(),'affine\n',np.round(img.affine,2))
    for name,col in [('cc200 value',ch.iloc[:,6].astype(int).values),('channel no',ch.iloc[:,0].astype(int).values)]:
        for flip in (1,-1):
            dd=[np.linalg.norm(cen[v]*[flip,1,1]-c) if v in cen else np.nan for v,c in zip(col,xyz)]
            print('  label=%-11s xflip=%2d: median %.2f mm, max %.2f, missing %d'%(name,flip,np.nanmedian(dd),np.nanmax(dd),np.isnan(dd).sum()))
    # nearest-centroid assignment
    C=np.array([cen[v] for v in u]); D=np.linalg.norm(xyz[:,None,:]-C[None],axis=2); j=D.argmin(1)
    print('  nearest label per channel: median dist %.2f, max %.2f, unique %d; matches cc200 value: %d/190'%(np.median(D.min(1)),D.min(1).max(),len(set(j)),(u[j]==ch.iloc[:,6].astype(int).values).sum()))

# %% [Python] Inspect yabplot plot_vertexwise arguments
import inspect, matplotlib; matplotlib.use('Agg'); import yabplot as yab
print(inspect.signature(yab.plot_vertexwise))
src=inspect.getsource(yab.plot_vertexwise); i=src.find('colorbar'); print(src[max(0,i-1500):i+800])

# %% [Python] Figure 2, first draft (inner colour bars present; superseded by the next cell)
import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import numpy as np, pandas as pd, nibabel as nib, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import yabplot as yab
C=os.environ['CS_WORKDIR']+'/.cache/'
Z=np.load(C+'seasonal_network_windows.npz'); CCN=Z['CCNc']; BLK=Z['BLKc']; GE=Z['GEc']; net=Z['net_cc']; doy=Z['doy']; N=Z['N']; S=Z['S']; n=len(doy)
TT=pd.read_csv('seasonal_network_tests.csv'); Tw=TT[(TT.atlas=='CC200')&(TT.measure=='within-network connectivity')]
AI='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/ROI time series data/Atlases info/'
ch=pd.read_excel(AI+'cc200_atlas/cc200_channels190.xlsx',header=1); labval=ch['cc200 value'].astype(int).values
lab_img=nib.load('/mnt/user-data/uploads/CC200_Atlas_withNetwork-ID/cc200_91x109x91_gm.nii'); Lv=np.asarray(lab_img.dataobj).astype(int)
nets=np.unique(net)
short={1:'SMH',2:'SMM',3:'CO',4:'AUD',5:'DMN',6:'MEM',7:'VIS',8:'FP',9:'SAL',10:'SUB',11:'VAN',12:'DAN',14:'UNC'}
# ---- four +-45-day windows of nuisance-adjusted values minus the annual mean (same as the computing cell) ----
def adjust(Y):
    X=np.column_stack([N,S]); b=np.linalg.lstsq(X,Y,rcond=None)[0]; return Y-N[:,1:]@b[1:N.shape[1]]
centres={'6 Feb':37,'8 May':128,'7 Aug':219,'7 Nov':311}
def windows(Y):
    A=adjust(Y); out={}; cnt={}
    for lab,c in centres.items():
        w=np.abs(((doy-c+182)%365)-182)<=45; out[lab]=A[w].mean(0)-A.mean(0); cnt[lab]=int(w.sum())
    return out,cnt
WC,cnt=windows(CCN); WB,_=windows(BLK.reshape(n,-1)); WB={k:v.reshape(len(nets),len(nets)) for k,v in WB.items()}; WG,_=windows(GE[:,None])
print('sessions per window',cnt); print('GE change',{k:round(float(v[0]),4) for k,v in WG.items()})
# ---- surface maps: region values written into the CC200 label volume, projected with nearest-neighbour sampling ----
Lp,Rp=yab.data.get_surface_paths('midthickness','bmesh')
def surf_img(region_vals,vmax,cmap):
    vol=np.full(Lv.shape,np.nan)
    for v,x in zip(labval,region_vals): vol[Lv==v]=x
    f=C+'tmp_vals.nii.gz'; nib.save(nib.Nifti1Image(vol.astype(np.float32),lab_img.affine),f)
    lh,rh=yab.project_vol2surf(f,bmesh='midthickness',interpolation='nearest')
    lm,rm=yab.load_vertexwise_mesh(Lp,Rp,lh,rh)
    pl=yab.plot_vertexwise(lm,rm,views=['left_lateral','right_lateral','left_medial','right_medial'],layout=(2,2),cmap=cmap,vminmax=[-vmax,vmax],
                           nan_color=(0.85,0.85,0.85),style='matte',display_type='object',figsize=(4,2.6))
    img=pl.screenshot(return_img=True,transparent_background=False,window_size=[1600,1040]); pl.close(); return img
vc=float(np.round(np.percentile(np.abs(np.concatenate(list(WC.values()))),97),3)); vw=0.03
print('colour limits: clustering +-%.3f, connectivity +-%.3f'%(vc,vw))
imgsC={k:surf_img(v,vc,'RdBu_r') for k,v in WC.items()}
imgsW={k:surf_img(np.array([np.diag(WB[k])[list(nets).index(x)] for x in net]),vw,'RdBu_r') for k in WB}
# ---- figure ----
apply_figure_style(sizes=(9,8,7))
fig=plt.figure(figsize=(7.2,8.4))
gs=fig.add_gridspec(4,3,width_ratios=[1.35,1.35,1.0],wspace=0.08,hspace=0.18,left=0.09,right=0.93,top=0.95,bottom=0.09)
cmap=plt.get_cmap('RdBu_r'); sig=set(Tw.loc[Tw.p_shift<0.05,'network'])
names=pd.read_excel(AI+'pp272_atlas/pp272_networkIDs.xlsx',header=None); netname=dict(zip(names[0].astype(int),names[3]))
rowlab={'6 Feb':'6 Feb','8 May':'8 May\n(GE trough)','7 Aug':'7 Aug','7 Nov':'7 Nov\n(GE peak)'}
for r,k in enumerate(centres):
    a1=fig.add_subplot(gs[r,0]); a1.imshow(imgsC[k]); a1.axis('off')
    a2=fig.add_subplot(gs[r,1]); a2.imshow(imgsW[k]); a2.axis('off')
    a3=fig.add_subplot(gs[r,2]); im=a3.imshow(WB[k],cmap=cmap,vmin=-vw,vmax=vw)
    a3.set_xticks(range(len(nets))); a3.set_yticks(range(len(nets)))
    a3.set_yticklabels([short[x] for x in nets],fontsize=6.5 if False else 7); a3.set_xticklabels([short[x] for x in nets] if r==3 else [],rotation=90)
    a3.tick_params(length=0,pad=1)
    for i,x in enumerate(nets):
        if netname[x] in sig: a3.add_patch(plt.Rectangle((i-0.5,i-0.5),1,1,fill=False,lw=0.9,ec='k'))
    a1.text(-0.04,0.5,f'{rowlab[k]}\nn = {cnt[k]}',transform=a1.transAxes,ha='right',va='center',fontsize=8)
    if r==0:
        a1.set_title('Regional clustering',loc='center'); a2.set_title('Within-network connectivity',loc='center'); a3.set_title('Network blocks',loc='center')
        for ax,l in zip((a1,a2,a3),'abc'): panel_letter(ax,l,dx=-0.02 if ax is not a1 else -0.32,dy=1.04)
# colour bars under columns
cb1=fig.add_axes([0.13,0.045,0.27,0.012]); cb=fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-vc,vc),cmap=cmap),cax=cb1,orientation='horizontal')
cb.set_label('Clustering coefficient, change from annual mean',fontsize=7); cb.ax.tick_params(labelsize=7)
cb2=fig.add_axes([0.50,0.045,0.40,0.012]); cb=fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-vw,vw),cmap=cmap),cax=cb2,orientation='horizontal')
cb.set_label('Connectivity (Fisher z), change from annual mean',fontsize=7); cb.ax.tick_params(labelsize=7)
fig.savefig('seasonal_network_figure.png')
# Methods:
# 1. Kirby, 154 sessions; CC200 ROI correlation matrices from the deconvolved time series; 13 networks from the CC200-to-Power network assignment (cc200_ROIs_netID.mat).
# 2. Regional clustering: nodal clustering coefficient of the binarised graph at 5, 10, 15, 20 % density, averaged over densities (graph() of the primary analysis).
# 3. Within-network connectivity: mean Fisher-z correlation over pairs of regions within a network; network blocks: mean over all pairs between two networks.
# 4. Nuisance terms of the primary Kirby model (time, time squared, mean FD, max FD, DVARS, weekday) removed; annual component kept.
# 5. Each row: mean over sessions within +-45 days of the date, minus the mean over all sessions.
# 6. Surface maps: region values written into the CC200 label volume (MNI 2 mm) and projected onto the fsLR 32k midthickness surface (nearest neighbour, yabplot); grey: no CC200 cortical region.
# 7. Boxes in c: networks with an uncorrected circular-shift p < 0.05 for an annual rhythm; none survive FDR correction across the 13 networks.
final_w,min_pt=7.2,7
from PIL import Image
scratch=pathlib.Path(os.environ['CS_WORKDIR'])/'.cache'; scratch.mkdir(parents=True,exist_ok=True)
found=render_check(fig,final_width_in=final_w,min_pt=min_pt); findings={k:v for k,v in found.items() if v}
saved_dpi=round(Image.open('seasonal_network_figure.png').info.get('dpi',(0,))[0],1) or 400
print('layout check: %.2f in wide;'%(Image.open('seasonal_network_figure.png').size[0]/saved_dpi), findings or 'nothing found', Image.open('seasonal_network_figure.png').size)
for stale in (*scratch.glob('whole.png'),*scratch.glob('crop_*.png')): stale.unlink(missing_ok=True)
im_=Image.open('seasonal_network_figure.png'); w=720; im_.resize((w,round(im_.height*w/im_.width))).save(scratch/'whole.png')
for letter,box in panel_crops(fig,dpi=saved_dpi).items(): Image.open('seasonal_network_figure.png').crop(box).save(scratch/f'crop_{letter}.png')
plt.close(fig)
# spot check: region with the largest clustering decrease on 7 Nov
i=np.argmin(WC['7 Nov']); print('largest 7-Nov clustering decrease: channel %d %s (%s), %.3f'%(i+1,ch.iloc[i,5],netname[net[i]],WC['7 Nov'][i]))

# %% [Python] Figure 2, final drawing (the version in the manuscript)
import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import numpy as np, pandas as pd, nibabel as nib, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import yabplot as yab
C=os.environ['CS_WORKDIR']+'/.cache/'
Z=np.load(C+'seasonal_network_windows.npz'); CCN=Z['CCNc']; BLK=Z['BLKc']; GE=Z['GEc']; net=Z['net_cc']; doy=Z['doy']; N=Z['N']; S=Z['S']; n=len(doy)
TT=pd.read_csv('seasonal_network_tests.csv'); Tw=TT[(TT.atlas=='CC200')&(TT.measure=='within-network connectivity')]
AI='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/ROI time series data/Atlases info/'
ch=pd.read_excel(AI+'cc200_atlas/cc200_channels190.xlsx',header=1); labval=ch['cc200 value'].astype(int).values
lab_img=nib.load('/mnt/user-data/uploads/CC200_Atlas_withNetwork-ID/cc200_91x109x91_gm.nii'); Lv=np.asarray(lab_img.dataobj).astype(int)
nets=np.unique(net)
short={1:'SMH',2:'SMM',3:'CO',4:'AUD',5:'DMN',6:'MEM',7:'VIS',8:'FP',9:'SAL',10:'SUB',11:'VAN',12:'DAN',14:'UNC'}
names=pd.read_excel(AI+'pp272_atlas/pp272_networkIDs.xlsx',header=None); netname=dict(zip(names[0].astype(int),names[3]))
# ---- four +-45-day windows of nuisance-adjusted values minus the annual mean ----
def adjust(Y):
    X=np.column_stack([N,S]); b=np.linalg.lstsq(X,Y,rcond=None)[0]; return Y-N[:,1:]@b[1:N.shape[1]]
centres={'6 Feb':37,'8 May':128,'7 Aug':219,'7 Nov':311}
def windows(Y):
    A=adjust(Y); out={}; cnt={}
    for lab,c in centres.items():
        w=np.abs(((doy-c+182)%365)-182)<=45; out[lab]=A[w].mean(0)-A.mean(0); cnt[lab]=int(w.sum())
    return out,cnt
WC,cnt=windows(CCN); WB,_=windows(BLK.reshape(n,-1)); WB={k:v.reshape(len(nets),len(nets)) for k,v in WB.items()}
pd.DataFrame({k:np.diag(v) for k,v in WB.items()},index=[netname[x] for x in nets]).to_csv('seasonal_within_network_windows_cc200.csv')
pd.DataFrame({'region':ch.iloc[:,5].values,'network':[netname[x] for x in net],**{k:v for k,v in WC.items()}}).to_csv('seasonal_regional_clustering_windows_cc200.csv',index=False)
# ---- surface maps ----
Lp,Rp=yab.data.get_surface_paths('midthickness','bmesh')
def crop(img):
    m=(img[...,:3]<250).any(2); r=np.where(m.any(1))[0]; c=np.where(m.any(0))[0]; return img[r[0]:r[-1]+1,c[0]:c[-1]+1]
def surf_img(region_vals,vmax,cmap):
    vol=np.full(Lv.shape,np.nan)
    for v,x in zip(labval,region_vals): vol[Lv==v]=x
    f=C+'tmp_vals.nii.gz'; nib.save(nib.Nifti1Image(vol.astype(np.float32),lab_img.affine),f)
    lh,rh=yab.project_vol2surf(f,bmesh='midthickness',interpolation='nearest')
    lm,rm=yab.load_vertexwise_mesh(Lp,Rp,lh,rh)
    pl=yab.plot_vertexwise(lm,rm,views=['left_lateral','right_lateral','left_medial','right_medial'],layout=(2,2),cmap=cmap,vminmax=[-vmax,vmax],
                           nan_color=(0.85,0.85,0.85),style='matte',display_type='object',figsize=(4,2.6))
    for name in list(pl.scalar_bars.keys()): pl.remove_scalar_bar(name)
    img=pl.screenshot(return_img=True,transparent_background=False,window_size=[1600,1040]); pl.close(); return crop(img)
vc=float(np.round(np.percentile(np.abs(np.concatenate(list(WC.values()))),97),3)); vw=0.03
print('colour limits: clustering +-%.3f, connectivity +-%.3f'%(vc,vw))
imgsC={k:surf_img(v,vc,'RdBu_r') for k,v in WC.items()}
imgsW={k:surf_img(np.array([np.diag(WB[k])[list(nets).index(x)] for x in net]),vw,'RdBu_r') for k in WB}
print('brain image shape',imgsC['7 Nov'].shape)
# ---- figure ----
apply_figure_style(sizes=(9,8,7))
fig=plt.figure(figsize=(7.2,8.2))
gs=fig.add_gridspec(4,3,width_ratios=[1.3,1.3,1.0],wspace=0.10,hspace=0.12,left=0.10,right=0.95,top=0.955,bottom=0.10)
cmap=plt.get_cmap('RdBu_r'); sig=set(Tw.loc[Tw.p_shift<0.05,'network'])
rowlab={'6 Feb':'6 Feb','8 May':'8 May\n(GE trough)','7 Aug':'7 Aug','7 Nov':'7 Nov\n(GE peak)'}
for r,k in enumerate(centres):
    a1=fig.add_subplot(gs[r,0]); a1.imshow(imgsC[k]); a1.axis('off')
    a2=fig.add_subplot(gs[r,1]); a2.imshow(imgsW[k]); a2.axis('off')
    a3=fig.add_subplot(gs[r,2]); a3.imshow(WB[k],cmap=cmap,vmin=-vw,vmax=vw)
    a3.set_xticks(range(len(nets))); a3.set_yticks(range(len(nets)))
    a3.set_yticklabels([short[x] for x in nets]); a3.set_xticklabels([short[x] for x in nets] if r==3 else [],rotation=90)
    a3.tick_params(length=0,pad=1)
    for i,x in enumerate(nets):
        if netname[x] in sig: a3.add_patch(plt.Rectangle((i-0.5,i-0.5),1,1,fill=False,lw=0.9,ec='k'))
    a1.text(-0.03,0.5,f'{rowlab[k]}\nn = {cnt[k]}',transform=a1.transAxes,ha='right',va='center',fontsize=8)
    if r==0:
        a1.set_title('Regional clustering',loc='center'); a2.set_title('Within-network connectivity',loc='center'); a3.set_title('Network blocks',loc='center')
        for ax,l in zip((a1,a2,a3),'abc'): panel_letter(ax,l,dx=-0.02 if ax is not a1 else -0.30,dy=1.04)
cb1=fig.add_axes([0.12,0.05,0.30,0.012]); cb=fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-vc,vc),cmap=cmap),cax=cb1,orientation='horizontal')
cb.set_label('Clustering coefficient,\nchange from annual mean',fontsize=7); cb.ax.tick_params(labelsize=7)
cb2=fig.add_axes([0.50,0.05,0.42,0.012]); cb=fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-vw,vw),cmap=cmap),cax=cb2,orientation='horizontal')
cb.set_label('Connectivity (Fisher z),\nchange from annual mean',fontsize=7); cb.ax.tick_params(labelsize=7)
fig.savefig('seasonal_network_figure.png',dpi=300)
# Methods:
# 1. Kirby, 154 sessions; CC200 ROI correlation matrices from the deconvolved time series; 13 networks from the CC200-to-Power network assignment (cc200_ROIs_netID.mat).
# 2. Regional clustering: nodal clustering coefficient of the binarised graph at 5, 10, 15, 20 % density, averaged over densities (graph() of the primary analysis).
# 3. Within-network connectivity: mean Fisher-z correlation over pairs of regions within a network; network blocks: mean over all pairs between two networks.
# 4. Nuisance terms of the primary Kirby model (time, time squared, mean FD, max FD, DVARS, weekday) removed; annual component kept.
# 5. Each row: mean over sessions within +-45 days of the date, minus the mean over all sessions.
# 6. Surface maps: region values written into the CC200 label volume (MNI 2 mm) and projected onto the fsLR 32k midthickness surface (nearest neighbour, yabplot); grey: no CC200 cortical region.
# 7. Boxes in c: networks with an uncorrected circular-shift p < 0.05 for an annual rhythm; none survive FDR correction across the 13 networks.
final_w,min_pt=7.2,7
from PIL import Image
scratch=pathlib.Path(os.environ['CS_WORKDIR'])/'.cache'
found=render_check(fig,final_width_in=final_w,min_pt=min_pt); findings={k:v for k,v in found.items() if v}
saved_dpi=round(Image.open('seasonal_network_figure.png').info.get('dpi',(0,))[0],1) or 300
print('layout check: %.2f in wide;'%(Image.open('seasonal_network_figure.png').size[0]/saved_dpi), findings or 'nothing found', Image.open('seasonal_network_figure.png').size, '%.2f MB'%(os.path.getsize('seasonal_network_figure.png')/1e6))
for stale in (*scratch.glob('whole.png'),*scratch.glob('crop_*.png')): stale.unlink(missing_ok=True)
im_=Image.open('seasonal_network_figure.png'); w=720; im_.resize((w,round(im_.height*w/im_.width))).save(scratch/'whole.png')
for letter,box in panel_crops(fig,dpi=saved_dpi).items(): Image.open('seasonal_network_figure.png').crop(box).save(scratch/f'crop_{letter}.png')
plt.close(fig)

# %% [Python] Summary numbers for the Results text
import numpy as np, pandas as pd, os
C=os.environ['CS_WORKDIR']+'/.cache/'
Z=np.load(C+'seasonal_network_windows.npz'); doy=Z['doy']; N=Z['N']; S=Z['S']; n=len(doy)
def adjust(Y):
    X=np.column_stack([N,S]); b=np.linalg.lstsq(X,Y,rcond=None)[0]; return Y-N[:,1:]@b[1:N.shape[1]]
centres={'6 Feb':37,'8 May':128,'7 Aug':219,'7 Nov':311}
def windows(Y):
    A=adjust(Y); return {lab:A[np.abs(((doy-c+182)%365)-182)<=45].mean(0)-A.mean(0) for lab,c in centres.items()}
for atlas,cc,blk in [('CC200',Z['CCNc'],Z['BLKc']),('Power 272',Z['CCNp'],Z['BLKp'])]:
    k=blk.shape[1]; WC=windows(cc); WB={l:v.reshape(k,k) for l,v in windows(blk.reshape(n,-1)).items()}
    off=~np.eye(k,dtype=bool); iu=np.triu_indices(k,1)
    print(atlas)
    for l in centres:
        print('  %s: regions with clustering above annual mean %.2f, mean change %+.4f; within-network mean %+.4f; between-network mean %+.4f'%(l,np.mean(WC[l]>0),WC[l].mean(),np.diag(WB[l]).mean(),WB[l][iu].mean()))
T=pd.read_csv('seasonal_network_tests.csv')
print(T[T.measure=='within-network connectivity'].groupby('atlas').q_family.min())
for a in ['CC200','Power 272']:
    R=T[(T.atlas==a)&(T.measure=='regional clustering')]; s=R[R.p_shift<0.05]
    print(a,'regions p_shift<0.05:',len(s),'of',len(R),'; networks of those:',s.network.value_counts().to_dict(),'; peaks:',s.peak.tolist())
print(pd.read_csv('seasonal_within_network_windows_cc200.csv',index_col=0).round(4).to_string())

# %% [Python] Check the Power 272 label volume against its MNI coordinates
import numpy as np, nibabel as nib, scipy.io as sio
AI='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/ROI time series data/Atlases info/pp272_atlas/'
NI=sio.loadmat(AI+'pp272_mni_mat_netID.mat'); xyz=NI['pp272_mni'].astype(float)
img=nib.load(AI+'pp272_all_ROIs_combined_2mm.nii.gz'); L=np.asarray(img.dataobj).astype(int); u=np.unique(L); u=u[u>0]
print('shape',L.shape,'labels',len(u),u.min(),u.max()); print(np.round(img.affine,2))
cen=np.array([nib.affines.apply_affine(img.affine,np.argwhere(L==v)).mean(0) for v in u])
d=np.linalg.norm(cen-xyz[u-1],axis=1); print('label k vs coordinate row k: median %.2f mm, max %.2f, over 10 mm: %d'%(np.median(d),d.max(),(d>10).sum()))
dd=np.linalg.norm(xyz[:,None]-cen[None],axis=2); print('nearest-label = own label: %d/272'%((u[dd.argmin(1)]==np.arange(1,273)).sum()))

# %% [Python] Supplementary Figure S1: the Power 272 version of Figure 2
import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import numpy as np, pandas as pd, nibabel as nib, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import yabplot as yab
C=os.environ['CS_WORKDIR']+'/.cache/'
Z=np.load(C+'seasonal_network_windows.npz'); CCN=Z['CCNp']; BLK=Z['BLKp']; net=Z['net_pp']; doy=Z['doy']; N=Z['N']; S=Z['S']; n=len(doy)
TT=pd.read_csv('seasonal_network_tests.csv'); Tw=TT[(TT.atlas=='Power 272')&(TT.measure=='within-network connectivity')]
AI='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/ROI time series data/Atlases info/'
lab_img=nib.load(AI+'pp272_atlas/pp272_all_ROIs_combined_2mm.nii.gz'); Lv=np.asarray(lab_img.dataobj).astype(int); labval=np.arange(1,273)
nets=np.unique(net)
short={1:'SMH',2:'SMM',3:'CO',4:'AUD',5:'DMN',6:'MEM',7:'VIS',8:'FP',9:'SAL',10:'SUB',11:'VAN',12:'DAN',14:'UNC'}
names=pd.read_excel(AI+'pp272_atlas/pp272_networkIDs.xlsx',header=None); netname=dict(zip(names[0].astype(int),names[3]))
# ---- four +-45-day windows of nuisance-adjusted values minus the annual mean (as for Figure 2) ----
def adjust(Y):
    X=np.column_stack([N,S]); b=np.linalg.lstsq(X,Y,rcond=None)[0]; return Y-N[:,1:]@b[1:N.shape[1]]
centres={'6 Feb':37,'8 May':128,'7 Aug':219,'7 Nov':311}
def windows(Y):
    A=adjust(Y); out={}; cnt={}
    for lab,c in centres.items():
        w=np.abs(((doy-c+182)%365)-182)<=45; out[lab]=A[w].mean(0)-A.mean(0); cnt[lab]=int(w.sum())
    return out,cnt
WC,cnt=windows(CCN); WB,_=windows(BLK.reshape(n,-1)); WB={k:v.reshape(len(nets),len(nets)) for k,v in WB.items()}
pd.DataFrame({k:np.diag(v) for k,v in WB.items()},index=[netname[x] for x in nets]).to_csv('seasonal_within_network_windows_power272.csv')
pd.DataFrame({'region':labval,'network':[netname[x] for x in net],**{k:v for k,v in WC.items()}}).to_csv('seasonal_regional_clustering_windows_power272.csv',index=False)
# ---- surface maps ----
Lp,Rp=yab.data.get_surface_paths('midthickness','bmesh')
def crop(img):
    m=(img[...,:3]<250).any(2); r=np.where(m.any(1))[0]; c=np.where(m.any(0))[0]; return img[r[0]:r[-1]+1,c[0]:c[-1]+1]
def surf_img(region_vals,vmax,cmap):
    vol=np.full(Lv.shape,np.nan)
    for v,x in zip(labval,region_vals): vol[Lv==v]=x
    f=C+'tmp_vals_pp.nii.gz'; nib.save(nib.Nifti1Image(vol.astype(np.float32),lab_img.affine),f)
    lh,rh=yab.project_vol2surf(f,bmesh='midthickness',interpolation='nearest')
    lm,rm=yab.load_vertexwise_mesh(Lp,Rp,lh,rh)
    pl=yab.plot_vertexwise(lm,rm,views=['left_lateral','right_lateral','left_medial','right_medial'],layout=(2,2),cmap=cmap,vminmax=[-vmax,vmax],
                           nan_color=(0.85,0.85,0.85),style='matte',display_type='object',figsize=(4,2.6))
    for name in list(pl.scalar_bars.keys()): pl.remove_scalar_bar(name)
    img=pl.screenshot(return_img=True,transparent_background=False,window_size=[1600,1040]); pl.close(); return crop(img)
vc=float(np.round(np.percentile(np.abs(np.concatenate(list(WC.values()))),97),3)); vw=0.03
print('colour limits: clustering +-%.3f, connectivity +-%.3f; sessions per window %s'%(vc,vw,cnt))
print('max |within-network change| %.4f (colour limit 0.03)'%max(np.abs(np.diag(v)).max() for v in WB.values()))
imgsC={k:surf_img(v,vc,'RdBu_r') for k,v in WC.items()}
imgsW={k:surf_img(np.array([np.diag(WB[k])[list(nets).index(x)] for x in net]),vw,'RdBu_r') for k in WB}
# ---- figure ----
apply_figure_style(sizes=(9,8,7))
fig=plt.figure(figsize=(7.2,8.2))
gs=fig.add_gridspec(4,3,width_ratios=[1.3,1.3,1.0],wspace=0.10,hspace=0.12,left=0.10,right=0.95,top=0.955,bottom=0.10)
cmap=plt.get_cmap('RdBu_r'); sig=set(Tw.loc[Tw.p_shift<0.05,'network'])
rowlab={'6 Feb':'6 Feb','8 May':'8 May\n(GE trough)','7 Aug':'7 Aug','7 Nov':'7 Nov\n(GE peak)'}
for r,k in enumerate(centres):
    a1=fig.add_subplot(gs[r,0]); a1.imshow(imgsC[k]); a1.axis('off')
    a2=fig.add_subplot(gs[r,1]); a2.imshow(imgsW[k]); a2.axis('off')
    a3=fig.add_subplot(gs[r,2]); a3.imshow(WB[k],cmap=cmap,vmin=-vw,vmax=vw)
    a3.set_xticks(range(len(nets))); a3.set_yticks(range(len(nets)))
    a3.set_yticklabels([short[x] for x in nets]); a3.set_xticklabels([short[x] for x in nets] if r==3 else [],rotation=90)
    a3.tick_params(length=0,pad=1)
    for i,x in enumerate(nets):
        if netname[x] in sig: a3.add_patch(plt.Rectangle((i-0.5,i-0.5),1,1,fill=False,lw=0.9,ec='k'))
    a1.text(-0.03,0.5,f'{rowlab[k]}\nn = {cnt[k]}',transform=a1.transAxes,ha='right',va='center',fontsize=8)
    if r==0:
        a1.set_title('Regional clustering',loc='center'); a2.set_title('Within-network connectivity',loc='center'); a3.set_title('Network blocks',loc='center')
        for ax,l in zip((a1,a2,a3),'abc'): panel_letter(ax,l,dx=-0.02 if ax is not a1 else -0.30,dy=1.04)
cb1=fig.add_axes([0.12,0.05,0.30,0.012]); cb=fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-vc,vc),cmap=cmap),cax=cb1,orientation='horizontal')
cb.set_label('Clustering coefficient,\nchange from annual mean',fontsize=7); cb.ax.tick_params(labelsize=7)
cb2=fig.add_axes([0.50,0.05,0.42,0.012]); cb=fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-vw,vw),cmap=cmap),cax=cb2,orientation='horizontal')
cb.set_label('Connectivity (Fisher z),\nchange from annual mean',fontsize=7); cb.ax.tick_params(labelsize=7)
fig.savefig('seasonal_network_figure_power272.png',dpi=300)
# Methods:
# 1. Kirby, 154 sessions; Power 272 ROI correlation matrices from the deconvolved time series; 13 networks from the Power 272 atlas labels.
# 2. Regional clustering: nodal clustering coefficient of the binarised graph at 5, 10, 15, 20 % density, averaged over densities (graph() of the primary analysis).
# 3. Within-network connectivity: mean Fisher-z correlation over pairs of regions within a network; network blocks: mean over all pairs between two networks.
# 4. Nuisance terms of the primary Kirby model (time, time squared, mean FD, max FD, DVARS, weekday) removed; annual component kept.
# 5. Each row: mean over sessions within +-45 days of the date, minus the mean over all sessions.
# 6. Surface maps: region values written into the Power 272 label volume (MNI 2 mm; 10 mm spheres for cortex) and projected onto the fsLR 32k midthickness surface (nearest neighbour, yabplot); grey: no Power 272 region.
# 7. Boxes in c: networks with an uncorrected circular-shift p < 0.05 for an annual rhythm; none survive FDR correction across the 13 networks.
final_w,min_pt=7.2,7
from PIL import Image
scratch=pathlib.Path(os.environ['CS_WORKDIR'])/'.cache'
found=render_check(fig,final_width_in=final_w,min_pt=min_pt); findings={k:v for k,v in found.items() if v}
saved_dpi=round(Image.open('seasonal_network_figure_power272.png').info.get('dpi',(0,))[0],1) or 300
print('layout check: %.2f in wide;'%(Image.open('seasonal_network_figure_power272.png').size[0]/saved_dpi), findings or 'nothing found', Image.open('seasonal_network_figure_power272.png').size)
for stale in (*scratch.glob('whole.png'),*scratch.glob('crop_*.png')): stale.unlink(missing_ok=True)
im_=Image.open('seasonal_network_figure_power272.png'); w=720; im_.resize((w,round(im_.height*w/im_.width))).save(scratch/'whole.png')
for letter,box in panel_crops(fig,dpi=saved_dpi).items(): Image.open('seasonal_network_figure_power272.png').crop(box).save(scratch/f'crop_{letter}.png')
plt.close(fig)
print('7 Nov: regions with clustering below annual mean %.2f; 8 May above %.2f'%(np.mean(WC['7 Nov']<0),np.mean(WC['8 May']>0)))
