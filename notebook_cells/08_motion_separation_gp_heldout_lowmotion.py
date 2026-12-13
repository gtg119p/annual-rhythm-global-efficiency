# Original analysis cells, copied verbatim from the analysis notebook, in the order they were run.
# They ran in one persistent Python session: later cells use variables set by earlier cells,
# and paths are those of the original analysis machine. "[Bash]" cells were shell commands.

# %% [Python] Partial-correlation global efficiency and low-motion subset tests (Kirby)
import scipy.io as sio
from scipy.sparse.csgraph import shortest_path
try:
    from sklearn.covariance import LedoitWolf; print('sklearn ok')
except Exception as e: print('no sklearn', e)
TS='/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/ROI time series data/'
cc=sio.loadmat(TS+'ts_cc200_all.mat')['ts_cc200_all'][:,:,keep]; pp=sio.loadmat(TS+'ts_pp272_all.mat')['ts_pp272_all'][:,:,keep]
def ge_from(C,dens=(0.05,0.10,0.15,0.20)):
    n_=C.shape[0]; iu=np.triu_indices(n_,1); v=C[iu]; o=np.sort(v)[::-1]; out=[]
    for d in dens:
        thr=o[int(round(d*len(v)))-1]; A=np.zeros((n_,n_)); A[iu]=(v>=thr); A=A+A.T
        D=shortest_path(A,unweighted=True,directed=False); np.fill_diagonal(D,np.inf); out.append((1/D).sum()/(n_*(n_-1)))
    return np.mean(out)
def pcorr(ts):
    X=(ts-ts.mean(0))/ts.std(0); P=np.linalg.inv(LedoitWolf().fit(X).covariance_); d=np.sqrt(np.diag(P)); return -P/np.outer(d,d)
# check Pearson GE reproduces the per-session file
gp_chk=np.array([ge_from(np.corrcoef(cc[:,:,s].T)) for s in range(3)]); print('Pearson GE check', gp_chk, ge[:3])
ge_pc_cc=np.array([ge_from(pcorr(cc[:,:,s])) for s in range(n)])
ge_pc_pp=np.array([ge_from(pcorr(pp[:,:,s])) for s in range(n)])
print('r(partial GE, Pearson GE) CC200 %.2f  Power %.2f'%(np.corrcoef(ge_pc_cc,ge)[0,1],np.corrcoef(ge_pc_pp,gek.GE_Power272)[0,1]))
print('r(partial GE CC200, mean FD) %.2f ; r(Pearson GE CC200, mean FD) %.2f'%(np.corrcoef(ge_pc_cc,m['Mean FD'])[0,1],np.corrcoef(ge,m['Mean FD'])[0,1]))
res3=[]
for lab,v in [('Partial-correlation GE, CC200',ge_pc_cc),('Partial-correlation GE, Power 272',ge_pc_pp)]:
    F,p,ps,pk,eta=cosinor(v); res3.append(dict(test=lab,n=n,F=F,p=p,shift_p=ps,peak=pk,eta2=eta)); print(res3[-1])
fd=m['Mean FD'].values; print('mean FD quantiles',np.percentile(fd,[10,25,50,75,90]).round(3),'n<0.2:',(fd<0.2).sum())
def cos_sub(v,idx):
    Ns=N[idx]; Ns=Ns[:,np.linalg.svd(Ns,compute_uv=False).size and np.ones(Ns.shape[1],bool)]
    keepc=[j for j in range(Ns.shape[1]) if Ns[:,j].std()>0 or j==0]; Ns=Ns[:,keepc]
    Ss=S[idx]; F,df,ab=F2(v[idx],Ns,Ss); nn=idx.sum(); Fn=np.array([F2(v[idx],Ns,np.roll(Ss,k,0))[0] for k in range(1,nn)])
    return F,df,st.f.sf(F,2,df),(1+(Fn>=F).sum())/nn,d2s((np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25),2*F/(2*F+df)
for lab,idx in [('Pearson GE CC200, mean FD < 0.2 mm',fd<0.2),('Pearson GE CC200, lower half of mean FD',fd<=np.median(fd)),('Pearson GE Power 272, mean FD < 0.2 mm',fd<0.2),('Pearson GE Power 272, lower half of mean FD',fd<=np.median(fd))]:
    v=ge if 'CC200' in lab else gek.GE_Power272.values
    F,df,p,ps,pk,eta=cos_sub(v,idx); res3.append(dict(test=lab,n=int(idx.sum()),F=F,p=p,shift_p=ps,peak=pk,eta2=eta)); print({k:(round(x,4) if isinstance(x,float) else x) for k,x in res3[-1].items()}, 'df',df)
    # season balance in subset
    print('   sessions by quarter:',np.bincount(((doy[idx]-1)//92).clip(0,3),minlength=4))
pd.DataFrame(res3).to_csv('ge_partialcorr_lowmotion.csv',index=False)

# %% [Python] Gaussian-process decomposition of Kirby global efficiency into annual, motion and drift parts
from scipy.optimize import minimize
P=365.25
def kparts(th, t1, M1, t2, M2, use_ann=True):
    # th (log): s_a, l_a, s_m, lm(3), s_lin, s_d, l_d, s_n
    s_a,l_a,s_m,lm1,lm2,lm3,s_lin,s_d,l_d,s_n=np.exp(th)
    dt=t1[:,None]-t2[None,:]
    Ka=s_a**2*np.exp(-2*np.sin(np.pi*dt/P)**2/l_a**2) if use_ann else 0*dt
    lm=np.array([lm1,lm2,lm3])[:M1.shape[1]]
    dM=((M1[:,None,:]-M2[None,:,:])/lm)**2
    Km=s_m**2*np.exp(-0.5*dM.sum(-1)) + s_lin**2*(M1@M2.T)
    Kd=s_d**2*np.exp(-0.5*(dt/l_d)**2)
    return Ka,Km,Kd,s_n
BOUNDS=[(np.log(1e-3),np.log(10)),(np.log(0.1),np.log(10)),(np.log(1e-3),np.log(10)),(np.log(0.3),np.log(30)),(np.log(0.3),np.log(30)),(np.log(0.3),np.log(30)),
        (np.log(1e-4),np.log(10)),(np.log(1e-3),np.log(10)),(np.log(550),np.log(5000)),(np.log(0.05),np.log(3))]
def nlml(th,t,M,y,use_ann):
    Ka,Km,Kd,s_n=kparts(th,t,M,t,M,use_ann); K=Ka+Km+Kd+(s_n**2+1e-8)*np.eye(len(y))
    try: L=np.linalg.cholesky(K)
    except np.linalg.LinAlgError: return 1e10
    a=np.linalg.solve(L.T,np.linalg.solve(L,y)); return 0.5*y@a+np.log(np.diag(L)).sum()+0.5*len(y)*np.log(2*np.pi)
def fit(t,M,y,use_ann=True,restarts=8,seed=0):
    rng=np.random.default_rng(seed); best=None
    for r in range(restarts):
        x0=np.array([rng.uniform(lo,hi) for lo,hi in BOUNDS])
        if not use_ann: x0[0]=BOUNDS[0][0]
        b=list(BOUNDS)
        if not use_ann: b[0]=(BOUNDS[0][0],BOUNDS[0][0]); b[1]=(0,0); x0[1]=0
        o=minimize(nlml,x0,args=(t,M,y,use_ann),method='L-BFGS-B',bounds=b)
        if best is None or o.fun<best.fun: best=o
    return best
def decompose(th,t,M,y):
    Ka,Km,Kd,s_n=kparts(th,t,M,t,M); K=Ka+Km+Kd+s_n**2*np.eye(len(y)); al=np.linalg.solve(K,y)
    return Ka@al,Km@al,Kd@al,K
# Kirby inputs: weekday removed linearly, standardised
Wd=np.column_stack([np.ones(n)]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
def prep(v): r=v-Wd@np.linalg.lstsq(Wd,v,rcond=None)[0]; return (r-r.mean())/r.std()
tK=(m.date-m.date.min()).dt.days.values.astype(float); MK=np.column_stack([z_(m['Mean FD']),z_(m['Max FD']),z_(m['DVARS_BET'])])
gp_rows=[]; GPK={}
for lab,v in [('Kirby GE CC200',ge),('Kirby GE Power 272',gek.GE_Power272.values)]:
    y=prep(v); f1=fit(tK,MK,y,True); f0=fit(tK,MK,y,False)
    fa,fm,fd_,K=decompose(f1.x,tK,MK,y)
    dll=f0.fun-f1.fun
    # shift null: annual kernel input shifted relative to the data (39 shifts)
    nul=[]
    for k in range(1,n,4):
        ts_=np.roll(tK,k)
        def nl(th):
            s_a,l_a=np.exp(th[:2]); dt=ts_[:,None]-ts_[None,:]; Ka=s_a**2*np.exp(-2*np.sin(np.pi*dt/P)**2/l_a**2)
            _,Km,Kd,s_n=kparts(th,tK,MK,tK,MK,False); Kt=Ka+Km+Kd+(s_n**2+1e-8)*np.eye(n)
            try: L=np.linalg.cholesky(Kt)
            except np.linalg.LinAlgError: return 1e10
            a=np.linalg.solve(L.T,np.linalg.solve(L,y)); return 0.5*y@a+np.log(np.diag(L)).sum()
        best=min((minimize(nl,f1.x+np.random.default_rng(k+r).normal(0,0.3,len(f1.x)),method='L-BFGS-B',bounds=BOUNDS) for r in range(3)),key=lambda o:o.fun)
        nul.append(f0.fun-(best.fun+0.5*n*np.log(2*np.pi)))
    nul=np.array(nul); p_shift=(1+(nul>=dll).sum())/(len(nul)+1)
    vy=np.var(y); shares=dict(annual=np.var(fa)/vy,motion=np.var(fm)/vy,drift=np.var(fd_)/vy)
    # phase of annual component and of the motion component
    ann_pk=d2s(doy[np.argmax(fa)])
    Fm,dfm,abm=F2(fm,np.column_stack([np.ones(n),tc,tc**2]),S); mot_pk=d2s((np.arctan2(abm[0],abm[1])*365.25/(2*np.pi))%365.25)
    Fa,dfa,aba=F2(fa,np.ones((n,1)),S); ann_pk=d2s((np.arctan2(aba[0],aba[1])*365.25/(2*np.pi))%365.25)
    hp=np.exp(f1.x)
    gp_rows.append(dict(data=lab,n=n,delta_logML=dll,shift_p=p_shift,annual_share=shares['annual'],motion_share=shares['motion'],drift_share=shares['drift'],
                        annual_peak=ann_pk,motion_component_peak=mot_pk,l_annual=hp[1],l_drift_days=hp[8],noise_sd=hp[9]))
    GPK[lab]=(f1.x,y,fa,fm,fd_)
    print({k:(round(x,3) if isinstance(x,float) else x) for k,x in gp_rows[-1].items()}, 'null dLL median %.2f max %.2f'%(np.median(nul),nul.max()),flush=True)
pd.DataFrame(gp_rows).to_csv('gp_decomposition_kirby.csv',index=False)

# %% [Python] Check how the time-trend terms affect the annual test, and rerun the GP after removing them
def F_with(cols):
    Nn=np.column_stack([N[:,c] for c in cols]); F,df,ab=F2(ge,Nn,S); return round(F,2),round(st.f.sf(F,2,df),4),d2s((np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25)
wd=list(range(6,N.shape[1]))
print('full (time+time2+motion+weekday):',F_with(list(range(N.shape[1]))))
print('no time terms (motion+weekday):',F_with([0,3,4,5]+wd))
print('linear time only (+motion+weekday):',F_with([0,1,3,4,5]+wd))
print('r(GE, time)=%.2f'%np.corrcoef(ge,tc)[0,1])
# GP after removing linear+quadratic time and weekday (as in the cosinor), annual + motion kernels only
Wt=np.column_stack([N[:,[0,1,2]]]+[N[:,wd]])
def prep2(v): r=v-Wt@np.linalg.lstsq(Wt,v,rcond=None)[0]; return (r-r.mean())/r.std()
y=prep2(ge); f1=fit(tK,MK,y,True); f0=fit(tK,MK,y,False); dll=f0.fun-f1.fun
fa,fm,fd_,K=decompose(f1.x,tK,MK,y); vy=np.var(y)
Fa,dfa,aba=F2(fa,np.ones((n,1)),S); Fm,dfm,abm=F2(fm,np.ones((n,1)),S)
print('GP detrended: dlogML %.2f, annual share %.3f, motion share %.3f, drift share %.3f, annual peak %s, motion-part peak %s'%(dll,np.var(fa)/vy,np.var(fm)/vy,np.var(fd_)/vy,
      d2s((np.arctan2(aba[0],aba[1])*365.25/(2*np.pi))%365.25), d2s((np.arctan2(abm[0],abm[1])*365.25/(2*np.pi))%365.25)))
nul=[]
for k in range(1,n,8):
    ts_=np.roll(tK,k)
    def nl(th):
        s_a,l_a=np.exp(th[:2]); dt=ts_[:,None]-ts_[None,:]; Ka=s_a**2*np.exp(-2*np.sin(np.pi*dt/P)**2/l_a**2)
        _,Km,Kd,s_n=kparts(th,tK,MK,tK,MK,False); Kt=Ka+Km+Kd+(s_n**2+1e-8)*np.eye(n)
        try: L=np.linalg.cholesky(Kt)
        except np.linalg.LinAlgError: return 1e10
        a=np.linalg.solve(L.T,np.linalg.solve(L,y)); return 0.5*y@a+np.log(np.diag(L)).sum()
    best=min((minimize(nl,f1.x+np.random.default_rng(k+r).normal(0,0.3,len(f1.x)),method='L-BFGS-B',bounds=BOUNDS) for r in range(3)),key=lambda o:o.fun)
    nul.append(f0.fun-(best.fun+0.5*n*np.log(2*np.pi)))
nul=np.array(nul); print('shift p %.3f (%d shifts), null median %.2f max %.2f'%((1+(nul>=dll).sum())/(len(nul)+1),len(nul),np.median(nul),nul.max()))
GPK['Kirby GE CC200 detrended']=(f1.x,y,fa,fm,fd_)
gp_rows.append(dict(data='Kirby GE CC200, time trend removed first',n=n,delta_logML=dll,shift_p=(1+(nul>=dll).sum())/(len(nul)+1),annual_share=np.var(fa)/vy,motion_share=np.var(fm)/vy,drift_share=np.var(fd_)/vy,
     annual_peak=d2s((np.arctan2(aba[0],aba[1])*365.25/(2*np.pi))%365.25),motion_component_peak=d2s((np.arctan2(abm[0],abm[1])*365.25/(2*np.pi))%365.25)))
pd.DataFrame(gp_rows).to_csv('gp_decomposition_kirby.csv',index=False)

# %% [Python] Gaussian-process decomposition of SIMON global efficiency
sm=pd.read_csv('/mnt/user-data/outputs/GE_package/ge_per_session_simon.csv'); sm['date']=pd.to_datetime(sm['date']); nS=len(sm)
tS=(sm.date-sm.date.min()).dt.days.values.astype(float); doyS=sm.date.dt.dayofyear.values; SS=np.column_stack([np.sin(2*np.pi*doyS/P),np.cos(2*np.pi*doyS/P)])
man=pd.get_dummies(sm.manufacturer,drop_first=True).values.astype(float)
MS=z_(sm.mean_FD.values)[:,None]
for atlas in ('CC200','Power272'):
    Xf=np.column_stack([np.ones(nS),man,z_(np.log(sm.volumes.astype(float))),sm['empty_'+atlas].values])
    r=sm['GE_'+atlas].values; r=r-Xf@np.linalg.lstsq(Xf,r,rcond=None)[0]; y=(r-r.mean())/r.std()
    f1=fit(tS,MS,y,True,restarts=10); f0=fit(tS,MS,y,False,restarts=10); dll=f0.fun-f1.fun
    fa,fm,fd_,K=decompose(f1.x,tS,MS,y); vy=np.var(y)
    Fa,dfa,aba=F2(fa,np.ones((nS,1)),SS); Fm,dfm,abm=F2(fm,np.ones((nS,1)),SS)
    nul=[]
    for k in range(1,nS,2):
        ts_=np.roll(tS,k)
        def nl(th):
            s_a,l_a=np.exp(th[:2]); dt=ts_[:,None]-ts_[None,:]; Ka=s_a**2*np.exp(-2*np.sin(np.pi*dt/P)**2/l_a**2)
            _,Km,Kd,s_n=kparts(th,tS,MS,tS,MS,False); Kt=Ka+Km+Kd+(s_n**2+1e-8)*np.eye(nS)
            try: L=np.linalg.cholesky(Kt)
            except np.linalg.LinAlgError: return 1e10
            a=np.linalg.solve(L.T,np.linalg.solve(L,y)); return 0.5*y@a+np.log(np.diag(L)).sum()
        best=min((minimize(nl,f1.x+np.random.default_rng(k+r_).normal(0,0.3,len(f1.x)),method='L-BFGS-B',bounds=BOUNDS) for r_ in range(3)),key=lambda o:o.fun)
        nul.append(f0.fun-(best.fun+0.5*nS*np.log(2*np.pi)))
    nul=np.array(nul); ps=(1+(nul>=dll).sum())/(len(nul)+1)
    row=dict(data=f'SIMON GE {atlas}',n=nS,delta_logML=dll,shift_p=ps,annual_share=np.var(fa)/vy,motion_share=np.var(fm)/vy,drift_share=np.var(fd_)/vy,
             annual_peak=d2s((np.arctan2(aba[0],aba[1])*365.25/(2*np.pi))%365.25),motion_component_peak=d2s((np.arctan2(abm[0],abm[1])*365.25/(2*np.pi))%365.25))
    gp_rows.append(row); GPK[f'SIMON GE {atlas}']=(f1.x,y,fa,fm,fd_)
    print({k:(round(x,3) if isinstance(x,float) else x) for k,x in row.items()},'shifts',len(nul),flush=True)
pd.DataFrame(gp_rows).to_csv('gp_decomposition.csv',index=False)

# %% [Python] Annual connectivity pattern learned on three years and tested on the held-out year (CC200 and Power 272 edges)
def edges(ts):
    k=ts.shape[1]; iu=np.triu_indices(k,1)
    return np.array([np.arctanh(np.clip(np.corrcoef(ts[:,:,s].T)[iu],-0.999,0.999)) for s in range(ts.shape[2])]),iu
Xcc,iucc=edges(cc); Xpp,iupp=edges(pp)
mot_cols=[3,4,5]+wd   # motion + weekday columns of N (removed with training coefficients)
def heldout(X,Sx,return_scores=False):
    """Learn annual maps on 3 blocks (edges ~ N + sin + cos), apply to held-out block.
    Returns T = mean over held-out sessions of (p_sin*sin + p_cos*cos) and per-block peaks."""
    T=0; peaks={}; scores=np.zeros(n); P2=np.zeros((n,2))
    for b in range(4):
        tr=blk!=b; te=~tr
        D=np.column_stack([N[tr],Sx[tr]]); B=np.linalg.lstsq(D,X[tr],rcond=None)[0]   # (k+2) x p
        U=B[-2:].T                                         # p x 2 annual maps (sin, cos)
        Bm=B[mot_cols]                                     # motion/weekday coefs
        Xte=X[te]-N[te][:,mot_cols]@Bm; Xte=Xte-Xte.mean(0)
        Pp=np.linalg.lstsq(U,Xte.T,rcond=None)[0].T        # held-out sessions' coordinates on (sin, cos) maps
        P2[te]=Pp
        ph=np.arctan2(*np.linalg.lstsq(Sx[tr],np.zeros(tr.sum()),rcond=None)[0]) if False else None
        # training peak direction: the map combination at the training peak equals sin/cos weights (1 at peak)
        amp=np.linalg.norm(U,axis=0)
        sc=Pp[:,0]*Sx[te,0]+Pp[:,1]*Sx[te,1]; scores[te]=sc
    T=(P2[:,0]*Sx[:,0]+P2[:,1]*Sx[:,1]).mean()
    return T,P2
out=[]
for lab,X in [('CC200 edges',Xcc),('Power 272 edges',Xpp)]:
    T,P2=heldout(X,S)
    Tn=np.array([heldout(X,np.roll(S,k,0))[0] for k in range(1,n,4)]); p=(1+(Tn>=T).sum())/(len(Tn)+1)
    # per held-out year: phase implied by held-out coordinates. Model: P2 ~ a*[sin(theta - phi) ...]; estimate phase shift by circular regression of decoded angle on true angle
    for b in range(4):
        te=blk==b
        # agreement: mean of cos(decoded angle - true angle), and amplitude
        dec=np.arctan2(P2[te,0],P2[te,1]); agree=np.mean(np.cos(dec-ang[te]))
        # held-out year's own phase of the projected pattern: regress P2 columns on that year's sin/cos
        c=np.linalg.lstsq(np.column_stack([np.ones(te.sum()),S[te]]),P2[te],rcond=None)[0]
        # if replicating, P2_sin ~ sin and P2_cos ~ cos: report slopes on own axes
        out.append(dict(features=lab,heldout_block=['Dec2009-2010','2011','2012','2013'][b],n=int(te.sum()),slope_sin_on_sin=c[1,0],slope_cos_on_cos=c[2,1],mean_cos_phase_error=agree))
    out.append(dict(features=lab,heldout_block='all (pooled)',n=n,T=T,shift_p=p,null_median=np.median(Tn)))
    print(lab,'T=%.3f shift p=%.3f null median %.3f'%(T,p,np.median(Tn)),flush=True)
R9=pd.DataFrame(out); print(R9.round(3).to_string(index=False)); R9.to_csv('heldout_year_annual_pattern.csv',index=False)

# %% [Python] Describe the annual connectivity pattern: edge peak dates and network pairs (load network IDs)
NI=sio.loadmat('/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/ROI time series data/Atlases info/pp272_atlas/pp272_mni_mat_netID.mat')
print({k:np.shape(v) for k,v in NI.items() if not k.startswith('__')})
nx=pd.read_excel('/mnt/user-data/uploads/Ranga/Other_projects/Poldrack_fMRI_studies/Kirby_data/_FINAL/ROI time series data/Atlases info/pp272_atlas/pp272_networkIDs.xlsx',header=None); print(nx.head(20).to_string())

# %% [Python] Describe the annual connectivity pattern: edge peak dates and network pairs
netid=NI['pp272_netID'].ravel().astype(int); nm=dict(zip(nx[0].astype(int),nx[3]))
def annual_maps(X):
    D=np.column_stack([N,S]); B=np.linalg.lstsq(D,X,rcond=None)[0]; return B[-2].copy(),B[-1].copy()
def peak_summary(us,uc,lab):
    amp=np.hypot(us,uc); pk=(np.arctan2(us,uc)*365.25/(2*np.pi))%365.25
    big=amp>=np.percentile(amp,90)
    def frac(lo,hi,sel): p=pk[sel]; return np.mean((p>=lo)&(p<hi))
    print(f'{lab}: edges with largest 10% annual amplitude - peak Sep-Dec {frac(244,366,big):.2f}, Mar-Jun {frac(60,182,big):.2f} (all edges: {frac(244,366,np.ones_like(big)):.2f} / {frac(60,182,np.ones_like(big)):.2f})')
    return amp,pk
us,uc=annual_maps(Xcc); peak_summary(us,uc,'CC200')
us,uc=annual_maps(Xpp); amp,pk=peak_summary(us,uc,'Power 272')
# value of each edge on 7 Nov relative to its annual mean (Fisher z), averaged within network pairs
thN=2*np.pi*pd.Timestamp('2011-11-07').dayofyear/365.25; vN=us*np.sin(thN)+uc*np.cos(thN)
i,j=iupp; ni,nj=netid[i],netid[j]; rows=[]
for a in sorted(set(netid)):
    for b in sorted(set(netid)):
        if b<a: continue
        sel=((ni==a)&(nj==b))|((ni==b)&(nj==a))
        if sel.sum()<20: continue
        rows.append(dict(pair=f'{nm.get(a,a)} - {nm.get(b,b)}',edges=int(sel.sum()),nov_minus_mean_z=vN[sel].mean(),frac_edges_up=np.mean(vN[sel]>0)))
NP=pd.DataFrame(rows).sort_values('nov_minus_mean_z');
print('mean over all edges: %.4f; fraction up %.2f'%(vN.mean(),np.mean(vN>0)))
print(NP.head(6).round(4).to_string(index=False)); print(NP.tail(6).round(4).to_string(index=False))
# within- vs between-network
within=ni==nj; print('7 Nov vs annual mean: within-network edges %.4f, between-network edges %.4f'%(vN[within].mean(),vN[~within].mean()))
NP.to_csv('annual_pattern_network_pairs_power272.csv',index=False)

# %% [Python] Per-year null for the held-out pattern test and GP annual curve for the figure
def block_agree(P2,Sx):
    angx=np.arctan2(Sx[:,0],Sx[:,1]); return np.array([np.mean(np.cos(np.arctan2(P2[blk==b,0],P2[blk==b,1])-angx[blk==b])) for b in range(4)])
T,P2=heldout(Xcc,S); obs=block_agree(P2,S)
nb=np.array([block_agree(heldout(Xcc,np.roll(S,k,0))[1],np.roll(S,k,0)) for k in range(1,n,4)])
lo,hi=np.percentile(nb,[2.5,97.5],axis=0); print('observed',obs.round(3)); print('null 2.5/97.5',lo.round(3),hi.round(3))
print('per-block shift p',[(1+(nb[:,b]>=obs[b]).sum())/(len(nb)+1) for b in range(4)])
# GP annual curve with 95% band (Kirby CC200, time trend removed first)
th,y,fa,fm,fd_=GPK['Kirby GE CC200 detrended']
Ka,Km,Kd,s_n=kparts(th,tK,MK,tK,MK); K=Ka+Km+Kd+s_n**2*np.eye(n); Ki=np.linalg.inv(K); al=Ki@y
g=np.arange(1,366); tg=((pd.Timestamp('2011-01-01')+pd.to_timedelta(g-1,unit='D'))-m.date.min()).days.values.astype(float)
s_a,l_a=np.exp(th[:2]); kg=s_a**2*np.exp(-2*np.sin(np.pi*(tg[:,None]-tK[None,:])/P)**2/l_a**2)
mu_g=kg@al; var_g=s_a**2-np.einsum('ij,jk,ik->i',kg,Ki,kg); sd_g=np.sqrt(np.maximum(var_g,0))
print('GP annual curve: peak doy',g[np.argmax(mu_g)],d2s(g[np.argmax(mu_g)]),'trough',d2s(g[np.argmin(mu_g)]),'peak-trough %.2f SD'%(mu_g.max()-mu_g.min()))
np.savez('.cache_fig.npz',g=g,mu=mu_g,sd=sd_g,fm=fm,doy=doy,obs=obs,lo=lo,hi=hi)

# %% [Python] Annual-vs-motion figure, final drawing (the first draft cell is omitted; its two lines defining mot_curve and est, which the final drawing reused, are placed at the top)
import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g_ in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g_ + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
Fm_,dfm_,abm_=F2(fm,np.ones((n,1)),S); mot_curve=abm_[0]*np.sin(2*np.pi*g/P)+abm_[1]*np.cos(2*np.pi*g/P)
est=[('Kirby, all sessions',311,True,'ge'),('Kirby, FD < 0.2 mm',314,True,'ge'),('Kirby, Power 272',311,True,'ge'),('Kirby, GP annual part',309,False,'ge'),
     ('SIMON',264,False,'ge'),('Kirby + SIMON',302,True,'ge'),('Partial-corr. GE',267,False,'ge'),('Head motion (FD)',150,True,'mot'),('GP motion part',211,False,'mot')]
apply_figure_style(sizes=(22,20,18))
plt.rcParams['savefig.bbox']='standard'
mt=[pd.Timestamp(2011,k,1).dayofyear for k in (1,4,7,10)]; ml=['Jan','Apr','Jul','Oct']
fig=plt.figure(figsize=(13.33,7.0))
a=fig.add_axes([0.08,0.14,0.25,0.72]); b=fig.add_axes([0.41,0.14,0.15,0.72]); c=fig.add_axes([0.80,0.14,0.18,0.72])
a.fill_between(g,mu_g-2*sd_g,mu_g+2*sd_g,color='#1F3864',alpha=0.18,lw=0)
a.plot(g,mu_g,color='#1F3864',lw=3,label='annual part'); a.plot(g,mot_curve,color='#8C8C8C',lw=3,ls='--',label='motion part')
a.axhline(0,color='#BBBBBB',lw=1); a.set_xticks(mt); a.set_xticklabels(ml); a.set_xlim(1,365)
a.set_ylabel('Global efficiency (SD)'); a.set_title('Gaussian process',loc='left')
a.legend(frameon=False,loc='lower right',fontsize=18,handlelength=1.6,borderaxespad=0.1)
xb=np.arange(4); b.bar(xb,obs,color='#1F3864',width=0.6)
b.errorbar(xb,(lo+hi)/2,yerr=[(hi-lo)/2,(hi-lo)/2],fmt='none',ecolor='#8C8C8C',elinewidth=3,capsize=7)
b.axhline(0,color='#BBBBBB',lw=1); b.set_xticks(xb); b.set_xticklabels(["'10","'11","'12","'13"])
b.set_xlabel('Held-out year'); b.set_ylabel('Phase agreement'); b.set_title('Held-out years',loc='left')
for k,(lab,d,sig,kind) in enumerate(est):
    col='#1F3864' if kind=='ge' else '#8C8C8C'
    c.scatter(d,k,s=170,marker='o',facecolor=col if sig else 'white',edgecolor=col,lw=2.5,zorder=3)
c.set_yticks(range(len(est))); c.set_yticklabels([e[0] for e in est]); c.invert_yaxis(); c.set_ylim(len(est)-0.4,-0.6)
c.set_xticks(mt); c.set_xticklabels(ml); c.set_xlim(1,365); c.set_title('Peak dates',loc='left')
c.axvspan(274,335,color='#1F3864',alpha=0.07,lw=0)
panel_letter(a,'a',dx=-0.3); panel_letter(b,'b',dx=-0.55); panel_letter(c,'c',dx=-1.15)
fig.savefig('annual_vs_motion_three_methods.png')
# Methods:
# 1. Kirby global efficiency (CC200 Pearson networks, 5-20% density), 154 sessions with mean FD <= 0.5 mm; weekday and linear+quadratic time removed.
# 2. a: Gaussian process with a 365.25-day periodic kernel, a motion kernel (mean FD, max FD, DVARS) and a slow drift; line = posterior annual part with 2 SD band; dashed = sinusoid fit to the motion part.
# 3. b: annual edge pattern (CC200, nuisance removed) learned on three year blocks; bar = mean cosine of the phase error in the held-out block; whisker = 95% range of 39 circular shifts.
# 4. c: peak dates from cosinor fits (filled: p < 0.05; open: not significant); shaded band Oct-Nov.
found=render_check(fig,final_width_in=13.33,min_pt=18); print({k:v for k,v in found.items() if v} or 'nothing found')
plt.close(fig)

# %% [Python] Pooled Gaussian-process test of the annual global-efficiency component in Kirby and SIMON (CC200)
from scipy.optimize import minimize
# inputs
yK=prep2(ge)                                            # Kirby: weekday + linear/quadratic time removed, standardised
Xf=np.column_stack([np.ones(nS),man,z_(np.log(sm.volumes.astype(float))),sm['empty_CC200'].values])
r=sm['GE_CC200'].values; r=r-Xf@np.linalg.lstsq(Xf,r,rcond=None)[0]; yS=(r-r.mean())/r.std()
y_all=np.r_[yK,yS]; nA=len(y_all); isK=np.r_[np.ones(n,bool),np.zeros(nS,bool)]
t_all=np.r_[tK, tS+(sm.date.min()-m.date.min()).days]          # common day axis (phase is what matters)
MKs, MSs = MK, MS
LB=lambda lo,hi:(np.log(lo),np.log(hi))
B2=[LB(1e-3,10),LB(0.1,10),                                   # shared annual: s_a, l_a
    LB(1e-3,10),LB(0.3,30),LB(0.3,30),LB(0.3,30),LB(1e-4,10),  # Kirby motion: s_m, l1..l3, s_lin
    LB(1e-3,10),LB(0.3,30),LB(1e-4,10),                        # SIMON motion: s_m, l, s_lin
    LB(1e-3,10),LB(550,5000),LB(1e-3,10),LB(550,5000),         # drifts K, S
    LB(0.05,3),LB(0.05,3)]                                     # noise K, S
def Kall(th,tt,use_ann=True):
    e=np.exp(th); K=np.zeros((nA,nA))
    if use_ann:
        dt=tt[:,None]-tt[None,:]; K+=e[0]**2*np.exp(-2*np.sin(np.pi*dt/P)**2/e[1]**2)
    dM=((MKs[:,None,:]-MKs[None,:,:])/e[3:6])**2
    Kk=e[2]**2*np.exp(-0.5*dM.sum(-1))+e[6]**2*(MKs@MKs.T)+e[10]**2*np.exp(-0.5*((tK[:,None]-tK[None,:])/e[11])**2)
    dS_=((MSs[:,None,0]-MSs[None,:,0])/e[8])**2
    Ks=e[7]**2*np.exp(-0.5*dS_)+e[9]**2*(MSs@MSs.T)+e[12]**2*np.exp(-0.5*((tS[:,None]-tS[None,:])/e[13])**2)
    K[:n,:n]+=Kk+e[14]**2*np.eye(n); K[n:,n:]+=Ks+e[15]**2*np.eye(nS)
    return K
def nl2(th,tt,use_ann):
    K=Kall(th,tt,use_ann)+1e-8*np.eye(nA)
    try: L=np.linalg.cholesky(K)
    except np.linalg.LinAlgError: return 1e10
    a=np.linalg.solve(L.T,np.linalg.solve(L,y_all)); return 0.5*y_all@a+np.log(np.diag(L)).sum()
def fit2(tt,use_ann,restarts=6,seed=0,x0s=None):
    rng=np.random.default_rng(seed); best=None
    b=list(B2)
    if not use_ann: b[0]=(B2[0][0],B2[0][0]); b[1]=(0,0)
    starts=x0s if x0s is not None else [np.array([rng.uniform(lo,hi) for lo,hi in b]) for _ in range(restarts)]
    for x0 in starts:
        x0=np.clip(x0,[lo for lo,hi in b],[hi for lo,hi in b])
        o=minimize(nl2,x0,args=(tt,use_ann),method='L-BFGS-B',bounds=b)
        if best is None or o.fun<best.fun: best=o
    return best
f1=fit2(t_all,True); f0=fit2(t_all,False); dll=f0.fun-f1.fun
K=Kall(f1.x,t_all); al=np.linalg.solve(K,y_all); e=np.exp(f1.x)
Ka=e[0]**2*np.exp(-2*np.sin(np.pi*(t_all[:,None]-t_all[None,:])/P)**2/e[1]**2); fa=Ka@al
doyA=np.r_[doy,doyS]; SA=np.column_stack([np.sin(2*np.pi*doyA/P),np.cos(2*np.pi*doyA/P)])
_,_,ab=F2(fa,np.ones((nA,1)),SA); pk=d2s((np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25)
print('pooled GP: dlogML %.2f (Bayes factor %.1f); annual share Kirby %.3f, SIMON %.3f; annual peak %s'%(dll,np.exp(dll),np.var(fa[isK])/np.var(yK),np.var(fa[~isK])/np.var(yS),pk),flush=True)
# circular-shift null: shift dates within each dataset
nul=[]
for k in range(1,n,8):
    tt=np.r_[np.roll(tK,k), np.roll(tS,k%nS)+(sm.date.min()-m.date.min()).days]
    o=fit2(tt,True,x0s=[f1.x+np.random.default_rng(k+r_).normal(0,0.3,len(f1.x)) for r_ in range(3)])
    nul.append(f0.fun-o.fun)
nul=np.array(nul); ps=(1+(nul>=dll).sum())/(len(nul)+1)
print('shift p %.3f (%d shifts), null median %.2f, max %.2f'%(ps,len(nul),np.median(nul),nul.max()))
pd.DataFrame([dict(data='Kirby + SIMON GE CC200, pooled GP (shared annual part, separate motion/drift/noise)',n=nA,delta_logML=dll,bayes_factor=np.exp(dll),shift_p=ps,n_shifts=len(nul),annual_peak=pk)]).to_csv('gp_pooled_kirby_simon_cc200.csv',index=False)

# %% [Python] Pooled Gaussian-process test of the annual global-efficiency component in Kirby and SIMON (CC200)
import numpy as np, pandas as pd, scipy.stats as st
from scipy.optimize import minimize
P=365.25; z_=lambda v:(np.asarray(v,float)-np.mean(v))/np.std(v); d2s=lambda pk:(pd.Timestamp("2011-01-01")+pd.Timedelta(days=float(pk)-1)).strftime("%d %b")
def F2(y,Nn,Sx):
    X=np.column_stack([Nn,Sx]); r0=y-Nn@np.linalg.lstsq(Nn,y,rcond=None)[0]; b=np.linalg.lstsq(X,y,rcond=None)[0]; r1=y-X@b; df=len(y)-np.linalg.matrix_rank(X)
    return ((r0@r0-r1@r1)/Sx.shape[1])/((r1@r1)/df),df,b[-Sx.shape[1]:]
# Kirby
mot=pd.read_csv('/mnt/user-data/outputs/GE_package/motion.csv'); mot['date']=pd.to_datetime(mot['Date'],format='%d-%m-%Y')
m=mot[mot['Mean FD']<=0.5].reset_index(drop=True); n=len(m)
gek=pd.read_csv('/mnt/user-data/outputs/GE_package/ge_per_session_kirby.csv'); assert (pd.to_datetime(gek.date).values==m.date.values).all()
tK=(m.date-m.date.min()).dt.days.values.astype(float); tc=tK/365.25; tc=tc-tc.mean(); dow=m.date.dt.dayofweek.values; doy=m.date.dt.dayofyear.values
Wt=np.column_stack([np.ones(n),tc,tc**2-(tc**2).mean()]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
r=gek.GE_CC200.values; r=r-Wt@np.linalg.lstsq(Wt,r,rcond=None)[0]; yK=(r-r.mean())/r.std()
MK=np.column_stack([z_(m['Mean FD']),z_(m['Max FD']),z_(m['DVARS_BET'])])
# SIMON
sm=pd.read_csv('/mnt/user-data/outputs/GE_package/ge_per_session_simon.csv'); sm['date']=pd.to_datetime(sm['date']); nS=len(sm)
tS=(sm.date-sm.date.min()).dt.days.values.astype(float); doyS=sm.date.dt.dayofyear.values
man=pd.get_dummies(sm.manufacturer,drop_first=True).values.astype(float)
Xf=np.column_stack([np.ones(nS),man,z_(np.log(sm.volumes.astype(float))),sm['empty_CC200'].values])
r=sm['GE_CC200'].values; r=r-Xf@np.linalg.lstsq(Xf,r,rcond=None)[0]; yS=(r-r.mean())/r.std(); MS=z_(sm.mean_FD.values)[:,None]
y_all=np.r_[yK,yS]; nA=len(y_all); off=float((sm.date.min()-m.date.min()).days); t_all=np.r_[tK,tS+off]
LB=lambda lo,hi:(np.log(lo),np.log(hi))
B2=[LB(1e-3,10),LB(0.1,10), LB(1e-3,10),LB(0.3,30),LB(0.3,30),LB(0.3,30),LB(1e-4,10), LB(1e-3,10),LB(0.3,30),LB(1e-4,10),
    LB(1e-3,10),LB(550,5000),LB(1e-3,10),LB(550,5000), LB(0.05,3),LB(0.05,3)]
DMK=(MK[:,None,:]-MK[None,:,:])**2; DMS=(MS[:,None,0]-MS[None,:,0])**2; DTK=(tK[:,None]-tK[None,:])**2; DTS=(tS[:,None]-tS[None,:])**2
def Kall(th,tt,use_ann=True):
    e=np.exp(th); K=np.zeros((nA,nA))
    if use_ann: K+=e[0]**2*np.exp(-2*np.sin(np.pi*(tt[:,None]-tt[None,:])/P)**2/e[1]**2)
    K[:n,:n]+=e[2]**2*np.exp(-0.5*(DMK/e[3:6]**2).sum(-1))+e[6]**2*(MK@MK.T)+e[10]**2*np.exp(-0.5*DTK/e[11]**2)+e[14]**2*np.eye(n)
    K[n:,n:]+=e[7]**2*np.exp(-0.5*DMS/e[8]**2)+e[9]**2*(MS@MS.T)+e[12]**2*np.exp(-0.5*DTS/e[13]**2)+e[15]**2*np.eye(nS)
    return K
def nl2(th,tt,use_ann):
    try: L=np.linalg.cholesky(Kall(th,tt,use_ann)+1e-8*np.eye(nA))
    except np.linalg.LinAlgError: return 1e10
    a=np.linalg.solve(L.T,np.linalg.solve(L,y_all)); return 0.5*y_all@a+np.log(np.diag(L)).sum()
def fit2(tt,use_ann,restarts=6,seed=0,x0s=None):
    rng=np.random.default_rng(seed); b=list(B2)
    if not use_ann: b[0]=(B2[0][0],B2[0][0]); b[1]=(0,0)
    lo=np.array([x[0] for x in b]); hi=np.array([x[1] for x in b])
    starts=x0s if x0s is not None else [rng.uniform(lo,hi) for _ in range(restarts)]
    best=None
    for x0 in starts:
        o=minimize(nl2,np.clip(x0,lo,hi),args=(tt,use_ann),method='L-BFGS-B',bounds=b)
        if best is None or o.fun<best.fun: best=o
    return best
f1=fit2(t_all,True); f0=fit2(t_all,False); dll=f0.fun-f1.fun
e=np.exp(f1.x); K=Kall(f1.x,t_all); al=np.linalg.solve(K,y_all)
fa=(e[0]**2*np.exp(-2*np.sin(np.pi*(t_all[:,None]-t_all[None,:])/P)**2/e[1]**2))@al
doyA=np.r_[doy,doyS]; SA=np.column_stack([np.sin(2*np.pi*doyA/P),np.cos(2*np.pi*doyA/P)])
_,_,ab=F2(fa,np.ones((nA,1)),SA); pk=d2s((np.arctan2(ab[0],ab[1])*365.25/(2*np.pi))%365.25)
print('pooled GP: dlogML %.2f (Bayes factor %.1f); annual share Kirby %.3f, SIMON %.3f; annual peak %s'%(dll,np.exp(dll),np.var(fa[:n])/np.var(yK),np.var(fa[n:])/np.var(yS),pk),flush=True)
nul=[]
for k in range(1,n,8):
    tt=np.r_[np.roll(tK,k),np.roll(tS,k%nS)+off]
    o=fit2(tt,True,x0s=[f1.x+np.random.default_rng(k+r_).normal(0,0.3,len(f1.x)) for r_ in range(3)])
    nul.append(f0.fun-o.fun)
nul=np.array(nul); ps=(1+(nul>=dll).sum())/(len(nul)+1)
print('shift p %.3f (%d shifts), null median %.2f, max %.2f'%(ps,len(nul),np.median(nul),nul.max()))
pd.DataFrame([dict(data='Kirby + SIMON GE CC200, pooled GP (shared annual part; separate motion, drift, noise)',n=nA,delta_logML=dll,bayes_factor=np.exp(dll),shift_p=ps,n_shifts=len(nul),annual_peak=pk)]).to_csv('gp_pooled_kirby_simon_cc200.csv',index=False)

