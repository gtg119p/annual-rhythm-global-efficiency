# Original analysis cells, copied verbatim from the analysis notebook, in the order they were run.
# They ran in one persistent Python session: later cells use variables set by earlier cells,
# and paths are those of the original analysis machine. "[Bash]" cells were shell commands.

# %% [Python] Check the Kirby environmental file against the session dates and an astronomical day-length calculation
import numpy as np, pandas as pd, json, urllib.request
X=pd.read_excel('/mnt/user-data/uploads/U_Abby/non-imaging_data.xlsx')
X=X[pd.to_datetime(X['Date.1'],errors='coerce').notna()].copy(); X['date']=pd.to_datetime(X['Date.1'])
cols={'dl_str':'Daylength in hours ','sun':'Sunlight intensity per day ','tempF':'Temperature at Baltimore (degrees F) (F= (C x 1.8) + 32 )','hum':'Humidity '}
for k,c in cols.items(): X[k]=X[c]
print('rows with a date:',len(X),' range',X.date.min().date(),X.date.max().date())
mot=pd.read_csv('/mnt/user-data/outputs/GE_package/motion.csv'); mot['date']=pd.to_datetime(mot['Date'],format='%d-%m-%Y')
sd=set(mot.date); xd=set(X.date)
print('Kirby sessions (156):',len(sd),'| in env file:',len(sd&xd),'| sessions missing from env file:',sorted(d.date() for d in sd-xd)[:20])
print('env dates not among sessions:',len(xd-sd), sorted(d.date() for d in xd-sd)[:30])
# day length parse
def hours(v):
    if pd.isna(v): return np.nan
    if hasattr(v,'hour'): return v.hour+v.minute/60+v.second/3600
    s=str(v); p=[float(a) for a in s.split(':')]; return p[0]+p[1]/60+(p[2]/3600 if len(p)>2 else 0)
X['dl_h']=X.dl_str.map(hours)
# astronomical day length, sunrise-to-sunset with -0.833 deg (NOAA)
def daylen(d,lat=39.2904):
    n=d.dayofyear; g=2*np.pi/365*(n-1)
    decl=0.006918-0.399912*np.cos(g)+0.070257*np.sin(g)-0.006758*np.cos(2*g)+0.000907*np.sin(2*g)-0.002697*np.cos(3*g)+0.00148*np.sin(3*g)
    la=np.radians(lat); ha=np.arccos(np.cos(np.radians(90.833))/(np.cos(la)*np.cos(decl))-np.tan(la)*np.tan(decl))
    return 2*np.degrees(ha)/15
X['dl_calc']=X.date.map(daylen)
dd=X.dl_h-X.dl_calc; print('day length: file vs calculation, mean diff %.3f h, max |diff| %.3f h, r=%.5f'%(dd.mean(),dd.abs().max(),np.corrcoef(X.dl_h,X.dl_calc)[0,1]))
print(X.loc[dd.abs()>0.05,['date','dl_str','dl_calc']].head(10))
print(X[['sun','tempF','hum']].describe().round(2))

# %% [Python] Fetch NASA POWER daily temperature and solar radiation for Baltimore and compare with the file
import numpy as np, pandas as pd, json, urllib.request, os
def power(lat,lon,start,end,params='T2M,T2M_MAX,T2M_MIN,ALLSKY_SFC_SW_DWN,CLRSKY_SFC_SW_DWN,RH2M'):
    u=f'https://power.larc.nasa.gov/api/temporal/daily/point?parameters={params}&community=RE&longitude={lon}&latitude={lat}&start={start}&end={end}&format=JSON'
    with urllib.request.urlopen(u,timeout=120) as r: d=json.load(r)
    P=d['properties']['parameter']; df=pd.DataFrame(P); df.index=pd.to_datetime(df.index,format='%Y%m%d'); return df.replace(-999,np.nan)
os.makedirs(os.environ['CS_WORKDIR']+'/.cache',exist_ok=True)
B=power(39.290438,-76.612359,'20090101','20131231'); B.to_csv(os.environ['CS_WORKDIR']+'/.cache/power_baltimore_2009_2013.csv')
print(B.shape, B.index.min().date(), B.index.max().date()); print(B.head(3))

# %% [Python] Compare the file's sunlight, temperature and humidity with NASA POWER on the scan dates
X=pd.read_excel('/mnt/user-data/uploads/U_Abby/non-imaging_data.xlsx')
X=X[pd.to_datetime(X['Date.1'],errors='coerce').notna()].copy(); X['date']=pd.to_datetime(X['Date.1'])
X['sun']=X['Sunlight intensity per day ']; X['tempC']=(X['Temperature at Baltimore (degrees F) (F= (C x 1.8) + 32 )']-32)/1.8; X['hum']=X['Humidity ']
J=X.join(B,on='date')
for a,b_ in [('sun','ALLSKY_SFC_SW_DWN'),('tempC','T2M'),('hum','RH2M')]:
    d=J[a]-J[b_]; print('%-6s vs %-18s r=%.4f  mean diff %.3f  max|diff| %.3f  exact(<0.01) %d/%d'%(a,b_,np.corrcoef(J[a],J[b_])[0,1],d.mean(),d.abs().max(),(d.abs()<0.01).sum(),len(d)))
# check same-day vs shifted-day match to detect date offsets
for a,b_ in [('sun','ALLSKY_SFC_SW_DWN'),('tempC','T2M')]:
    best=[(k,np.corrcoef(J[a],B[b_].reindex(J.date+pd.Timedelta(days=k)).values)[0,1]) for k in range(-10,11)]
    print(a,'best lag (days, r):',max(best,key=lambda x:x[1]), ' lag0 r=%.4f'%dict(best)[0])
d=(J.tempC-J.T2M).abs(); print(J.loc[d>3,['date','tempC','T2M']].head(12))

# %% [Python] (no description)
for a,b_ in [('sun','ALLSKY_SFC_SW_DWN'),('tempC','T2M'),('hum','RH2M')]:
    d=(J[a]-J[b_]).abs(); print(a); print(J.loc[d>=0.01,['date',a,b_]].to_string())
mot=pd.read_csv('/mnt/user-data/outputs/GE_package/motion.csv'); mot['date']=pd.to_datetime(mot['Date'],format='%d-%m-%Y')
print([d.date() for d in mot.date if d.year==2012 and d.month in (4,5)])
print(X.loc[X.date.dt.year.eq(2012)&X.date.dt.month.isin([4,5]),['Date','date']].to_string())
print(J.loc[J.date.dt.year.eq(2011)&J.date.dt.month.eq(4),['date']].to_string())

# %% [Python] Fetch NASA POWER for SIMON scan sites and 1991-2020 climatologies; build environmental features with lags and anomalies
C=os.environ['CS_WORKDIR']+'/.cache/'
ph=pd.read_excel('/mnt/user-data/uploads/U_Abby/Simon dataset/SIMON_pheno_final_oct2020.xlsx'); ph['date']=pd.to_datetime(ph['Acq_date'])
sm=pd.read_csv('/mnt/user-data/outputs/GE_package/ge_per_session_simon.csv'); sm['date']=pd.to_datetime(sm['date'])
assert (ph.date.values==sm.date.values).all()
gps=ph['GPS coordinates'].astype(str).str.split(',',expand=True).astype(float); ph['lat']=gps[0].round(2); ph['lon']=gps[1].round(2)
locs=ph[['lat','lon']].drop_duplicates().values; print('SIMON unique sites:',len(locs)); print(ph[['date','Location (Canada and abroad)','lat','lon']].drop_duplicates(['lat','lon']).to_string())
SITES={(39.29,-76.61):'Baltimore'}
for la,lo in locs: SITES[(la,lo)]=f'{la},{lo}'
DAILY={}; CLIM={}
for (la,lo) in SITES:
    f=C+f'power_{la}_{lo}.csv'
    if os.path.exists(f): D=pd.read_csv(f,index_col=0,parse_dates=True)
    else:
        D=pd.concat([power(la,lo,'19910101','20001231','T2M,ALLSKY_SFC_SW_DWN,CLRSKY_SFC_SW_DWN'),power(la,lo,'20010101','20101231','T2M,ALLSKY_SFC_SW_DWN,CLRSKY_SFC_SW_DWN'),
                     power(la,lo,'20110101','20181231','T2M,ALLSKY_SFC_SW_DWN,CLRSKY_SFC_SW_DWN')]); D.to_csv(f)
    DAILY[(la,lo)]=D
print({k:(v.index.min().date(),v.index.max().date(),int(v.isna().sum().sum())) for k,v in DAILY.items()})

# %% [Python] Build lagged environmental features, climatology anomalies and the calendar baseline for Kirby and SIMON
def daylen(doy,lat):
    g=2*np.pi/365*(np.asarray(doy)-1)
    decl=0.006918-0.399912*np.cos(g)+0.070257*np.sin(g)-0.006758*np.cos(2*g)+0.000907*np.sin(2*g)-0.002697*np.cos(3*g)+0.00148*np.sin(3*g)
    la=np.radians(lat); x=np.cos(np.radians(90.833))/(np.cos(la)*np.cos(decl))-np.tan(la)*np.tan(decl)
    return 2*np.degrees(np.arccos(np.clip(x,-1,1)))/15
W=[(0,0),(1,7),(8,28),(29,56),(57,84),(85,112),(113,140)]
def prep_site(D):
    D=D.copy().interpolate(limit=5); D['CLOUD']=1-D.ALLSKY_SFC_SW_DWN/D.CLRSKY_SFC_SW_DWN.replace(0,np.nan)
    base=D.loc['1991':'2020']; clim={}
    for v in ['T2M','ALLSKY_SFC_SW_DWN','CLOUD']:
        c=base[v].groupby(base.index.dayofyear).mean().reindex(range(1,367)).interpolate()
        c=pd.Series(np.convolve(np.r_[c.values[-15:],c.values,c.values[:15]],np.ones(31)/31,'valid'),index=c.index)
        D[v+'_anom']=D[v]-c.reindex(D.index.dayofyear).values
    return D
def features(dates,D,lat):
    rows=[]
    for d in dates:
        r={'DL':daylen(d.dayofyear,lat),'dDL':daylen(d.dayofyear,lat)-daylen((d-pd.Timedelta(days=7)).dayofyear,lat)}
        for (a,b) in W:
            seg=D.loc[d-pd.Timedelta(days=b):d-pd.Timedelta(days=a)]
            for v,s in [('T2M','T'),('ALLSKY_SFC_SW_DWN','SOL'),('CLOUD','CLD')]:
                r[f'{s}_{a}_{b}']=seg[v].mean(); r[f'{s}anom_{a}_{b}']=seg[v+'_anom'].mean()
        rows.append(r)
    return pd.DataFrame(rows)
DB=prep_site(DAILY[(39.29,-76.61)]); DM=prep_site(DAILY[(45.5,-73.57)])
mot=pd.read_csv('/mnt/user-data/outputs/GE_package/motion.csv'); mot['date']=pd.to_datetime(mot['Date'],format='%d-%m-%Y')
m=mot[mot['Mean FD']<=0.5].reset_index(drop=True); n=len(m)
FK=features(m.date,DB,39.29); FS=features(sm.date,DM,45.50)
print(FK.shape,FS.shape,'NaN',FK.isna().sum().sum(),FS.isna().sum().sum())
print('Kirby: r(DL, T_8_28)=%.2f  r(DL, Tanom_8_28)=%.2f  r(Tanom_1_7, CLDanom_1_7)=%.2f'%(np.corrcoef(FK.DL,FK.T_8_28)[0,1],np.corrcoef(FK.DL,FK.Tanom_8_28)[0,1],np.corrcoef(FK.Tanom_1_7,FK.CLDanom_1_7)[0,1]))
print('Kirby anomaly SDs (deg C): same day %.2f, 1-7 d %.2f, 8-28 d %.2f'%(FK.Tanom_0_0.std(),FK.Tanom_1_7.std(),FK.Tanom_8_28.std()))
FK.to_csv(C+'env_features_kirby.csv',index=False); FS.to_csv(C+'env_features_simon.csv',index=False)
# record file check results
chk=pd.DataFrame([dict(item='Kirby env file (U_Abby/non-imaging_data.xlsx): dates',finding='157 dated rows; includes 2 dates not in the 156-session release (2010-07-09, 2012-03-15); lacks session 2011-04-14'),
 dict(item='Day length',finding='matches astronomical calculation for Baltimore within 0.06 h (r = 0.9998)'),
 dict(item='Sunlight',finding='equals NASA POWER ALLSKY_SFC_SW_DWN on 155/157 dates; 2011-11-03 and 2013-04-03 differ by 0.07-0.20 kWh/m2/day'),
 dict(item='Temperature',finding='equals NASA POWER T2M on 155/157 dates; 2012-04-20 and 2012-04-25 hold 20 and 25 Feb 2012 values (date typo, 14 and 10 C too low)'),
 dict(item='Humidity',finding='equals NASA POWER RH2M on 154/157 dates; 2011-11-03 differs by 9.9 points'),
 dict(item='Decision',finding='use NASA POWER directly (Baltimore 39.29N 76.61W for Kirby; Montreal 45.50N 73.57W for SIMON, the participant\'s home city), day length computed astronomically')])
chk.to_csv('environment_file_checks.csv',index=False); print(chk.to_string(index=False))

# %% [Python] Predict motion-removed global efficiency from environmental variables: year-block CV in Kirby and transfer to SIMON
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
import warnings; warnings.filterwarnings('ignore')
print('check typo claim: T2M 2012-02-20 %.2f, 2012-02-25 %.2f'%(DB.loc['2012-02-20','T2M'],DB.loc['2012-02-25','T2M']))
z_=lambda v:(np.asarray(v,float)-np.mean(v))/np.std(v)
gek=pd.read_csv('/mnt/user-data/outputs/GE_package/ge_per_session_kirby.csv')
t=(m.date-m.date.min()).dt.days.values/365.25; tc=t-t.mean(); dow=m.date.dt.dayofweek.values; doy=m.date.dt.dayofyear.values
N=np.column_stack([np.ones(n),tc,tc**2-(tc**2).mean(),z_(m['Mean FD']),z_(m['Max FD']),z_(m['DVARS_BET'])]+[(dow==k).astype(float) for k in sorted(set(dow))[1:]])
yrs=m.date.dt.year.values; blk=np.where(yrs<=2010,0,yrs-2010)
yK_raw=gek.GE_CC200.values
CAL=lambda d: np.column_stack([np.sin(2*np.pi*d/365.25),np.cos(2*np.pi*d/365.25)])
envcols=['DL','dDL']+[f'{s}_{a}_{b}' for s in ('T','SOL','CLD') for (a,b) in W]
sets={'Calendar (sin/cos of date)':CAL(doy),'Environment (day length, temperature, sunlight, cloud; 0-20 wk lags)':FK[envcols].values}
def make(kind):
    if kind=='ridge': return RidgeCV(alphas=np.logspace(-2,4,25))
    return HistGradientBoostingRegressor(max_depth=2,learning_rate=0.05,max_iter=150,min_samples_leaf=12,random_state=0)
def cv_pred(F,y,kind):
    yh=np.zeros(n)
    for b in range(4):
        tr=blk!=b; te=~tr
        B=np.linalg.lstsq(N[tr],y[tr],rcond=None)[0]; ytr=y[tr]-N[tr]@B           # nuisance fitted on training years
        mu,sd=F[tr].mean(0),F[tr].std(0)+1e-12
        mdl=make(kind).fit((F[tr]-mu)/sd,ytr); yh[te]=mdl.predict((F[te]-mu)/sd)
    return yh
yres=yK_raw-N@np.linalg.lstsq(N,yK_raw,rcond=None)[0]     # target for scoring (full-sample nuisance removal)
def score(yh,y): return np.corrcoef(yh,y)[0,1], 1-((y-yh)**2).sum()/((y-y.mean())**2).sum()
rows=[]
for kind in ('ridge','boost'):
    for name,F in sets.items():
        yh=cv_pred(F,yK_raw,kind); r,R2=score(yh,yres)
        nr=np.array([score(cv_pred(F,np.roll(yK_raw,k),kind),np.roll(yres,k))[0] for k in range(1,n,4)])
        p=(1+(nr>=r).sum())/(len(nr)+1)
        rows.append(dict(test='Kirby, held-out year',model=kind,features=name,r=r,R2=R2,shift_p=p)); print(rows[-1],flush=True)
# transfer: train on all Kirby, test on SIMON
FSm=FS.copy(); doyS=sm.date.dt.dayofyear.values
man=pd.get_dummies(sm.manufacturer,drop_first=True).values.astype(float); tS=(sm.date-sm.date.min()).dt.days.values/365.25
NS=np.column_stack([np.ones(len(sm)),tS-tS.mean(),z_(sm.mean_FD),man,z_(np.log(sm.volumes.astype(float))),sm.empty_CC200.values])
yS=sm.GE_CC200.values; ySres=yS-NS@np.linalg.lstsq(NS,yS,rcond=None)[0]
ytrK=yres
setsS={'Calendar (sin/cos of date)':CAL(doyS),'Environment (day length, temperature, sunlight, cloud; 0-20 wk lags)':FSm[envcols].values}
for kind in ('ridge','boost'):
    for name in sets:
        F=sets[name]; FS_=setsS[name]; mu,sd=F.mean(0),F.std(0)+1e-12
        mdl=make(kind).fit((F-mu)/sd,ytrK); yh=mdl.predict((FS_-mu)/sd)
        r=np.corrcoef(yh,ySres)[0,1]; nr=np.array([np.corrcoef(yh,np.roll(ySres,k))[0,1] for k in range(1,len(sm))]); p=(1+(nr>=r).sum())/len(sm)
        rows.append(dict(test='Train Kirby, test SIMON',model=kind,features=name,r=r,R2=np.nan,shift_p=p)); print(rows[-1],flush=True)
R13=pd.DataFrame(rows); R13.to_csv('environment_prediction.csv',index=False)

# %% [Python] Single-variable lagged environment models with in-fold lag selection, and the weather-anomaly test
import scipy.stats as st
def series_lag(D,dates,var,lag,width=30,lat=None):
    out=[]
    for d in dates:
        e=d-pd.Timedelta(days=lag)
        if var=='DL': out.append(daylen(e.dayofyear,lat))
        else: out.append(D.loc[e-pd.Timedelta(days=width-1):e,var].mean())
    return np.array(out)
LAGS=list(range(0,181,15))
LK={(v,L):series_lag(DB,m.date,v,L,lat=39.29) for v in ('DL','T2M','ALLSKY_SFC_SW_DWN') for L in LAGS}
LS={(v,L):series_lag(DM,sm.date,v,L,lat=45.50) for v in ('DL','T2M','ALLSKY_SFC_SW_DWN') for L in LAGS}
def cv_single(var,y,blk_=blk):
    yh=np.zeros(n); chosen=[]
    for b in range(4):
        tr=blk_!=b; te=~tr
        B=np.linalg.lstsq(N[tr],y[tr],rcond=None)[0]; ytr=y[tr]-N[tr]@B
        best=max(LAGS,key=lambda L: abs(np.corrcoef(LK[(var,L)][tr],ytr)[0,1]))
        x=LK[(var,best)]; c=np.polyfit(x[tr],ytr,1); yh[te]=np.polyval(c,x[te]); chosen.append(best)
    return yh,chosen
rows=[]
for var,lab in [('DL','Day length'),('T2M','Temperature (30-day mean)'),('ALLSKY_SFC_SW_DWN','Sunlight (30-day mean)')]:
    yh,ch=cv_single(var,yK_raw); r,R2=score(yh,yres)
    nr=np.array([score(cv_single(var,np.roll(yK_raw,k))[0],np.roll(yres,k))[0] for k in range(1,n,4)]); p=(1+(nr>=r).sum())/(len(nr)+1)
    # full-data best lag and sign, then transfer to SIMON with that lag
    best=max(LAGS,key=lambda L: abs(np.corrcoef(LK[(var,L)],yres)[0,1])); c=np.polyfit(LK[(var,best)],yres,1)
    yhS=np.polyval(c,LS[(var,best)]); rS=np.corrcoef(yhS,ySres)[0,1]; nS_=np.array([np.corrcoef(yhS,np.roll(ySres,k))[0,1] for k in range(1,len(sm))]); pS=(1+(nS_>=rS).sum())/len(sm)
    rows.append(dict(variable=lab,lags_chosen_in_folds=ch,kirby_heldout_r=r,kirby_R2=R2,kirby_shift_p=p,full_data_lag_days=best,slope_sign=np.sign(c[0]),simon_transfer_r=rS,simon_shift_p=pS))
    print({k:(round(v,3) if isinstance(v,float) else v) for k,v in rows[-1].items()},flush=True)
pd.DataFrame(rows).to_csv('environment_single_variable_lag_models.csv',index=False)
# ---- weather-anomaly test: GE residual ~ nuisance + annual sin/cos + anomaly windows
SK=CAL(doy); res=[]
for s,lab in [('Tanom','Temperature anomaly'),('SOLanom','Sunlight anomaly'),('CLDanom','Cloudiness anomaly')]:
    A=FK[[f'{s}_{a}_{b}' for (a,b) in W[:4]]].values; A=(A-A.mean(0))/A.std(0)
    Nn=np.column_stack([N,SK]); X=np.column_stack([Nn,A])
    r0=yK_raw-Nn@np.linalg.lstsq(Nn,yK_raw,rcond=None)[0]; b=np.linalg.lstsq(X,yK_raw,rcond=None)[0]; r1=yK_raw-X@b
    df=n-np.linalg.matrix_rank(X); F=((r0@r0-r1@r1)/A.shape[1])/((r1@r1)/df); p=st.f.sf(F,A.shape[1],df)
    # single-window t-stats
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*(r1@r1)/df); tvals=b[-A.shape[1]:]/se[-A.shape[1]:]
    res.append(dict(dataset='Kirby',anomaly=lab,windows='same day, 1-7, 8-28, 29-56 days before',F=F,df=f'{A.shape[1]},{df}',p=p,t_by_window=np.round(tvals,2).tolist(),partial_eta2=A.shape[1]*F/(A.shape[1]*F+df)))
    print(res[-1],flush=True)
# SIMON anomaly test (Montreal weather)
SS_=CAL(doyS)
for s,lab in [('Tanom','Temperature anomaly'),('SOLanom','Sunlight anomaly'),('CLDanom','Cloudiness anomaly')]:
    A=FS[[f'{s}_{a}_{b}' for (a,b) in W[:4]]].values; A=(A-A.mean(0))/A.std(0); Nn=np.column_stack([NS,SS_]); X=np.column_stack([Nn,A])
    r0=yS-Nn@np.linalg.lstsq(Nn,yS,rcond=None)[0]; b=np.linalg.lstsq(X,yS,rcond=None)[0]; r1=yS-X@b
    df=len(yS)-np.linalg.matrix_rank(X); F=((r0@r0-r1@r1)/A.shape[1])/((r1@r1)/df); p=st.f.sf(F,A.shape[1],df)
    res.append(dict(dataset='SIMON',anomaly=lab,windows='same day, 1-7, 8-28, 29-56 days before',F=F,df=f'{A.shape[1]},{df}',p=p,t_by_window=None,partial_eta2=A.shape[1]*F/(A.shape[1]*F+df)))
    print(res[-1],flush=True)
pd.DataFrame(res).to_csv('weather_anomaly_test.csv',index=False)

# %% [Python] Figure: global efficiency vs lagged day length, temperature and sunlight, and out-of-sample prediction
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
lags=np.arange(0,241,5)
curves={lab:np.array([np.corrcoef(series_lag(DB,m.date,v,L,lat=39.29),yres)[0,1] for L in lags]) for v,lab in [('DL','Day length'),('T2M','Temperature'),('ALLSKY_SFC_SW_DWN','Sunlight')]}
for k,c in curves.items(): print(k,'max r %.3f at lag %d d'%(c.max(),lags[c.argmax()]))
apply_figure_style(sizes=(22,20,18)); plt.rcParams['savefig.bbox']='standard'
fig=plt.figure(figsize=(13.33,6.4)); a=fig.add_axes([0.08,0.15,0.40,0.72]); b=fig.add_axes([0.62,0.15,0.35,0.72])
cols={'Day length':'#1F3864','Temperature':'#C26A00','Sunlight':'#6A8D2F'}
for k,c in curves.items(): a.plot(lags,c,lw=3,color=cols[k],label=k)
a.axhline(0,color='#BBBBBB',lw=1); a.set_xlabel('Days before the scan'); a.set_ylabel('Correlation with global efficiency'); a.set_title('Kirby: environment months earlier tracks GE',loc='left')
a.legend(frameon=False,loc='lower left',fontsize=18); a.set_xlim(0,240)
lab=['Calendar','Day length','Temperature','Sunlight']
kir=[0.2197,0.249,0.240,0.249]; sim=[0.182,0.187,0.204,0.210]
x=np.arange(4); b.bar(x-0.19,kir,0.36,color='#1F3864',label='Kirby, held-out year'); b.bar(x+0.19,sim,0.36,color='#8FA8C8',label='SIMON, trained on Kirby')
b.set_xticks(x); b.set_xticklabels(lab,rotation=20,ha='right'); b.set_ylabel('Out-of-sample r'); b.set_title('Prediction from season',loc='left'); b.set_ylim(0,0.32)
b.legend(frameon=False,loc='upper left',fontsize=18)
panel_letter(a,'a',dx=-0.17); panel_letter(b,'b',dx=-0.25)
fig.savefig('environment_prediction_figure.png')
# Methods:
# 1. Target: Kirby global efficiency (CC200) with linear+quadratic time, mean FD, max FD, DVARS and weekday removed (154 sessions).
# 2. Environment from NASA POWER (Baltimore for Kirby, Montreal for SIMON); day length computed astronomically; temperature and sunlight as 30-day means ending L days before the scan.
# 3. a: correlation of the target with each variable at lag L (full data).
# 4. b: Kirby bars = prediction of each held-out year from a model trained on the other three (lag chosen within training years); SIMON bars = model trained on all Kirby sessions applied to SIMON.
found=render_check(fig,final_width_in=13.33,min_pt=18); print({k:v for k,v in found.items() if v} or 'nothing found'); plt.close(fig)

# %% [Python] Redraw the environment figure with clear legends and titles
apply_figure_style(sizes=(22,20,18)); plt.rcParams['savefig.bbox']='standard'
fig=plt.figure(figsize=(13.33,6.6)); a=fig.add_axes([0.10,0.27,0.38,0.62]); b=fig.add_axes([0.62,0.27,0.35,0.62])
for k,c in curves.items(): a.plot(lags,c,lw=3,color=cols[k],label=k)
a.axhline(0,color='#BBBBBB',lw=1); a.set_xlabel('Days before the scan'); a.set_ylabel('Correlation with GE'); a.set_title('Lagged environment vs GE',loc='left'); a.set_xlim(0,240)
a.legend(frameon=False,loc='upper left',bbox_to_anchor=(-0.02,-0.2),ncol=3,fontsize=18,columnspacing=1.0,handlelength=1.4)
b.bar(x-0.19,kir,0.36,color='#1F3864',label='Kirby, held-out year'); b.bar(x+0.19,sim,0.36,color='#8FA8C8',label='SIMON, trained on Kirby')
b.set_xticks(x); b.set_xticklabels(['Calendar','Day len.','Temp.','Sunlight']); b.set_ylabel('Out-of-sample r'); b.set_title('Prediction from season',loc='left'); b.set_ylim(0,0.3)
b.legend(frameon=False,loc='upper left',bbox_to_anchor=(-0.02,-0.12),ncol=1,fontsize=18)
panel_letter(a,'a',dx=-0.24); panel_letter(b,'b',dx=-0.27)
fig.savefig('environment_prediction_figure.png')
# Methods:
# 1. Target: Kirby global efficiency (CC200) with linear+quadratic time, mean FD, max FD, DVARS and weekday removed (154 sessions).
# 2. Environment from NASA POWER (Baltimore for Kirby, Montreal for SIMON); day length computed astronomically; temperature and sunlight as 30-day means ending L days before the scan.
# 3. a: correlation of the target with each variable at lag L (full data).
# 4. b: Kirby bars = prediction of each held-out year from a model trained on the other three (lag chosen within training years); SIMON bars = model trained on all Kirby sessions applied to SIMON.
found=render_check(fig,final_width_in=13.33,min_pt=18); print({k:v for k,v in found.items() if v} or 'nothing found'); plt.close(fig)

