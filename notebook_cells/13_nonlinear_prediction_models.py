# Original analysis cells, copied verbatim from the analysis notebook, in the order they were run.
# They ran in one persistent Python session: later cells use variables set by earlier cells,
# and paths are those of the original analysis machine. "[Bash]" cells were shell commands.

# %% [Python] Check the prediction inputs and that scikit-learn is available
import sklearn; print(sklearn.__version__)
print(type(EK), np.shape(EK), np.shape(ES)); print(envcols)
print(pd.Series(blk).value_counts().to_dict()); print(np.shape(yres), np.shape(ySres))
src=open(os.environ['CS_WORKDIR']+'/.cache/setup_env_analysis.py').read(); i=src.find('yres'); print(src[i-400:i+300])

# %% [Python] Held-out-year prediction of motion-removed global efficiency from environment: linear baselines vs random forest, boosting, SVR, kNN, Gaussian process and neural network
import os, time, warnings; warnings.filterwarnings('ignore')
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as CK
print('cpus',os.cpu_count())
CAL=np.column_stack([np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25)])
CALS=np.column_stack([np.sin(2*np.pi*doyS/365.25),np.cos(2*np.pi*doyS/365.25)])
J=-1
MODELS={  # name: (feature set, [candidate estimators])
 'Calendar (sin/cos), linear':('cal',[make_pipeline(StandardScaler(),LinearRegression())]),
 'Ridge, all environment':('env',[make_pipeline(StandardScaler(),Ridge(alpha=a)) for a in (1,10,100,1000)]),
 'PLS, all environment':('env',[make_pipeline(StandardScaler(),PLSRegression(k)) for k in (1,2,3)]),
 'SVR (RBF)':('env',[make_pipeline(StandardScaler(),SVR(C=C,gamma=g,epsilon=0.1)) for C in (0.3,1,3) for g in (0.01,0.05)]),
 'k-nearest neighbours':('env',[make_pipeline(StandardScaler(),KNeighborsRegressor(k,weights='distance')) for k in (5,15,30)]),
 'Random forest':('env',[RandomForestRegressor(300,min_samples_leaf=l,max_features=f,n_jobs=J,random_state=0) for l in (5,15) for f in (0.33,1.0)]),
 'Extra trees':('env',[ExtraTreesRegressor(300,min_samples_leaf=l,max_features=0.5,n_jobs=J,random_state=0) for l in (5,15)]),
 'Gradient boosting':('env',[HistGradientBoostingRegressor(learning_rate=lr,max_depth=d,max_iter=150,min_samples_leaf=10,l2_regularization=1.0,random_state=0) for lr in (0.02,0.05) for d in (2,3)]),
 'Gaussian process (RBF + noise)':('env',[make_pipeline(StandardScaler(),GaussianProcessRegressor(CK(1.0)*RBF(5.0,(0.5,100))+WhiteKernel(1.0),normalize_y=True,random_state=0))]),
 'Neural network (MLP)':('env',[make_pipeline(StandardScaler(),MLPRegressor(h,alpha=a,max_iter=3000,early_stopping=False,random_state=0)) for h in ((16,),(32,16)) for a in (1.0,10.0)]),
}
from sklearn.base import clone
def fitpred(est,Xtr,ytr,Xte):
    e=clone(est); e.fit(Xtr,ytr); return np.ravel(e.predict(Xte))
def cv_predict(cands,X,y,b):
    pred=np.zeros_like(y)
    for o in range(4):
        tr=b!=o; te=b==o
        if len(cands)>1:   # inner leave-one-block-out on the training blocks, pick lowest MSE
            ib=b[tr]; Xt,yt=X[tr],y[tr]; mse=[]
            for est in cands:
                pi=np.zeros(tr.sum())
                for ii in np.unique(ib): pi[ib==ii]=fitpred(est,Xt[ib!=ii],yt[ib!=ii],Xt[ib==ii])
                mse.append(((pi-yt)**2).mean())
            best=cands[int(np.argmin(mse))]
        else: best=cands[0]
        pred[te]=fitpred(best,X[tr],y[tr],X[te])
    return pred
def score(p,y): return np.corrcoef(p,y)[0,1], 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
y=(yres-yres.mean())/yres.std()
feats={'cal':CAL,'env':EK}
shifts=np.linspace(1,len(y)-1,39).astype(int)
res=[]; t0=time.time()
for name,(fs,cands) in MODELS.items():
    X=feats[fs]; p=cv_predict(cands,X,y,blk); r,R2=score(p,y)
    nul=[score(cv_predict(cands,X,np.roll(y,k),blk),np.roll(y,k))[0] for k in shifts]
    res.append(dict(model=name,r=r,R2=R2,shift_p=(1+(np.array(nul)>=r).sum())/(len(shifts)+1)))
    print(f'{name:34s} r={r:.3f} R2={R2:.3f} p={res[-1]["shift_p"]:.3f}  ({time.time()-t0:.0f}s)',flush=True)
pd.DataFrame(res).to_csv('ml_environment_prediction_heldout_years.csv',index=False)

# %% [Python] Finish the nonlinear models: point estimates first, then a 19-shift null for each
slow=['Random forest','Extra trees','Gradient boosting','Gaussian process (RBF + noise)','Neural network (MLP)']
MODELS['Random forest']=('env',[RandomForestRegressor(150,min_samples_leaf=l,max_features=f,n_jobs=J,random_state=0) for l in (5,15) for f in (0.33,1.0)])
MODELS['Extra trees']=('env',[ExtraTreesRegressor(150,min_samples_leaf=l,max_features=0.5,n_jobs=J,random_state=0) for l in (5,15)])
t0=time.time(); est={}
for name in slow:
    fs,c=MODELS[name]; p=cv_predict(c,feats[fs],y,blk); est[name]=(p,)+score(p,y)
    print(f'{name:34s} r={est[name][1]:.3f} R2={est[name][2]:.3f} ({time.time()-t0:.0f}s)',flush=True)
sh19=np.linspace(1,len(y)-1,19).astype(int)
for name in slow:
    fs,c=MODELS[name]
    nul=[score(cv_predict(c,feats[fs],np.roll(y,k),blk),np.roll(y,k))[0] for k in sh19]
    res=[r_ for r_ in res if r_['model']!=name]+[dict(model=name,r=est[name][1],R2=est[name][2],shift_p=(1+(np.array(nul)>=est[name][1]).sum())/20)]
    print(f'{name:34s} shift p={res[-1]["shift_p"]:.3f} ({time.time()-t0:.0f}s)',flush=True)
pd.DataFrame(res).to_csv('ml_environment_prediction_heldout_years.csv',index=False)

# %% [Python] Fix the neural-network setup and run the 39-shift nulls for the nonlinear models
MODELS['Neural network (MLP)']=('env',[make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=h,alpha=a,max_iter=3000,random_state=0)) for h in ((16,),(32,16)) for a in (1.0,10.0)])
t0=time.time()
fs,c=MODELS['Neural network (MLP)']; p=cv_predict(c,feats[fs],y,blk); est['Neural network (MLP)']=(p,)+score(p,y)
print('MLP r=%.3f R2=%.3f (%ds)'%(est['Neural network (MLP)'][1],est['Neural network (MLP)'][2],time.time()-t0),flush=True)
for name in slow:
    fs,c=MODELS[name]
    nul=[score(cv_predict(c,feats[fs],np.roll(y,k),blk),np.roll(y,k))[0] for k in shifts]
    res=[r_ for r_ in res if r_['model']!=name]+[dict(model=name,r=est[name][1],R2=est[name][2],shift_p=(1+(np.array(nul)>=est[name][1]).sum())/(len(shifts)+1))]
    print(f'{name:34s} shift p={res[-1]["shift_p"]:.3f} ({time.time()-t0:.0f}s)',flush=True)
pd.DataFrame(res).to_csv('ml_environment_prediction_heldout_years.csv',index=False)

# %% [Python] Transfer each model trained on all Kirby years to SIMON
yS_=(ySres-ySres.mean())/ySres.std(); featsS={'cal':CALS,'env':ES}; tr=[]
for name,(fs,c) in MODELS.items():
    if len(c)>1:
        mse=[]
        for e in c:
            pi=np.zeros(len(y))
            for ii in range(4): pi[blk==ii]=fitpred(e,feats[fs][blk!=ii],y[blk!=ii],feats[fs][blk==ii])
            mse.append(((pi-y)**2).mean())
        best=c[int(np.argmin(mse))]
    else: best=c[0]
    p=fitpred(best,feats[fs],y,featsS[fs]); r=np.corrcoef(p,yS_)[0,1]
    nul=np.array([np.corrcoef(p,np.roll(yS_,k))[0,1] for k in range(1,len(yS_))])
    tr.append(dict(model=name,r_SIMON=r,shift_p_SIMON=(1+(nul>=r).sum())/len(yS_)))
T=pd.DataFrame(tr); R=pd.DataFrame(res).merge(T,on='model')
order=list(MODELS); R['o']=R.model.map(order.index); R=R.sort_values('o').drop(columns='o')
R.to_csv('ml_environment_prediction_heldout_years.csv',index=False); print(R.round(3).to_string(index=False))

