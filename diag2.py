import numpy as np, lightgbm as lgb
from sklearn.metrics import f1_score
from experiments_ab import make_focal, softmax, SEED
rs=np.random.RandomState(0); n=20000; K=7
z=rs.randn(n,4)@rs.randn(4,K)+rs.randn(n,K)*0.3
y=z.argmax(1); X=z
Xtr,Xva=X[:16000],X[16000:]; ytr,yva=y[:16000],y[16000:]
dtr=lgb.Dataset(Xtr,label=ytr); dva=lgb.Dataset(Xva,label=yva,reference=dtr)
def run(gamma,lr,hess_mode):
    fobj,fmet=make_focal(gamma,np.ones(K))
    if hess_mode=="ce":  # override to true CE hessian 2p(1-p)
        def fobj2(preds,dtrain):
            yy=dtrain.get_label().astype(int)
            P=preds if preds.ndim==2 else preds.reshape(len(yy),-1)
            p=softmax(P); oh=np.zeros_like(p); oh[np.arange(len(yy)),yy]=1
            Kk=len(yy); pt=np.clip(p[np.arange(Kk),yy],1e-15,1)
            M=(1-pt)**(gamma-1)*((1-pt)-gamma*pt*np.log(pt)) if gamma>0 else np.ones_like(pt)
            g=(M[:,None]*(p-oh)).ravel(); h=(2*p*(1-p)+1e-3).ravel()
            return g,h
        use=fobj2
    else: use=fobj
    params=dict(num_leaves=31,learning_rate=lr,num_threads=8,verbose=-1,seed=SEED,num_class=K,objective=use)
    b=lgb.train(params,dtr,num_boost_round=150,valid_sets=[dva],feval=fmet,callbacks=[lgb.log_evaluation(0)])
    P=softmax(b.predict(Xva)); pred=P.argmax(1)
    return (pred==yva).mean(), f1_score(yva,pred,average="macro")
for g in [0.0,2.0]:
    for hm in ["floor","ce"]:
        a,f=run(g,0.06,hm); print(f"gamma={g} hess={hm}: acc={a:.4f} macroF1={f:.4f}")
