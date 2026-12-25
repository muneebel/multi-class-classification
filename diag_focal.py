import numpy as np, lightgbm as lgb
from sklearn.metrics import f1_score
from experiments_ab import make_focal, softmax, SEED
rs=np.random.RandomState(0); n=20000; K=7
W=rs.randn(4,K); z=rs.randn(n,4)@W+rs.randn(n,K)*0.3
y=z.argmax(1); X=z
Xtr,Xva=X[:16000],X[16000:]; ytr,yva=y[:16000],y[16000:]

# CE baseline (should learn)
m=lgb.LGBMClassifier(n_estimators=200,num_leaves=31,learning_rate=0.06,num_threads=8,verbose=-1)
m.fit(Xtr,ytr); print("CE baseline acc=%.4f macroF1=%.4f"%((m.predict(Xva)==yva).mean(),f1_score(yva,m.predict(Xva),average="macro")))

# focal, FIXED rounds, flat grad
fobj,fmet=make_focal(2.0,np.ones(K))
dtr=lgb.Dataset(Xtr,label=ytr); dva=lgb.Dataset(Xva,label=yva,reference=dtr)
params=dict(num_leaves=31,learning_rate=0.06,num_threads=8,verbose=-1,seed=SEED,num_class=K,objective=fobj)
for nr in [50,200]:
    b=lgb.train(params,dtr,num_boost_round=nr,valid_sets=[dva],feval=fmet,callbacks=[lgb.log_evaluation(0)])
    P=softmax(b.predict(Xva)); pred=P.argmax(1)
    print(f"focal fixed nr={nr}: acc={(pred==yva).mean():.4f} macroF1={f1_score(yva,pred,average='macro'):.4f}")
    # show focal metric trace
    sc=b.eval_valid(dva) if hasattr(b,"eval_valid") else None
