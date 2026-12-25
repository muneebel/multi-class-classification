import numpy as np, lightgbm as lgb
from sklearn.metrics import f1_score
from experiments_ab import make_focal, softmax, SEED
rs=np.random.RandomState(0); n=20000; K=7
z=rs.randn(n,4)@rs.randn(4,K)+rs.randn(n,K)*0.5
y=z.argmax(1); X=z
Xtr,Xva=X[:16000],X[16000:]; ytr,yva=y[:16000],y[16000:]
for gamma in [1.0,2.0]:
    fobj,fmet=make_focal(gamma,np.ones(K))
    dtr=lgb.Dataset(Xtr,label=ytr); dva=lgb.Dataset(Xva,label=yva,reference=dtr)
    params=dict(num_leaves=31,learning_rate=0.06,num_threads=8,verbose=-1,seed=SEED,num_class=K,objective=fobj)
    b=lgb.train(params,dtr,num_boost_round=800,valid_sets=[dva],feval=fmet,
                callbacks=[lgb.early_stopping(50,verbose=False),lgb.log_evaluation(0)])
    P=softmax(b.predict(Xva)); pred=P.argmax(1)
    print(f"gamma={gamma} best_iter={b.best_iteration} VAL macroF1={f1_score(yva,pred,average='macro'):.4f} acc={(pred==yva).mean():.4f}")
