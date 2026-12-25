import numpy as np, lightgbm as lgb
from sklearn.metrics import f1_score
from experiments_ab import softmax, SEED
rs=np.random.RandomState(0); n=20000; K=7
z=rs.randn(n,4)@rs.randn(4,K)+rs.randn(n,K)*0.3
y=z.argmax(1); X=z
Xtr,Xva=X[:16000],X[16000:]; ytr,yva=y[:16000],y[16000:]
dtr=lgb.Dataset(Xtr,label=ytr); dva=lgb.Dataset(Xva,label=yva,reference=dtr)
def run(shape,lr):
    def fobj(preds,dtrain):
        yy=dtrain.get_label().astype(int)
        P=preds if preds.ndim==2 else preds.reshape(len(yy),-1)
        p=softmax(P); oh=np.zeros_like(p); oh[np.arange(len(yy)),yy]=1
        g=(p-oh); h=(2*p*(1-p)+1e-3)
        if shape=="flat": return g.ravel(),h.ravel()
        return g,h   # 2d
    params=dict(num_leaves=31,learning_rate=lr,num_threads=8,verbose=-1,seed=SEED,num_class=K,objective=fobj)
    b=lgb.train(params,dtr,num_boost_round=150,valid_sets=[dva],callbacks=[lgb.log_evaluation(0)])
    P=softmax(b.predict(Xva)); pred=P.argmax(1)
    return (pred==yva).mean()
for shape in ["flat","2d"]:
    for lr in [0.06,0.2]:
        print(f"gamma=0(CE) grad={shape} lr={lr}: acc={run(shape,lr):.4f}")
