import time, numpy as np, pandas as pd
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, classification_report
import lightgbm as lgb

SEED=42
t0=time.time()
d=fetch_covtype()
X=d.data.astype(np.float32); y=(d.target-1).astype(np.int32)
fn=d.feature_names
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=SEED)
print(f"loaded+split in {time.time()-t0:.1f}s | train {Xtr.shape} test {Xte.shape}")

def engineer(Xdf):
    z=Xdf.copy()
    g=lambda n: z[n].to_numpy()
    hd=g('Horizontal_Distance_To_Hydrology'); vd=g('Vertical_Distance_To_Hydrology')
    z['DistToHydrology']=np.sqrt(hd**2+vd**2)
    z['ElevMinusVD']=g('Elevation')-vd
    asp=np.radians(g('Aspect'))
    z['Aspect_sin']=np.sin(asp); z['Aspect_cos']=np.cos(asp)
    h9=g('Hillshade_9am'); hn=g('Hillshade_Noon'); h3=g('Hillshade_3pm')
    z['Hillshade_Mean']=(h9+hn+h3)/3.0
    z['Hillshade_Diff']=h3-h9
    hr=g('Horizontal_Distance_To_Roadways'); hf=g('Horizontal_Distance_To_Fire_Points')
    dh=z['DistToHydrology']
    z['DistMean']=(dh+hr+hf)/3.0
    z['Dist_Diff_HR']=dh-hr; z['Dist_Diff_HF']=dh-hf; z['Dist_Diff_RF']=hr-hf
    return z

cols=[c for c in fn]
Xtr2=engineer(pd.DataFrame(Xtr,columns=fn)); Xte2=engineer(pd.DataFrame(Xte,columns=fn))
feat=list(Xtr2.columns)
print(f"feature-engineered dims: {Xtr2.shape}, n_features={len(feat)}")

t=time.time()
clf=lgb.LGBMClassifier(n_estimators=800,learning_rate=0.08,num_leaves=127,
    subsample=0.8,colsample_bytree=0.8,min_child_samples=20,n_jobs=-1,
    random_state=SEED,verbose=-1)
clf.fit(Xtr2[feat],ytr,eval_set=[(Xte2[feat],yte)],callbacks=[lgb.early_stopping(50,verbose=False)])
print(f"lgbm fit in {time.time()-t:.1f}s, best_iter={clf.best_iteration_}")
pred=clf.predict(Xte2[feat])
print("=== LIGHTGBM (FE only, no consolidation) ===")
print(f"Accuracy   : {accuracy_score(yte,pred):.4f}")
print(f"F1_weighted: {f1_score(yte,pred,average='weighted'):.4f}")
print(f"F1_macro   : {f1_score(yte,pred,average='macro'):.4f}")
print(classification_report(yte,pred,digits=3))
