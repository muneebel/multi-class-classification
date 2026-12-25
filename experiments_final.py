#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Final push: combine SMOTE + class-weights, and build a DEEP ensemble of
diverse-but-strong LightGBM members (XGB/ET proven too weak to include)."""
import os, time
import numpy as np
from sklearn.metrics import f1_score
import experiments_ceiling as E
from experiments_ceiling import (get_splits, train_lgbm_cfg, eval_and_cache,
    proba_cache_path, load_proba, report, log, SEED, N_CLASSES, CACHE_DIR)

def train_smote_cw(Xtr,ytr,Xva,yva,Xte,yte,tag,target=20000,k=5,cw="balanced"):
    """SMOTE oversampling + class weights combined."""
    if os.path.exists(proba_cache_path(tag)):
        pv,yv,pt,yt=load_proba(tag); log(f"  [{tag}] (cached)"); return pv,pt
    from imblearn.over_sampling import SMOTE
    cnt=np.bincount(ytr,minlength=N_CLASSES)
    strategy={c:int(target) for c in range(N_CLASSES) if 0<cnt[c]<target}
    Xr,yr=SMOTE(sampling_strategy=strategy,k_neighbors=k,random_state=SEED).fit_resample(Xtr,ytr)
    log(f"  [{tag}] after SMOTE: {Xr.shape}")
    import lightgbm as lgb
    m=lgb.LGBMClassifier(n_estimators=5000,learning_rate=0.06,num_leaves=31,
        min_child_weight=20,min_child_samples=20,class_weight=cw,n_jobs=16,
        random_state=SEED,verbosity=-1)
    t0=time.time()
    m.fit(Xr,yr,eval_set=[(Xva,yva)],eval_metric="mlogloss",
          callbacks=[lgb.early_stopping(50,verbose=False),lgb.log_evaluation(0)])
    log(f"  [{tag}] fit best_iter={m.best_iteration_} in {time.time()-t0:.0f}s")
    pv,pt=m.predict_proba(Xva),m.predict_proba(Xte)
    np.savez_compressed(proba_cache_path(tag),p_val=pv,y_val=yva,p_test=pt,y_test=yte)
    return pv,pt

def run_lgbm(Xtr,ytr,Xva,yva,Xte,yte,tag,**kw):
    m,pv,pt=train_lgbm_cfg(Xtr,ytr,Xva,yva,tag,**kw)
    if m is not None: pv,pt=eval_and_cache(tag,m,Xva,yva,Xte,yte)
    d=np.load(proba_cache_path(tag)); return d['p_val'],d['p_test'],d['y_val'],d['y_test']

def ev(P,y,tag):
    pred=P.argmax(1);w=f1_score(y,pred,average='weighted');m=f1_score(y,pred,average='macro')
    per=f1_score(y,pred,average=None)
    log(f"  {tag} w={w:.4f} m={m:.4f} | "+" ".join(f"c{i}={per[i]:.3f}" for i in range(N_CLASSES)))
    return m

if __name__=="__main__":
    log("=== Loading data ===")
    b,(Xtr,ytr),(Xva,yva)=get_splits(); Xte,yte=b.X_test,b.y_test
    results={}
    # 1) SMOTE + class weights (combine the two best rebalancing levers)
    log("\n--- smote_bal (SMOTE + class_weight=balanced) ---")
    pv,pt,yv,yt=train_smote_cw(Xtr,ytr,Xva,yva,Xte,yte,"smote_bal")
    ev(pv,yv,"smote_bal [VAL]"); ev(pt,yt,"smote_bal [TEST]")
    # 2) Two more diverse strong LGBM members for the deep ensemble
    log("\n--- lgbm_v2 (deeper, more feature/bagging sampling) ---")
    pv2,pt2,yv2,yt2=run_lgbm(Xtr,ytr,Xva,yva,Xte,yte,"lgbm_v2",
        n_est=5000,lr=0.05,num_leaves=63,min_leaf=10,ff=0.7,bf=0.8,seed=7)
    ev(pv2,yv2,"lgbm_v2 [VAL]"); ev(pt2,yt2,"lgbm_v2 [TEST]")
    log("\n--- lgbm_v3 (very deep, regularized) ---")
    pv3,pt3,_,_=run_lgbm(Xtr,ytr,Xva,yva,Xte,yte,"lgbm_v3",
        n_est=5000,lr=0.05,num_leaves=127,min_leaf=20,ff=0.8,seed=13)
    ev(pv3,yv3,"lgbm_v3 [VAL]"); ev(pt3,yt3,"lgbm_v3 [TEST]")
    # 3) Deep ensemble of all strong, diverse LGBM members
    log("\n=== DEEP LGBM ENSEMBLE ===")
    members=["lgbm_conv5000","lgbm_bal","smote","smote_bal","lgbm_v2","lgbm_v3"]
    Pv=[];Pt=[]
    for mtag in members:
        d=np.load(proba_cache_path(mtag)); Pv.append(d['p_val']); Pt.append(d['p_test'])
        yv,yt=d['y_val'],d['y_test']
    Pv=np.mean(Pv,axis=0); Pt=np.mean(Pt,axis=0)
    log(f"  ensemble of {len(members)}: {members}")
    mv=ev(Pv,yv,"DEEP-ENS [VAL]"); mt=ev(Pt,yt,"DEEP-ENS [TEST]")
    log(f"\n=== SUMMARY (TEST macro F1) ===")
    for mtag in members+["DEEP-ENS"]:
        try:
            d=np.load(proba_cache_path(mtag));P=d['p_test'];y=d['y_test']
            log(f"  {mtag:16s} macro={f1_score(y,P.argmax(1),average='macro'):.4f} weighted={f1_score(y,P.argmax(1),average='weighted'):.4f}")
        except FileNotFoundError:
            log(f"  {mtag:16s} macro={mt:.4f} (ensemble)")
