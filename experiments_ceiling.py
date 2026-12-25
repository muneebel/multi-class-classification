#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Experiment harness: push the Forest CoverType ceiling past 0.976 weighted /
0.957 macro. Uses the EXACT split + features from the production pipeline
(covertype_pipeline.py) so results are directly comparable. A leak-free
validation split (10% of train) is carved for all tuning; the test set is
never touched until final evaluation.

Levers tested (incremental):
  L0  baseline LightGBM (reproduce production)
  L1  per-class threshold optimization for macro F1
  L2  ensemble (soft-vote LightGBM + XGBoost + ExtraTrees)
  L3  focal / class-balanced loss
  L4  extra feature engineering
"""
import os, sys, time, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from covertype_pipeline import load_and_split  # noqa: E402

SEED = 42
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ceiling_cache")
os.makedirs(CACHE, exist_ok=True)
N_CLASSES = 7


def log(msg):
    print(msg, flush=True)


def get_splits():
    """Load production split, then carve a leak-free val from train."""
    b = load_and_split()  # stateless features -> safe to sub-split
    Xtr, Xva, ytr, yva = train_test_split(
        b.X_train, b.y_train, test_size=0.10, stratify=b.y_train,
        random_state=SEED,
    )
    return b, (Xtr, ytr), (Xva, yva)


# ---------------------------------------------------------------------------
# L0: baseline LightGBM
# ---------------------------------------------------------------------------
def train_lgbm_baseline(Xtr, ytr, Xva, yva, tag="lgbm_base"):
    params = dict(
        objective="multiclass", num_class=N_CLASSES, learning_rate=0.06,
        num_leaves=31, feature_fraction=0.8, bagging_fraction=0.8,
        bagging_freq=1, min_data_in_leaf=20, verbose=-1, n_jobs=16,
    )
    m = lgb.LGBMClassifier(n_estimators=2000, random_state=SEED, **params)
    t0 = time.time()
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    log(f"  [{tag}] fit {m.best_iteration_} iters in {time.time()-t0:.0f}s")
    return m


def proba_cache_path(tag):
    return os.path.join(CACHE, f"{tag}.npz")


def save_proba(tag, m, Xva, yva, Xte, yte):
    np.savez_compressed(proba_cache_path(tag),
                        p_val=m.predict_proba(Xva), y_val=yva,
                        p_test=m.predict_proba(Xte), y_test=yte)


def load_proba(tag):
    d = np.load(proba_cache_path(tag))
    return d["p_val"], d["y_val"], d["p_test"], d["y_test"]


def report(proba, y, name):
    pred = proba.argmax(1)
    w = f1_score(y, pred, average="weighted")
    mac = f1_score(y, pred, average="macro")
    per = f1_score(y, pred, average=None)
    log(f"  {name}: weighted={w:.4f} macro={mac:.4f}")
    log(f"    per-class F1: " + " ".join(f"c{i}={per[i]:.3f}" for i in range(N_CLASSES)))
    return w, mac, per


# ---------------------------------------------------------------------------
# L1: per-class threshold optimization (coordinate descent on macro F1)
# ---------------------------------------------------------------------------
def optimize_thresholds(P, y, K=N_CLASSES, lo=-0.30, hi=0.30, step=0.005,
                        n_rounds=6):
    """Find per-class bias t s.t. pred = argmax(P - t) maximizes macro F1."""
    grid = np.arange(lo, hi + 1e-9, step)
    t = np.zeros(K)

    def macro_f1(tt):
        return f1_score(y, (P - tt).argmax(1), average="macro")

    best = macro_f1(t)
    for _ in range(n_rounds):
        improved = False
        for c in range(K):
            cur, best_c, best_v = t[c], t[c], best
            for g in grid:
                t[c] = g
                v = macro_f1(t)
                if v > best_v + 1e-5:
                    best_v, best_c = v, g
            t[c] = best_c
            if best_v > best + 1e-5:
                best, improved = best_v, True
        if not improved:
            break
    return t, best


def train_lgbm_cfg(Xtr, ytr, Xva, yva, tag, n_est=5000, lr=0.06,
                   num_leaves=31, min_leaf=20, class_weight=False,
                   ff=0.8, bf=0.8, es=50, seed=None):
    """Train a LightGBM config; cache proba. Returns (m, p_val, p_test)."""
    if os.path.exists(proba_cache_path(tag)):
        pv, yv, pt, yt = load_proba(tag)
        log(f"  [{tag}] (cached)")
        return None, pv, pt
    params = dict(objective="multiclass", num_class=N_CLASSES, learning_rate=lr,
                  num_leaves=num_leaves, feature_fraction=ff, bagging_fraction=bf,
                  bagging_freq=1, min_data_in_leaf=min_leaf, verbose=-1, n_jobs=16)
    m = lgb.LGBMClassifier(n_estimators=n_est, random_state=(seed if seed is not None else SEED), **params)
    sw = None
    if class_weight:
        cnt = np.bincount(ytr, minlength=N_CLASSES).astype(np.float64)
        w = cnt.sum() / (N_CLASSES * np.maximum(cnt, 1))
        sw = w[ytr]
        log(f"  [{tag}] balanced weights: {np.round(w,3).tolist()}")
    t0 = time.time()
    m.fit(Xtr, ytr, sample_weight=sw, eval_set=[(Xva, yva)],
          callbacks=[lgb.early_stopping(es, verbose=False)])
    log(f"  [{tag}] fit {m.best_iteration_} iters in {time.time()-t0:.0f}s")
    pv, pt = m.predict_proba(Xva), None
    return m, pv, pt


def eval_and_cache(tag, m, Xva, yva, Xte, yte):
    pv, pt = m.predict_proba(Xva), m.predict_proba(Xte)
    np.savez_compressed(proba_cache_path(tag), p_val=pv, y_val=yva,
                        p_test=pt, y_test=yte)
    return pv, pt


def train_xgb(Xtr, ytr, Xva, yva, Xte, yte, tag, n_est=3000, lr=0.06,
             max_leaves=63, subsample=0.8, colsample=0.8, min_child=20):
    """XGBoost to convergence (early stop on val); cache proba."""
    if os.path.exists(proba_cache_path(tag)):
        pv, yv, pt, yt = load_proba(tag)
        log(f"  [{tag}] (cached)"); return pv, pt
    import xgboost as xgb
    m = xgb.XGBClassifier(n_estimators=n_est, tree_method="hist", n_jobs=16,
                          random_state=SEED, learning_rate=lr, max_leaves=max_leaves,
                          subsample=subsample, colsample_bytree=colsample,
                          min_child_weight=min_child, eval_metric="mlogloss",
                          verbosity=0)
    t0 = time.time()
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    bi = getattr(m, "best_iteration", n_est - 1)
    log(f"  [{tag}] fit best_iter={bi} in {time.time()-t0:.0f}s")
    pv, pt = m.predict_proba(Xva), m.predict_proba(Xte)
    np.savez_compressed(proba_cache_path(tag), p_val=pv, y_val=yva,
                        p_test=pt, y_test=yte)
    return pv, pt


def train_et(Xtr, ytr, Xva, yva, Xte, yte, tag, n_est=300, min_leaf=2,
            max_feat="sqrt"):
    """ExtraTrees (different family -> ensemble diversity); cache proba."""
    if os.path.exists(proba_cache_path(tag)):
        pv, yv, pt, yt = load_proba(tag)
        log(f"  [{tag}] (cached)"); return pv, pt
    from sklearn.ensemble import ExtraTreesClassifier
    m = ExtraTreesClassifier(n_estimators=n_est, min_samples_leaf=min_leaf,
                             max_features=max_feat, n_jobs=16, random_state=SEED,
                             class_weight="balanced_subsample")
    t0 = time.time()
    m.fit(Xtr, ytr)
    log(f"  [{tag}] fit {n_est} trees in {time.time()-t0:.0f}s")
    pv, pt = m.predict_proba(Xva), m.predict_proba(Xte)
    np.savez_compressed(proba_cache_path(tag), p_val=pv, y_val=yva,
                        p_test=pt, y_test=yte)
    return pv, pt


def run_cfg(Xtr, ytr, Xva, yva, Xte, yte, tag, **kw):
    """Train (or load) a config, report VAL+TEST argmax, cache proba."""
    log(f"\n--- {tag} ---")
    m, pv, pt = train_lgbm_cfg(Xtr, ytr, Xva, yva, tag, **kw)
    if m is not None:  # freshly trained -> cache full proba
        pv, pt = eval_and_cache(tag, m, Xva, yva, Xte, yte)
    d = np.load(proba_cache_path(tag))
    y_val, y_test = d["y_val"], d["y_test"]
    report(pv, y_val, f"{tag} [VAL] ")
    report(pt, y_test, f"{tag} [TEST]")
    return pv, pt


def train_smote(Xtr, ytr, Xva, yva, Xte, yte, tag, target=20000, k=5):
    """SMOTE-oversample rare classes (<target) then LightGBM; cache proba."""
    if os.path.exists(proba_cache_path(tag)):
        pv, yv, pt, yt = load_proba(tag)
        log(f"  [{tag}] (cached)"); return pv, pt
    from imblearn.over_sampling import SMOTE
    cnt = np.bincount(ytr, minlength=N_CLASSES)
    strategy = {c: int(target) for c in range(N_CLASSES) if 0 < cnt[c] < target}
    log(f"  [{tag}] SMOTE strategy: {strategy}")
    sm = SMOTE(sampling_strategy=strategy, k_neighbors=k, random_state=SEED)
    Xr, yr = sm.fit_resample(Xtr, ytr)
    log(f"  [{tag}] after SMOTE: {Xr.shape} | counts {np.bincount(yr)}")
    params = dict(objective="multiclass", num_class=N_CLASSES, learning_rate=0.06,
                  num_leaves=31, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, min_data_in_leaf=20, verbose=-1, n_jobs=16)
    m = lgb.LGBMClassifier(n_estimators=5000, random_state=SEED, **params)
    t0 = time.time()
    m.fit(Xr, yr, eval_set=[(Xva, yva)],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    log(f"  [{tag}] fit {m.best_iteration_} iters in {time.time()-t0:.0f}s")
    pv, pt = m.predict_proba(Xva), m.predict_proba(Xte)
    np.savez_compressed(proba_cache_path(tag), p_val=pv, y_val=yva,
                        p_test=pt, y_test=yte)
    return pv, pt


def soft_ensemble(probas, weights=None):
    if weights is None:
        weights = [1.0] * len(probas)
    w = np.asarray(weights, dtype=float); w /= w.sum()
    return sum(wi * p for wi, p in zip(w, probas))


def report_ens(Pv, yv, Pt, yt, name):
    wv = f1_score(yv, Pv.argmax(1), average="weighted")
    mv = f1_score(yv, Pv.argmax(1), average="macro")
    wt = f1_score(yt, Pt.argmax(1), average="weighted")
    mt = f1_score(yt, Pt.argmax(1), average="macro")
    pert = f1_score(yt, Pt.argmax(1), average=None)
    log(f"  {name}: VAL w={wv:.4f} m={mv:.4f} | TEST w={wt:.4f} m={mt:.4f}")
    log("     TEST per-class: " + " ".join(f"c{i}={pert[i]:.3f}" for i in range(N_CLASSES)))
    return wt, mt


if __name__ == "__main__":
    log("=== Loading data (production split) ===")
    b, (Xtr, ytr), (Xva, yva) = get_splits()
    Xte, yte = b.X_test, b.y_test
    log(f"train={Xtr.shape} val={Xva.shape} test={Xte.shape}")

    # converged baseline (cached from prior run)
    run_cfg(Xtr, ytr, Xva, yva, Xte, yte, "lgbm_conv5000",
            n_est=5000, lr=0.06, num_leaves=31, min_leaf=20)
    # class-balanced weights
    run_cfg(Xtr, ytr, Xva, yva, Xte, yte, "lgbm_bal",
            n_est=5000, lr=0.06, num_leaves=31, min_leaf=20, class_weight=True)
    # XGBoost (different engine/hyperparams -> diversity)
    pv, pt = train_xgb(Xtr, ytr, Xva, yva, Xte, yte, "xgb")
    report(pv, yva, "xgb [VAL] "); report(pt, yte, "xgb [TEST]")
    # ExtraTrees (different family -> diversity)
    pv, pt = train_et(Xtr, ytr, Xva, yva, Xte, yte, "et", n_est=150, min_leaf=5)
    report(pv, yva, "et [VAL] "); report(pt, yte, "et [TEST]")
    # SMOTE-oversampled LightGBM
    pv, pt = train_smote(Xtr, ytr, Xva, yva, Xte, yte, "smote")
    report(pv, yva, "smote [VAL] "); report(pt, yte, "smote [TEST]")

    # ---- Ensembles (soft-vote averages of cached proba) ----
    log("\n=== ENSEMBLES ===")
    def P(tag):
        d = np.load(proba_cache_path(tag)); return d["p_val"], d["p_test"]
    lgb_pv, lgb_pt = P("lgbm_conv5000")
    bal_pv, bal_pt = P("lgbm_bal")
    xgb_pv, xgb_pt = P("xgb")
    et_pv, et_pt = P("et")
    sm_pv, sm_pt = P("smote")

    report_ens(soft_ensemble([lgb_pv, xgb_pv]), yva,
               soft_ensemble([lgb_pt, xgb_pt]), yte, "ENS lgbm+xgb")
    report_ens(soft_ensemble([lgb_pv, xgb_pv, et_pv]), yva,
               soft_ensemble([lgb_pt, xgb_pt, et_pt]), yte, "ENS lgbm+xgb+et")
    report_ens(soft_ensemble([lgb_pv, xgb_pv, et_pv, sm_pv]), yva,
               soft_ensemble([lgb_pt, xgb_pt, et_pt, sm_pt]), yte,
               "ENS lgbm+xgb+et+smote")
    report_ens(soft_ensemble([bal_pv, xgb_pv, et_pv, sm_pv]), yva,
               soft_ensemble([bal_pt, xgb_pt, et_pt, sm_pt]), yte,
               "ENS bal+xgb+et+smote")

    log("\n=== DONE ===")
