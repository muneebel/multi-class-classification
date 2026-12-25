#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
A/B experiment: which pushes the CoverType ceiling harder?

  Approach A = TWO-STAGE CASCADE
      converged LightGBM base -> balanced SPECIALIST reclassifier trained only
      on the minority/confusable classes -> confidence-gated routing.
      Threshold tau tuned on VAL.

  Approach B = COST-SENSITIVE FOCAL LOSS
      custom LightGBM objective: FL = -alpha_t (1-p_t)^gamma log(p_t)
      class-balanced alpha + gamma focusing on hard rare-boundary examples.
      gamma tuned on VAL. Exact focal gradient; safe positive Hessian approx.

Both reuse the SAME production split and SAME strong LightGBM base, so the
comparison isolates the technique. Hyper-params (tau, gamma) are selected on
the leak-free VALIDATION split; TEST is scored exactly once, at the end.
"""
import os, time
import numpy as np
import lightgbm as lgb
from sklearn.metrics import f1_score
import experiments_ceiling as E
from experiments_ceiling import (get_splits, log, proba_cache_path,
                                 N_CLASSES, SEED)

EPS = 1e-12
HARD_COUNT_THRESH = 30000


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def perclass(y, pred):
    return f1_score(y, pred, average=None)


def fmt(name, w, m, per):
    return f"  {name:26s} w={w:.4f} m={m:.4f} | " + " ".join(
        f"c{i}={per[i]:.3f}" for i in range(N_CLASSES))


def ev_line(name, P, y):
    pred = P.argmax(1)
    w = f1_score(y, pred, average="weighted"); m = f1_score(y, pred, average="macro")
    log(fmt(name, w, m, perclass(y, pred)))
    return w, m


# ======================= Approach B : focal loss =======================
def make_focal(gamma, alpha):
    alpha = np.asarray(alpha, dtype=np.float64)

    def focal_obj(preds, dtrain):
        y = dtrain.get_label().astype(int)
        P = preds if preds.ndim == 2 else preds.reshape(len(y), -1)
        p = softmax(P)
        pt = np.clip(p[np.arange(len(y)), y], EPS, 1.0)
        a_t = alpha[y]
        bracket = (1.0 - pt) - gamma * pt * np.log(pt)
        w = np.clip(a_t * (1.0 - pt) ** (gamma - 1.0) * bracket, 0.0, None)
        onehot = np.zeros_like(p); onehot[np.arange(len(y)), y] = 1.0
        grad = w[:, None] * (p - onehot)   # 2-D (n,K): LGBM 4.6 multiclass needs 2-D grad/hess (flat is misread)
        hess = 2.0 * p * (1.0 - p) + 0.5    # floored, non-vanishing -> bounded Newton steps
        return grad, hess

    def focal_metric(preds, dtrain):
        y = dtrain.get_label().astype(int)
        P = preds if preds.ndim == 2 else preds.reshape(len(y), -1)
        p = softmax(P)
        pt = np.clip(p[np.arange(len(y)), y], EPS, 1.0)
        loss = -np.mean(alpha[y] * (1.0 - pt) ** gamma * np.log(pt))
        return "focal", loss, False

    return focal_obj, focal_metric


def train_focal(Xtr, ytr, Xva, yva, Xte, gamma, tag, n_round=5000):
    cache = proba_cache_path(tag + ".focal")
    cnt = np.bincount(ytr, minlength=N_CLASSES).astype(np.float64)
    # uniform alpha: focal's hard-sample focusing already up-weights rare-class
    # samples; extreme balanced weights (up to 30x) destabilize the Newton step.
    alpha = np.ones(N_CLASSES)
    if os.path.exists(cache + ".val.npy"):
        log(f"  [{tag}] gamma={gamma} (cached)")
        return np.load(cache + ".val.npy"), np.load(cache + ".test.npy")
    fobj, fmet = make_focal(gamma, alpha)
    dtrain = lgb.Dataset(Xtr, label=ytr, free_raw_data=False)
    dval = lgb.Dataset(Xva, label=yva, reference=dtrain, free_raw_data=False)
    params = dict(num_leaves=31, learning_rate=0.06, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, min_data_in_leaf=20,
                  num_threads=16, verbose=-1, seed=SEED, num_class=N_CLASSES,
                  objective=fobj)
    t0 = time.time()
    booster = lgb.train(params, dtrain, num_boost_round=n_round, valid_sets=[dval],
                        feval=fmet,
                        callbacks=[lgb.early_stopping(50, verbose=False),
                                   lgb.log_evaluation(0)])
    log(f"  [{tag}] gamma={gamma} best_iter={booster.best_iteration} "
        f"in {time.time()-t0:.0f}s")
    Pv = softmax(booster.predict(Xva)); Pt = softmax(booster.predict(Xte))
    np.save(cache + ".val.npy", Pv); np.save(cache + ".test.npy", Pt)
    return Pv, Pt


# ======================= Approach A : cascade =======================
def train_specialist(Xtr, ytr, Xva, yva, Xte, hard, tag):
    hard = np.array(sorted(hard)); loc = {c: i for i, c in enumerate(hard)}
    K = len(hard)
    mtr = np.isin(ytr, hard); mva = np.isin(yva, hard)
    ys = np.array([loc[y] for y in ytr[mtr]])
    yvs = np.array([loc[y] for y in yva[mva]])
    params = dict(objective="multiclass", num_class=K, learning_rate=0.06,
                  num_leaves=31, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, min_data_in_leaf=20, verbose=-1, n_jobs=16,
                  class_weight="balanced")
    m = lgb.LGBMClassifier(n_estimators=5000, random_state=SEED, **params)
    t0 = time.time()
    m.fit(Xtr[mtr], ys, eval_set=[(Xva[mva], yvs)],
          callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
    log(f"  [{tag}] specialist classes={sorted(hard.tolist())} (n={int(mtr.sum())}) "
        f"best_iter={m.best_iteration_} in {time.time()-t0:.0f}s")

    def to_global(P_local):
        Pg = np.zeros((P_local.shape[0], N_CLASSES)); Pg[:, hard] = P_local
        return Pg
    return to_global(m.predict_proba(Xva)), to_global(m.predict_proba(Xte))


def cascade_route(P_base, P_spec, y, hard_set, taus):
    base_pred = P_base.argmax(1); base_max = P_base.max(1)
    in_hard = np.isin(base_pred, hard_set); spec_pred = P_spec.argmax(1)
    best = (-1.0, None, 0)
    for tau in taus:
        pred = base_pred.copy()
        route = (base_max < tau) & in_hard
        pred[route] = spec_pred[route]
        mac = f1_score(y, pred, average="macro")
        if mac > best[0]:
            best = (mac, tau, int(route.sum()))
    return best


if __name__ == "__main__":
    log("=== Loading production split ===")
    b, (Xtr, ytr), (Xva, yva) = get_splits()
    Xte, yte = b.X_test, b.y_test
    log(f"train={Xtr.shape} val={Xva.shape} test={Xte.shape}")
    cnt = np.bincount(ytr, minlength=N_CLASSES)
    hard = np.where(cnt < HARD_COUNT_THRESH)[0]
    log(f"train counts: {cnt.tolist()}")
    log(f"HARD/minority (<{HARD_COUNT_THRESH} rows): {hard.tolist()}")

    d = np.load(proba_cache_path("lgbm_conv5000"))
    P_base_val, P_base_test = d["p_val"], d["p_test"]
    log("\n--- BASELINE lgbm_conv5000 ---")
    w0v, m0v = ev_line("baseline [VAL]", P_base_val, yva)
    base_pred_te = P_base_test.argmax(1)
    w0 = f1_score(yte, base_pred_te, average="weighted")
    m0 = f1_score(yte, base_pred_te, average="macro")
    log(fmt("baseline [TEST]", w0, m0, perclass(yte, base_pred_te)))

    # ===== Approach A =====
    log("\n================= APPROACH A : TWO-STAGE CASCADE =================")
    Ps_val, Ps_test = train_specialist(Xtr, ytr, Xva, yva, Xte, hard, "specialist")
    taus = np.round(np.arange(0.30, 0.96, 0.01), 2)
    mac_val, best_tau, n_route_val = cascade_route(P_base_val, Ps_val, yva, hard, taus)
    log(f"  best tau (VAL-optimal) = {best_tau}  (val macro={mac_val:.4f}, "
        f"rerouted {n_route_val}/{len(yva)} val)")
    base_max = P_base_test.max(1)
    route_te = (base_max < best_tau) & np.isin(base_pred_te, hard)
    pred_te = base_pred_te.copy(); pred_te[route_te] = Ps_test.argmax(1)[route_te]
    log(f"  cascade rerouted {int(route_te.sum())}/{len(yte)} TEST samples")
    wA = f1_score(yte, pred_te, average="weighted"); mA = f1_score(yte, pred_te, average="macro")
    log(fmt("CASCADE [TEST]", wA, mA, perclass(yte, pred_te)))

    # ===== Approach B =====
    log("\n================= APPROACH B : COST-SENSITIVE FOCAL LOSS =================")
    best_g, best_gmac, best_gP = None, -1.0, None
    for gamma in [1.0, 2.0, 4.0]:
        Pv, Pt = train_focal(Xtr, ytr, Xva, yva, Xte, gamma, f"focal_g{gamma}")
        gmac = f1_score(yva, Pv.argmax(1), average="macro")
        log(f"  focal gamma={gamma}: VAL macro={gmac:.4f}")
        if gmac > best_gmac:
            best_g, best_gmac, best_gP = gamma, gmac, (Pv, Pt)
    Pv, Pt = best_gP
    log(f"  --> selected gamma={best_g} (VAL macro={best_gmac:.4f})")
    ev_line(f"focal g={best_g} [VAL]", Pv, yva)
    wB = f1_score(yte, Pt.argmax(1), average="weighted"); mB = f1_score(yte, Pt.argmax(1), average="macro")
    log(fmt("FOCAL [TEST]", wB, mB, perclass(yte, Pt.argmax(1))))

    # ===== Verdict =====
    log("\n================= VERDICT (TEST) =================")
    log(f"  {'baseline':20s} weighted={w0:.4f}  macro={m0:.4f}")
    log(f"  {'A: cascade':20s} weighted={wA:.4f}  macro={mA:.4f}   dMacro={mA-m0:+.4f}")
    log(f"  {'B: focal loss':20s} weighted={wB:.4f}  macro={mB:.4f}   dMacro={mB-m0:+.4f}")
    winner = "A (cascade)" if mA > mB else ("B (focal)" if mB > mA else "tie")
    log(f"\n  >>> WINNER by macro F1: {winner}")
    log(f"  >>> beats baseline?  cascade:{'YES' if mA>m0 else 'NO'}   focal:{'YES' if mB>m0 else 'NO'}")
    log("=== DONE ===")
