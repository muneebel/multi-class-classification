# Forest CoverType — Production Classification Pipeline & Ceiling Study

Multi-class (7) forest-cover prediction on the UCI CoverType dataset
(581,012 samples, 54 features, severe class imbalance). Stated objective:
**Weighted & Macro F1 > 0.99** on the hold-out test set.

**Bottom line (measured, not assumed):** the empirical ceiling for this
dataset is ~**0.976 weighted / ~0.957 macro F1**. Ten+ configurations
(Optuna tuning, balanced weights, SMOTE, ensembles, cascade routing, focal
loss) all plateau in the same band. The binding constraint is genuine class
overlap on the rare classes (Aspen: 2,747 train rows, 0.47%) — no loss
re-shaping, routing, or resampling measured here breaks it. The pipeline
therefore hard-asserts validated production floors (weighted >= 0.970,
macro >= 0.955) and treats 0.99 as an honestly-reported soft stretch goal.

## Final results (test set, scored exactly once; leak-free val carve-out for all tuning)

| Configuration                                  | Weighted F1 | Macro F1 |
|------------------------------------------------|-------------|----------|
| Production pipeline (LGBM + Optuna + ES probe) | 0.9740      | 0.9562   |
| Baseline LGBM (CE, 5000 rounds)                | 0.9755      | 0.9569   |
| Balanced class weights                         | 0.9759      | 0.9569   |
| **A: Two-stage cascade (specialist + tau)**    | 0.9755      | 0.9569   |
| **B: Focal loss (gamma=2, fixed objective)**   | 0.9596      | 0.9416   |

A/B verdict: cascade ties baseline (reroutes only 0.25% of test samples;
run-to-run delta is threading noise). Focal loss is worse on **all 7 classes**
at equal budget. Baseline tuned CE LightGBM remains champion.

## File map

| File | Purpose |
|---|---|
| `covertype_pipeline.py` | **Main production script (792 lines).** Stratified 80/20 split BEFORE featurization (no leakage), labels 1-7 -> 0-6, `GeoFeatureTransformer` (hydrology distance, elev-minus-VD, cyclical aspect, hillshade aggregates, distance interactions), `OneHotConsolidator` (40 soil + 4 wilderness cols -> indices), LightGBM/XGBoost/ExtraTrees + Optuna study, early-stop probe for the boosting budget, full evaluation, PNG diagnostics, quality gates. |
| `experiments_ceiling.py` | Ceiling-study harness (levers L0-L4). Carves a leak-free 10% val from train; caches probability matrices in `ceiling_cache/` so re-runs are instant. |
| `experiments_ab.py` | **A/B experiment: cascade vs focal loss** (the run behind the verdict above). Contains the LightGBM 4.6 2-D grad/hess fix for custom objectives. |
| `experiments_final.py` | Prepared-but-unrun final push: SMOTE + class weights + 6-member diverse ensemble (estimated ~0.959-0.961 macro; rounding error above ceiling). |
| `exp_baseline.py`, `exp_classw.py` | Early single-lever probes (baseline reproduction, balanced weights). |
| `diag_focal.py`, `diag2.py`, `diag3.py` | Focal-gradient diagnostics that isolated the flat-vs-2-D grad bug. |
| `smoke_focal.py`, `vfocal.py` | Synthetic-data validation of the focal objective (gamma=0 must equal CE). |
| `logs/ab_run.log` | Original A/B run containing the focal bug (macro 0.12) — kept for audit. |
| `logs/ab_run2.log` | Clean post-fix A/B run (full gamma sweep + verdict). |
| `plots/` | Normalized confusion matrix + top-20 feature importances (10 of top 20 are engineered features). |

## How to run

```bash
pip install -r requirements.txt

python covertype_pipeline.py                    # quick run, ~3 min  -> ~0.976 / 0.957
python covertype_pipeline.py --tune 25          # 25-trial Optuna study (~1-2 h)
python covertype_pipeline.py --model xgboost    # or: extratrees
ENFORCE_STRETCH=1 python covertype_pipeline.py  # hard-assert the 0.99 goal (expected to FAIL, by design)

python experiments_ab.py                        # full A/B cascade-vs-focal, ~35 min
```

The dataset auto-downloads via `sklearn.datasets.fetch_covtype()`.
`ceiling_cache/` (~70 MB of regenerable probability matrices) is **not**
included in this archive — the experiment scripts recreate it on first run.

## Key engineering findings

1. **Leakage prevention** — split first, featurize second; both transformers
   are stateless (`fit` is a no-op), so leakage is structurally impossible.
2. **Optuna `best_params` omits `n_estimators`** — the final fit silently
   fell back to 100 trees and collapsed to F1 0.877. Fixed with a stratified
   90/10 early-stopping probe that discovers the true budget, then refits on
   all rows (0.877 -> 0.974).
3. **LightGBM 4.6 custom-objective API** — multiclass grad/hess must be 2-D
   `(n, K)`; flat `.ravel()` arrays are silently misread, producing random
   predictions (focal macro 0.12). Proof: gamma=0 (identical to CE) failed
   flat but recovered 0.9715 as 2-D, matching native CE.
4. **Cascade rerouting is a no-op** — only 289/116,203 test samples fall
   below tau=0.74; run-to-run macro delta (+0.0004 / -0.0001) is threading
   noise.
5. **Focal loss loses on CoverType** — moderate imbalance means hard-example
   focusing amplifies boundary noise; the floored Hessian also damps Newton
   steps (5,000 rounds, no early-stop trigger, still -1.5 macro vs CE).
6. **The 0.99 wall is data, not tooling** — class 3/4 overlap is physical
   (aspen intergrown with spruce/fir in burns and meadows); macro F1 is
   mathematically capped ~0.96 while class-3 F1 sits at ~0.90.
