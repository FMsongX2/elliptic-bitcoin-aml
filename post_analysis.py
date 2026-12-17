"""최종 모델을 바꾸지 않는 사후 분석 (보고서 5장, 6장의 추가 분석).

모델과 설정은 모두 time step 1~34에서 이미 정해진 것을 그대로 쓴다. 이 script의 결과로 feature, 모델,
hyperparameter, threshold를 바꾸지 않는다.

  verify     ensemble_model.py가 notebook과 같은 예측을 내는지 확인 (다르면 멈춘다)
  topk       최종 ensemble의 precision@k, confusion matrix, precision-recall curve
  ablation   feature 묶음(57, 149) × 모델(LightGBM, scorecard, ensemble)의 CV PR-AUC와 test PR-AUC
  f1_same    feature 165개와 57개 LightGBM의 test F1. threshold는 ensemble과 같은 방식으로 정한다
  retrain    time step마다 다시 학습한 최종 ensemble (label이 1 step, 2 step 늦게 오는 경우)
  bootstrap  test time step을 단위로 다시 뽑은 PR-AUC 차이의 95% 신뢰구간
  lr_clip    logistic regression 입력을 ±10으로 잘랐을 때
  rf_sqrt    random forest의 분할 후보를 √57개로 줄였을 때
  precision  입력을 float64와 float32로 주었을 때의 차이
  stability  안정성 점검의 두 무리 사이 빈 구간

최종 모델은 results/blend_extras_summary.json의 CV PR-AUC로 정한다. tuning으로 오른 폭이 0.01 이상이면
tuning 후 설정, 미만이면 tuning 전 설정이다.

실행: python post_analysis.py   (run_setting_b_all.ipynb 다음)
결과: results/post_analysis.json, results/post_*.csv
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import ensemble_model as em
from common import FEATURE_SETS, feature_cols
from ensemble_model import (BUCKETS, FOLD_CUTS, LGBM_CW, RAW, RES, STABLE, STEP, Y, blend_cv, dev, fit_blend, lgbm,
                            make_scorecard, oof, oof_threshold, run_cv, score, test, train_all, tune_threshold, tuned_config)

OUT = {}
PERIODS = [("35~49", 35, 49), ("35~42", 35, 42), ("43~49", 43, 49)]
y, step = test["y"].values, test["time_step"].values
ytr = train_all["y"].values
CV_KEYS = [f"PR-AUC h{lo}~{hi}" for lo, hi in BUCKETS] + ["PR-AUC 평균"]

summary = json.loads((RES / "blend_extras_summary.json").read_text(encoding="utf-8"))
cv_before, cv_after = summary["base_blend_cv"]["PR-AUC 평균"], summary["tuning"]["best_both_cv"]["PR-AUC 평균"]
FINAL = "tuned" if cv_after - cv_before >= 0.01 else "base"
CONFIGS = {"base": (make_scorecard, LGBM_CW), "tuned": tuned_config()}
OUT["final_model"] = {"choice": FINAL, "cv_before": cv_before, "cv_after": cv_after, "gain": cv_after - cv_before, "rule": 0.01}
print("최종 모델:", FINAL, f"(CV {cv_before:.4f} → {cv_after:.4f}, 차이 {cv_after - cv_before:+.4f})")


def mask(lo, hi):
    return (step >= lo) & (step <= hi)


def save_csv(rows, name):
    d = pd.DataFrame(rows)
    d.to_csv(RES / name, index=False, encoding="utf-8-sig")
    print(f"\n== {name}\n{d.to_string(index=False)}")
    return d


# ---------------------------------------------------------------- 예측과 확인
preds, cv, thr = {}, {}, {}
for name, (sc, lg) in CONFIGS.items():
    cv[name] = blend_cv(sc, lg, STABLE)
    thr[name] = oof_threshold(cv[name][0])
    preds[name] = fit_blend(train_all, STABLE, sc, lg)(test)

nb = pd.read_csv(RES / "blend_tuned_test.csv", encoding="utf-8-sig")
checks = {"cv_before": (score(cv["base"][0])["PR-AUC 평균"], cv_before),
          "cv_after": (score(cv["tuned"][0])["PR-AUC 평균"], cv_after)}
for name, i in [("base", 0), ("tuned", 3)]:
    checks[f"test_{name}"] = (ap(y, preds[name][0]), nb.loc[i, "PR-AUC"])
    checks[f"threshold_{name}"] = (thr[name], nb.loc[i, "임계값"])
for k, (here, there) in checks.items():
    print(f"확인 {k}: module {here:.6f} / notebook {there:.6f}")
    if abs(here - there) > 6e-4:
        raise SystemExit(f"notebook과 다르다: {k}")
OUT["verify"] = {k: {"module": float(a), "notebook": float(b)} for k, (a, b) in checks.items()}
p_final, thr_final = preds[FINAL][0], thr[FINAL]

# ---------------------------------------------------------------- topk
rows, curves = [], []
for name, lo, hi in PERIODS:
    m = mask(lo, hi)
    yy, pp = y[m], p_final[m]
    order = np.argsort(-pp, kind="stable")
    for k in (50, 100, 200, 500, 1000):
        hit = int(yy[order[:k]].sum())
        rows.append({"period": name, "k": k, "hits": hit, "precision": hit / k, "recall": hit / int(yy.sum()),
                     "base_rate": float(yy.mean())})
    pr, rc, _ = precision_recall_curve(yy, pp)
    keep = np.unique(np.r_[np.linspace(0, len(pr) - 1, 600).astype(int), len(pr) - np.arange(1, min(200, len(pr)) + 1)])
    curves.append(pd.DataFrame({"period": name, "recall": rc[keep], "precision": pr[keep], "base_rate": yy.mean()}))
save_csv(rows, "post_precision_at_k.csv")
pd.concat(curves).to_csv(RES / "post_pr_curve.csv", index=False, encoding="utf-8-sig")
rows = []
for name, lo, hi in PERIODS:
    m = mask(lo, hi)
    hat = p_final[m] >= thr_final
    rows.append({"period": name, "threshold": thr_final, "TP": int((hat & (y[m] == 1)).sum()), "FP": int((hat & (y[m] == 0)).sum()),
                 "FN": int((~hat & (y[m] == 1)).sum()), "TN": int((~hat & (y[m] == 0)).sum())})
save_csv(rows, "post_confusion.csv")

# ---------------------------------------------------------------- 오류 유형 (최종 모델 기준, 그림 17)
n_in, n_out = test["cnt_n_in"].values, test["cnt_n_out"].values
shape = np.select([(n_in == 1) & (n_out == 1), (n_in == 1) & (n_out == 2)], ["1in1out", "1in2out"], "other")
rows = []
for name in CONFIGS:
    hat = preds[name][0] >= thr[name]
    for pname, lo, hi in PERIODS[1:]:
        for s in ("1in1out", "1in2out", "other"):
            m = mask(lo, hi) & (shape == s)
            rows.append({"model": name, "period": pname, "shape": s, "TP": int((hat & (y == 1) & m).sum()),
                         "FN": int((~hat & (y == 1) & m).sum()), "FP": int((hat & (y == 0) & m).sum()),
                         "FN_2in_le2out": int((~hat & (y == 1) & m & (n_in >= 2) & (n_out <= 2)).sum())})
save_csv(rows, "post_errors_by_shape.csv")

# ---------------------------------------------------------------- ablation
sc, lg = CONFIGS[FINAL]
reg = lgbm(n_estimators=200, learning_rate=0.05, num_leaves=8, min_child_samples=100, reg_lambda=5.0)
# 6.1~6.3절의 test 값은 float64 입력으로 냈다(x1_feature_scope.py, fe_experiment.py). 보고서 값과 비교하는 행은 그대로 따른다
p_reg = [reg(s).fit(train_all[RAW], ytr).predict_proba(test[RAW])[:, 1] for s in (0, 1, 2)]
s = score(run_cv(reg, RAW))
rows = [{"features": 57, "model": "regularized LightGBM (6.3)", **{k: s[k] for k in CV_KEYS}, "test": float(np.mean([ap(y, p) for p in p_reg]))}]
single = {}
for cols in (RAW, STABLE):
    (e, a, b) = blend_cv(sc, lg, cols)
    pe, pa, pb = fit_blend(train_all, cols, sc, lg)(test)
    single[len(cols)] = {"ensemble": pe, "scorecard": pa, "LightGBM": pb}
    for model, c, p in [("LightGBM", b, pb), ("scorecard", a, pa), ("ensemble", e, pe)]:
        s = score(c)
        rows.append({"features": len(cols), "model": model, **{k: s[k] for k in CV_KEYS}, "test": ap(y, p)})
save_csv(rows, "post_ablation.csv")

# ---------------------------------------------------------------- f1_same: 165개와 57개에 같은 threshold 방식
full = em.df_all[em.is_lab].reset_index(drop=True)
assert (full["txId"].values == em.lab["txId"].values).all()
rows = []
for fs in ("all", "time"):
    cols = feature_cols(full, fs)
    tr, te = full["time_step"].values <= 34, full["time_step"].values >= 35
    em.dev = pd.concat([full.loc[tr, ["time_step"] + cols]]).reset_index(drop=True)
    o = oof(run_cv(em.LGBM_DEFAULT, cols))
    m = np.isfinite(o)
    t = tune_threshold(Y[m], o[m])
    X = full[cols].to_numpy(np.float64)
    ps = [em.LGBM_DEFAULT(s).fit(X[tr], ytr).predict_proba(X[te])[:, 1] for s in (0, 1, 2)]
    mean = np.mean(ps, axis=0)
    rows.append({"features": len(cols), "threshold": t, "F1": f1_score(y, mean >= t), "precision": precision_score(y, mean >= t),
                 "recall": recall_score(y, mean >= t), "F1_seed_mean": np.mean([f1_score(y, p >= t) for p in ps]),
                 "F1_at_0.5_seed_mean": np.mean([f1_score(y, p >= 0.5) for p in ps]),
                 "PR_AUC_seed_mean": np.mean([ap(y, p) for p in ps])})
em.dev = dev
save_csv(rows, "post_f1_same_rule.csv")

# ---------------------------------------------------------------- retrain
lab = em.lab
rows = []
for t in range(35, 50):
    te = lab[lab["time_step"] == t]
    r = {"test_step": t, "n_illicit": int(te["y"].sum()), "static": ap(te["y"], p_final[step == t])}
    for lag in (1, 2):
        r[f"retrain_lag{lag}"] = ap(te["y"], fit_blend(lab[lab["time_step"] <= t - lag], STABLE, sc, lg)(te)[0])
    rows.append(r)
d = save_csv(rows, "post_retrain.csv").set_index("test_step")
OUT["retrain"] = {p: d.loc[lo:hi, ["static", "retrain_lag1", "retrain_lag2"]].mean().to_dict() for p, lo, hi in PERIODS}
print(json.dumps(OUT["retrain"], indent=1))

# ---------------------------------------------------------------- bootstrap
rng = np.random.default_rng(0)
by_step = {t: np.flatnonzero(step == t) for t in range(35, 50)}
draws = [np.concatenate([by_step[t] for t in rng.choice(np.arange(35, 50), 15)]) for _ in range(1000)]
single_ap = lambda p: (lambda idx: ap(y[idx], p[idx]))
reg_ap = lambda idx: float(np.mean([ap(y[idx], p[idx]) for p in p_reg]))
pairs = [("final ensemble - regularized LightGBM(57)", single_ap(p_final), reg_ap),
         ("tuned ensemble - base ensemble", single_ap(preds["tuned"][0]), single_ap(preds["base"][0])),
         ("final ensemble - LightGBM(149)", single_ap(p_final), single_ap(single[149]["LightGBM"]))]
everything, rows = np.arange(len(y)), []
for name, f, g in pairs:
    diff = np.array([f(i) - g(i) for i in draws])
    lo, hi = np.percentile(diff, [2.5, 97.5])
    rows.append({"pair": name, "diff": f(everything) - g(everything), "ci_low": lo, "ci_high": hi, "share_positive": (diff > 0).mean()})
save_csv(rows, "post_bootstrap.csv")

# ---------------------------------------------------------------- lr_clip, rf_sqrt
lr = lambda clip: make_pipeline(StandardScaler(), *([FunctionTransformer(np.clip, kw_args={"a_min": -10, "a_max": 10})] if clip else []),
                                LogisticRegression(max_iter=2000))
X57, T57 = train_all[FEATURE_SETS["time"]], test[FEATURE_SETS["time"]]
OUT["lr"] = {("clip10" if c else "as_reported"): ap(y, lr(c).fit(X57, ytr).predict_proba(T57)[:, 1]) for c in (False, True)}
rf = [ap(y, RandomForestClassifier(n_estimators=500, max_features="sqrt", n_jobs=8, random_state=s).fit(X57, ytr).predict_proba(T57)[:, 1])
      for s in (0, 1, 2)]
OUT["rf_sqrt"] = {"pr_auc": rf, "mean": float(np.mean(rf))}
# 위 두 설명이 1~34 안에서도 성립하는지 CV로 본다. 선택에는 쓰지 않는다
make_rf = lambda k: (lambda s: RandomForestClassifier(n_estimators=500, max_features=k, n_jobs=4, random_state=s))
OUT["cv_57"] = {"lr": score(run_cv(lambda s: lr(False), RAW, seeds=(0,)))["PR-AUC 평균"],
                "lr_clip10": score(run_cv(lambda s: lr(True), RAW, seeds=(0,)))["PR-AUC 평균"],
                "rf_50": score(run_cv(make_rf(50), RAW))["PR-AUC 평균"], "rf_sqrt": score(run_cv(make_rf("sqrt"), RAW))["PR-AUC 평균"]}

# ---------------------------------------------------------------- 입력의 부동소수점 정밀도만 바꿨을 때 (1장)
OUT["input_precision"] = {
    name: {dt: float(np.mean([ap(y, make(s).fit(train_all[RAW].to_numpy(dt), ytr).predict_proba(test[RAW].to_numpy(dt))[:, 1]) for s in (0, 1, 2)]))
           for dt in ("float64", "float32")} for name, make in [("default", em.LGBM_DEFAULT), ("regularized", reg)]}
z = np.abs(StandardScaler().fit(X57).transform(X57))
OUT["abs_z_over_10"] = {"share_of_rows": float((z > 10).any(axis=1).mean()), "max": float(z.max())}

# ---------------------------------------------------------------- 6.4절의 "leaf 수를 바꿔도 CV가 같다" (CV만, 선택에는 쓰지 않는다)
OUT["leaf_sensitivity_cv"] = {n: score(run_cv(lgbm(n_estimators=300, learning_rate=0.03, num_leaves=n, min_child_samples=40, reg_lambda=5.0,
                                                   class_weight="balanced"), STABLE))["PR-AUC 평균"] for n in (7, 15, 31)}

# ---------------------------------------------------------------- stability: 후보 174개(relp_ 제외)의 빈 구간
s = em.stab[~em.stab["피처"].str.startswith("relp_")].rename(columns={"추세 |ρ|": "rho", "η²": "eta2", "시점에 따라 변함": "drop"})
kept, gone = s[~s["drop"]], s[s["drop"]]
by_rho = gone[gone["rho"] > em.TREND_MAX]
OUT["stability"] = {"candidates": len(s), "dropped": len(gone), "kept_max_rho": kept["rho"].max(), "kept_max_eta2": kept["eta2"].max(),
                    "dropped_by_rho_min_rho": by_rho["rho"].min(),
                    "dropped_only_by_eta2": gone[gone["rho"] <= em.TREND_MAX].set_index("피처")[["rho", "eta2"]].to_dict("index")}
(RES / "post_analysis.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(json.dumps(OUT, ensure_ascii=False, indent=1, default=float))
