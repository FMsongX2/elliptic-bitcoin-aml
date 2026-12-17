"""최종 보고서에 쓰는 수치 가운데 다른 결과 CSV에 없는 값을 계산한다 (설정 B, 거래 시점 feature 57개).

1) 구간별 거래 수와 불법 비율
2) "입력 1개·출력 1개" 거래의 기간별 불법 비율, 불법 거래 중 이 모양의 비율
3) 결정 트리 깊이 1~8의 test F1 (fe_experiment.py와 같은 절차: 1~30 학습 → 31~34에서 임계값,
   같은 깊이로 1~34 재학습 → 35~49 평가)
4) LightGBM 기본 설정의 학습 구간 F1 (1~34 학습, 같은 1~34를 임계값 0.5로 예측)
5) feature 57개가 time step과 함께 움직이는 정도 (1~34의 전체 거래, label은 쓰지 않는다)
   trend = feature 값과 time step의 Spearman 상관 절댓값, eta2 = time step 사이 분산 / 전체 분산
6) time step별 feature 중앙값과 전체 거래 수, PCA 첫 두 축의 설명 분산 비율

7) feature 값을 10개 분위수 구간으로 나눴을 때, 불법 비율이 가운데 구간에서 가장 높거나 낮은 feature의 수 (1~34)

실행: python report_checks.py
결과: results/report_checks.json
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import (BASE, DARK_MARKET_STEP, TEST_STEPS, TRAIN_STEPS, VAL_STEPS, feature_cols,
                    load_dataset, split, tune_threshold, z_to_count)
from x1_feature_scope import make_model

warnings.filterwarnings("ignore", category=UserWarning)


def split_stats(df):
    rows = {}
    for name, steps in [("train_1_30", TRAIN_STEPS), ("val_31_34", VAL_STEPS), ("test_35_49", TEST_STEPS),
                        ("test_35_42", range(min(TEST_STEPS), DARK_MARKET_STEP)),
                        ("test_43_49", range(DARK_MARKET_STEP, max(TEST_STEPS) + 1))]:
        d = df[df["time_step"].isin(steps)]
        rows[name] = {"labeled": len(d), "illicit": int(d["y"].sum()), "illicit_ratio": round(d["y"].mean(), 4)}
    return rows


def one_in_one_out(df_all, df):
    n_in = pd.Series(z_to_count(df_all["local_3"].values), index=df_all["txId"].values)
    n_out = pd.Series(z_to_count(df_all["local_4"].values), index=df_all["txId"].values)
    flag = ((n_in == 1) & (n_out == 1)).loc[df["txId"]].values
    rows = {}
    for name, lo, hi in [("1_30", 1, 30), ("31_34", 31, 34), ("1_34", 1, 34), ("35_42", 35, 42), ("43_49", 43, 49)]:
        m = df["time_step"].between(lo, hi).values
        y = df["y"].values[m]
        f = flag[m]
        rows[name] = {"n_1in1out": int(f.sum()),
                      "illicit_ratio_in_1in1out": round(float(y[f].mean()), 4),
                      "share_of_illicit_that_is_1in1out": round(float(f[y == 1].mean()), 4)}
    return rows


def tree_depth_curve(train, val, test, cols):
    trainval = pd.concat([train, val])
    rows = {}
    for depth in range(1, 9):
        tree = DecisionTreeClassifier(max_depth=depth, random_state=0)
        threshold = tune_threshold(val["y"], tree.fit(train[cols], train["y"]).predict_proba(val[cols])[:, 1])
        prob = tree.fit(trainval[cols], trainval["y"]).predict_proba(test[cols])[:, 1]
        rows[depth] = {"threshold": round(threshold, 3),
                       "test_f1": round(f1_score(test["y"], prob >= threshold), 4),
                       "test_pr_auc": round(average_precision_score(test["y"], prob), 4),
                       "train_f1": round(f1_score(trainval["y"], tree.predict_proba(trainval[cols])[:, 1] >= threshold), 4)}
    return rows


def lightgbm_train_fit(train, val, test, cols):
    trainval = pd.concat([train, val])
    model = make_model(0).fit(trainval[cols], trainval["y"])
    return {"train_f1": round(f1_score(trainval["y"], model.predict_proba(trainval[cols])[:, 1] >= 0.5), 4),
            "test_f1": round(f1_score(test["y"], model.predict_proba(test[cols])[:, 1] >= 0.5), 4)}


def feature_stability(df_all, cols):
    d = df_all[df_all["time_step"] <= max(VAL_STEPS)]
    step = d["time_step"]
    rows = {}
    for c in cols:
        v = d[c]
        group = v.groupby(step).agg(["mean", "size"])
        eta2 = (group["size"] * (group["mean"] - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum()
        rows[c] = {"trend": round(abs(float(v.rank().corr(step.rank()))), 4), "eta2": round(float(eta2), 4)}
    return rows


def step_profile(df_all, df, cols):
    medians = df_all.groupby("time_step")[["local_1", "agg_7", "local_0"]].median().round(4)
    scaled = StandardScaler().fit_transform(df.loc[df["time_step"] < min(TEST_STEPS), cols])   # test 구간 제외
    return {"n_transactions": df_all.groupby("time_step").size().to_dict(),
            "illicit_ratio": df.groupby("time_step")["y"].mean().round(4).to_dict(),
            "median": {c: medians[c].to_dict() for c in medians.columns},
            "pca_explained_variance_ratio": PCA(n_components=2, random_state=0).fit(scaled)
            .explained_variance_ratio_.round(4).tolist()}


def non_monotonic(train, cols):
    """구간을 4개 이상 만들 수 있는 feature 가운데, 불법 비율의 최댓값이나 최솟값이 가운데 구간에 있고
    양 끝 구간과의 차이가 두 구간 표준오차 합의 4배를 넘는 것을 센다."""
    y, usable, names = train["y"].astype(int).values, 0, []
    for c in cols:
        g = pd.DataFrame({"q": pd.qcut(train[c], 10, duplicates="drop"), "y": y}).groupby("q", observed=True)["y"].agg(["mean", "size"])
        if len(g) < 4:
            continue
        usable += 1
        rate, se = g["mean"].values, np.sqrt(y.mean() * (1 - y.mean()) / g["size"].values)

        def inner(t, sign):
            return 0 < t < len(rate) - 1 and all(sign * (rate[t] - rate[k]) > 4 * (se[t] + se[k]) for k in (0, -1))
        if inner(rate.argmax(), 1) or inner(rate.argmin(), -1):
            names.append(c)
    return {"usable": usable, "non_monotonic": len(names), "names": names}


def main():
    df_all = load_dataset(labeled_only=False)
    df = df_all[df_all["y"].notna()].copy()
    df["y"] = df["y"].astype(int)
    train, val, test = split(df)
    cols = feature_cols(df, "time")
    out = {"split": split_stats(df),
           "one_in_one_out": one_in_one_out(df_all, df),
           "non_monotonic": non_monotonic(df[df["time_step"] <= max(VAL_STEPS)], feature_cols(df, "time")),
           "tree_depth": tree_depth_curve(train, val, test, cols),
           "lightgbm_default": lightgbm_train_fit(train, val, test, cols),
           "feature_stability": feature_stability(df_all, cols),
           "step_profile": step_profile(df_all, df, cols)}
    (BASE / "results" / "report_checks.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
