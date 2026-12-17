"""최종 보고서(report/)의 그림을 만든다.

fig03, fig04는 데이터(data/elliptic)를 읽고, 나머지는 results/의 결과 파일만 읽는다.
글꼴 문제를 피하려고 그림 안의 글자는 영어로만 쓴다.

실행: python post_analysis.py, python report_checks.py 다음에 python final_report_figures.py
결과: report/figures/fig01 ~ fig21 (PNG와 LaTeX용 PDF). 번호는 파일 이름일 뿐이고, 보고서의 그림 번호는 LaTeX이 매긴다
"""
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from common import BASE, DARK_MARKET_STEP, TEST_STEPS, VAL_STEPS, feature_cols, load_dataset

RES = BASE / "results"
OUT = BASE / "report" / "figures"
BLUE, GRAY, ORANGE, GREEN, DARK = "#1f4fa3", "#a9adb5", "#e07b39", "#2e8b6f", "#3a3d45"
LIGHT_BLUE, LIGHT_GRAY, LIGHT_ORANGE = "#dfe8f7", "#eef0f3", "#fbe6d8"
FIRST_BLEND, TUNED_BLEND = "블렌드 (첫 채점, 노트북 설정)", "튜닝 블렌드 (두 번째 채점)"

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e8ec", "axes.axisbelow": True, "savefig.dpi": 200, "pdf.fonttype": 42})


def csv(name):
    return pd.read_csv(RES / name, encoding="utf-8-sig")


def checks():
    return json.loads((RES / "report_checks.json").read_text(encoding="utf-8"))


def blend_summary():
    return json.loads((RES / "blend_extras_summary.json").read_text(encoding="utf-8"))


def final_choice():
    """최종 모델: CV PR-AUC가 0.01 이상 올랐으면 "tuned", 아니면 "base" (post_analysis.py가 정한 값)."""
    return json.loads((RES / "post_analysis.json").read_text(encoding="utf-8"))["final_model"]["choice"]


def e2_time(model):
    res = csv("results.csv")
    rows = res[(res["experiment"] == "E2") & (res["model"] == model) & (res["feature_set"] == "time")
               & (res["note"] == "threshold=0.5")]
    return rows[["f1", "pr_auc"]].mean()


def label_bars(ax, bars, fmt="{:.3f}", dy=0.01, size=9, rotation=0):
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + dy, fmt.format(bar.get_height()),
                ha="center", va="bottom", fontsize=size, rotation=rotation)


def save(fig, name, width=8.6):
    """보고서 본문 폭(약 6.3 inch)에 넣었을 때 글자가 작아지지 않도록 그림을 width inch 이하로 줄여 저장한다."""
    w, h = fig.get_size_inches()
    if w > width:
        fig.set_size_inches(width, h * width / w)
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    fig.savefig(OUT / name.replace(".png", ".pdf"), bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    print("saved", name)


def diagram(figsize):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_axis_off()
    ax.grid(False)
    return fig, ax


def box(ax, x, y, w, h, title, body="", face=LIGHT_GRAY, edge=GRAY, title_color=DARK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=face, edgecolor=edge, linewidth=1.2))
    ax.text(x + w / 2, y + h - 0.16 if body else y + h / 2, title, ha="center", va="top" if body else "center",
            fontsize=10, fontweight="bold", color=title_color)
    if body:
        ax.text(x + w / 2, y + (h - 0.42) / 2 + 0.04, body, ha="center", va="center", fontsize=8.5, color=DARK,
                linespacing=1.35)


def arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": DARK, "lw": 1.2})


# ---------------------------------------------------------------- 문제와 데이터
def fig01_overview():
    steps = [("Problem", "binary\nclassification"),
             ("Data", "labels per step,\nPCA"),
             ("Preparation", "hold out test,\ndrop future info"),
             ("Models", "linear, trees,\nboosting, MLP"),
             ("Tuning", "randomized search,\nimbalance"),
             ("Error analysis", "distribution shift,\nretraining")]
    fig, ax = diagram((11, 1.9))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 1.5)
    for i, (title, body) in enumerate(steps):
        x = 0.1 + i * 2.25
        box(ax, x, 0.15, 1.95, 1.2, title, body, face=LIGHT_BLUE if i in (2, 5) else LIGHT_GRAY,
            edge=BLUE if i in (2, 5) else GRAY)
        if i:
            arrow(ax, (x - 0.28, 0.75), (x - 0.02, 0.75))
    save(fig, "fig01_overview.png")


def fig02_labels():
    split = checks()["split"]
    n_all = sum(checks()["step_profile"]["n_transactions"].values())
    labeled = split["train_1_30"]["labeled"] + split["val_31_34"]["labeled"] + split["test_35_49"]["labeled"]
    illicit = split["train_1_30"]["illicit"] + split["val_31_34"]["illicit"] + split["test_35_49"]["illicit"]
    fig, ax = plt.subplots(figsize=(8.5, 2.2))
    ax.grid(False)
    rows = [("all transactions", [(labeled, BLUE, "labeled"), (n_all - labeled, LIGHT_GRAY, "unlabeled")]),
            ("labeled transactions", [(labeled - illicit, GRAY, "licit"), (illicit, ORANGE, "illicit")])]
    for y, (name, parts) in zip([1, 0], rows):
        total, left = sum(p[0] for p in parts), 0
        for count, color, text in parts:
            ax.barh(y, count / total, left=left, color=color, edgecolor="white", height=0.55)
            share = count / total
            narrow = share < 0.15
            ax.text(left + share + 0.01 if narrow else left + share / 2, y, f"{text}\n{count:,} ({share:.0%})",
                    ha="left" if narrow else "center", va="center", fontsize=9,
                    color=DARK if narrow or color not in (BLUE, ORANGE) else "white")
            left += share
    ax.set_yticks([1, 0], [r[0] for r in rows])
    ax.set_xticks([])
    ax.set_xlim(0, 1.14)
    ax.spines[["left", "bottom"]].set_visible(False)
    save(fig, "fig02_labels.png", width=7.4)


def fig03_time_steps(df):
    counts = df.groupby(["time_step", "y"]).size().unstack(fill_value=0)
    steps, licit, illicit = counts.index.values, counts[0].values, counts[1].values
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True, gridspec_kw={"height_ratios": [2, 1.3]})
    top.bar(steps, licit, color=GRAY, label="licit")
    top.bar(steps, illicit, bottom=licit, color=ORANGE, label="illicit")
    top.set_ylabel("labeled transactions")
    top.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1.0))
    bottom.plot(steps, illicit / (licit + illicit), color=ORANGE, marker="o", markersize=3)
    bottom.set_ylabel("illicit ratio")
    bottom.set_xlabel("time step")
    for ax in (top, bottom):
        ax.axvspan(min(VAL_STEPS) - 0.5, max(VAL_STEPS) + 0.5, color=GREEN, alpha=0.10, lw=0)
        ax.axvspan(min(TEST_STEPS) - 0.5, max(TEST_STEPS) + 0.5, color=BLUE, alpha=0.07, lw=0)
        ax.axvline(DARK_MARKET_STEP - 0.5, color="#444", ls="--", lw=1)
    top.set_title("train 1-30  |  validation 31-34 (green)  |  test 35-49 (blue)", loc="left", fontsize=9)
    bottom.text(DARK_MARKET_STEP - 0.2, bottom.get_ylim()[1] * 0.85, "step 43", fontsize=9)
    save(fig, "fig03_time_steps.png")


def fig04_pca(df):
    """test 구간을 빼고 time step 1~34의 label이 있는 거래만 투영한다."""
    df = df[df["time_step"] < min(TEST_STEPS)]
    cols = feature_cols(df, "time")
    xy = PCA(n_components=2, random_state=0).fit_transform(StandardScaler().fit_transform(df[cols]))
    y = df["y"].values
    fig, ax = plt.subplots(figsize=(6, 4.4))
    ax.scatter(*xy[y == 0].T, s=3, color=GRAY, alpha=0.35, label="licit", rasterized=True)
    ax.scatter(*xy[y == 1].T, s=3, color=ORANGE, alpha=0.6, label="illicit", rasterized=True)
    lo, hi = np.percentile(xy, [0.5, 99.5], axis=0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.legend(frameon=False, markerscale=4)
    save(fig, "fig04_pca.png", width=5.2)


# ---------------------------------------------------------------- 전처리와 평가 설계
def fig06_splits():
    rows = [("final evaluation", 34, 49, "test")] + [(f"CV fold T={t}", t, 34, "validate") for t in (30, 26, 22, 18, 14)]
    fig, ax = plt.subplots(figsize=(9, 2.9))
    ax.grid(False)
    for i, (name, train_end, eval_end, kind) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, train_end, left=0.5, color=GRAY, height=0.6)
        ax.barh(y, eval_end - train_end, left=train_end + 0.5, color=BLUE if kind == "test" else GREEN, height=0.6)
        ax.text(train_end / 2 + 0.5, y, f"train 1-{train_end}", ha="center", va="center", fontsize=9, color="white")
        narrow = eval_end - train_end < 6
        ax.text(eval_end + 1 if narrow else (train_end + eval_end) / 2 + 0.5, y, f"{kind} {train_end + 1}-{eval_end}",
                ha="left" if narrow else "center", va="center", fontsize=9, color=DARK if narrow else "white")
    ax.axvline(DARK_MARKET_STEP - 0.5, color="#444", ls="--", lw=1)
    ax.text(DARK_MARKET_STEP - 0.3, len(rows) - 0.45, "step 43", fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlim(0.5, 49.5)
    ax.set_xlabel("time step")
    ax.spines["left"].set_visible(False)
    save(fig, "fig06_splits.png")


def fig05_feature_groups():
    x1 = csv("x1_feature_scope.csv").set_index("variant")
    groups = [("transaction\n(21)", "tx", BLUE), ("past\nneighbors (36)", "nbr_in", BLUE),
              ("address\nstats (72)", "addr", ORANGE), ("future\nneighbors (36)", "nbr_out", ORANGE),
              ("transaction-time\n(57)", "tx+nbr_in", BLUE), ("all\n(165)", "all", ORANGE)]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    bars = ax.bar([g[0] for g in groups], [x1.loc[g[1], "pr_auc_35_49"] for g in groups], color=[g[2] for g in groups],
                  width=0.6)
    label_bars(ax, bars)
    ax.axvline(3.5, color="#444", lw=0.8)
    ax.bar([0], [0], color=BLUE, label="known at transaction time")
    ax.bar([0], [0], color=ORANGE, label="contains future information")
    ax.legend(frameon=False, loc="upper left")
    ax.set_ylabel("LightGBM test PR-AUC")
    ax.set_ylim(0, 1)
    save(fig, "fig05_feature_groups.png")


# ---------------------------------------------------------------- 모델 선택
def fig08_models():
    mlp = csv("x6_gat_embedding.csv").set_index(["variant", "encoder", "inputs"])["pr_auc_35_49"][("time", "mlp", "head")]
    fe = csv("fe_summary.csv").set_index(["variant", "model"])["pr_auc"]
    birch = csv("eval_bootstrap.csv").set_index("method")["pr_auc"]["BIRCH 0%"]
    scores = {"LightGBM\n(boosting)": e2_time("LightGBM")["pr_auc"], "MLP\n(neural network)": mlp,
              "Decision Tree\n(depth 4)": fe[("B0 time", "결정 트리")],
              "Random Forest\n(bagging)": e2_time("RandomForest")["pr_auc"],
              "BIRCH\n(unsupervised)": birch, "Logistic\nRegression": e2_time("LogReg")["pr_auc"]}
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    bars = ax.bar(list(scores), list(scores.values()), color=[BLUE] + [GRAY] * 5, width=0.6)
    label_bars(ax, bars)
    ax.axhline(0.065, color="#444", ls="--", lw=1)
    ax.set_xlim(-0.5, 6.2)
    ax.text(6.15, 0.075, "random\n0.065", ha="right", fontsize=9)
    ax.set_ylabel("test PR-AUC (steps 35-49)")
    ax.set_ylim(0, 0.7)
    save(fig, "fig08_models.png")


def fig09_validation():
    tree_test = checks()["tree_depth"]["2"]
    lgbm = e2_time("LightGBM")
    cv = csv("forward_cv_summary.csv").set_index(["model", "variant"])
    tree = [tree_test["test_f1"], tree_test["test_pr_auc"],
            cv.loc[("결정 트리 깊이 2", "B0 time"), "F1 평균"], cv.loc[("결정 트리 깊이 2", "B0 time"), "PR-AUC 평균"]]
    boost = [lgbm["f1"], lgbm["pr_auc"],
             cv.loc[("LightGBM 기본", "B0 time"), "F1 평균"], cv.loc[("LightGBM 기본", "B0 time"), "PR-AUC 평균"]]
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    label_bars(ax, ax.bar(x - 0.19, tree, 0.36, color=GRAY, label="decision tree (depth 2)"))
    label_bars(ax, ax.bar(x + 0.19, boost, 0.36, color=BLUE, label="LightGBM (default)"))
    ax.set_xticks(x, ["test F1", "test PR-AUC", "CV F1", "CV PR-AUC"])
    ax.axvline(1.5, color="#444", lw=0.8)
    ax.set_ylim(0, 0.85)
    ax.legend(frameon=False, loc="upper center", ncol=2)
    save(fig, "fig09_validation.png", width=7.0)


def fig10_overfitting():
    tree = checks()["tree_depth"]
    depth = sorted(int(d) for d in tree)
    cv = csv("forward_cv_summary.csv").set_index(["model", "variant"])
    blend = blend_summary()["base_blend_cv"]
    horizon = ["PR-AUC h1~4", "PR-AUC h5~8", "PR-AUC h9~15"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    left.plot(depth, [tree[str(d)]["train_f1"] for d in depth], color=GRAY, marker="o", label="train F1 (steps 1-34)")
    left.plot(depth, [tree[str(d)]["test_f1"] for d in depth], color=BLUE, marker="o", label="test F1 (steps 35-49)")
    left.set_xlabel("decision tree depth")
    left.set_ylabel("F1")
    left.set_ylim(0, 1)
    left.legend(frameon=False, loc="lower left")
    for name, values, color in [
            ("LightGBM default (57 features)", cv.loc[("LightGBM 기본", "B0 time"), horizon].values, GRAY),
            ("LightGBM regularized (57 features)", cv.loc[("LightGBM 규제", "B0 time"), horizon].values, GREEN),
            ("ensemble (149 features)", [blend[h] for h in horizon], BLUE)]:
        right.plot(range(3), values, marker="o", color=color, label=name)
    right.set_xticks(range(3), ["1-4 steps ahead", "5-8 steps ahead", "9-15 steps ahead"])
    right.set_ylabel("time series CV PR-AUC")
    right.set_ylim(0.5, 0.9)
    right.legend(frameon=False, loc="lower left", fontsize=9)
    save(fig, "fig10_overfitting.png")


# ---------------------------------------------------------------- feature 가공과 최종 모델
def fig07_feature_stability():
    data = checks()
    stability = pd.DataFrame(data["feature_stability"]).T
    unstable = (stability["trend"] > 0.2) | (stability["eta2"] > 0.15)
    medians = data["step_profile"]["median"]
    steps = sorted(int(s) for s in medians["local_1"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    for column, name, color in [("agg_7", "block height of input transactions (agg_7)", ORANGE),
                                ("local_1", "transaction fee (local_1)", BLUE),
                                ("local_0", "transaction volume (local_0)", GRAY)]:
        left.plot(steps, [medians[column][str(s)] for s in steps], color=color, label=name)
    left.set_xlabel("time step")
    left.set_ylabel("median of z-scored feature")
    left.legend(frameon=False, fontsize=8.5, loc="upper left")
    right.scatter(stability.loc[~unstable, "trend"], stability.loc[~unstable, "eta2"], s=22, color=BLUE,
                  label=f"kept ({int((~unstable).sum())})")
    right.scatter(stability.loc[unstable, "trend"], stability.loc[unstable, "eta2"], s=22, color=ORANGE,
                  label=f"dropped ({int(unstable.sum())})")
    right.axvline(0.2, color="#444", ls="--", lw=1)
    right.axhline(0.15, color="#444", ls="--", lw=1)
    right.set_xlabel("|Spearman correlation with time step|")
    right.set_ylabel("variance explained by time step ($\\eta^2$)")
    right.legend(frameon=False, loc="center right")
    save(fig, "fig07_feature_stability.png")


def fig11_final_pipeline():
    fig, ax = diagram((11, 3.0))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 3.2)
    box(ax, 0.1, 1.0, 2.2, 1.2, "57 features", "known at\ntransaction time")
    box(ax, 2.9, 1.0, 2.6, 1.2, "feature engineering", "real units, relative levels\nshape flags, past graph")
    box(ax, 6.1, 1.0, 2.0, 1.2, "149 features", "25 time-dependent\nfeatures dropped", face=LIGHT_BLUE, edge=BLUE)
    box(ax, 8.7, 1.85, 2.3, 1.2, "scorecard", "quantile bins +\nlogistic regression")
    box(ax, 8.7, 0.15, 2.3, 1.2, "LightGBM", "boosting,\nclass weight")
    box(ax, 11.5, 1.0, 1.6, 1.2, "soft voting", "mean of two\nprobabilities", face=LIGHT_BLUE, edge=BLUE)
    arrow(ax, (2.34, 1.6), (2.86, 1.6))
    arrow(ax, (5.54, 1.6), (6.06, 1.6))
    arrow(ax, (8.14, 1.8), (8.66, 2.35))
    arrow(ax, (8.14, 1.4), (8.66, 0.85))
    arrow(ax, (11.04, 2.35), (11.46, 1.85))
    arrow(ax, (11.04, 0.85), (11.46, 1.35))
    save(fig, "fig11_final_pipeline.png")


def fig12_final_model():
    cv = csv("forward_cv_summary.csv").set_index(["model", "variant"])
    blend = csv("blend_tuned_test.csv").set_index(["모델", "기간"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
    fe = csv("fe_summary.csv").set_index(["variant", "model"])["pr_auc"]
    row, ensemble_cv = ((TUNED_BLEND, blend_summary()["tuning"]["best_both_cv"]) if final_choice() == "tuned"
                        else (FIRST_BLEND, blend_summary()["base_blend_cv"]))
    x = np.arange(2)
    series = [("LightGBM default (57 features)", [cv.loc[("LightGBM 기본", "B0 time"), "PR-AUC 평균"], e2_time("LightGBM")["pr_auc"]], GRAY),
              ("LightGBM regularized (57 features)", [cv.loc[("LightGBM 규제", "B0 time"), "PR-AUC 평균"], fe[("B0 time", "LightGBM 규제")]], GREEN),
              ("ensemble (149 features)", [ensemble_cv["PR-AUC 평균"], blend.loc[(row, "35~49"), "PR-AUC"]], BLUE)]
    for i, (name, values, color) in enumerate(series):
        label_bars(left, left.bar(x + (i - 1) * 0.27, values, 0.25, color=color, label=name), size=8.5)
    left.set_xticks(x, ["time series CV", "test (steps 35-49)"])
    left.set_ylabel("PR-AUC")
    left.set_ylim(0, 1.15)
    left.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    left.legend(frameon=False, loc="upper right", fontsize=9)
    periods = ["35~42", "43~49"]
    label_bars(right, right.bar(range(2), [blend.loc[(row, p), "PR-AUC"] for p in periods], 0.5,
                                color=[BLUE, ORANGE]))
    right.set_xticks(range(2), ["test steps 35-42", "test steps 43-49"])
    right.set_ylabel("ensemble PR-AUC")
    right.set_ylim(0, 1)
    save(fig, "fig12_final_model.png")


def fig13_tuning():
    tuning = csv("blend_tuning.csv")
    summary = blend_summary()
    imbalance = csv("blend_imbalance.csv")
    blend = csv("blend_tuned_test.csv").set_index(["모델", "기간"])
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [1.1, 1.15, 1.3]})
    rng = np.random.default_rng(0)
    for i, (model, name) in enumerate([("LightGBM", "LightGBM\n(31 settings)"), ("스코어카드", "scorecard\n(18 settings)")]):
        rows = tuning[tuning["모델"] == model]
        current = rows["이름"] == "현재 설정"
        left.scatter(i + rng.uniform(-0.13, 0.13, (~current).sum()), rows.loc[~current, "PR-AUC 평균"], s=18, color=GRAY)
        left.scatter([i], rows.loc[current, "PR-AUC 평균"], s=50, color=BLUE, zorder=3,
                     label="setting before tuning" if i == 0 else None)
    left.axhline(summary["tuning"]["best_both_cv"]["PR-AUC 평균"], color=ORANGE, ls="--", lw=1.2,
                 label="best of both combined")
    left.set_xticks([0, 1], ["LightGBM\n(31 settings)", "scorecard\n(18 settings)"])
    left.set_xlim(-0.5, 1.5)
    left.tick_params(axis="x", labelsize=8.5)
    left.set_ylabel("ensemble CV PR-AUC")
    left.set_ylim(0.72, 0.80)
    left.legend(frameon=False, fontsize=8.5, loc="lower right")
    x = np.arange(2)
    before = [summary["base_blend_cv"]["PR-AUC 평균"], blend.loc[(FIRST_BLEND, "35~49"), "PR-AUC"]]
    after = [summary["tuning"]["best_both_cv"]["PR-AUC 평균"], blend.loc[(TUNED_BLEND, "35~49"), "PR-AUC"]]
    label_bars(middle, middle.bar(x - 0.19, before, 0.36, color=GRAY, label="before tuning"), size=8)
    label_bars(middle, middle.bar(x + 0.19, after, 0.36, color=BLUE, label="after tuning"), size=8)
    middle.set_xticks(x, ["CV", "test"])
    middle.set_ylabel("PR-AUC")
    middle.set_ylim(0, 1)
    middle.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    names = {"클래스 가중 balanced (현재)": "class\nweight", "가중 √(음성/양성) = 2.8": "sqrt\nweight",
             "언더샘플링 1:3": "under-\nsample\n1:3", "가중 없음": "none", "언더샘플링 1:1": "under-\nsample\n1:1"}
    rows = imbalance.set_index("이름").loc[list(names)]
    label_bars(right, right.bar([names[n] for n in rows.index], rows["PR-AUC 평균"], 0.6,
                                color=[BLUE] + [GRAY] * 4), dy=0.001, size=8)
    right.set_ylabel("ensemble CV PR-AUC")
    right.set_ylim(0.74, 0.79)
    right.tick_params(axis="x", labelsize=8)
    save(fig, "fig13_tuning.png")


# ---------------------------------------------------------------- unlabeled data, graph
def fig14_unsupervised():
    summary = csv("e6b_B_summary.csv")
    best = summary[summary["mode"] == "best"].sort_values("val_pr_auc").groupby("model").tail(1)
    best = best.set_index("model")["pr_auc_mean"].sort_values()
    names = {"BIRCH": "BIRCH", "PCA-recon": "PCA reconstruction", "GMM-component": "GMM component",
             "OCSVM": "One-Class SVM", "HDBSCAN": "HDBSCAN", "KPCA-recon": "Kernel PCA reconstruction",
             "IForest": "Isolation Forest", "GMM-density": "GMM density"}
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    bars = ax.barh([names[m] for m in best.index], best.values, color=[BLUE if m == "BIRCH" else GRAY for m in best.index],
                   height=0.6)
    for bar in bars:
        ax.text(bar.get_width() + 0.004, bar.get_y() + bar.get_height() / 2, f"{bar.get_width():.3f}", va="center",
                fontsize=9)
    ax.axvline(0.065, color="#444", ls="--", lw=1)
    ax.text(0.068, -0.75, "random 0.065", fontsize=9)
    ax.set_xlabel("test PR-AUC (steps 35-49)")
    ax.set_xlim(0, 0.36)
    ax.set_ylim(-1.1, len(best) - 0.4)
    ax.grid(axis="y", visible=False)
    save(fig, "fig14_unsupervised.png", width=6.6)


def fig15_label_efficiency():
    boot = csv("eval_bootstrap.csv").set_index("method")["pr_auc"]
    labels = ["1%", "5%", "10%"]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    label_bars(ax, ax.bar(x - 0.19, [boot[f"LGBM {p}"] for p in labels], 0.36, color=GRAY, label="LightGBM"))
    label_bars(ax, ax.bar(x + 0.19, [boot[f"ST {p}"] for p in labels], 0.36, color=BLUE, label="LightGBM + self-training"))
    ax.axhline(boot["LGBM 100%"], color="#444", ls="--", lw=1)
    ax.text(2.55, boot["LGBM 100%"], f"LightGBM, 100% labels\n{boot['LGBM 100%']:.3f}", va="center", fontsize=9)
    ax.axhline(boot["BIRCH 0%"], color=ORANGE, ls=":", lw=1.2)
    ax.text(2.55, boot["BIRCH 0%"], f"BIRCH, no labels\n{boot['BIRCH 0%']:.3f}", va="center", fontsize=9, color=ORANGE)
    ax.set_xticks(x, [f"{p} of train labels" for p in labels])
    ax.set_ylabel("test PR-AUC (steps 35-49)")
    ax.set_ylim(0, 0.8)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    save(fig, "fig15_label_efficiency.png", width=7.0)


def fig16_graph():
    e3 = csv("e3_summary.csv")
    e3 = e3[e3["setting"] == "B"].set_index("variant")["pr_auc"]
    x6 = csv("x6_gat_embedding.csv").set_index(["variant", "encoder", "inputs"])["pr_auc_35_49"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 3.7), gridspec_kw={"width_ratios": [1, 1.9]})
    names = {"time": "57\nfeatures", "time+pstruct": "+ past\nstructure", "time+pnbr": "+ ancestor\nmeans",
             "time+pstruct+pnbr": "+ both"}
    label_bars(left, left.bar([names[v] for v in names], [e3[v] for v in names], 0.6, color=[GRAY, BLUE, BLUE, BLUE]),
               dy=0.003)
    left.set_ylabel("LightGBM test PR-AUC")
    left.set_ylim(0.5, 0.65)
    left.tick_params(axis="x", labelsize=7.5)
    series = [("LightGBM on raw features", ("none", "raw"), GRAY), ("MLP", ("mlp", "head"), "#c9ccd3"),
              ("GraphSAGE", ("sage", "head"), GREEN), ("GAT", ("gat", "head"), ORANGE),
              ("LightGBM on raw + GAT embedding", ("gat", "raw+emb"), BLUE)]
    variants = [("tx", "transaction\n(21)"), ("time", "transaction-time\n(57)"), ("all", "all\n(165)")]
    x = np.arange(len(variants))
    width = 0.16
    for i, (name, key, color) in enumerate(series):
        bars = right.bar(x + (i - 2) * width, [x6[(v, *key)] for v, _ in variants], width, color=color, label=name)
        label_bars(right, bars, fmt="{:.2f}", dy=0.015, size=7.5, rotation=90)
    right.set_xticks(x, [v[1] for v in variants])
    right.set_ylabel("test PR-AUC")
    right.set_ylim(0, 1.45)
    right.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    right.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    save(fig, "fig16_graph.png")


# ---------------------------------------------------------------- 43번째 time step 이후
def fig17_errors():
    errors = csv("post_errors_by_shape.csv")
    errors = errors[errors["model"] == final_choice()]
    total = errors.groupby("period")[["TP", "FN"]].sum()
    shapes = {"1in1out": "1 in,\n1 out", "1in2out": "1 in,\n2 out", "other": "other"}
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [0.8, 1.2, 1.2]})
    recall = [total.loc[p, "TP"] / total.loc[p].sum() for p in ("35~42", "43~49")]
    label_bars(axes[0], axes[0].bar(["35-42", "43-49"], recall, 0.5, color=[BLUE, ORANGE]))
    axes[0].set_xlabel("test time steps")
    axes[0].set_ylabel("recall of the ensemble")
    axes[0].set_ylim(0, 1)
    for ax, period, title in [(axes[1], "35~42", "steps 35-42"), (axes[2], "43~49", "steps 43-49")]:
        rows = errors[errors["period"] == period].set_index("shape").loc[list(shapes)]
        x = np.arange(len(shapes))
        for i, (column, name, color) in enumerate([("TP", "detected illicit (TP)", BLUE), ("FN", "missed illicit (FN)", ORANGE),
                                                    ("FP", "false alarm (FP)", GRAY)]):
            label_bars(ax, ax.bar(x + (i - 1) * 0.26, rows[column], 0.26, color=color, label=name), fmt="{:.0f}", dy=4, size=8)
        ax.set_xticks(x, list(shapes.values()))
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylim(0, 700)
    axes[1].set_ylabel("transactions")
    axes[2].legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "fig17_errors.png")


def fig18_shift_cause():
    one = checks()["one_in_one_out"]
    shift = csv("theory_shift.csv").set_index(["period", "group"])
    periods = [("1_30", "train\n1-30"), ("31_34", "validation\n31-34"), ("35_42", "test\n35-42"), ("43_49", "test\n43-49")]
    colors = [GRAY, GRAY, BLUE, ORANGE]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    label_bars(left, left.bar([p[1] for p in periods], [one[p[0]]["illicit_ratio_in_1in1out"] for p in periods], 0.6,
                              color=colors), fmt="{:.1%}")
    left.set_ylabel("illicit ratio among\n1-input, 1-output transactions")
    left.set_ylim(0, 1.05)
    spans = ["1-34", "35-42", "43-49"]
    x = np.arange(len(spans))
    label_bars(right, right.bar(x - 0.19, [shift.loc[(s, "single"), "share_of_illicit"] for s in spans], 0.36,
                                color=BLUE, label="share of illicit that is single-input"), fmt="{:.1%}", size=8)
    label_bars(right, right.bar(x + 0.19, [shift.loc[(s, "single"), "p_illicit_in_group"] for s in spans], 0.36,
                                color=GRAY, label="illicit ratio among single-input"), fmt="{:.1%}", size=8)
    right.set_xticks(x, [f"steps {s}" for s in spans])
    right.set_ylim(0, 1.25)
    right.legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "fig18_shift_cause.png")


def fig19_retraining():
    rolling = csv("e8_partB.csv").groupby(["variant", "test_step"])["pr_auc"].mean().unstack(0)
    part_a = csv("e8_partA.csv").groupby("condition").agg(labels=("n_post_labels", "mean"), mean=("pr_auc_46_49", "mean"),
                                                         std=("pr_auc_46_49", "std"), n=("pr_auc_46_49", "size"))
    curve = part_a.loc[["train_1_42", "train_1_42_post0.1_w1", "train_1_42_post0.25_w1", "train_1_42_post0.5_w1",
                        "train_1_42_post1_w1"]]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
    left.plot(rolling.index, rolling["static"], color=GRAY, marker="o", markersize=4, label="trained once (steps 1-34)")
    left.plot(rolling.index, rolling["expanding"], color=BLUE, marker="o", markersize=4,
              label="retrained before every step")
    left.axvline(DARK_MARKET_STEP - 0.5, color="#444", ls="--", lw=1)
    left.set_xlabel("test time step")
    left.set_ylabel("LightGBM PR-AUC per step")
    left.set_ylim(0, 1)
    left.legend(frameon=False, loc="lower left", fontsize=9)
    right.errorbar(curve["labels"], curve["mean"], yerr=curve["std"] / np.sqrt(curve["n"]), color=BLUE, marker="o",
                   capsize=3)
    for labels, mean in zip(curve["labels"], curve["mean"]):
        right.text(labels + 90, mean - 0.035, f"{mean:.3f}", fontsize=8.5)
    right.set_xlabel("labels from steps 43-45 added")
    right.set_ylabel("PR-AUC on steps 46-49")
    right.set_ylim(0, 0.6)
    right.set_xlim(-250, 4900)
    save(fig, "fig19_retraining.png")


def fig20_pr_curve():
    curve = csv("post_pr_curve.csv")
    topk = csv("post_precision_at_k.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    for period, name, color in [("35~49", "steps 35-49 (all test)", DARK), ("35~42", "steps 35-42", BLUE), ("43~49", "steps 43-49", ORANGE)]:
        rows = curve[curve["period"] == period].sort_values(["recall", "precision"], ascending=[True, False])
        base = rows["base_rate"].iloc[0]
        left.plot(rows["recall"], rows["precision"], color=color, lw=1.8, label=f"{period.replace('~', '-')} (random {base:.3f})")
        left.axhline(base, color=color, ls=":", lw=1.2)
        k = topk[topk["period"] == period]
        right.plot(range(len(k)), k["precision"], color=color, marker="o", lw=1.8, label=name)
        for i, v in enumerate(k["precision"]):
            right.text(i, v + (-0.09 if period == "35~49" else 0.035), f"{v:.2f}", color=color, fontsize=8.5, ha="center")
    left.set_xlabel("recall")
    left.set_ylabel("precision")
    left.set_xlim(0, 1)
    left.set_ylim(0, 1.03)
    left.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0.0, 0.1))
    right.set_xticks(range(5), ["50", "100", "200", "500", "1000"])
    right.set_xlabel("k (transactions with the highest scores)")
    right.set_ylabel("precision@k")
    right.set_ylim(0, 1.12)
    right.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    save(fig, "fig20_pr_curve.png")


def fig21_retrain_ensemble():
    d = csv("post_retrain.csv")
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    for column, name, color, style in [("static", "trained once (steps 1-34)", GRAY, "-"),
                                       ("retrain_lag1", "retrained, labels up to t-1", BLUE, "-"),
                                       ("retrain_lag2", "retrained, labels up to t-2", GREEN, "--")]:
        ax.plot(d["test_step"], d[column], color=color, ls=style, marker="o", markersize=4, label=name)
    ax.axvline(DARK_MARKET_STEP - 0.5, color="#444", ls="--", lw=1)
    ax.text(DARK_MARKET_STEP - 0.4, 1.03, "step 43", fontsize=9)
    ax.set_xlabel("test time step")
    ax.set_ylabel("ensemble PR-AUC per step")
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    save(fig, "fig21_retrain_ensemble.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_dataset(labeled_only=True)
    fig01_overview()
    fig02_labels()
    fig03_time_steps(df)
    fig04_pca(df)
    fig05_feature_groups()
    fig06_splits()
    fig07_feature_stability()
    fig08_models()
    fig09_validation()
    fig10_overfitting()
    fig11_final_pipeline()
    fig12_final_model()
    fig13_tuning()
    fig14_unsupervised()
    fig15_label_efficiency()
    fig16_graph()
    fig17_errors()
    fig18_shift_cause()
    fig19_retraining()
    fig20_pr_curve()
    fig21_retrain_ensemble()


if __name__ == "__main__":
    main()
