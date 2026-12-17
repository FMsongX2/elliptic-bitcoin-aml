"""RESULTS_DELTA.md를 만든다: 보고서에 실린 값과 기준 환경에서 다시 낸 값을 나란히 적는다.

보고서 값은 이 파일에 적어 둔 것(final_report.pdf, 2026-12-02)이고, 기준 환경 값은 results/에서 읽는다.
실행: python make_results_delta.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
csv = lambda n, **k: pd.read_csv(R / n, encoding="utf-8-sig", **k)
js = lambda n: json.loads((R / n).read_text(encoding="utf-8"))
ROWS, MISSING = [], []


def add(where, item, old, new, script, d=3):
    """old: 보고서 값, new: 기준 환경 값 (둘 다 숫자)"""
    diff = round(new, d) - round(old, d)
    ROWS.append((where, item, f"{old:,.{d}f}", f"{new:,.{d}f}", "같음" if abs(diff) < 10 ** -d / 2 else f"{diff:+,.{d}f}", script))


# ---- 4.2절, 6.1~6.3절, 6.7절 (A5)
x1 = csv("x1_feature_scope.csv").set_index("variant")
for k, name, old in [("tx", "거래 자체 21개", .418), ("nbr_in", "이전 거래 집계 36개", .181), ("addr", "주소 누적 통계 72개", .783),
                     ("nbr_out", "이후 거래 집계 36개", .662), ("tx+nbr_in", "거래 시점 57개", .585), ("all", "전체 165개", .808)]:
    add("4.2절, 그림 5", f"test PR-AUC, {name}", old, x1.loc[k, "pr_auc_35_49"], "x1_feature_scope.py")
res = csv("results.csv")
e2 = res[(res["experiment"] == "E2") & (res["feature_set"] == "time") & (res["note"] == "threshold=0.5")].groupby("model")[["f1", "pr_auc"]].mean()
fe = csv("fe_summary.csv").set_index(["variant", "model"])
add("표 7, 그림 8", "LightGBM", .585, e2.loc["LightGBM", "pr_auc"], "e2_baseline.py")
add("표 7, 그림 8", "decision tree (깊이 4)", .483, fe.loc[("B0 time", "결정 트리"), "pr_auc"], "fe_experiment.py")
add("표 7, 그림 8", "random forest", .431, e2.loc["RandomForest", "pr_auc"], "e2_baseline.py")
add("표 7, 그림 8", "logistic regression", .208, e2.loc["LogReg", "pr_auc"], "e2_baseline.py")
x6 = csv("x6_gat_embedding.csv").set_index(["variant", "encoder", "inputs"])["pr_auc_35_49"]
add("표 7, 그림 8", "MLP", .530, x6[("time", "mlp", "head")], "x6_gat_embedding.py")
tree = js("report_checks.json")["tree_depth"]["2"]
cv = csv("forward_cv_summary.csv").set_index(["model", "variant"])
add("6.2절, 그림 9", "깊이 2 tree, test F1", .709, tree["test_f1"], "report_checks.py")
add("6.2절, 그림 9", "깊이 2 tree, test PR-AUC", .538, tree["test_pr_auc"], "report_checks.py")
add("6.2절, 그림 9", "깊이 2 tree, CV F1", .459, cv.loc[("결정 트리 깊이 2", "B0 time"), "F1 평균"], "forward_cv.py")
add("6.2절, 그림 9", "깊이 2 tree, CV PR-AUC", .455, cv.loc[("결정 트리 깊이 2", "B0 time"), "PR-AUC 평균"], "forward_cv.py")
add("6.2절, 그림 9", "LightGBM, test F1", .545, e2.loc["LightGBM", "f1"], "e2_baseline.py")
add("6.2절, 그림 9", "LightGBM, CV F1", .569, cv.loc[("LightGBM 기본", "B0 time"), "F1 평균"], "forward_cv.py")
add("6.2절, 그림 9", "LightGBM, CV PR-AUC", .677, cv.loc[("LightGBM 기본", "B0 time"), "PR-AUC 평균"], "forward_cv.py")
H = ["PR-AUC h1~4", "PR-AUC h5~8", "PR-AUC h9~15"]
for h, old in zip(H, (.802, .642, .588)):
    add("6.3절, 그림 10", f"LightGBM 기본, {h}", old, cv.loc[("LightGBM 기본", "B0 time"), h], "forward_cv.py")
for h, old in zip((H[0], H[2], "PR-AUC 평균"), (.826, .641, .726)):
    add("6.3절, 그림 10", f"LightGBM regularization, {h}", old, cv.loc[("LightGBM 규제", "B0 time"), h], "forward_cv.py")
add("6.3절", "LightGBM regularization, test PR-AUC", .631, fe.loc[("B0 time", "LightGBM 규제"), "pr_auc"], "fe_experiment.py")
add("6.4절", "백분위 feature 묶음, CV PR-AUC", .675, cv.loc[("LightGBM 기본", "B4 pct only"), "PR-AUC 평균"], "forward_cv.py")
add("6.4절", "백분위 feature 묶음, test PR-AUC", .688, fe.loc[("B4 pct only", "LightGBM 기본"), "pr_auc"], "fe_experiment.py")
e3 = csv("e3_summary.csv")
e3 = e3[e3["setting"] == "B"].set_index("variant")["pr_auc"]
for k, old in [("time", .585), ("time+pstruct", .589), ("time+pnbr", .604), ("time+pstruct+pnbr", .606)]:
    add("6.7절, 그림 16", f"graph feature, {k}", old, e3[k], "e3_graph_features.py")

# ---- 6.4~6.5절 (A4)
s, P = js("blend_extras_summary.json"), js("post_analysis.json")
before, after = s["base_blend_cv"], s["tuning"]["best_both_cv"]
a = csv("post_ablation.csv")
one = lambda n, m: a[(a["features"] == n) & (a["model"] == m)].iloc[0]
add("6.4절", "CV PR-AUC, LightGBM 단독", .770, one(149, "LightGBM")["PR-AUC 평균"], "run_setting_b_all.ipynb")
add("6.4절", "CV PR-AUC, scorecard 단독", .757, one(149, "scorecard")["PR-AUC 평균"], "run_setting_b_all.ipynb")
leaf = P["leaf_sensitivity_cv"]
add("6.4절", "leaf 7~31개의 CV PR-AUC, 최솟값", .767, min(leaf.values()), "post_analysis.py")
add("6.4절", "leaf 7~31개의 CV PR-AUC, 최댓값", .772, max(leaf.values()), "post_analysis.py")
add("6.4절, 그림 12", "CV PR-AUC, ensemble (tuning 전)", .779, before["PR-AUC 평균"], "run_setting_b_all.ipynb")
for h, old in zip(H, (.809, .775, .751)):
    add("그림 10", f"ensemble (tuning 전), {h}", old, before[h], "run_setting_b_all.ipynb")
st = csv("m_blend_validation.csv", index_col=0)["PR-AUC 평균"]
add("6.4절", "stacking과 평균의 CV 차이 (절댓값)", .002, abs(st["스코어카드 + LightGBM | 스태킹"] - st["스코어카드 + LightGBM | 평균"]), "run_setting_b_all.ipynb")
add("6.5절, 그림 13", "CV PR-AUC, tuning 후", .793, after["PR-AUC 평균"], "run_setting_b_all.ipynb")
add("6.5절", "tuning으로 오른 CV PR-AUC", .014, after["PR-AUC 평균"] - before["PR-AUC 평균"], "run_setting_b_all.ipynb", 4)
t = csv("blend_tuned_test.csv")
old9 = [[.326, .6402, .9123, .4846, .3752, .6842], [.326, .7809, .9419, .6192, .5052, .7998], [.326, .0468, .7531, .0287, .0189, .0592],
        [.316, .6398, .9115, .4766, .3640, .6898], [.316, .7777, .9397, .6105, .4962, .7932], [.316, .0499, .7619, .0579, .0372, .1302]]
for i, vals in enumerate(old9):
    name = ("tuning 전" if i < 3 else "tuning 후") + ", " + t.loc[i, "기간"]
    for c, v in zip(["임계값", "PR-AUC", "ROC-AUC", "F1", "Precision", "Recall"], vals):
        if c != "임계값" or i in (0, 3):
            add("표 8" if c == "임계값" else "표 9", f"{name}, {'threshold' if c == '임계값' else c}", v, t.loc[i, c], "run_setting_b_all.ipynb", 3 if c == "임계값" else 4)
for name, old in [("클래스 가중 balanced (현재)", .779), ("언더샘플링 1:3", .773), ("가중 √(음성/양성) = 2.8", .772), ("언더샘플링 1:1", .772), ("가중 없음", .766)]:
    add("6.5절, 그림 13", f"불균형 처리 CV, {name}", old, csv("blend_imbalance.csv").set_index("이름").loc[name, "PR-AUC 평균"], "run_setting_b_all.ipynb")
for name, old in [("확률 임계값 (현재)", .676), ("time step별 상위 k%", .628), ("고정 경보율 (과거 불법 비율)", .546)]:
    add("6.5절", f"threshold 방식 CV F1, {name}", old, csv("blend_threshold.csv").set_index("방식").loc[name, "F1 평균"], "run_setting_b_all.ipynb")
add("6.6절", "ensemble + self-training, CV PR-AUC", .758, s["self_training"]["cv"]["PR-AUC 평균"], "run_setting_b_all.ipynb")
er = csv("post_errors_by_shape.csv").set_index(["model", "period", "shape"])
b, tu = er.loc["base"], er.loc["tuned"]
add("6.8절, 그림 17", "tuning 전, false positive 수", 1234, b["FP"].sum(), "post_analysis.py", 0)
add("6.8절, 그림 17", "tuning 전, 입력 1개·출력 2개인 false positive", 818, b.xs("1in2out", level=1)["FP"].sum(), "post_analysis.py", 0)
add("6.8절, 그림 17", "tuning 전, 35~42에서 찾은 불법", 731, b.loc["35~42", "TP"].sum(), "post_analysis.py", 0)
add("6.8절, 그림 17", "tuning 전, 그중 입력 1개·출력 1개", 621, b.loc[("35~42", "1in1out"), "TP"], "post_analysis.py", 0)
add("6.8절, 그림 17", "tuning 전, 43~49에서 놓친 불법", 159, b.loc["43~49", "FN"].sum(), "post_analysis.py", 0)
add("6.8절, 그림 17", "tuning 전, 그중 두 모양 밖", 141, b.loc[("43~49", "other"), "FN"], "post_analysis.py", 0)
add("6.8절, 그림 17", "tuning 후, 35~42에서 찾은 불법 (914건 중)", 725, tu.loc["35~42", "TP"].sum(), "post_analysis.py", 0)
add("6.8절, 그림 17", "tuning 후, 43~49에서 찾은 불법 (169건 중)", 22, tu.loc["43~49", "TP"].sum(), "post_analysis.py", 0)

# ---- 6.7절 GNN
for v, n in [("tx", "21개"), ("time", "57개"), ("all", "165개")]:
    for key, name, olds in [(("mlp", "head"), "MLP", dict(tx=.452, time=.530, all=.675)), (("sage", "head"), "GraphSAGE", dict(tx=.455, time=.492, all=.677)),
                            (("gat", "head"), "GAT", dict(tx=.353, time=.350, all=.610)), (("none", "raw"), "LightGBM", dict(tx=.422, time=.587, all=.808)),
                            (("mlp", "raw+emb"), "LightGBM + MLP embedding", dict(tx=.362, time=.588, all=.737)),
                            (("sage", "raw+emb"), "LightGBM + GraphSAGE embedding", dict(tx=.492, time=.537, all=.682)),
                            (("gat", "raw+emb"), "LightGBM + GAT embedding", dict(tx=.605, time=.617, all=.702))]:
        add("6.7절, 그림 16", f"{name}, feature {n}", olds[v], x6[(v, *key)], "x6_gat_embedding.py")
x3 = csv("x3_gnn.csv").set_index(["variant", "kind"])["pr_auc_35_49"] if "kind" in csv("x3_gnn.csv") else csv("x3_gnn.csv").set_index(list(csv("x3_gnn.csv").columns[:2]))["pr_auc_35_49"]
add("6.7절", "양방향 edge의 GraphSAGE, feature 21개", .519, x3[("tx", "sage")], "x3_gnn.py")

# ---- 6.6절, 6.8절 (A6)
g = csv("e6b_B_summary.csv")
g = g[g["mode"] == "best"].sort_values("val_pr_auc").groupby("model").tail(1).set_index("model")["pr_auc_mean"]
for k, old in [("BIRCH", .299), ("PCA-recon", .177), ("GMM-component", .156), ("OCSVM", .149), ("HDBSCAN", .111), ("KPCA-recon", .098), ("IForest", .097), ("GMM-density", .080)]:
    add("6.6절, 그림 14", k, old, g[k], "e6b_improved.py")
q = csv("eval_bootstrap.csv").set_index("method")["pr_auc"]
for k, old in [("LGBM 1%", .489), ("ST 1%", .544), ("LGBM 5%", .594), ("ST 5%", .593), ("LGBM 10%", .624), ("ST 10%", .635), ("LGBM 100%", .593)]:
    add("6.6절, 그림 15", k.replace("LGBM", "LightGBM").replace("ST", "self-training"), old, q[k], "eval_reliability.py")
pa = csv("eval_paired.csv").set_index(["a", "b"])
pr = pa.loc[("ST 1%", "LGBM 1%")]
lo, hi = "ci95_low_steps", "ci95_high_steps"
add("6.6절", "label 10%, self-training의 이득", .012, pa.loc[("ST 10%", "LGBM 10%"), "diff"], "eval_reliability.py")
add("6.6절", "label 1%, 차이의 95% 신뢰구간 아래쪽", .033, pr[lo], "eval_reliability.py")
add("6.6절", "label 1%, 차이의 95% 신뢰구간 위쪽", .076, pr[hi], "eval_reliability.py")
roll = csv("e8_partB.csv").groupby(["variant", "test_step"])["pr_auc"].mean().unstack(0)
for lo_, hi_, o1, o2 in [(43, 49, .175, .439), (35, 42, .743, .876)]:
    add("6.8절, 그림 19", f"한 번 학습, {lo_}~{hi_}의 time step별 평균", o1, roll.loc[lo_:hi_, "static"].mean(), "e8_shift_recovery.py")
    add("6.8절, 그림 19", f"매 step 재학습, {lo_}~{hi_}의 time step별 평균", o2, roll.loc[lo_:hi_, "expanding"].mean(), "e8_shift_recovery.py")
A = csv("e8_partA.csv").groupby("condition")["pr_auc_46_49"].mean()
for k, old, n in [("train_1_42", .212, "0건"), ("train_1_42_post0.1_w1", .271, "10%"), ("train_1_42_post0.25_w1", .321, "25%"), ("train_1_42_post0.5_w1", .422, "50%"), ("train_1_42_post1_w1", .460, "전부")]:
    add("6.8절, 그림 19", f"43~45의 label {n}를 더했을 때 46~49 PR-AUC", old, A[k], "e8_shift_recovery.py")
one11 = js("report_checks.json")["one_in_one_out"]
for k, old in [("1_30", .701), ("31_34", .663), ("35_42", .893), ("43_49", 0.0)]:
    add("6.8절, 그림 18", f"입력 1개·출력 1개 가운데 불법 비율, {k.replace('_', '~')}", old, one11[k]["illicit_ratio_in_1in1out"], "report_checks.py")
sh = csv("theory_shift.csv").set_index(["period", "group"])
for k, o1, o2 in [("1-34", .923, .219), ("35-42", .911, .120), ("43-49", .118, .006)]:
    add("6.8절, 그림 18", f"불법 중 입력이 1개인 비율, {k}", o1, sh.loc[(k, "single"), "share_of_illicit"], "theory_checks.py")
    add("6.8절, 그림 18", f"입력 1개 가운데 불법 비율, {k}", o2, sh.loc[(k, "single"), "p_illicit_in_group"], "theory_checks.py")

HEAD = (ROOT / "RESULTS_DELTA.head.md").read_text(encoding="utf-8") if (ROOT / "RESULTS_DELTA.head.md").exists() else "# RESULTS_DELTA\n"
same = sum(r[4] == "같음" for r in ROWS)
body = [HEAD.rstrip(), "", "## 항목별 비교", "", f"{len(ROWS)}개 항목 가운데 {same}개는 보고서에 적힌 자릿수까지 같고 {len(ROWS) - same}개가 다르다. 위치는 기존 `final_report.pdf`의 번호다.", "",
        "| 보고서 위치 | 항목 | 보고서 값 | 기준 환경 값 | 차이 | 만든 script |", "|---|---|---:|---:|---:|---|"]
body += ["| " + " | ".join(c.replace("|", "\\|") for c in r[:5]) + f" | `{r[5]}` |" for r in ROWS]
(ROOT / "RESULTS_DELTA.md").write_text("\n".join(body) + "\n", encoding="utf-8")
print(f"{len(ROWS)}개 항목, 다른 것 {len(ROWS) - same}개")
for r in ROWS:
    if r[4] != "같음":
        print(" | ".join(r[:5]))
