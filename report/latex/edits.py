"""최종 보고서의 수정 목록. 숫자는 results/에서 읽어 채운다.

where: 기존 보고서의 위치, old: 원고(final_report.md)의 기존 문장, new: 새 문장.
show_old, show_new: REPORT_EDITS.md에 짧게 적을 때만 쓴다. 그림 20, 21과 표 13~16은 새로 넣은 것이고,
보고서에 찍히는 번호는 LaTeX이 나온 순서대로 다시 매긴다.
"""
import json
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[2] / "results"
TABLE_SPEC = {
    "1": "L{26mm}L{46mm}Y", "2": "L{34mm}Y", "3": "L{30mm}rY", "4": "L{28mm}L{26mm}rrr", "5": "L{52mm}Y", "6": "L{50mm}Y",
    "7": "L{34mm}L{28mm}Yr", "8": "L{22mm}YY", "9": "L{22mm}L{34mm}rrrrr", "10": "L{64mm}Y", "11": "L{32mm}Y", "12": "L{40mm}YL{16mm}",
    "13": "L{46mm}Y", "14": "L{16mm}L{56mm}rrrrr", "15": "L{34mm}rrrr",
}


def csv(n, **k):
    return pd.read_csv(R / n, encoding="utf-8-sig", **k)


def f(x, d=3):
    return f"{x:.{d}f}"


def sg(x, d=3):
    return f"{x:+.{d}f}".replace("-", "−").replace("+", "")


J = json.loads((R / "blend_extras_summary.json").read_text(encoding="utf-8"))
P = json.loads((R / "post_analysis.json").read_text(encoding="utf-8"))
assert P["final_model"]["choice"] == "base", "최종 모델 판정이 바뀌었다. 문장을 다시 써야 한다."
before, after = J["base_blend_cv"]["PR-AUC 평균"], J["tuning"]["best_both_cv"]["PR-AUC 평균"]
B = csv("blend_tuned_test.csv")
b, t = B.iloc[0:3].set_index("기간"), B.iloc[3:6].set_index("기간")
W = "35~49"
IMB = {x["이름"]: x["PR-AUC 평균"] for x in J["imbalance"]["table"]}
THM = {x["방식"]: x["F1 평균"] for x in J["threshold"]["table"]}
valid = csv("m_validation.csv")
topk = csv("post_precision_at_k.csv").set_index(["period", "k"])
conf = csv("post_confusion.csv").set_index("period")
abl = csv("post_ablation.csv")
A = {(r["features"], r["model"]): r for _, r in abl.iterrows()}
same = csv("post_f1_same_rule.csv").set_index("features")
boot = csv("post_bootstrap.csv")
err = csv("post_errors_by_shape.csv")
err = err[err["model"] == "base"].set_index(["period", "shape"])
ret = P["retrain"]
fwd = csv("forward_cv_summary.csv").set_index(["model", "variant"])
reg_cv = fwd.loc[("LightGBM 규제", "B0 time"), "PR-AUC 평균"]
H = ["PR-AUC h1~4", "PR-AUC h5~8", "PR-AUC h9~15"]
m_test = csv("m_test_results.csv")
m_test = m_test.set_index(m_test["모델"].str.strip())
strict = m_test.loc["변형: 엄격한 과거 기준"]
cv_lg, cv_sc = A[(149, "LightGBM")]["PR-AUC 평균"], A[(149, "scorecard")]["PR-AUC 평균"]
det = csv("determinism_check.csv").set_index("조건")
det_base = det.loc["기준 (thread 4, row-wise)"]
r42, r49 = P["retrain"]["35~42"], P["retrain"]["43~49"]
sk = json.loads((R / "sklearn_version_check.json").read_text(encoding="utf-8"))
timing = json.loads((Path(__file__).resolve().parent / "run_time.json").read_text(encoding="utf-8"))


def ci(i):
    r = boot.iloc[i]
    return sg(r["diff"]), f"{sg(r['ci_low'])}~{sg(r['ci_high'])}", r


tp = {p: int(conf.loc[p, "TP"]) for p in ("35~42", "43~49")}
pos = {p: int(conf.loc[p, "TP"] + conf.loc[p, "FN"]) for p in ("35~42", "43~49")}
fp_all = int(err["FP"].sum())
fp_12 = int(err.xs("1in2out", level=1)["FP"].sum())
early, late = err.loc["35~42"], err.loc["43~49"]
x6 = csv("x6_gat_embedding.csv").set_index(["variant", "encoder", "inputs"])["pr_auc_35_49"]
x3 = csv("x3_gnn.csv").set_index(["variant", "graph"])["pr_auc_35_49"]
st_cv = J["self_training"]["cv"]["PR-AUC 평균"]
EDITS = []


def e(where, old, new, **show):
    EDITS.append({"where": where, "old": old, "new": new, **show})


exec((Path(__file__).resolve().parent / "sentences.py").read_text(encoding="utf-8"))
exec((Path(__file__).resolve().parent / "edits_text.py").read_text(encoding="utf-8"))
