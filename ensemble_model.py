"""run_setting_b_all.ipynb 4단계의 ensemble(feature 가공, 안정성 점검, 전진 검증, 학습)을 module로 옮긴 것.

추가 분석(post_analysis.py, determinism_check.py)이 notebook을 다시 실행하지 않고 같은 함수를 쓰게 한다.
함수 본문은 notebook의 cell과 같다. 같은 예측이 나오는지는 post_analysis.py가 시작할 때
results/m_test_predictions.csv, results/blend_extras_summary.json과 비교해 확인한다.

    from ensemble_model import dev, test, STABLE, RAW, run_cv, score, fit_blend
"""
import json
import os
import warnings

os.environ["PYTHONWARNINGS"] = "ignore"

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer

from common import BASE, DARK_MARKET_STEP, NBR_IN, TEST_STEPS, TX, load_dataset, load_edges, z_to_count
from graph_features import build_past_graph_features

warnings.filterwarnings("ignore")

N_JOBS = 8                      # 동시에 학습하는 모델 수 (예측값에는 영향이 없다)
SEEDS = (0, 1, 2)               # 검증용 seed
FINAL_SEEDS = (0, 1, 2, 3, 4)   # 최종 LightGBM의 seed (평균)
RES, FIG = BASE / "results", BASE / "figures"

df_all = load_dataset(labeled_only=False)
edges = load_edges()
is_lab = df_all["y"].notna().values


# ---- feature 가공 (notebook 1장)
STEP0_BLOCK, STRIDE = 391_200, 2016
AFFINE = {   # z → BTC (기울기, 절편). 사토시 단위까지 맞도록 전체 정밀도로 적는다
    "local_0": (158.53961614979636, 27.424606039228657),      # 거래 금액
    "local_1": (0.003863237109353783, 0.0008134145375891326), # 수수료
    "local_7": (154.95285232436652, 25.35739216423343),       # 입력 금액 최솟값
    "local_8": (157.15537929625287, 26.63160914847197),       # 입력 금액 최댓값
    "local_10": (155.12596873124446, 25.74307707460844),      # 입력 금액 평균
    "local_15": (10.967286910576039, 0.6295355371031877),     # 출력 금액 최솟값
    "local_16": (154.2064249964282, 26.392485792178636),      # 출력 금액 최댓값
    "local_18": (66.95687375555653, 11.802101672840028),      # 출력 금액 평균
}
HEIGHT_AGG7 = (30705.62, 437070.73)        # agg_7 → 블록 높이


def level(z):
    """등간격 값을 0부터 시작하는 정수 수준으로 바꾼다."""
    u = np.unique(z)
    d = np.diff(u)
    return np.rint((z - u[0]) / d[d > 1e-9].min())


def safe_div(a, b):
    return np.divide(a, b, out=np.full(len(a), np.nan), where=np.abs(b) > 1e-12)


def chain_length(flag, pred):
    """flag가 참인 거래가 과거 방향(유일한 선행 거래)으로 몇 번 연속됐는지."""
    chain, has = flag.astype(int), pred >= 0
    for _ in range(len(flag)):
        prev = np.zeros_like(chain)
        prev[has] = chain[pred[has]]
        new = np.where(flag, 1 + prev, 0)
        if np.array_equal(new, chain):
            break
        chain = new
    return chain


def build_features(df, edges):
    """설정 B의 정보(TX, NBR_IN, 과거 쪽 연결)만으로 가공 피처를 만든다. 라벨은 쓰지 않는다."""
    n, f, step = len(df), {}, df["time_step"].values

    # ---- 개수와 거래 모양
    n_in, n_out = z_to_count(df["local_3"].values), z_to_count(df["local_4"].values)
    u_in, u_out = z_to_count(df["local_5"].values), z_to_count(df["local_13"].values)
    f["cnt_n_in"], f["cnt_n_out"], f["cnt_u_in"], f["cnt_u_out"] = n_in, n_out, u_in, u_out
    f["cnt_1in1out"] = ((n_in == 1) & (n_out == 1)).astype(int)
    f["cnt_1out"] = (n_out == 1).astype(int)
    f["cnt_2out"] = (n_out == 2).astype(int)
    f["cnt_out_minus_in"] = n_out - n_in
    f["cnt_log_out_in"] = np.log(n_out / n_in)
    f["cnt_in_addr_per_input"] = u_in / n_in
    f["cnt_out_addr_per_output"] = u_out / n_out
    est_size = 148.0 * n_in + 34.0 * n_out + 10.0                 # 바이트 (P2PKH 기준 추정)

    # ---- 금액 (BTC)
    dec = {c: a * df[c].values + b for c, (a, b) in AFFINE.items()}
    total, fee = dec["local_0"], dec["local_1"]
    in_min, in_max, in_mean = dec["local_7"], dec["local_8"], dec["local_10"]
    out_min, out_max, out_mean = dec["local_15"], dec["local_16"], dec["local_18"]
    in_total, out_total = in_mean * n_in, out_mean * n_out
    f["val_log_total"] = np.log10(np.clip(total, 1e-8, None))
    f["val_log_fee"] = np.log10(np.clip(fee, 1e-8, None))
    f["val_fee_frac"] = safe_div(fee, np.clip(in_total, 1e-8, None))
    f["val_feerate_est"] = fee * 1e8 / est_size                   # sat/byte (추정)
    f["val_fee_per_output"] = fee / n_out
    f["val_out_max_share"] = safe_div(out_max, out_total)
    f["val_out_min_share"] = safe_div(out_min, out_total)
    f["val_in_max_share"] = safe_div(in_max, in_total)
    f["val_in_min_share"] = safe_div(in_min, in_total)
    f["val_log_out_max"] = np.log10(np.clip(out_max, 1e-8, None))
    f["val_log_out_min"] = np.log10(np.clip(out_min, 1e-8, None))
    f["val_log_in_max"] = np.log10(np.clip(in_max, 1e-8, None))
    for name, v in [("total", total), ("out_max", out_max), ("out_min", out_min), ("fee", fee)]:
        cur = np.rint(np.clip(v, 0, None) * 1e8).astype(np.int64)
        tz = np.zeros(n, dtype=int)                               # 사토시 단위 끝자리 0의 개수 (딱 떨어지는 금액)
        for _ in range(8):
            more = (cur > 0) & (cur % 10 == 0)
            tz += more
            cur = np.where(more, cur // 10, cur)
        f[f"val_round_{name}"] = tz

    # ---- 코인 나이 (블록 수)
    h_max = np.rint(HEIGHT_AGG7[0] * df["agg_7"].values + HEIGHT_AGG7[1])
    single_in = n_in == 1          # 입력이 1개면 최솟값 = 최댓값 = 평균. 이 관계로 agg_6, agg_9의 눈금을 agg_7에 맞춘다
    h_min = np.rint(np.polyval(np.polyfit(df["agg_6"].values[single_in], h_max[single_in], 1), df["agg_6"].values))
    h_mean = np.polyval(np.polyfit(df["agg_9"].values[single_in], h_max[single_in], 1), df["agg_9"].values)
    h_min = np.minimum(h_min, h_max)
    ref = pd.Series(h_max).groupby(step).transform("max").values   # 그 step에서 관측된 가장 최근 블록
    f["age_young"] = np.clip(ref - h_max, 0, None)                 # 가장 최근에 받은 코인의 나이
    f["age_old"] = np.clip(ref - h_min, 0, None)
    f["age_mean"] = np.clip(ref - h_mean, 0, None)
    f["age_span"] = np.clip(h_max - h_min, 0, None)
    f["age_log_young"] = np.log10(1 + f["age_young"])
    f["age_log_old"] = np.log10(1 + f["age_old"])
    f["age_young_lt_window"] = (f["age_young"] <= 16).astype(int)  # 같은 창 안에서 받은 코인을 바로 씀
    f["age_young_lt_day"] = (f["age_young"] <= 144).astype(int)

    # ---- 시장 수준 대비 상대값 (rel_: 같은 창 중앙값, relp_: 직전 step 중앙값)
    levels = {"feerate": np.log10(np.clip(f["val_feerate_est"], 1e-3, None)), "fee": f["val_log_fee"],
              "total": f["val_log_total"], "out_max": f["val_log_out_max"], "out_min": f["val_log_out_min"],
              "in_max": f["val_log_in_max"]}
    steps_sorted = np.sort(np.unique(step))
    for name, v in levels.items():
        med = pd.Series(v).groupby(step).median()
        f[f"rel_{name}"] = v - med.reindex(step).values
        prev = med.shift(1).reindex(steps_sorted)
        prev.iloc[0] = med.iloc[0]
        f[f"relp_{name}"] = v - prev.reindex(step).values
    f["rel_feerate_rank"] = pd.Series(f["val_feerate_est"]).groupby(step).rank(pct=True).values
    f["rel_total_rank"] = pd.Series(total).groupby(step).rank(pct=True).values

    # ---- 과거 쪽 연결 (데이터셋 엣지의 선행 거래)
    pos = pd.Series(np.arange(n), index=df["txId"].values)
    src, dst = pos.loc[edges["txId1"]].values, pos.loc[edges["txId2"]].values
    P = sp.csr_matrix((np.ones(len(src)), (dst, src)), shape=(n, n))     # P[i, j] = 1: j가 i의 선행 거래
    in_deg = np.asarray(P.sum(axis=1)).ravel()
    Pn = sp.diags(np.divide(1.0, in_deg, out=np.zeros(n), where=in_deg > 0)) @ P
    pred = np.full(n, -1)
    single = np.flatnonzero(in_deg == 1)
    pred[single] = P.indices[P.indptr[single]]
    f["anc_in_share"] = np.clip(in_deg / n_in, 0, 1)                # 입력 중 같은 창 안 선행 거래에서 온 비중
    f["anc_has_parent"] = (in_deg > 0).astype(int)
    f["anc_chain_1in1out"] = chain_length((n_in == 1) & (n_out == 1), pred)
    f["anc_chain_1in"] = chain_length(n_in == 1, pred)
    depth = np.zeros(n)
    for _ in range(200):                                            # 창 안에서 가장 긴 과거 경로 길이
        new = np.where(in_deg > 0, 1 + np.asarray(P.multiply(depth[None, :]).max(axis=1).todense()).ravel(), 0)
        if np.array_equal(new, depth):
            break
        depth = new
    f["anc_depth"] = depth
    par = np.column_stack([f["age_young"], f["age_old"], f["cnt_1in1out"], f["cnt_1out"], n_out, n_in,
                           f["val_log_total"], f["val_feerate_est"], f["val_out_max_share"]])
    M1 = Pn @ np.nan_to_num(par)
    for j, name in enumerate(["age_young", "age_old", "is_1in1out", "is_1out", "n_out", "n_in", "log_total",
                              "feerate", "out_max_share"]):
        f[f"anc_p1_{name}"] = np.where(in_deg > 0, M1[:, j], np.nan)

    # ---- 선행 거래 집계(NBR_IN)를 같은 단위로 되돌려 자기 거래와 비교
    one = np.flatnonzero((n_in == 1) & (in_deg == 1))     # 입력 1개 + 그 선행 거래가 창 안에 있음 → 집계 = 그 거래의 값
    cal = {a: np.polyfit(df[a].values[one], df[l].values[pred[one]], 1) for a, l in [("agg_3", "local_0"), ("agg_15", "local_1")]}
    par_value = AFFINE["local_0"][0] * np.polyval(cal["agg_3"], df["agg_3"].values) + AFFINE["local_0"][1]
    par_fee = AFFINE["local_1"][0] * np.polyval(cal["agg_15"], df["agg_15"].values) + AFFINE["local_1"][1]
    f["par_log_value_mean"] = np.log10(np.clip(par_value, 1e-8, None))
    f["par_log_fee_mean"] = np.log10(np.clip(par_fee, 1e-8, None))
    f["par_value_ratio"] = np.log10(np.clip(total, 1e-8, None) / np.clip(par_value, 1e-8, None))
    f["par_fee_ratio"] = np.log10(np.clip(fee, 1e-8, None) / np.clip(par_fee, 1e-8, None))
    for name, v in [("par_value", f["par_log_value_mean"]), ("par_fee", f["par_log_fee_mean"])]:
        f[f"rel_{name}"] = v - pd.Series(v).groupby(step).median().reindex(step).values
    for name, c, off in [("min_n_in", "agg_24", 0), ("max_n_in", "agg_25", 0), ("min_n_out", "agg_30", 1), ("max_n_out", "agg_31", 1)]:
        f[f"par_{name}"] = level(df[c].values) + off      # 입력 수 = 수준(0 = 코인베이스), 출력 수 = 수준 + 1
    f["par_all_1out"] = (f["par_max_n_out"] == 1).astype(int)
    f["par_all_1in"] = ((f["par_max_n_in"] == 1) & (f["par_min_n_in"] == 1)).astype(int)
    f["par_coinbase"] = (f["par_min_n_in"] == 0).astype(int)        # 채굴 보상을 직접 쓰는 거래

    out = pd.DataFrame(f)
    out.insert(0, "txId", df["txId"].values)
    checks = {"total": total, "fee": fee, "n_in": n_in, "n_out": n_out, "in_deg": in_deg, "pred": pred}
    return out.merge(build_past_graph_features(df, edges), on="txId", how="left"), checks   # + 팀의 p_*, pin_*, p2in_*


feats, chk = build_features(df_all, edges)


# ---- 안정성 점검 (notebook 2장)
TREND_MAX, ETA2_MAX = 0.2, 0.15      # 넘으면 '시점에 따라 변함'

scr = df_all.loc[df_all["time_step"] <= 34, ["txId", "time_step"] + TX + NBR_IN].merge(feats, on="txId")   # 1~34만. 테스트 구간은 보지 않는다
rows = []
for c in [c for c in scr.columns if c not in ("txId", "time_step")]:
    v = scr[c].astype(float)
    m = v.notna()
    vv, ss = v[m], scr["time_step"][m]
    gm = vv.groupby(ss).agg(["mean", "size"])
    tot = float(((vv - vv.mean()) ** 2).sum())
    eta2 = float((gm["size"] * (gm["mean"] - vv.mean()) ** 2).sum() / tot) if tot > 0 else 0.0
    trend = abs(float(vv.rank().corr(ss.rank()))) if vv.nunique() > 1 else 0.0
    rows.append({"피처": c, "추세 |ρ|": trend, "η²": eta2})
stab = pd.DataFrame(rows)
stab["시점에 따라 변함"] = (stab["추세 |ρ|"] > TREND_MAX) | (stab["η²"] > ETA2_MAX)
UNSTABLE = set(stab.loc[stab["시점에 따라 변함"], "피처"])


def cols_of(*prefixes):
    return [c for c in feats.columns if c.startswith(prefixes)]


RAW = TX + NBR_IN                                                       # 팀 설정 B 그대로 (57개)
ENG = cols_of("cnt_", "val_", "age_", "rel_", "par_", "anc_", "p_")     # 가공 피처 (relp_ 제외)
GRAPH = cols_of("pin_", "p2in_")                                        # 팀의 조상 거래 평균
keep = lambda cols: [c for c in cols if c not in UNSTABLE]

SETS = {
    "raw (팀 설정 B 57개)": RAW,
    "raw_stable (raw에서 변하는 피처 제외)": keep(RAW),
    "plus (raw + 가공 피처 전부)": RAW + ENG,
    "stable (안정 피처만)": keep(RAW + ENG + GRAPH),
}

lab = df_all.loc[is_lab, ["txId", "time_step", "y"] + RAW].merge(feats, on="txId").reset_index(drop=True)
lab["y"] = lab["y"].astype(int)
dev = lab[lab["time_step"] <= 34].reset_index(drop=True)     # 개발용: 1~34. 9장 전까지는 이것만 쓴다
dev_f = dev.fillna(-1.0)                                     # 결측을 받지 않는 모델용 (선행 거래 없음 등 → -1)
STABLE = SETS["stable (안정 피처만)"]
train_all = lab[lab["time_step"] <= 34].reset_index(drop=True)
test = lab[lab["time_step"] >= 35].reset_index(drop=True)


# ---- 전진 검증 (notebook 3장)
FOLD_CUTS, NEXT = [14, 18, 22, 26, 30], 4
BUCKETS = [(1, 4), (5, 8), (9, 15)]
Y, STEP = dev["y"].values, dev["time_step"].values
FOLDS = {T: {"train": STEP <= T, "next": (STEP > T) & (STEP <= T + NEXT), "long": STEP > T} for T in FOLD_CUTS}


def best_f1(y, prob):
    """라벨을 보고 고른 임계값의 F1 (도달 가능한 상한, 진단용)."""
    p, r, _ = precision_recall_curve(y, prob)
    return float((2 * p * r / np.clip(p + r, 1e-12, None)).max())


def tune_threshold(y, prob):
    """F1이 최대인 임계값. 후보는 예측값의 분위수라서 확률 눈금이 달라도 쓸 수 있다."""
    grid = np.unique(np.quantile(prob, np.linspace(0.30, 0.999, 500)))
    return float(grid[int(np.argmax([f1_score(y, prob >= t, zero_division=0) for t in grid]))])


def run_cv(make_model, cols, seeds=SEEDS, fill=False):
    """폴드별 예측 {T: 배열}. 학습 행은 NaN, 시드 평균."""
    X = (dev_f if fill else dev)[cols].to_numpy(dtype=np.float32)
    jobs = [(T, s) for T in FOLD_CUTS for s in seeds]

    # 함수 안에서 정의해 joblib worker가 이 module을 import(데이터 다시 읽기)하지 않게 한다
    def _fit_predict(make_model, X, y, tr, ev, seed):
        return make_model(seed).fit(X[tr], y[tr]).predict_proba(X[ev])[:, 1]

    res = Parallel(n_jobs=N_JOBS)(delayed(_fit_predict)(make_model, X, Y, FOLDS[T]["train"], FOLDS[T]["long"], s) for T, s in jobs)
    preds = {T: np.full(len(dev), np.nan) for T in FOLD_CUTS}
    for T in FOLD_CUTS:
        preds[T][FOLDS[T]["long"]] = np.mean([p for (t, _), p in zip(jobs, res) if t == T], axis=0)
    return preds


def score(preds, folds=FOLD_CUTS):
    """예측 거리별 PR-AUC와, 과거에서 정한 임계값을 적용한 F1."""
    out = {}
    for lo, hi in BUCKETS:
        aps, f1s = [], []
        for T in folds:
            m = (STEP >= T + lo) & (STEP <= min(T + hi, 34))
            if m.sum() == 0 or Y[m].sum() == 0:
                continue
            aps.append(average_precision_score(Y[m], preds[T][m]))
            past = [t for t in folds if t < T]
            if past:
                th = tune_threshold(np.concatenate([Y[FOLDS[t]["next"]] for t in past]),
                                    np.concatenate([preds[t][FOLDS[t]["next"]] for t in past]))
                f1s.append(f1_score(Y[m], preds[T][m] >= th, zero_division=0))
        out[f"PR-AUC h{lo}~{hi}"] = float(np.mean(aps))
        out[f"F1 h{lo}~{hi}"] = float(np.mean(f1s))
    out["PR-AUC 평균"] = float(np.mean([out[f"PR-AUC h{lo}~{hi}"] for lo, hi in BUCKETS]))
    out["F1 평균"] = float(np.mean([out[f"F1 h{lo}~{hi}"] for lo, hi in BUCKETS]))
    v = FOLDS[30]["next"]
    out["공식 검증 PR-AUC"] = float(average_precision_score(Y[v], preds[30][v]))
    return out


def oof(preds):
    """각 폴드의 다음 4 step 예측을 이어 붙인 것 (step 15~34)."""
    out = np.full(len(dev), np.nan)
    for T in FOLD_CUTS:
        out[FOLDS[T]["next"]] = preds[T][FOLDS[T]["next"]]
    return out


# ---- 모델 (notebook 4장, 6장, 9장)
def lgbm(n_estimators=500, learning_rate=0.05, num_leaves=31, min_child_samples=20, colsample_bytree=0.5, reg_lambda=0.0, **kw):
    def make(seed):
        return lgb.LGBMClassifier(n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
                                  min_child_samples=min_child_samples, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=colsample_bytree, reg_lambda=reg_lambda, random_state=seed,
                                  n_jobs=4, deterministic=True, force_row_wise=True, verbose=-1, **kw)
    return make


LGBM_DEFAULT = lgbm()                                                     # 팀 E2 설정
LGBM_MID = lgbm(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40, reg_lambda=5.0)

LGBM_CW = lgbm(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40, reg_lambda=5.0, class_weight="balanced")


def make_scorecard(seed=0):
    return make_pipeline(KBinsDiscretizer(n_bins=8, encode="onehot", strategy="quantile", quantile_method="averaged_inverted_cdf"),
                         LogisticRegression(C=0.05, max_iter=3000))


def make_scorecard_of(C, bins):
    """설정이 다른 scorecard를 만드는 함수를 돌려준다 (tuning 후 설정용)."""
    def make(seed=0):
        return make_pipeline(KBinsDiscretizer(n_bins=int(bins), encode="onehot", strategy="quantile",
                                              quantile_method="averaged_inverted_cdf"),
                             LogisticRegression(C=float(C), max_iter=3000))
    return make


def tuned_config():
    """tuning 후 설정의 (scorecard 함수, LightGBM 함수). results/blend_extras_summary.json에서 읽는다."""
    t = json.loads((RES / "blend_extras_summary.json").read_text(encoding="utf-8"))["tuning"]
    ints = ("num_leaves", "min_child_samples", "n_estimators")
    cfg = {k: (int(v) if k in ints else float(v)) for k, v in t["best_lgbm"].items()}
    return (make_scorecard_of(t["best_scorecard"]["C"], t["best_scorecard"]["bins"]),
            lgbm(class_weight="balanced", **cfg))


def blend_cv(make_sc, make_lg, cols):
    """두 모델의 전진 검증 예측. 반환: (ensemble, scorecard, LightGBM)"""
    p_sc = run_cv(make_sc, cols, seeds=(0,), fill=True)
    p_lg = run_cv(make_lg, cols)
    return {T: (p_sc[T] + p_lg[T]) / 2 for T in FOLD_CUTS}, p_sc, p_lg


def oof_threshold(preds):
    """전진 검증 예측(time step 15~34)에서 F1이 최대인 threshold."""
    o = oof(preds)
    m = np.isfinite(o)
    return tune_threshold(Y[m], o[m])


def fit_blend(train_df, cols, make_sc=make_scorecard, make_lg=LGBM_CW, seeds=FINAL_SEEDS):
    """최종 설정의 두 모델을 학습한다. 반환: predict(df) → (ensemble, scorecard, LightGBM) 확률"""
    ytr = train_df["y"].values
    sc = make_sc().fit(train_df[cols].fillna(-1.0).to_numpy(np.float32), ytr)
    lgs = [make_lg(s).fit(train_df[cols].to_numpy(np.float32), ytr) for s in seeds]

    def predict(d):
        p_sc = sc.predict_proba(d[cols].fillna(-1.0).to_numpy(np.float32))[:, 1]
        p_lg = np.mean([m.predict_proba(d[cols].to_numpy(np.float32))[:, 1] for m in lgs], axis=0)
        return (p_sc + p_lg) / 2, p_sc, p_lg
    return predict
