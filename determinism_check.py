"""ensemble의 수치가 실행 조건에 따라 얼마나 달라지는지 잰다 (보고서 1장).

모델 설정은 바꾸지 않고 thread 수, LightGBM의 histogram 방식, OpenBLAS가 쓰는 CPU 명령어 집합만 바꾼다.
각 조건을 새 process에서 실행해 tuning 전후의 CV PR-AUC와 차이, tuning 전 설정의 threshold와 test PR-AUC를 적는다.

실행: python determinism_check.py            결과: results/determinism_check.csv
"""
import hashlib
import json
import os
import subprocess
import sys

CASES = [   # 이름, LightGBM 인자, 환경변수
    ("기준 (thread 4, row-wise)", {}, {}),
    ("기준을 한 번 더", {}, {}),
    ("LightGBM thread 1", {"n_jobs": 1}, {}),
    ("LightGBM thread 8", {"n_jobs": 8}, {}),
    ("LightGBM column-wise histogram", {"force_row_wise": False, "force_col_wise": True}, {}),
    ("LightGBM deterministic 끔", {"deterministic": False, "force_row_wise": False}, {}),
    ("OpenBLAS thread 1", {}, {"OPENBLAS_NUM_THREADS": "1"}),
    ("OpenBLAS Haswell (AVX2) kernel", {}, {"OPENBLAS_CORETYPE": "Haswell"}),
    ("OpenBLAS Nehalem (SSE) kernel", {}, {"OPENBLAS_CORETYPE": "Nehalem"}),
]


def with_params(base, extra):
    return lambda seed: base(seed).set_params(**extra)


def one(extra):
    import numpy as np
    from sklearn.metrics import average_precision_score as ap

    import ensemble_model as em
    sc_t, lg_t = em.tuned_config()
    sha = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:12]
    base = em.blend_cv(em.make_scorecard, with_params(em.LGBM_CW, extra), em.STABLE)
    tuned = em.blend_cv(sc_t, with_params(lg_t, extra), em.STABLE)
    s = [em.score(p)["PR-AUC 평균"] for p in (base[0], tuned[0], base[1], base[2])]
    pe, pa, pb = em.fit_blend(em.train_all, em.STABLE, em.make_scorecard, with_params(em.LGBM_CW, extra))(em.test)
    y = em.test["y"].values
    print("RESULT " + json.dumps({
        "cv_before": s[0], "cv_after": s[1], "gain": s[1] - s[0], "cv_scorecard": s[2], "cv_lightgbm": s[3],
        "threshold": em.oof_threshold(base[0]), "test_pr_auc": ap(y, pe), "test_scorecard": ap(y, pa), "test_lightgbm": ap(y, pb),
        "features_sha": sha(em.dev_f[em.STABLE].to_numpy(np.float64)), "scorecard_sha": sha(pa), "lightgbm_sha": sha(pb)}))


def main():
    import pandas as pd
    rows = []
    for name, extra, env in CASES:
        run = subprocess.run([sys.executable, __file__, "--one", json.dumps(extra)], env={**os.environ, **env}, capture_output=True, text=True)
        line = [x for x in run.stdout.splitlines() if x.startswith("RESULT ")]
        if not line:
            raise SystemExit(run.stderr[-2000:])
        rows.append({"조건": name, **json.loads(line[0][7:])})
        print(name, line[0][7:], flush=True)
    pd.DataFrame(rows).to_csv("results/determinism_check.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    one(json.loads(sys.argv[2])) if "--one" in sys.argv else main()
