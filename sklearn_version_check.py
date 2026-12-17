"""scorecard의 예측이 scikit-learn 버전에 따라 달라지는지 확인한다 (보고서 1장).

실행: python sklearn_version_check.py /경로/scikit-learn-1.9을/설치한/venv/bin/python
결과: results/sklearn_version_check.json
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def scorecard(npz, out):
    import sklearn
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import KBinsDiscretizer
    d, res = np.load(npz), {"version": np.array(sklearn.__version__)}
    for name, kw in [("explicit", {"quantile_method": "averaged_inverted_cdf"}), ("default", {}), ("linear", {"quantile_method": "linear"})]:
        m = make_pipeline(KBinsDiscretizer(n_bins=8, encode="onehot", strategy="quantile", **kw), LogisticRegression(C=0.05, max_iter=3000))
        res[name] = m.fit(d["X"], d["y"]).predict_proba(d["T"])[:, 1]
    np.savez(out, **res)


def main(other):
    import ensemble_model as em
    from sklearn.metrics import average_precision_score as ap
    with tempfile.TemporaryDirectory() as tmp:
        npz = Path(tmp) / "data.npz"
        np.savez(npz, X=em.train_all[em.STABLE].fillna(-1.0).to_numpy(np.float32), y=em.train_all["y"].values,
                 T=em.test[em.STABLE].fillna(-1.0).to_numpy(np.float32))
        r = []
        for py in (sys.executable, other):
            subprocess.run([py, "-W", "ignore", __file__, "--one", str(npz), f"{tmp}/p.npz"], check=True)
            r.append(dict(np.load(f"{tmp}/p.npz")))
    y = em.test["y"].values
    out = {"versions": [str(x["version"]) for x in r]}
    for k in ("explicit", "default", "linear"):
        out[k] = {"max_abs_diff": float(np.abs(r[0][k] - r[1][k]).max()), "test_pr_auc": [float(ap(y, x[k])) for x in r]}
    (em.RES / "sklearn_version_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    scorecard(*sys.argv[2:]) if sys.argv[1] == "--one" else main(sys.argv[1])
