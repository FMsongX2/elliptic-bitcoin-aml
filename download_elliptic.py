"""Elliptic Bitcoin 데이터셋 다운로드와 검증.

기본 경로는 PyTorch Geometric 공개 미러(data.pyg.org)다. 인증이 필요 없다.
--kaggle을 주면 Kaggle API를 먼저 쓰고, 인증이나 패키지가 없어 실패하면 미러로 넘어간다.
파일이 이미 있으면 받지 않고 검증만 한다.

실행: python download_elliptic.py [--kaggle]
결과: data/elliptic/ 아래에 CSV 3개
"""
import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data" / "elliptic"
FILES = ["elliptic_txs_features.csv", "elliptic_txs_edgelist.csv", "elliptic_txs_classes.csv"]
KAGGLE_DATASET = "ellipticco/elliptic-data-set"
PYG_MIRROR = "https://data.pyg.org/datasets/elliptic"
N_NODES, N_EDGES = 203_769, 234_355
N_ILLICIT, N_LICIT, N_UNKNOWN = 4_545, 42_019, 157_205


def download_from_kaggle():
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(KAGGLE_DATASET, path=DATA_DIR, unzip=True)
    # Kaggle 압축은 elliptic_bitcoin_dataset/ 하위 폴더에 풀리므로 위로 옮긴다
    for f in FILES:
        for found in DATA_DIR.rglob(f):
            if found.parent != DATA_DIR:
                found.replace(DATA_DIR / f)


def download_from_pyg_mirror():
    for f in FILES:
        if (DATA_DIR / f).exists():
            print(f"[skip] {f} 이미 존재")
            continue
        zip_path = DATA_DIR / f"{f}.zip"
        print(f"[download] {PYG_MIRROR}/{f}.zip", flush=True)
        urllib.request.urlretrieve(f"{PYG_MIRROR}/{f}.zip", zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(DATA_DIR)
        zip_path.unlink()


def verify():
    features = pd.read_csv(DATA_DIR / FILES[0], header=None)
    edges = pd.read_csv(DATA_DIR / FILES[1])
    labels = pd.read_csv(DATA_DIR / FILES[2])["class"].astype(str).value_counts()
    checks = [("node x 열", features.shape, (N_NODES, 167)), ("edge", len(edges), N_EDGES),
              ("time step", (features[1].min(), features[1].max()), (1, 49)),
              ("불법 label", labels["1"], N_ILLICIT), ("합법 label", labels["2"], N_LICIT),
              ("label 있음", labels["1"] + labels["2"], N_ILLICIT + N_LICIT), ("label 없음", labels["unknown"], N_UNKNOWN)]
    for name, got, want in checks:
        ok = tuple(got) == want if isinstance(want, tuple) else got == want
        print(f"{name}: {got} (예상 {want}) {'OK' if ok else '불일치'}")
        assert ok, f"{name}이 예상과 다르다. {DATA_DIR}를 지우고 다시 받는다"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaggle", action="store_true", help="Kaggle API를 먼저 쓴다 (실패하면 공개 미러)")
    args = ap.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if all((DATA_DIR / f).exists() for f in FILES):
        print("파일이 모두 있다. 검증만 한다.")
    else:
        if args.kaggle:
            try:
                download_from_kaggle()
            except (Exception, SystemExit) as e:  # kaggle 패키지는 인증이 없으면 SystemExit을 낸다
                print(f"Kaggle 다운로드 실패({type(e).__name__}). 공개 미러로 받는다.")
        if not all((DATA_DIR / f).exists() for f in FILES):
            download_from_pyg_mirror()
    verify()
    print(f"완료: {DATA_DIR}")


if __name__ == "__main__":
    sys.exit(main())
