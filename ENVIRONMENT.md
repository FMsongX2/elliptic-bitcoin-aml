# 기준 환경

`final-repro` branch의 수치는 모두 아래 환경에서 냈다.

| 항목 | 값 |
|---|---|
| OS | Ubuntu 26.04.1 LTS, kernel 7.0.0-44-generic, glibc 2.43 |
| CPU | AMD Ryzen 9 9950X3D, 16코어 32 thread |
| RAM | 121 GB |
| GPU | NVIDIA GeForce RTX 5090 32 GB, driver 580.178.04 (CUDA 13.0) |
| Python | 3.11.3 (python-build-standalone 20230507) |
| 공통 라이브러리 | numpy 2.3.5, pandas 2.3.3, scikit-learn 1.7.2, scipy 1.17.1, joblib 1.6.0, lightgbm 4.7.0, matplotlib 3.10.7, networkx 3.5 |
| notebook, test | nbconvert 7.17.2, ipykernel 7.4.0, pytest 9.2.0 |
| GNN (별도 venv) | torch 2.11.0 (CUDA 12.8 wheel), torch_geometric 2.8.1 |
| BLAS | OpenBLAS 0.3.30 (numpy, scipy wheel에 포함된 것, SkylakeX kernel) |

전체 package 목록은 `requirements-lock.txt`(`pip freeze`)에 있다. 시스템 package는 설치하지 않았다.

## 설치

```bash
python3.11 -m venv venv
venv/bin/pip install -r requirements.txt -r requirements-dev.txt
# GNN 실험을 돌릴 때만
venv/bin/pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
venv/bin/pip install -r requirements-gnn.txt
```

## 같은 결과를 내기 위한 설정

`run_all.sh`가 아래 환경변수를 정한다. script를 하나씩 실행할 때는 직접 넣는다.

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OMP_THREAD_LIMIT=8
```

- `OMP_THREAD_LIMIT=8`은 수치가 아니라 시간 때문에 넣었다. `n_jobs=-1`인 LightGBM이 논리 코어 32개를 모두 쓰면 학습 한 번이 몇 분까지 늘어난다.
- notebook, `ensemble_model.py`, `e7_semi_supervised.py`, `e7c_search.py`, `e9_minority_fix.py`, `shift_analysis.py`의 LightGBM에는 `deterministic=True, force_row_wise=True`와 고정한 thread 수를 넣었다. 4.2절과 6.1~6.3절의 script는 보고서 값이 이미 재현되므로 모델 설정을 건드리지 않았다.
- `KBinsDiscretizer`의 `quantile_method`는 모든 호출에 `"averaged_inverted_cdf"`로 적혀 있다.
