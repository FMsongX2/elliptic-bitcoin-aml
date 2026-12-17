# Elliptic 비트코인 불법 거래 탐지

Elliptic 데이터셋에서 불법 거래를 탐지하는 기계학습 팀 프로젝트의 실험 저장소다. 높은 F1을 재현하는 데서 멈추지 않고, 그 수치가 어떤 피처와 평가 설정에 의존하는지를 분해한다.

진행 기록은 [PROGRESS.md](PROGRESS.md)에 날짜순으로 쌓는다.

## 연구 질문

라벨이 부족한 비트코인 거래 그래프에서, 그래프 구조 정보와 라벨의 양은 불법 거래 탐지 성능에 각각 얼마나 기여하는가?

1. 거래 자체 정보만으로 어디까지 탐지되는가?
2. 그래프 구조 정보(이웃 집계, 직접 설계한 피처, GNN)는 성능을 얼마나 올리는가?
3. 라벨 없이, 또는 라벨 일부만으로 어디까지 가능한가?
4. 시간이 지나 범죄 패턴이 바뀌면 모델은 어떻게 무너지는가?
5. 평가 설정(피처에 담긴 미래 정보, 학습 때 보이는 그래프 범위)은 결론을 얼마나 바꾸는가?

## 지금까지의 결과

공통 설정은 time step 1~34 학습, 35~49 평가, 불법 클래스 기준 지표다.

| 실험 | 내용 | 핵심 결과 |
|---|---|---|
| E1 | 규칙 기반, 얕은 결정 트리 | 도메인 규칙 F1 0.09~0.14, 깊이 2 트리 0.739 |
| E2 | LogReg / Random Forest / LightGBM | LightGBM(165개 피처) F1 0.825, PR-AUC 0.808 |
| E3 | 엣지리스트로 만든 그래프 피처 | 최고 F1 0.827. 기존 집계 피처 위에서는 거의 늘지 않는다 |
| X1 | 피처 범위별 기여도 | F1이 거래 자체 21개 0.357, 주소 통계 72개 0.773, 거래 시점에 계산 가능한 57개 0.545 |
| X2 | 학습·테스트 구간 주소 중복 | 테스트 불법 거래 1,083건 중 학습 구간 주소 공유 5건. 합법 거래는 35~42 구간의 37%가 공유 |
| X3 | GraphSAGE 대 같은 피처의 MLP 대 엣지를 섞은 그래프 (양방향 엣지, 이후 거래 포함) | 165개 피처에서 PR-AUC가 MLP 0.670, GraphSAGE 0.731, 섞은 그래프 0.537, LightGBM 0.808 |
| X4 | 주소 단위(Elliptic++)에서 누수 있는 피처와 없는 피처 | 시간 분할을 지키면 LightGBM F1 0.431 대 0.419 |
| X5 | 폐쇄 전후 불법 거래의 피처 변화 | 깊이 2 트리 규칙을 만족하는 불법 거래가 35~42 구간 69.9%, 43~49 구간 0.0% |
| X6 | GAT, GNN 임베딩 + LightGBM (과거 방향 엣지만) | 원 피처 + GAT 임베딩의 PR-AUC가 거래 자체 21개에서 0.422 → 0.605, 설정 B에서 0.587 → 0.617, 설정 A에서 0.808 → 0.702. GraphSAGE 단독은 MLP를 넘지 못한다 |
| E6b-B | 설정 B, label 없이 anomaly score (detector 8종) | 최고 BIRCH PR-AUC 0.299 (random 0.065). 8종 모두 score 방향이 반대 |
| E7 | 설정 B, train label 1-100%만 공개 (Self-training, Label Spreading, cluster 방법, Active learning) | label 1% Self-training 0.544 대 LightGBM 0.489. 5-10%는 label 100% LightGBM(0.593)과 우열 판정 불가 |
| E7c·E7d | 설정 B, hyperparameter config·variant 탐색, test 기간 unlabeled 거래로 adaptation | 일관된 개선 없음 |
| E8 | 설정 B, 43-45의 새 label로 46-49 회복 | 1-42 label만 0.212, 43-45 label 418건 더하면 0.271, 4,182건 전부면 0.460 |
| E8b | 설정 B, 옛 label도 10%일 때 semi-supervised로 더 빨리 회복하나 | Self-training과 LightGBM의 차이 판정 불가 |
| E9 | 설정 B, 새 label 없이 adjustment 6종·Hedge 2종 | 35-49 전체에서 Baseline model(0.599)보다 높은 방법 없음. 폐쇄 뒤를 올리면 폐쇄 전을 내준다 |

43번째 time step(다크마켓 폐쇄로 해석되는 시점) 이후에는 모든 방법의 F1이 0.1 아래로 떨어진다. X1에서 사후 최적 임계값으로도 F1 0.2를 넘지 못해, 임계값이 아니라 순위의 실패다. X5에서 원인을 확인했다. 폐쇄 전 불법 거래의 대부분은 수명이 짧은 입력 주소에서 나오는데, 폐쇄 후 불법 거래에는 이 유형이 없다.

자세한 분석은 [docs/01_문제재정의_문헌_데이터.md](docs/01_문제재정의_문헌_데이터.md)에 있다. 설정 B의 unsupervised·semi-supervised와 43번째 time step 이후 분석은 [docs/02_설정B_unsupervised_semi_supervised.md](docs/02_설정B_unsupervised_semi_supervised.md)에 있다.

최종 보고서는 [report/final_report_latex.pdf](report/final_report_latex.pdf)다. LaTeX 원고는 `report/latex/main.tex`이고 LuaLaTeX으로 조판한다(Overleaf에서는 compiler를 LuaLaTeX으로 고른다). 앞선 판(`report/final_report.md`, `report/final_report.pdf`)에서 고친 문장은 [REPORT_EDITS.md](REPORT_EDITS.md)에, 다시 실행해 달라진 수치는 [RESULTS_DELTA.md](RESULTS_DELTA.md)에 있다.

## 구성

```
run_all.sh                  보고서의 수치와 그림을 처음부터 다시 만든다
common.py                   공통 모듈: 데이터 로드, 시간 분할, 평가, 결과 기록
graph_features.py           엣지리스트 기반 그래프 피처
download_elliptic.py        Elliptic 다운로드와 검증
build_feature_semantics.py  피처 의미 표 생성 (Šafář et al., 2026)
eda_plots.py                E0 EDA
e1_rules.py                 E1 규칙 기반
e2_baseline.py              E2 지도학습 베이스라인
e3_graph_features.py        E3 그래프 피처
x1_feature_scope.py         X1 피처 범위별 기여도
x2_address_overlap.py       X2 주소 중복 (Elliptic++ 필요)
x3_gnn.py                   X3 그래프의 순수 기여 (requirements-gnn.txt)
x4_address_leakage.py       X4 주소 단위 누수 비교 (Elliptic++, 재계산 피처 필요)
x5_drift_profile.py         X5 폐쇄 전후 피처 변화
x6_gat_embedding.py         X6 GAT, GNN 임베딩 + LightGBM (requirements-gnn.txt)
prep.py                     distance-based 방법용 preprocessing (E6b)
detectors.py, detectors_e6b.py  unsupervised detector (E6, E6b)
prep_diagnostics.py         설정 B feature distribution 진단
prep_research_b.py          설정 B distance space 비교 (validation만 사용)
e6_unsupervised.py          E6 unsupervised (165개, e6b_improved.py가 함수를 가져다 쓴다)
e6b_improved.py             E6b unsupervised, --setting B = 57개
e7_semi_supervised.py       E7 semi-supervised (label 1-100%)
e7b_semi_supervised.py      E7b distance space와 label이 적을 때의 threshold
e7c_search.py               E7c hyperparameter config·Self-training variant 탐색 (rolling-origin validation)
e7c_report.py               E7c 선택 규칙 분석
e7c_confirm.py              E7c 대표 방법을 seed 3-5로 다시 실행
e7d_test_time_st.py         E7d test 기간 unlabeled 거래로 Self-training
eval_reliability.py         bootstrap CI, top-k, calibration, ensemble (seed 6개)
e8_shift_recovery.py        E8 43번째 time step 이후 새 label로 회복
e8b_shift_ssl.py            E8b 옛 label도 적을 때의 회복 (semi-supervised)
shift_analysis.py           43번째 time step 전후 cluster·feature 변화 (post-hoc)
minority_analysis.py        single-input·multi-input group별 illicit probability 변화
e9_minority_fix.py          E9 새 label 없는 adjustment 6종
e9_hedge.py                 E9 Baseline model + multi-input specialist model
theory_checks.py            docs/02 8장의 이론 점검
report_tables.py            docs/02의 표를 results/에서 채운다 (--check: 맞는지만 확인)
report_figures.py           docs/02의 그림 (figures/fig01-09)
feature_engineering.py      설정 B 가공 feature (shape, pred, pct)
fe_experiment.py            가공 feature 묶음 비교와 LightGBM regularization
forward_cv.py               time step 1~34 안의 time series cross-validation
run_setting_b_all.ipynb     scorecard + LightGBM ensemble: feature 가공, CV, test 채점, tuning, 오류 분석
ensemble_model.py           위 notebook의 ensemble을 module로 옮긴 것
post_analysis.py            최종 모델의 추가 분석: precision@k, ablation, 재학습, bootstrap
determinism_check.py        thread 수와 BLAS kernel에 따른 ensemble 수치의 차이
sklearn_version_check.py    scikit-learn 버전에 따른 scorecard 예측의 차이
make_results_delta.py       보고서 값과 다시 낸 값의 비교표 (RESULTS_DELTA.md)
blend_extras.py, blend_tuned_test.py  notebook 5~6단계를 옮긴 참고용 script. 실행할 필요가 없다
report_checks.py            최종 보고서의 보조 수치 (results/report_checks.json)
final_report_figures.py     최종 보고서의 그림 (report/figures/)
report/                     최종 보고서 원고, 그림, 빌드 script
tests/                      설정 B 실험과 docs/02 표의 테스트 (pytest)
results/                    실험 결과 CSV
figures/                    그림
docs/                       분석 문서
papers/                     참고 문헌 목록
```

`e*`는 팀 계획의 실험 번호를 따르고, `x*`는 평가 설정을 점검하는 추가 실험이다.

## 실행

```bash
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
bash run_all.sh
```

`run_all.sh`가 데이터를 받는 것부터 그림을 그리는 것까지 순서대로 한다. 인터넷은 데이터를 받을 때만 필요하다.

| 명령 | 다시 만드는 것 | 시간 |
|---|---|---|
| `bash run_all.sh` | 4.2절, 6.1~6.5절, 추가 분석, 그림 | 약 26분 |
| `bash run_all.sh --full` | 6.6절, 6.8절의 실험까지 | 약 2시간 |
| `bash run_all.sh --gpu` | 6.7절의 GNN까지 (`requirements-gnn.txt`와 GPU 필요) | 11분 추가 |
| `python -m pytest tests` | 실험 code와 결과 표의 test | 1분 이내 |

시간은 [ENVIRONMENT.md](ENVIRONMENT.md)의 환경(16코어)에서 잰 값이다. 결과 표는 `results/`에, 보고서의 그림은 `report/figures/`에, 실행한 notebook은 `run_setting_b_all_executed.ipynb`에 생긴다. 단계별 log와 소요 시간은 `logs/`에 남는다. `--full`과 `--gpu`를 주지 않으면 6.6~6.8절의 그림은 저장소에 있는 `results/`의 값으로 그린다.

보고서에 쓰지 않은 실험까지 모두 돌리는 순서는 다음과 같다.

```bash
python download_elliptic.py        # data/elliptic/
python build_feature_semantics.py  # feature_semantics.csv
python e2_baseline.py
python e3_graph_features.py
python e1_rules.py                 # E2, E3 결과를 참고치로 읽는다
python x1_feature_scope.py
python x2_address_overlap.py       # data/ellipticpp/ 필요
python x3_gnn.py                   # GPU 권장, pip install -r requirements-gnn.txt
python x4_address_leakage.py       # data/ellipticpp/, data/ellipticpp_lr/ 필요
python x5_drift_profile.py
python x6_gat_embedding.py         # GPU 권장, 약 25분

# 설정 B (docs/02, 위에서부터 순서대로)
python prep_diagnostics.py --setting B
python prep_research_b.py
python e6b_improved.py --setting B
python e7_semi_supervised.py
python e7b_semi_supervised.py
python e7c_search.py --stage 1
python e7c_search.py --stage 2 --base-config '{"kind":"sup","base":"small","half_life":20,"unsup":true}'
python e7c_search.py --stage 2 --base-config '{"kind":"sup","base":"team","half_life":null,"unsup":false}'
python e7c_report.py
python e7c_confirm.py
python eval_reliability.py         # e7c_search·e7c_confirm이 저장한 results/*.joblib 예측을 읽는다
python e7d_test_time_st.py
python e8_shift_recovery.py
python e8b_shift_ssl.py
python shift_analysis.py
python minority_analysis.py
python e9_minority_fix.py
python e9_hedge.py
python theory_checks.py
python report_figures.py
python report_tables.py
python -m pytest tests            # pip install pytest
```

## 데이터

데이터는 저장소에 넣지 않는다.

| 데이터 | 받는 곳 | 위치 |
|---|---|---|
| Elliptic | `download_elliptic.py` (PyG 미러, `--kaggle`을 주면 Kaggle) | `data/elliptic/` |
| Elliptic++ | https://github.com/git-disl/EllipticPlusPlus (Google Drive) | `data/ellipticpp/Elliptic++ Dataset/` |
| 누수 제거 Elliptic++ 주소 피처 | https://github.com/DukHaanYumCha/Leakage-Resistant-Elliptic_pp | `data/ellipticpp_lr/` |
| 거래 해시 매핑 | https://www.kaggle.com/datasets/alexbenzik/deanonymized-995-pct-of-elliptic-transactions | `data/elliptic_deanon/` |

Elliptic 데이터셋은 CC BY-NC-ND 4.0이다. 가공한 데이터를 재배포하지 않는다.

## 참고

피처 의미는 Šafář et al. (2026)의 복원 결과를 따른다. 문헌 목록은 [papers/README.md](papers/README.md)에 있다.
