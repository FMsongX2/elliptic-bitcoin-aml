# 보고서 값과 기준 환경 값의 비교

## 최종 모델 판정이 바뀌었다

보고서는 "CV PR-AUC가 0.01 이상 오를 때만 설정을 바꾼다"는 규칙을 미리 정해 두었다. 이 규칙을 기준 환경의 값에 그대로 적용했다.

| | tuning 전 CV PR-AUC | tuning 후 CV PR-AUC | 오른 폭 | 판정 |
|---|---:|---:|---:|---|
| 보고서(팀이 처음 실행한 컴퓨터) | 0.7787 | 0.7926 | +0.0139 | tuning 후 채택 |
| 이전 Linux 재실행 | 0.7804 | 0.7898 | +0.0094 | tuning 전 유지 |
| **기준 환경(ENVIRONMENT.md)** | **0.7804** | **0.7898** | **+0.0094** | **tuning 전 유지** |

오른 폭이 0.01에 못 미치므로 **최종 모델은 tuning 전 설정의 ensemble**이다. 탐색에서 뽑힌 설정은 세 실행이 모두 같고, CV 점수만 조금 다르다. 같은 컴퓨터에서 OpenBLAS의 계산 kernel을 Nehalem용으로 바꾸면 오른 폭이 +0.0118이 되어 판정이 뒤집힌다(`results/determinism_check.csv`). 다만 Nehalem에서 낸 값도 보고서 값과 같지는 않으므로, 처음 컴퓨터와 차이가 난 원인이 kernel이라고 확인된 것은 아니다.

test 점수는 이 판정에 쓰지 않았다. 참고로 tuning 후 설정의 test PR-AUC(0.647)가 tuning 전(0.641)보다 높지만, 차이의 bootstrap 95% 신뢰구간은 −0.005~0.020으로 0을 포함한다.

이 판정 때문에 고쳐야 하는 위치는 다음과 같다. 새 문장은 `REPORT_EDITS.md`에 있고 `report/final_report_latex.pdf`에는 이미 반영했다.

- 초록: 최종 모델의 점수와 tuning에 대한 문장
- 6.4절: 단일 모델과 ensemble의 CV PR-AUC, 표 8의 threshold, 표 9 전체
- 6.5절: tuning 결과와 판정, 불균형 처리와 threshold 방식의 값, 절 끝의 해석, 그림 13
- 6.8절: 구간별 recall, 오류의 개수, 그림 17
- 7.1절: 결론 3

## 그 밖에 알아 둘 점

- `KBinsDiscretizer`의 분위수 계산 방식은 저장소의 코드에 이미 `averaged_inverted_cdf`로 적혀 있어 그대로 두었다. 작업 지시서의 예시인 `linear`로 바꾸면 scorecard의 구간이 달라져 모델 자체가 바뀐다.
- GNN은 GPU에서 다시 학습했다. 같은 컴퓨터에서 두 번 실행해도 GraphSAGE와 GAT의 test PR-AUC(seed 10개 평균)는 최대 0.006 달라진다. MLP와 LightGBM은 두 번 모두 같았다.
- 초록과 6.8절의 재학습 값 0.175와 0.439는 feature 57개 LightGBM의 결과다. 최종 ensemble을 같은 방식으로 다시 학습하면 0.081에서 0.162로만 오른다.
- 표 7의 random forest는 분할 후보를 57개 중 50개로 둔 설정이다. 후보를 7개로 줄이면 test PR-AUC가 0.647로 최종 ensemble(0.641)보다 높다. CV PR-AUC는 0.670으로 최종 ensemble(0.780)보다 낮고 test를 본 뒤의 분석이므로 모델 선택에는 쓰지 않았지만, 보고서 6.1절에 그대로 적었다.
- 6.6절과 6.8절의 실험(e6b, e7, e7c, confirm, e8, e9, shift_analysis, eval_reliability, theory_checks)은 기준 환경에서 처음부터 다시 돌렸고 약 80분이 걸렸다. 보고서에 실린 값 가운데 달라진 것은 HDBSCAN(0.111에서 0.110)과 label 10%에서의 self-training 이득(0.012에서 0.011)뿐이고 결론은 같다.

## clean-room 확인

저장소를 새로 clone하고 새 venv에 `requirements.txt`와 `requirements-dev.txt`만 설치한 뒤 `bash run_all.sh`를 실행했다. 26분 만에 오류 없이 끝났고 `pytest tests`의 67개 test도 통과했다.

- notebook에 출력된 소수 1,414개와 결과 CSV가 첫 실행과 모두 같다. 다른 것은 경로, 소요 시간, Python patch 버전 표시뿐이다.
- Python patch 버전은 첫 실행이 3.11.3, clean-room이 3.11.18이었다.
- `--full`과 `--gpu`의 실험은 clean-room에서 다시 돌리지 않았다. 같은 script를 별도 폴더에서 한 번 실행했고, GNN은 두 번 실행해 비교했다.

## 항목별 비교

150개 항목 가운데 73개는 보고서에 적힌 자릿수까지 같고 77개가 다르다. 위치는 기존 `final_report.pdf`의 번호다.

| 보고서 위치 | 항목 | 보고서 값 | 기준 환경 값 | 차이 | 만든 script |
|---|---|---:|---:|---:|---|
| 4.2절, 그림 5 | test PR-AUC, 거래 자체 21개 | 0.418 | 0.418 | 같음 | `x1_feature_scope.py` |
| 4.2절, 그림 5 | test PR-AUC, 이전 거래 집계 36개 | 0.181 | 0.181 | 같음 | `x1_feature_scope.py` |
| 4.2절, 그림 5 | test PR-AUC, 주소 누적 통계 72개 | 0.783 | 0.783 | 같음 | `x1_feature_scope.py` |
| 4.2절, 그림 5 | test PR-AUC, 이후 거래 집계 36개 | 0.662 | 0.662 | 같음 | `x1_feature_scope.py` |
| 4.2절, 그림 5 | test PR-AUC, 거래 시점 57개 | 0.585 | 0.585 | 같음 | `x1_feature_scope.py` |
| 4.2절, 그림 5 | test PR-AUC, 전체 165개 | 0.808 | 0.808 | 같음 | `x1_feature_scope.py` |
| 표 7, 그림 8 | LightGBM | 0.585 | 0.585 | 같음 | `e2_baseline.py` |
| 표 7, 그림 8 | decision tree (깊이 4) | 0.483 | 0.483 | 같음 | `fe_experiment.py` |
| 표 7, 그림 8 | random forest | 0.431 | 0.431 | 같음 | `e2_baseline.py` |
| 표 7, 그림 8 | logistic regression | 0.208 | 0.207 | -0.001 | `e2_baseline.py` |
| 표 7, 그림 8 | MLP | 0.530 | 0.527 | -0.003 | `x6_gat_embedding.py` |
| 6.2절, 그림 9 | 깊이 2 tree, test F1 | 0.709 | 0.709 | 같음 | `report_checks.py` |
| 6.2절, 그림 9 | 깊이 2 tree, test PR-AUC | 0.538 | 0.538 | 같음 | `report_checks.py` |
| 6.2절, 그림 9 | 깊이 2 tree, CV F1 | 0.459 | 0.459 | 같음 | `forward_cv.py` |
| 6.2절, 그림 9 | 깊이 2 tree, CV PR-AUC | 0.455 | 0.455 | 같음 | `forward_cv.py` |
| 6.2절, 그림 9 | LightGBM, test F1 | 0.545 | 0.545 | 같음 | `e2_baseline.py` |
| 6.2절, 그림 9 | LightGBM, CV F1 | 0.569 | 0.569 | 같음 | `forward_cv.py` |
| 6.2절, 그림 9 | LightGBM, CV PR-AUC | 0.677 | 0.677 | 같음 | `forward_cv.py` |
| 6.3절, 그림 10 | LightGBM 기본, PR-AUC h1~4 | 0.802 | 0.802 | 같음 | `forward_cv.py` |
| 6.3절, 그림 10 | LightGBM 기본, PR-AUC h5~8 | 0.642 | 0.642 | 같음 | `forward_cv.py` |
| 6.3절, 그림 10 | LightGBM 기본, PR-AUC h9~15 | 0.588 | 0.588 | 같음 | `forward_cv.py` |
| 6.3절, 그림 10 | LightGBM regularization, PR-AUC h1~4 | 0.826 | 0.826 | 같음 | `forward_cv.py` |
| 6.3절, 그림 10 | LightGBM regularization, PR-AUC h9~15 | 0.641 | 0.641 | 같음 | `forward_cv.py` |
| 6.3절, 그림 10 | LightGBM regularization, PR-AUC 평균 | 0.726 | 0.726 | 같음 | `forward_cv.py` |
| 6.3절 | LightGBM regularization, test PR-AUC | 0.631 | 0.631 | 같음 | `fe_experiment.py` |
| 6.4절 | 백분위 feature 묶음, CV PR-AUC | 0.675 | 0.675 | 같음 | `forward_cv.py` |
| 6.4절 | 백분위 feature 묶음, test PR-AUC | 0.688 | 0.688 | 같음 | `fe_experiment.py` |
| 6.7절, 그림 16 | graph feature, time | 0.585 | 0.585 | 같음 | `e3_graph_features.py` |
| 6.7절, 그림 16 | graph feature, time+pstruct | 0.589 | 0.589 | 같음 | `e3_graph_features.py` |
| 6.7절, 그림 16 | graph feature, time+pnbr | 0.604 | 0.604 | 같음 | `e3_graph_features.py` |
| 6.7절, 그림 16 | graph feature, time+pstruct+pnbr | 0.606 | 0.606 | 같음 | `e3_graph_features.py` |
| 6.4절 | CV PR-AUC, LightGBM 단독 | 0.770 | 0.766 | -0.004 | `run_setting_b_all.ipynb` |
| 6.4절 | CV PR-AUC, scorecard 단독 | 0.757 | 0.769 | +0.012 | `run_setting_b_all.ipynb` |
| 6.4절 | leaf 7~31개의 CV PR-AUC, 최솟값 | 0.767 | 0.759 | -0.008 | `post_analysis.py` |
| 6.4절 | leaf 7~31개의 CV PR-AUC, 최댓값 | 0.772 | 0.766 | -0.006 | `post_analysis.py` |
| 6.4절, 그림 12 | CV PR-AUC, ensemble (tuning 전) | 0.779 | 0.780 | +0.001 | `run_setting_b_all.ipynb` |
| 그림 10 | ensemble (tuning 전), PR-AUC h1~4 | 0.809 | 0.811 | +0.002 | `run_setting_b_all.ipynb` |
| 그림 10 | ensemble (tuning 전), PR-AUC h5~8 | 0.775 | 0.780 | +0.005 | `run_setting_b_all.ipynb` |
| 그림 10 | ensemble (tuning 전), PR-AUC h9~15 | 0.751 | 0.751 | 같음 | `run_setting_b_all.ipynb` |
| 6.4절 | stacking과 평균의 CV 차이 (절댓값) | 0.002 | 0.002 | 같음 | `run_setting_b_all.ipynb` |
| 6.5절, 그림 13 | CV PR-AUC, tuning 후 | 0.793 | 0.790 | -0.003 | `run_setting_b_all.ipynb` |
| 6.5절 | tuning으로 오른 CV PR-AUC | 0.0140 | 0.0094 | -0.0046 | `run_setting_b_all.ipynb` |
| 표 8 | tuning 전, 35~49, threshold | 0.326 | 0.319 | -0.007 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 전, 35~49, PR-AUC | 0.6402 | 0.6412 | +0.0010 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 전, 35~49, ROC-AUC | 0.9123 | 0.9144 | +0.0021 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 전, 35~49, F1 | 0.4846 | 0.4879 | +0.0033 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 전, 35~49, Precision | 0.3752 | 0.3775 | +0.0023 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 전, 35~49, Recall | 0.6842 | 0.6898 | +0.0056 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 전, 35~42, PR-AUC | 0.7809 | 0.7828 | +0.0019 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 전, 35~42, ROC-AUC | 0.9419 | 0.9437 | +0.0018 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 전, 35~42, F1 | 0.6192 | 0.6244 | +0.0052 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 전, 35~42, Precision | 0.5052 | 0.5090 | +0.0038 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 전, 35~42, Recall | 0.7998 | 0.8074 | +0.0076 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 전, 43~49, PR-AUC | 0.0468 | 0.0477 | +0.0009 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 전, 43~49, ROC-AUC | 0.7531 | 0.7564 | +0.0033 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 전, 43~49, F1 | 0.0287 | 0.0258 | -0.0029 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 전, 43~49, Precision | 0.0189 | 0.0170 | -0.0019 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 전, 43~49, Recall | 0.0592 | 0.0533 | -0.0059 | `run_setting_b_all.ipynb` |
| 표 8 | tuning 후, 35~49, threshold | 0.316 | 0.305 | -0.011 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 후, 35~49, PR-AUC | 0.6398 | 0.6469 | +0.0071 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 후, 35~49, ROC-AUC | 0.9115 | 0.9148 | +0.0033 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 후, 35~49, F1 | 0.4766 | 0.4833 | +0.0067 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 후, 35~49, Precision | 0.3640 | 0.3709 | +0.0069 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 후, 35~49, Recall | 0.6898 | 0.6934 | +0.0036 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 후, 35~42, PR-AUC | 0.7777 | 0.7844 | +0.0067 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 후, 35~42, ROC-AUC | 0.9397 | 0.9427 | +0.0030 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 후, 35~42, F1 | 0.6105 | 0.6169 | +0.0064 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 후, 35~42, Precision | 0.4962 | 0.5035 | +0.0073 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 후, 35~42, Recall | 0.7932 | 0.7965 | +0.0033 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 후, 43~49, PR-AUC | 0.0499 | 0.0511 | +0.0012 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 후, 43~49, ROC-AUC | 0.7619 | 0.7656 | +0.0037 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 후, 43~49, F1 | 0.0579 | 0.0615 | +0.0036 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 후, 43~49, Precision | 0.0372 | 0.0397 | +0.0025 | `run_setting_b_all.ipynb` |
| 표 9 | tuning 후, 43~49, Recall | 0.1302 | 0.1361 | +0.0059 | `run_setting_b_all.ipynb` |
| 6.5절, 그림 13 | 불균형 처리 CV, 클래스 가중 balanced (현재) | 0.779 | 0.780 | +0.001 | `run_setting_b_all.ipynb` |
| 6.5절, 그림 13 | 불균형 처리 CV, 언더샘플링 1:3 | 0.773 | 0.776 | +0.003 | `run_setting_b_all.ipynb` |
| 6.5절, 그림 13 | 불균형 처리 CV, 가중 √(음성/양성) = 2.8 | 0.772 | 0.776 | +0.004 | `run_setting_b_all.ipynb` |
| 6.5절, 그림 13 | 불균형 처리 CV, 언더샘플링 1:1 | 0.772 | 0.771 | -0.001 | `run_setting_b_all.ipynb` |
| 6.5절, 그림 13 | 불균형 처리 CV, 가중 없음 | 0.766 | 0.774 | +0.008 | `run_setting_b_all.ipynb` |
| 6.5절 | threshold 방식 CV F1, 확률 임계값 (현재) | 0.676 | 0.678 | +0.002 | `run_setting_b_all.ipynb` |
| 6.5절 | threshold 방식 CV F1, time step별 상위 k% | 0.628 | 0.631 | +0.003 | `run_setting_b_all.ipynb` |
| 6.5절 | threshold 방식 CV F1, 고정 경보율 (과거 불법 비율) | 0.546 | 0.548 | +0.002 | `run_setting_b_all.ipynb` |
| 6.6절 | ensemble + self-training, CV PR-AUC | 0.758 | 0.756 | -0.002 | `run_setting_b_all.ipynb` |
| 6.8절, 그림 17 | tuning 전, false positive 수 | 1,234 | 1,232 | -2 | `post_analysis.py` |
| 6.8절, 그림 17 | tuning 전, 입력 1개·출력 2개인 false positive | 818 | 800 | -18 | `post_analysis.py` |
| 6.8절, 그림 17 | tuning 전, 35~42에서 찾은 불법 | 731 | 738 | +7 | `post_analysis.py` |
| 6.8절, 그림 17 | tuning 전, 그중 입력 1개·출력 1개 | 621 | 623 | +2 | `post_analysis.py` |
| 6.8절, 그림 17 | tuning 전, 43~49에서 놓친 불법 | 159 | 160 | +1 | `post_analysis.py` |
| 6.8절, 그림 17 | tuning 전, 그중 두 모양 밖 | 141 | 142 | +1 | `post_analysis.py` |
| 6.8절, 그림 17 | tuning 후, 35~42에서 찾은 불법 (914건 중) | 725 | 728 | +3 | `post_analysis.py` |
| 6.8절, 그림 17 | tuning 후, 43~49에서 찾은 불법 (169건 중) | 22 | 23 | +1 | `post_analysis.py` |
| 6.7절, 그림 16 | MLP, feature 21개 | 0.452 | 0.451 | -0.001 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | GraphSAGE, feature 21개 | 0.455 | 0.456 | +0.001 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | GAT, feature 21개 | 0.353 | 0.351 | -0.002 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | LightGBM, feature 21개 | 0.422 | 0.422 | 같음 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | LightGBM + MLP embedding, feature 21개 | 0.362 | 0.370 | +0.008 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | LightGBM + GraphSAGE embedding, feature 21개 | 0.492 | 0.489 | -0.003 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | LightGBM + GAT embedding, feature 21개 | 0.605 | 0.605 | 같음 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | MLP, feature 57개 | 0.530 | 0.527 | -0.003 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | GraphSAGE, feature 57개 | 0.492 | 0.487 | -0.005 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | GAT, feature 57개 | 0.350 | 0.342 | -0.008 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | LightGBM, feature 57개 | 0.587 | 0.587 | 같음 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | LightGBM + MLP embedding, feature 57개 | 0.588 | 0.589 | +0.001 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | LightGBM + GraphSAGE embedding, feature 57개 | 0.537 | 0.535 | -0.002 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | LightGBM + GAT embedding, feature 57개 | 0.617 | 0.617 | 같음 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | MLP, feature 165개 | 0.675 | 0.670 | -0.005 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | GraphSAGE, feature 165개 | 0.677 | 0.672 | -0.005 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | GAT, feature 165개 | 0.610 | 0.606 | -0.004 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | LightGBM, feature 165개 | 0.808 | 0.808 | 같음 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | LightGBM + MLP embedding, feature 165개 | 0.737 | 0.736 | -0.001 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | LightGBM + GraphSAGE embedding, feature 165개 | 0.682 | 0.682 | 같음 | `x6_gat_embedding.py` |
| 6.7절, 그림 16 | LightGBM + GAT embedding, feature 165개 | 0.702 | 0.702 | 같음 | `x6_gat_embedding.py` |
| 6.7절 | 양방향 edge의 GraphSAGE, feature 21개 | 0.519 | 0.516 | -0.003 | `x3_gnn.py` |
| 6.6절, 그림 14 | BIRCH | 0.299 | 0.299 | 같음 | `e6b_improved.py` |
| 6.6절, 그림 14 | PCA-recon | 0.177 | 0.177 | 같음 | `e6b_improved.py` |
| 6.6절, 그림 14 | GMM-component | 0.156 | 0.156 | 같음 | `e6b_improved.py` |
| 6.6절, 그림 14 | OCSVM | 0.149 | 0.149 | 같음 | `e6b_improved.py` |
| 6.6절, 그림 14 | HDBSCAN | 0.111 | 0.110 | -0.001 | `e6b_improved.py` |
| 6.6절, 그림 14 | KPCA-recon | 0.098 | 0.098 | 같음 | `e6b_improved.py` |
| 6.6절, 그림 14 | IForest | 0.097 | 0.097 | 같음 | `e6b_improved.py` |
| 6.6절, 그림 14 | GMM-density | 0.080 | 0.080 | 같음 | `e6b_improved.py` |
| 6.6절, 그림 15 | LightGBM 1% | 0.489 | 0.489 | 같음 | `eval_reliability.py` |
| 6.6절, 그림 15 | self-training 1% | 0.544 | 0.544 | 같음 | `eval_reliability.py` |
| 6.6절, 그림 15 | LightGBM 5% | 0.594 | 0.594 | 같음 | `eval_reliability.py` |
| 6.6절, 그림 15 | self-training 5% | 0.593 | 0.593 | 같음 | `eval_reliability.py` |
| 6.6절, 그림 15 | LightGBM 10% | 0.624 | 0.624 | 같음 | `eval_reliability.py` |
| 6.6절, 그림 15 | self-training 10% | 0.635 | 0.635 | 같음 | `eval_reliability.py` |
| 6.6절, 그림 15 | LightGBM 100% | 0.593 | 0.593 | 같음 | `eval_reliability.py` |
| 6.6절 | label 10%, self-training의 이득 | 0.012 | 0.011 | -0.001 | `eval_reliability.py` |
| 6.6절 | label 1%, 차이의 95% 신뢰구간 아래쪽 | 0.033 | 0.033 | 같음 | `eval_reliability.py` |
| 6.6절 | label 1%, 차이의 95% 신뢰구간 위쪽 | 0.076 | 0.076 | 같음 | `eval_reliability.py` |
| 6.8절, 그림 19 | 한 번 학습, 43~49의 time step별 평균 | 0.175 | 0.175 | 같음 | `e8_shift_recovery.py` |
| 6.8절, 그림 19 | 매 step 재학습, 43~49의 time step별 평균 | 0.439 | 0.439 | 같음 | `e8_shift_recovery.py` |
| 6.8절, 그림 19 | 한 번 학습, 35~42의 time step별 평균 | 0.743 | 0.743 | 같음 | `e8_shift_recovery.py` |
| 6.8절, 그림 19 | 매 step 재학습, 35~42의 time step별 평균 | 0.876 | 0.876 | 같음 | `e8_shift_recovery.py` |
| 6.8절, 그림 19 | 43~45의 label 0건를 더했을 때 46~49 PR-AUC | 0.212 | 0.212 | 같음 | `e8_shift_recovery.py` |
| 6.8절, 그림 19 | 43~45의 label 10%를 더했을 때 46~49 PR-AUC | 0.271 | 0.271 | 같음 | `e8_shift_recovery.py` |
| 6.8절, 그림 19 | 43~45의 label 25%를 더했을 때 46~49 PR-AUC | 0.321 | 0.321 | 같음 | `e8_shift_recovery.py` |
| 6.8절, 그림 19 | 43~45의 label 50%를 더했을 때 46~49 PR-AUC | 0.422 | 0.422 | 같음 | `e8_shift_recovery.py` |
| 6.8절, 그림 19 | 43~45의 label 전부를 더했을 때 46~49 PR-AUC | 0.460 | 0.460 | 같음 | `e8_shift_recovery.py` |
| 6.8절, 그림 18 | 입력 1개·출력 1개 가운데 불법 비율, 1~30 | 0.701 | 0.701 | 같음 | `report_checks.py` |
| 6.8절, 그림 18 | 입력 1개·출력 1개 가운데 불법 비율, 31~34 | 0.663 | 0.663 | 같음 | `report_checks.py` |
| 6.8절, 그림 18 | 입력 1개·출력 1개 가운데 불법 비율, 35~42 | 0.893 | 0.893 | 같음 | `report_checks.py` |
| 6.8절, 그림 18 | 입력 1개·출력 1개 가운데 불법 비율, 43~49 | 0.000 | 0.000 | 같음 | `report_checks.py` |
| 6.8절, 그림 18 | 불법 중 입력이 1개인 비율, 1-34 | 0.923 | 0.923 | 같음 | `theory_checks.py` |
| 6.8절, 그림 18 | 입력 1개 가운데 불법 비율, 1-34 | 0.219 | 0.219 | 같음 | `theory_checks.py` |
| 6.8절, 그림 18 | 불법 중 입력이 1개인 비율, 35-42 | 0.911 | 0.911 | 같음 | `theory_checks.py` |
| 6.8절, 그림 18 | 입력 1개 가운데 불법 비율, 35-42 | 0.120 | 0.120 | 같음 | `theory_checks.py` |
| 6.8절, 그림 18 | 불법 중 입력이 1개인 비율, 43-49 | 0.118 | 0.118 | 같음 | `theory_checks.py` |
| 6.8절, 그림 18 | 입력 1개 가운데 불법 비율, 43-49 | 0.006 | 0.006 | 같음 | `theory_checks.py` |
