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
