---
title: "거래 시점 정보를 활용한 비트코인 불법 거래 탐지"
author: "1팀: 박제영, 서종우, 심규민, 양하정"
date: "기계학습 팀 프로젝트 최종 보고서, 2026년 12월"
abstract: |
  Elliptic dataset은 비트코인 불법 거래 탐지에 널리 쓰이는 benchmark이고, 기존 연구는 feature 165개를 모두 사용해 F1 0.8 안팎을 보고한다. 그런데 이 가운데 108개는 거래가 일어난 뒤에야 알 수 있는 정보를 담고 있다. 이 보고서는 거래 시점에 알 수 있는 feature 57개만으로, 과거 거래로 학습해 미래 거래의 불법 여부를 판정하는 문제를 다룬다. 미래 정보를 담은 feature를 빼면 LightGBM의 test PR-AUC는 0.808에서 0.585로 내려간다. 이 조건에서 linear model, decision tree, bagging, boosting, neural network, unsupervised model을 비교했고, 최종 모델의 feature와 설정은 test set 대신 time series cross-validation으로 골랐다. regularization으로 test PR-AUC가 0.631로 올랐고, 시기에 따라 수준이 변하는 feature를 가공해 만든 feature 149개와 scorecard·LightGBM ensemble로 0.641을 얻었다. 이 모델이 점수를 가장 높게 준 test 거래 100건 가운데 94건이 불법이었다. hyperparameter tuning으로 CV 점수가 오른 폭은 미리 정한 기준에 못 미쳐 tuning 전 설정을 유지했다. label이 1%뿐일 때는 self-training이 PR-AUC를 0.055 올렸다. 43번째 time step 이후에는 불법 거래의 유형이 바뀌어 시험한 모든 모델의 성능이 크게 떨어졌다. feature 57개의 LightGBM을 time step마다 다시 학습하자 이 구간의 time step별 PR-AUC 평균이 0.175에서 0.439로 회복됐다. 최종 ensemble은 같은 방식으로 다시 학습해도 0.081에서 0.162로 오르는 데 그쳤다.

  **주제어**: 불법 거래 탐지, data leakage, time series cross-validation, LightGBM, ensemble, distribution shift
---

# 실행 환경과 라이브러리 버전

보고서의 수치는 모두 표 1의 환경에서 계산했다. 같은 코드라도 라이브러리 버전이 다르면 결과가 달라진다. 거래 시점 feature 57개로 학습한 LightGBM의 test PR-AUC는 표 1의 버전에서 0.585이고, numpy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1을 설치한 환경에서는 0.599였다. 수치를 재현하려면 표 1의 버전을 그대로 설치해야 한다.

| 구분 | 항목 | 값 |
|:-----------------|:-----------------|:---------------------------------------|
| 컴퓨터 | OS | Ubuntu 26.04.1 LTS (Linux 7.0.0, glibc 2.43) |
| | CPU, RAM | AMD Ryzen 9 9950X3D (16코어), 121GB |
| | GPU | NVIDIA GeForce RTX 5090 32GB. GNN 실험에만 썼다 |
| 공통 라이브러리 | Python | 3.11.3 |
| | numpy, pandas | 2.3.5, 2.3.3 |
| | scikit-learn, lightgbm | 1.7.2, 4.7.0 |
| | scipy, joblib | 1.17.1, 1.6.0 |
| | matplotlib, networkx | 3.10.7, 3.5 |
| notebook, test | nbconvert, ipykernel, pytest | 7.17.2, 7.4.0, 9.2.0 |
| GNN 실험 | torch, torch_geometric | 2.11.0 (CUDA 12.8 wheel), 2.8.1 |

: 표 1. 실행 환경

```bash
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
bash run_all.sh            # 데이터 download부터 4.2절, 6.1~6.5절의 수치와 그림까지 (약 26분)
bash run_all.sh --full     # 6.6절, 6.8절의 실험까지 (약 2시간)
bash run_all.sh --gpu      # 6.7절의 GNN까지. requirements-gnn.txt와 GPU가 필요하다 (약 11분 추가)
```

- **데이터**: Elliptic dataset[1]은 용량(약 680MB)과 license(CC BY-NC-ND 4.0) 때문에 제출물에 넣지 않았다. `download_elliptic.py`가 PyTorch Geometric의 공개 mirror에서 원본 CSV 3개를 받아 거래, edge, label 수를 검증한다. 인터넷은 이 단계에서만 필요하다.
- **결정성**: `run_all.sh`는 난수 seed, thread 수, hash seed를 고정한다. ensemble과 6.6절, 6.8절의 LightGBM에는 `deterministic=True`와 `force_row_wise=True`를 주었다. notebook을 두 번 실행해 출력된 수치가 모두 같은 것을 확인했다.
- **컴퓨터에 따른 차이**: 팀이 ensemble을 처음 만든 컴퓨터에서는 같은 설정의 test PR-AUC가 0.640, threshold가 0.326이었다. 이 환경에서는 0.641과 0.319이다. 이 차이의 원인은 하나로 좁히지 못했다. 이 환경에서 thread 수와 LightGBM의 histogram 계산 방식을 바꿨을 때는 수치가 모두 같았다. 그러나 OpenBLAS가 CPU에 맞춰 고르는 계산 kernel을 구형 CPU용(Nehalem)으로 바꾸자 가공 feature의 소수점 끝자리가 달라졌고 CV PR-AUC가 0.780에서 0.778로, threshold가 0.319에서 0.329로 바뀌었다. tree는 값의 순서로 분할을 정하므로 작은 차이도 다른 분할로 이어질 수 있다. feature 57개의 LightGBM도 입력의 정밀도만 float64에서 float32로 바꾸면 test PR-AUC가 0.585에서 0.601로 달라진다. PR-AUC의 0.01 안팎 차이는 이런 계산상의 차이로도 생길 수 있음을 감안해 읽어야 한다. GPU로 학습한 GraphSAGE와 GAT는 같은 컴퓨터에서 다시 실행해도 test PR-AUC(seed 10개 평균)가 최대 0.006 달라졌다.
- **scorecard의 구간**: `KBinsDiscretizer`의 분위수 계산 방식은 `quantile_method="averaged_inverted_cdf"`로 지정했다. scikit-learn 1.9에서 기본값이 바뀌는 인자여서, 지정하지 않으면 버전에 따라 구간이 달라진다. 방식을 지정한 scorecard의 test PR-AUC는 1.7.2와 1.9.1에서 0.6376으로 같았다.
- **실행 순서**와 파일별 역할은 8장에 정리했다.

# 서론

## 문제 정의

비트코인 거래 한 건의 feature를 입력받아 그 거래가 불법(illicit)일 확률을 출력하는 binary classification 문제다. 여기서 불법 거래란 사기, 랜섬웨어, 다크마켓처럼 불법 활동을 하는 주체가 만든 거래를 말한다. 비트코인 protocol을 어겼는지는 따지지 않는다. 불법 여부 label은 dataset을 공개한 Elliptic사가 붙인 것을 그대로 썼다[1].

이 프로젝트의 목표는 실제 거래 심사처럼 아래 조건을 지키며 모델을 만들고 평가하는 것이다.

1. 모델은 **거래가 일어난 시점에 알 수 있는 정보**만 입력으로 받는다.
2. 모델은 **과거의 거래로 학습해 미래의 거래**를 판정한다.

모델의 출력은 심사자가 조사할 거래의 순서를 정하는 데 쓰고, 불법 여부를 확정하는 데에는 쓰지 않는다고 가정한다. 그래서 모델은 순위를 평가하는 PR-AUC로 비교하고(4.3절), 운용 관점의 지표로 상위 $k$건 가운데 불법의 비율(precision@k)을 함께 보고한다.

## 문제의 난점

- **미래 정보가 섞인 feature.** Elliptic dataset의 feature 165개 가운데 108개는 거래 이후의 정보를 담고 있다(4.2절). 기존 연구는 이 feature를 모두 써서 F1 0.8 안팎을 보고한다[1]. 실제 심사 시점에는 얻을 수 없는 성능이다.
- **불균형과 label 부족.** label이 있는 거래는 전체의 23%이고, 그중 불법은 10%다.
- **시기에 따른 변화.** 불법 거래의 비율과 유형이 시기마다 다르다. 43번째 time step부터는 불법 거래의 구성이 크게 바뀐다.
- **graph 구조.** 거래는 돈의 흐름으로 서로 이어져 있고, 이 연결은 같은 time step 안에만 있다.

## 연구 질문

이 보고서는 새로운 알고리즘을 제안하지 않는다. 현실적인 평가 조건을 먼저 세우고, 그 조건에 맞춰 강의에서 다룬 방법들을 비교해 아래 질문에 답한다. 진행 순서는 그림 1과 같다.

1. 미래 정보를 빼면 성능은 얼마나 남는가? (4.2절)
2. 어떤 모델이 적합하고, 모델과 설정은 무엇을 기준으로 골라야 하는가? (6.1~6.5절)
3. label이 없는 77%의 거래와 graph 구조는 도움이 되는가? (6.6~6.7절)
4. 시기가 바뀌어 성능이 떨어지면 어떻게 회복하는가? (6.8절)

![그림 1. 프로젝트의 진행 순서. 파란 상자는 이 보고서에서 비중을 둔 단계다.](figures/fig01_overview.png){width=100%}

# 데이터

## 구성

Elliptic dataset[1]은 비트코인 거래를 node로, 거래 사이의 돈의 흐름을 edge로 둔 graph다. 구성은 표 2와 같고, label의 비율은 그림 2에 나타냈다.

| 항목 | 값 |
|:-----------------|:-----------------------------------------------------|
| 거래 (node) | 203,769건 |
| 돈의 흐름 (edge) | 234,355개. 거래 A의 출력을 거래 B가 입력으로 쓰면 A → B |
| time step | 49개 (약 2주 간격) |
| feature | 거래마다 165개 (표준화된 값) |
| label | 불법 4,545건, 합법 42,019건, label 없음 157,205건 |

: 표 2. Elliptic dataset의 구성

![그림 2. label의 구성. label이 있는 거래는 23%이고, 그중 불법은 10%다.](figures/fig02_labels.png){width=80%}

time step 하나는 3시간 이내에 일어난 거래의 묶음이고[2], time step 사이의 간격은 약 2주다. edge는 같은 time step 안의 거래끼리만 이어져 있어서, 전체 graph는 서로 연결되지 않은 graph 49개로 나뉜다.

## feature의 의미

원 dataset에는 feature 이름이 공개되지 않았고 값도 z-score로 표준화되어 있다. Šafář et al.[2]이 feature 165개 중 150개의 의미를 복원했다. 이 결과에 따라 feature를 네 묶음으로 나눴다(표 3). 어느 묶음이 거래 시점에 알 수 있는 정보인지는 4.2절에서 다룬다.

| 묶음 | 개수 | 내용 |
|:----------------|----:|:-------------------------------------------------------|
| 거래 자체 | 21 | 금액, 수수료, 입력 수, 출력 수, 입출력 금액의 통계 |
| 이전 거래 집계 | 36 | 이 거래에 돈을 보내 준 거래들의 금액, 수수료, block height 등의 통계 |
| 주소 누적 통계 | 72 | 입출력 주소의 총 수신액, 총 송신액, 거래 수, 사용 기간 |
| 이후 거래 집계 | 36 | 이 거래의 돈을 받아 쓴 거래들의 금액, 수수료 등의 통계 |

: 표 3. feature 165개의 네 묶음[2]

## 탐색적 분석

**시기별 label 분포.** 그림 3은 label이 있는 거래 수와 불법 비율을 time step별로 보여 준다. 불법 비율은 time step마다 0.3%에서 36.0%까지 크게 달라진다. 43번째부터 46번째 time step까지는 2% 아래로 내려간다. dataset을 공개한 논문에서는 43번째 time step에 큰 다크마켓이 폐쇄되었다고 설명한다[1].

![그림 3. time step별 label이 있는 거래 수(위)와 불법 비율(아래). 점선은 43번째 time step의 시작이다.](figures/fig03_time_steps.png){width=95%}

**feature 공간에서의 분포.** 그림 4는 time step 1~34의 label이 있는 거래를 거래 시점 feature 57개(4.2절)로 PCA한 뒤 첫 두 축에 투영한 것이다. PCA는 데이터의 분산이 가장 큰 방향을 첫 축으로, 그와 직교하면서 분산이 다음으로 큰 방향을 둘째 축으로 잡는 차원 축소 방법이다. 두 축이 설명하는 분산은 20.2%여서 이 그림은 전체 구조의 일부만 보여 준다. 이 한계를 감안해 그림을 보고 가설 두 개를 세웠다.

- 두 class가 이 평면에서 직선 하나로 나뉘지 않는다. feature의 선형 결합만 쓰는 모델은 불리할 수 있다.
- 불법 거래는 outlier처럼 흩어져 있지 않고 좁은 띠에 모여 있다. "다른 거래와 동떨어질수록 불법"이라고 보는 anomaly detection은 불리할 수 있다.

두 가설은 6.1절과 6.6절의 실험에서 다시 확인한다.

![그림 4. time step 1~34의 거래를 거래 시점 feature 57개로 PCA한 투영. 불법 거래(주황)는 좁은 띠에 모여 있다.](figures/fig04_pca.png){width=62%}

# 전처리와 평가 설계

## test set 분리

모델을 만들기 전에 test set(time step 35~49)을 먼저 떼어 두었다. 다만 개발 과정에서 여러 실험을 같은 test set으로 평가했고 그 결과를 보며 다음 실험을 정했으므로, 한 번도 보지 않은 데이터로 하는 최종 검증은 하지 못했다(7.2절). 분할은 time step 순서를 따른다(표 4). 거래를 무작위로 섞어 나누면 미래의 거래가 학습에 들어가 성능이 실제보다 높게 나오므로, random split과 stratified K-fold는 쓰지 않았다.

| 구간 | time step | label이 있는 거래 | 불법 | 불법 비율 |
|:------------|:---------|----------:|------:|--------:|
| train | 1~30 | 26,905 | 2,954 | 11.0% |
| validation | 31~34 | 2,989 | 508 | 17.0% |
| test | 35~49 | 16,670 | 1,083 | 6.5% |

: 표 4. 시간 순서에 따른 분할

## 미래 정보를 담은 feature의 제거

표 3의 네 묶음 가운데 두 묶음은 거래 시점에 알 수 없다.

- **주소 누적 통계**는 dataset을 만든 시점(block height 575,059)을 기준으로 계산되어 있다[2]. test 기간이 끝난 뒤의 활동까지 포함한 값이므로, 시간 순서로 분할해도 feature 안에 미래 정보가 남는다.
- **이후 거래 집계**는 해당 거래의 돈을 나중에 쓴 거래의 정보여서 거래가 일어난 시점에는 아직 없다.

이 두 묶음 108개를 빼고, 거래 자체 21개와 이전 거래 집계 36개를 합친 **거래 시점 feature 57개**만 사용했다. 그림 5는 같은 설정의 LightGBM을 feature 묶음별로 학습한 결과다.

![그림 5. feature 묶음별 LightGBM의 test PR-AUC (seed 3개 평균). 파랑은 거래 시점에 알 수 있는 feature, 주황은 미래 정보를 담은 feature다.](figures/fig05_feature_groups.png){width=92%}

- feature 165개로 얻은 PR-AUC 0.808은 대부분 주소 누적 통계에서 나온다. 이 묶음 72개만 써도 0.783이다.
- 미래 정보를 빼면 PR-AUC는 0.808에서 0.585로 0.22 내려간다. 0.808은 실제 운용에서 얻을 수 없는 값이다.

기존 연구의 F1과도 비교했다. time series cross-validation의 예측에서 threshold를 정하면(4.4절) feature 165개 LightGBM의 test F1은 0.804로, 기존 연구가 보고한 F1 0.8 안팎과 같은 수준이다. 거래 시점 feature 57개에서는 0.545이다.

이후의 실험은 따로 밝히지 않는 한 모두 거래 시점 feature 57개에서 출발한다.

## 평가 지표

불법을 positive class로 둔다. 불법으로 판정해 맞힌 거래 수를 $TP$, 합법을 불법으로 잘못 판정한 수를 $FP$, 불법을 놓친 수를 $FN$이라 하면 지표는 식 (1)과 같다.

$$
\text{Precision} = \frac{TP}{TP + FP}, \qquad
\text{Recall} = \frac{TP}{TP + FN}, \qquad
F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} \tag{1}
$$

**accuracy는 쓰지 않는다.** label이 있는 거래의 90%가 합법이어서, 모든 거래를 합법으로 판정해도 accuracy가 90%다.

**모델 비교의 주 지표는 PR-AUC다.** positive가 드물면 ROC-AUC는 높게 나오기 쉽고, precision과 recall을 직접 보는 PR-AUC가 차이를 더 잘 드러낸다[3]. PR-AUC는 scikit-learn의 average precision으로 계산했다. 예측 확률이 높은 순서로 threshold를 내려가며 얻은 $k$번째 precision $P_k$와 recall $R_k$로 식 (2)와 같이 정의한다. 무작위로 순서를 매기면 PR-AUC의 기댓값은 불법 비율과 거의 같다. test set 전체의 기준선은 0.065다.

$$
\text{PR-AUC} = \sum_{k} \left(R_k - R_{k-1}\right) P_k \tag{2}
$$

**F1은 threshold에 따라 달라진다.** threshold는 test set을 보지 않고 time step 1~34 안에서 정했다. 그래서 모델의 순위를 매길 때는 threshold가 필요 없는 PR-AUC를 쓰고, F1, precision, recall은 보조 지표로만 보고한다. 최종 모델에는 점수가 높은 거래부터 $k$건을 조사했을 때의 불법 비율인 precision@k를 더했다.

## time series cross-validation

validation 구간(31~34)만으로 모델을 고르면 특정 time step에 선택이 좌우된다. 이 구간의 불법 508건 중 342건이 time step 32에 몰려 있기 때문이다. 그래서 같은 규칙을 과거 방향으로 반복하는 expanding window 방식의 time series cross-validation을 썼다(식 (3), 그림 6). $t$는 거래의 time step, $T$는 fold의 학습 구간이 끝나는 time step이다.

$$
\text{fold } T:\quad \text{학습 } \{t \le T\} \;\longrightarrow\; \text{검증 } \{T < t \le 34\}, \qquad T \in \{14,\ 18,\ 22,\ 26,\ 30\} \tag{3}
$$

test set은 학습 구간 끝에서 1~15 step 떨어져 있다. 검증에서도 같은 거리를 평가하도록, 학습 구간 끝에서 검증 거래까지의 거리 $d = t - T$를 1~4, 5~8, 9~15의 세 구간으로 나누어 PR-AUC를 구하고 세 값의 평균을 선택 기준으로 삼았다. 이 보고서에서 "CV PR-AUC"는 이 평균을 가리킨다. CV F1은 각 fold보다 앞선 fold의 예측에서 정한 threshold를 적용해 구한 값이다.

6.3~6.5절에서 다루는 feature, 모델 종류, hyperparameter, threshold는 이 점수로 정했고, test set은 설정을 고정한 뒤에 채점했다. 6.1절, 6.6절, 6.7절의 비교 실험은 선택 방식이 다르므로 각 절에 따로 적었다.

![그림 6. 최종 평가의 분할(맨 위)과 time series cross-validation의 fold 5개.](figures/fig06_splits.png){width=92%}

## feature 가공

6.3절에서 보듯, 거래 시점 feature 57개를 그대로 쓴 모델은 학습 구간에서 멀어질수록 성능이 빠르게 떨어진다. 한 가지 원인은 시기에 따라 수준이 변하는 feature다. 그림 7의 왼쪽은 전체 거래에서 구한 세 feature의 time step별 중앙값이다. 이전 거래의 block height는 시간이 지나면 계속 커지므로 사실상 날짜와 같다. 이런 feature로 학습한 기준은 학습 구간을 벗어나면 의미가 달라진다.

![그림 7. 왼쪽: 세 feature의 time step별 중앙값. 오른쪽: 거래 시점 feature 57개가 time step과 함께 움직이는 정도. 점선은 제외 기준이다.](figures/fig07_feature_stability.png){width=100%}

이 문제를 줄이기 위해 feature를 세 단계로 가공했다. label은 쓰지 않았다.

**1단계: 실제 단위로 되돌리기.** 표준화된 값을 원래 단위로 복원했다. 입력 수와 출력 수처럼 개수를 세는 feature는 값의 간격이 일정하다는 점을 이용해 정수로 바꿨고, 금액은 같은 거래의 원래 금액이 공개된 Elliptic++[4]와 거래 ID로 맞춰 구한 일차식으로 BTC 단위로 환산했다. 금액 feature 8개 모두 일차식이 원래 값과 정확히 맞았다($R^2 = 1$).

**2단계: 시기와 상관없는 값으로 바꾸기.** 실제 단위의 값에서 다음 feature를 만들었다.

- 거래의 모양: 입력 1개·출력 1개인지, 출력이 2개인지를 나타내는 0/1 값과 입출력 수의 비율
- 금액의 구조: 가장 큰 출력이 전체에서 차지하는 비중, 금액의 끝자리 0의 개수(금액이 딱 떨어지는지)
- coin age: 그 time step에서 관측된 가장 최근 block height에서 이전 거래의 block height를 뺀 값(식 (4)). 절대 block height와 달리 시기가 바뀌어도 뜻이 같다
- 상대 수준: 수수료와 금액 $x$를 같은 time step의 중앙값과 비교한 값(식 (5))
- 이전 거래의 요약: 이전 거래의 모양과 coin age의 평균, 과거 방향으로 두 단계까지의 feature 평균

$$
\text{age} = \max_{v \in \text{step } t} \text{height}_v \;-\; \text{height} \tag{4}
$$

$$
\text{rel}_x = \log_{10} x \;-\; \operatorname*{median}_{v \in \text{step } t} \log_{10} x_v \tag{5}
$$

**3단계: 시기에 따라 변하는 feature 제외.** time step 1~34의 전체 거래(label이 없는 거래 포함)에서, feature 값이 time step과 함께 움직이는 정도를 두 값으로 쟀다. 하나는 feature 값과 time step 사이 Spearman 상관계수의 절댓값 $|\rho|$이고, 다른 하나는 feature의 분산 중 time step 사이의 차이가 차지하는 비율 $\eta^2$다(식 (6)). $n_t$와 $\bar x_t$는 time step $t$의 거래 수와 feature 평균, $\bar x$는 전체 평균이다.

$$
\eta^2 = \frac{\sum_{t} n_t \left(\bar x_t - \bar x\right)^2}{\sum_{i} \left(x_i - \bar x\right)^2} \tag{6}
$$

$|\rho| > 0.2$ 또는 $\eta^2 > 0.15$인 feature를 제외했다. 원래 feature 57개와 가공 feature 117개를 합친 후보 174개 중 25개가 제외됐다. 원래 57개 중에서는 block height 3개와 수수료 수준 관련 feature 등 11개가 해당한다(그림 7의 오른쪽). 결과는 기준값에 민감하지 않다. 남긴 feature는 모두 $|\rho| \le 0.134$, $\eta^2 \le 0.097$에 모여 있고, 뺀 feature는 $|\rho| \ge 0.229$이거나 $\eta^2 \ge 0.180$이다. 두 무리 사이의 빈 구간 어디에 기준을 두어도 빠지는 feature는 같다.

남은 feature는 **149개**다. 원래 feature 46개와 가공 feature 103개다.

# 알고리즘

이 장에서는 실험에 쓴 알고리즘의 원리와 이 문제에서 각 알고리즘에 기대한 점을 정리한다. 입력 feature vector를 $\mathbf{x}$, label을 $y \in \{0, 1\}$(불법이 1), 모델이 출력하는 불법 확률을 $\hat p$로 쓴다.

## logistic regression

feature의 선형 결합을 sigmoid 함수 $\sigma$에 넣어 확률을 낸다(식 (7)). 가중치 $\mathbf{w}$와 편향 $w_0$은 식 (8)의 log loss에 L2 penalty를 더한 값을 최소화하도록 학습한다. scikit-learn의 $C$는 penalty의 세기를 정하며, 작을수록 규제가 강하다.

$$
\hat p(\mathbf{x}) = \sigma\!\left(\mathbf{w}^{\top}\mathbf{x} + w_0\right), \qquad \sigma(z) = \frac{1}{1 + e^{-z}} \tag{7}
$$

$$
L(\mathbf{w}, w_0) = -\sum_{i=1}^{n} \Bigl[\, y_i \log \hat p_i + (1 - y_i) \log (1 - \hat p_i) \Bigr] + \frac{1}{2C}\,\lVert \mathbf{w} \rVert^2 \tag{8}
$$

decision boundary가 입력 feature 공간의 평면이다. 원래 feature를 그대로 넣은 logistic regression을 linear model의 기준선으로 사용했다.

## decision tree

CART 알고리즘은 한 번에 feature 하나와 기준값 하나를 골라 데이터를 둘로 나눈다[5]. node의 데이터 $S$에서 class $c$의 비율을 $p_c$라 하면 Gini impurity는 식 (9)이고, 나눈 뒤 두 node $S_L$, $S_R$의 impurity 가중 평균이 가장 작아지는 feature $j$와 기준값 $\theta$를 고른다(식 (10)).

$$
I(S) = 1 - \sum_{c \in \{0, 1\}} p_c^{\,2} \tag{9}
$$

$$
(j^{*}, \theta^{*}) = \operatorname*{arg\,min}_{j,\ \theta}\ \left[ \frac{|S_L|}{|S|}\, I(S_L) + \frac{|S_R|}{|S|}\, I(S_R) \right] \tag{10}
$$

기준값으로 자르는 방식이라 비선형 경계를 만들 수 있고 사람이 규칙을 읽을 수 있다. 반면 tree가 깊어지면 학습 데이터의 세부까지 맞추는 overfitting이 생기고, 데이터가 조금만 바뀌어도 tree가 달라진다. 깊이를 hyperparameter로 두고 규제했다.

## bagging과 random forest

bagging은 학습 데이터에서 복원 추출한 표본마다 모델을 따로 학습해 예측을 평균한다. random forest는 여기에 더해 node를 나눌 때마다 feature의 일부만 후보로 둔다[6]. tree $B$개의 예측 $\hat p_b$를 평균하므로(식 (11)), tree 사이의 상관이 낮을수록 variance가 줄어든다.

$$
\hat p(\mathbf{x}) = \frac{1}{B} \sum_{b=1}^{B} \hat p_b(\mathbf{x}) \tag{11}
$$

tree 하나의 예측 분산을 $\sigma^2$, 두 tree 예측의 상관을 $\rho$라 하면 $B$개를 평균한 예측의 분산은 $\rho\sigma^2 + (1-\rho)\sigma^2/B$다. tree를 늘리면 둘째 항만 줄어들고 첫째 항은 그대로 남는다. 분할마다 feature의 일부만 후보로 두는 것은 tree 사이의 상관 $\rho$를 낮춰 첫째 항까지 줄이기 위해서다.

## boosting과 LightGBM

boosting은 tree를 하나씩 순서대로 더한다. $m$번째 tree $g_m$은 그때까지의 모델 $F_{m-1}$이 남긴 오차를 줄이도록, loss의 negative gradient에 맞춰 학습한다[7]. $\nu$는 learning rate다.

$$
F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \nu\, g_m(\mathbf{x}), \qquad
g_m \approx -\left.\frac{\partial L(y, F)}{\partial F}\right|_{F = F_{m-1}}, \qquad
\hat p(\mathbf{x}) = \sigma\bigl(F_M(\mathbf{x})\bigr) \tag{12}
$$

bagging은 variance를 줄이고 boosting은 bias를 줄인다. boosting은 그만큼 학습 데이터에 더 잘 맞으므로 overfitting에 더 주의해야 한다. LightGBM[8]은 feature 값을 histogram으로 묶어 분할 후보를 빠르게 찾고, 깊이를 맞춰 늘리는 대신 loss를 가장 많이 줄이는 leaf부터 나누는 leaf-wise 방식으로 tree를 키운다. leaf 하나의 출력을 $w$라 하고, 그 leaf에 속한 거래 $i$에서 loss의 1차, 2차 미분을 $g_i$, $h_i$라 하자. log loss에서는 $g_i = \hat p_i - y_i$, $h_i = \hat p_i(1 - \hat p_i)$다. loss를 현재 예측 근처에서 2차까지 전개하고 L2 penalty를 더하면 식 (21)이 된다. $G$와 $H$는 leaf에 속한 $g_i$와 $h_i$의 합이고, `reg_lambda`가 $\lambda$다.

$$
\sum_i \left( g_i w + \tfrac{1}{2} h_i w^2 \right) + \tfrac{1}{2}\lambda w^2 = G w + \tfrac{1}{2}(H + \lambda) w^2 \tag{21}
$$

이를 최소로 하는 $w$가 식 (13)이다.

$$
w_{\text{leaf}} = -\frac{G}{H + \lambda} \tag{13}
$$

이 값을 다시 넣으면 node 하나를 둘로 나눌 때 loss가 줄어드는 양은 식 (22)와 같다. 아래 첨자 $L$, $R$은 나눈 뒤의 왼쪽과 오른쪽 node를 가리킨다.

$$
\text{gain} = \frac{1}{2} \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{G^2}{H + \lambda} \right] \tag{22}
$$

거래가 적은 leaf는 $H$가 작으므로 $\lambda$의 영향을 크게 받아 이 값이 작아진다. 따라서 $\lambda$와 `min_child_samples`를 키우면 적은 수의 거래에만 맞는 분할이 만들어지기 어렵다. 6.3절에서 regularization이 가까운 미래보다 먼 미래의 점수를 더 크게 올린 결과도 이 설명과 맞는다. 이 보고서에서 조정한 hyperparameter는 표 5와 같다.

| hyperparameter | 역할 |
|:--------------------|:------------------------------------------------------------|
| `n_estimators` | tree의 수 $M$. 많을수록 학습 데이터에 더 맞춘다 |
| `num_leaves` | tree 하나의 leaf 수. 작을수록 단순한 tree가 된다 |
| `min_child_samples` | leaf 하나에 들어가야 하는 최소 데이터 수. 크면 적은 수의 거래에만 맞는 규칙이 만들어지지 않는다 |
| `reg_lambda` | 식 (13)의 $\lambda$. 크면 leaf의 출력값이 0에 가까워진다 |
| `learning_rate` | 식 (12)의 $\nu$ |
| `colsample_bytree`, `subsample` | tree마다 feature와 데이터의 일부만 사용한다 |

: 표 5. LightGBM의 regularization 관련 hyperparameter

## multilayer perceptron

neural network의 기준선으로 hidden layer 2개(각 128 unit)의 MLP를 썼다. 각 layer는 선형 변환 뒤 ReLU를 거치고(식 (14)), 마지막 layer 출력에 sigmoid를 적용해 확률을 낸다. dropout 0.3과 weight decay $5\times10^{-4}$으로 규제했고, Adam optimizer로 log loss를 최소화했다. learning rate는 0.01에서 시작해 cosine 곡선을 따라 0까지 줄였고, 학습 데이터 전체를 한 번에 넣어 300 epoch을 학습했다. early stopping은 쓰지 않았다. 표준화된 feature에는 값이 매우 큰 거래가 있어 입력을 $\pm 10$으로 잘랐다.

$$
\mathbf{h}^{(l)} = \operatorname{ReLU}\!\left(\mathbf{W}^{(l)} \mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}\right), \qquad \mathbf{h}^{(0)} = \mathbf{x} \tag{14}
$$

## scorecard

scorecard는 feature마다 값을 구간으로 나누고, 구간별 점수를 더해 판정하는 모델이다. feature $x_j$를 학습 데이터 분위수에 따라 $K$개 구간으로 나눈 뒤, 각 구간에 속하는지를 나타내는 0/1 값으로 logistic regression을 학습한다(식 (15)).

$$
\operatorname{logit} \hat p(\mathbf{x}) = \beta_0 + \sum_{j} \sum_{k=1}^{K} \beta_{jk}\, \mathbb{1}\!\left[x_j \in \text{구간}_{jk}\right] \tag{15}
$$

feature마다 구간별 점수 $\beta_{jk}$를 따로 매기므로 개별 feature의 비선형 관계는 표현한다. feature 사이의 상호작용은 표현하지 못한다. 그만큼 학습 데이터의 특정 조합에 맞춰지기 어렵고, 시기가 바뀌어도 성능이 덜 떨어질 것으로 기대했다.

## ensemble: soft voting과 stacking

soft voting은 여러 모델의 예측 확률을 평균한다(식 (16)). scorecard는 feature별 구간 점수를 더하고, LightGBM은 feature 사이의 상호작용을 학습한다. 두 모델이 틀리는 거래가 다르면 두 예측을 평균한 값이 각 모델보다 나을 수 있다. stacking은 평균 대신, 1단 모델들의 출력을 입력으로 받는 2단 모델을 한 번 더 학습해 결합 방식을 데이터에서 배운다.

$$
\hat p_{\text{ens}}(\mathbf{x}) = \frac{1}{2} \Bigl[\, \hat p_{\text{scorecard}}(\mathbf{x}) + \hat p_{\text{LightGBM}}(\mathbf{x}) \Bigr] \tag{16}
$$

## 불균형 처리

- **class weight**: loss에서 class $c$의 거래에 가중치 $w_c$를 곱한다. `balanced` 설정은 식 (17)처럼 수가 적은 class에 큰 가중치를 준다. $n$은 전체 거래 수, $n_c$는 class $c$의 거래 수다. 가중치를 주면 예측 확률이 실제 비율보다 높게 나오므로 threshold를 그에 맞춰 다시 정해야 한다.
- **undersampling**: 합법 거래의 일부만 남겨 불법과 합법의 비율을 1:1이나 1:3으로 맞춘다. 버려진 합법 거래의 정보는 쓰지 못한다.

$$
w_c = \frac{n}{2\, n_c} \tag{17}
$$

SMOTE처럼 가짜 표본을 만드는 방법은 쓰지 않았다. 입력 수와 출력 수 같은 feature는 정수이고, 거래는 graph 안에서 다른 거래와 연결되어 있다. 두 거래의 값을 보간해 만든 표본은 실제로 있을 수 있는 거래라고 보기 어렵다.

## unsupervised anomaly detection

label 없이 거래마다 anomaly score를 매기는 detector 8종을 비교했다(표 6). 보통은 score가 높을수록, 곧 다른 거래와 다를수록 이상하다고 본다.

| detector | anomaly score |
|:--------------------------|:--------------------------------------------------------------|
| BIRCH[9] | 데이터를 clustering feature tree로 요약해 만든 cluster 중 가장 가까운 cluster 중심까지의 거리 |
| PCA reconstruction | 주성분 몇 개로 줄였다가 되돌렸을 때의 복원 오차 |
| Kernel PCA reconstruction | RBF kernel PCA로 줄였다가 되돌렸을 때의 복원 오차 |
| GMM density | Gaussian mixture model이 준 log-likelihood의 음수 |
| GMM component | 거래가 속한 mixture component의 부피 |
| Isolation Forest | 무작위 분할로 그 거래를 따로 떼어 내기 쉬운 정도. 필요한 분할 횟수가 적을수록 높다 |
| One-Class SVM | 정상 영역을 감싸는 경계까지의 거리 |
| HDBSCAN | 밀도 기반 cluster에서 벗어난 정도 |

: 표 6. unsupervised detector 8종과 anomaly score

BIRCH는 PCA를 적용해 20차원으로 줄인 데이터 1만 건으로 subcluster를 만들고, 이를 다시 8개 cluster로 묶어 사용했다. detector는 label이 없는 거래까지 포함해 time step 1~34의 전체 거래로 학습했고, 1만 건도 이 구간에서 무작위로 뽑았다. test 구간의 거래는 학습에 넣지 않았다.

## self-training

semi-supervised learning의 한 방법이다. label이 있는 거래로 모델을 학습하고, label이 없는 거래 중 모델이 확신한 거래에 pseudo-label을 붙여 학습 데이터에 더한 뒤 다시 학습한다. 이 보고서에서는 예측 확률이 0.95 이상이면 불법, 0.05 이하이면 합법으로 pseudo-label을 붙였고 이 과정을 최대 5회 반복했다. label이 없는 거래는 time step 1~34에서 무작위로 뽑은 3만 건을 사용했고, test 구간의 거래는 넣지 않았다. base model인 LightGBM에는 class weight를 주지 않았으므로 0.95와 0.05는 보정하지 않은 확률에 적용한 기준이다.

## graph neural network

GNN은 node의 표현을 이웃 node의 표현과 섞어 갱신한다. GraphSAGE[10]는 이웃 $\mathcal{N}(v)$의 표현을 평균해 자기 표현과 결합한다(식 (18)). GAT[11]는 평균 대신 이웃마다 다른 attention 가중치 $\alpha_{vu}$를 학습한다(식 (19)). GAT는 attention을 4벌(head) 따로 학습해 그 출력을 이어 붙였다.

$$
\mathbf{h}_v^{(l)} = \operatorname{ReLU}\!\left( \mathbf{W}_1^{(l)}\, \mathbf{h}_v^{(l-1)} + \mathbf{W}_2^{(l)} \cdot \frac{1}{|\mathcal{N}(v)|} \sum_{u \in \mathcal{N}(v)} \mathbf{h}_u^{(l-1)} \right) \tag{18}
$$

$$
\mathbf{h}_v^{(l)} = \operatorname{ReLU}\!\left( \sum_{u \in \mathcal{N}(v) \cup \{v\}} \alpha_{vu}\, \mathbf{W}^{(l)}\, \mathbf{h}_u^{(l-1)} \right), \qquad \sum_{u} \alpha_{vu} = 1 \tag{19}
$$

두 모델 모두 graph 전체가 아니라 이웃 정보를 모으는 방식을 학습하므로, 학습 때 보지 못한 graph에도 적용할 수 있다. 이 dataset은 time step마다 graph가 분리되어 있어 이런 성질이 필요하다. 이웃 $\mathcal{N}(v)$에는 거래 $v$에 돈을 보내 준 이전 거래만 넣었다. 이후 거래까지 이웃으로 두면 4.2절에서 뺀 미래 정보를 다시 쓰게 된다. layer 수, hidden unit, dropout과 학습 설정은 5.5절의 MLP와 같고, GAT의 head 4개는 각각 32차원이다. time step 1~34의 graph 전체를 한 번에 넣어 학습했다.

# 실험 결과

특별히 밝히지 않으면 time step 1~34로 학습하고 35~49(test)로 평가한 결과다.

## 모델 비교

거래 시점 feature 57개로 여섯 종류의 모델을 학습했다(표 7, 그림 8). 이 비교는 tuning 전의 출발점이다. decision tree의 깊이와 BIRCH의 설정만 validation 구간(31~34)에서 골랐고, 나머지는 표에 적은 설정을 그대로 썼다.

| 모델 | 종류 | 설정 | test PR-AUC |
|:--------------------|:---------------|:--------------------------------------------|--------:|
| LightGBM | boosting | tree 500개, leaf 31개, learning rate 0.05 | 0.585 |
| MLP | neural network | hidden layer 2개(128 unit), dropout 0.3 | 0.527 |
| decision tree | tree | 깊이 4 (validation F1로 선택) | 0.483 |
| random forest | bagging | tree 500개, 분할마다 feature 50개를 후보로 사용 | 0.431 |
| BIRCH | unsupervised | label 없이 학습 | 0.299 |
| logistic regression | linear | 표준화 후 학습, $C = 1$ | 0.207 |
| 무작위 | | | 0.065 |

: 표 7. 모델별 test PR-AUC. LightGBM, random forest, BIRCH는 seed 3개, MLP는 seed 10개의 평균이다.

![그림 8. 모델별 test PR-AUC. 점선은 무작위로 순서를 매겼을 때의 값이다.](figures/fig08_models.png){width=90%}

- boosting 계열인 LightGBM이 가장 높다.
- random forest(0.431)는 깊이 4의 decision tree(0.483)보다 낮다. 분할마다 57개 중 50개를 후보로 두어 tree들이 거의 같은 분할을 고르므로 tree 사이의 상관이 높고, 평균으로 줄어드는 분산이 작다(5.3절). 실제로 후보를 $\sqrt{57} \approx 7$개로 줄이면 test PR-AUC는 0.647로 오르고, CV PR-AUC도 0.507에서 0.670으로 오른다. 이 설정은 CV에서는 regularization을 적용한 LightGBM의 0.726(6.3절)보다 여전히 낮지만 test 값만 보면 최종 ensemble의 0.641(6.4절)보다도 높다. 표 7의 순위는 표에 적은 설정으로 얻은 것이며, 이를 random forest라는 방법 자체의 한계로 볼 수는 없다. 후보를 줄인 실험은 test를 본 뒤에 한 사후 분석이어서 모델 선택에는 쓰지 않았다.
- 원래 feature를 그대로 넣은 logistic regression이 가장 낮다. 표준화된 feature에는 값이 매우 큰 거래가 있지만(5.5절) 이것이 낮은 점수의 주된 원인은 아니다. 입력을 $\pm 10$으로 잘라도 test PR-AUC는 0.200으로 오르지 않았다(CV에서도 0.304에서 0.308로 거의 같다). 같은 feature 57개를 분위수 구간으로 나눠 넣은 logistic regression(scorecard)은 0.611이다(표 14). 학습 구간에서 feature 값을 10개 구간으로 나눠 보면, 구간을 4개 이상으로 나눌 수 있는 feature 47개 중 30개는 가운데 구간의 불법 비율이 양 끝보다 뚜렷하게 높거나 낮다. 원래 값을 그대로 넣은 선형 모델은 이런 모양을 feature마다 기울기 하나로 나타내야 하므로 불리했을 것으로 보인다.
- label을 쓰지 않는 BIRCH는 무작위보다 4.6배 높지만 supervised model에는 크게 못 미친다.

## test F1로 모델을 고를 때의 문제

test F1만 보면 결론이 달라진다. 깊이 2의 decision tree는 "출력이 1개이고 입력이 1개이면 불법"이라는 규칙 하나에 가까운데, test F1이 0.709로 LightGBM의 0.545보다 높다(그림 9의 왼쪽). LightGBM의 threshold는 0.5로 두었다. 4.2절처럼 CV 예측에서 정한 threshold를 써도 0.545로 같다. 그러나 time series cross-validation에서는 F1과 PR-AUC 모두 LightGBM이 높다(그림 9의 오른쪽).

![그림 9. 깊이 2의 decision tree와 LightGBM. 왼쪽 두 묶음은 test, 오른쪽 두 묶음은 time series cross-validation의 결과다.](figures/fig09_validation.png){width=85%}

순위가 뒤집힌 원인은 test 기간의 구성에 있다. 입력 1개·출력 1개인 거래 가운데 불법 비율은 train 구간에서 70.1%였고 test의 35~42 구간에서는 89.3%로 올랐다. 35~42 구간은 이 규칙이 유난히 잘 맞는 시기였다. 43~49 구간에서는 같은 비율이 0.0%가 된다(6.8절).

test 구간 하나의 F1은 그 시기의 구성에 좌우되므로 모델을 고르는 기준으로 쓸 수 없다.

## overfitting과 regularization

두 모델 모두 학습 데이터에 지나치게 맞춰져 있었다(그림 10).

- **decision tree.** 깊이를 늘리면 train F1은 0.551(깊이 1)에서 0.872(깊이 8)까지 대체로 오르지만, test F1은 깊이 2에서 가장 높고 깊이를 5에서 6으로 늘리면 0.585에서 0.262로 절반 아래로 떨어진다.
- **LightGBM.** 기본 설정(tree 500개, leaf 31개)의 train F1은 1.000이다. 또 CV PR-AUC를 학습 구간 끝에서 떨어진 거리별로 보면 1~4 step 뒤 0.802, 5~8 step 뒤 0.642, 9~15 step 뒤 0.588로 빠르게 떨어진다.

![그림 10. 왼쪽: decision tree의 깊이에 따른 train F1과 test F1. 오른쪽: LightGBM의 기본 설정, regularization을 적용한 설정, 6.4절의 ensemble의 CV PR-AUC를 학습 구간의 끝에서부터의 거리별로 나타낸 값.](figures/fig10_overfitting.png){width=100%}

LightGBM에 regularization을 적용했다. tree를 500개에서 200개로, leaf를 31개에서 8개로 줄이고, leaf당 최소 데이터 수를 100건, `reg_lambda`를 5.0으로 두었다. CV PR-AUC가 0.677에서 0.726으로 올랐다. 가까운 미래(1~4 step) 점수는 0.802에서 0.826으로 조금 오른 데 비해, 먼 미래(9~15 step) 점수는 0.588에서 0.641로 상승 폭이 더 컸다. 이 설정의 test PR-AUC는 0.631로, 기본 설정의 0.585보다 0.046 높다.

## feature 가공과 ensemble

regularization을 적용해도 거리가 멀어질수록 성능이 떨어지는 현상은 남는다(그림 10의 오른쪽). 4.5절의 feature 가공을 더하고 두 모델을 결합했다. 구성은 그림 11, 설정은 표 8의 "tuning 전" 열과 같다.

![그림 11. ensemble의 구성.](figures/fig11_final_pipeline.png){width=100%}

| 항목 | tuning 전 | tuning 후 (6.5절) |
|:-----------|:--------------------------------------|:--------------------------------------|
| feature | 4.5절의 149개 | 같음 |
| scorecard | 분위수 8구간, $C = 0.05$ | 분위수 12구간, $C = 0.01$ |
| LightGBM | tree 300개, leaf 15개, learning rate 0.03, leaf당 최소 40건, `reg_lambda` 5.0, `colsample_bytree` 0.5 | tree 300개, leaf 7개, learning rate 0.1, leaf당 최소 20건, `reg_lambda` 0, `colsample_bytree` 0.8 |
| 불균형 처리 | LightGBM에 class weight `balanced` | 같음 |
| 결합 | 두 모델의 확률 평균 (LightGBM은 seed 5개 평균) | 같음 |
| threshold | CV의 예측(time step 15~34)에서 F1이 가장 높은 값: 0.319 | 같은 방식: 0.305 |

: 표 8. ensemble의 설정. 모두 time step 1~34 안에서 정했다.

feature 묶음, 모델 종류, 결합 방법은 CV로 비교해 정했다.

- 시기에 따라 변하는 feature를 그대로 둔 묶음은 1~4 step 뒤에서 가장 높았지만, 5 step 뒤부터는 안정적인 feature만 쓴 쪽보다 낮았다.
- 단일 모델 사이의 차이는 작았다. CV PR-AUC는 LightGBM 0.766, scorecard 0.769이다. LightGBM은 6.3절보다 약한 regularization을 썼고, leaf 수를 7개에서 31개까지 바꿔도 CV PR-AUC는 0.759~0.766으로 거의 같았다.
- 두 모델의 예측을 평균하자 0.780으로 단일 모델보다 0.01가량 높아졌다. stacking은 단순 평균과 차이가 0.002로 거의 없었다.

표 14에서는 feature 가공의 효과와 ensemble의 효과를 나누어 비교했다. 두 모델의 설정은 ensemble의 것으로 고정하고 feature 묶음과 모델만 바꿨다.

| feature | 모델 | 1~4 | 5~8 | 9~15 | CV 평균 | test |
|----:|:------------------|----:|----:|----:|----:|----:|
| 57 | LightGBM (6.3절의 regularization) | 0.826 | 0.712 | 0.641 | 0.726 | 0.631 |
| 57 | LightGBM | 0.835 | 0.702 | 0.614 | 0.717 | 0.641 |
|  | scorecard | 0.757 | 0.672 | 0.608 | 0.679 | 0.611 |
|  | ensemble | 0.810 | 0.711 | 0.634 | 0.718 | 0.638 |
| 149 | LightGBM | 0.801 | 0.761 | 0.737 | 0.766 | 0.632 |
|  | scorecard | 0.799 | 0.776 | 0.734 | 0.769 | 0.638 |
|  | ensemble | 0.811 | 0.780 | 0.751 | 0.780 | 0.641 |

: 표 14. feature 묶음과 모델에 따른 CV PR-AUC(거리 구간별 값과 평균)와 test PR-AUC. 선택은 CV로 했고, test는 설정을 고정한 뒤에 계산했다.

CV에서는 feature 가공의 효과가 크다. 같은 ensemble에서 feature를 57개에서 149개로 바꾸면 CV 평균이 0.718에서 0.780으로 오른다. 오른 폭은 1~4 step 뒤에서 거의 없고 9~15 step 뒤에서 가장 크다(0.634에서 0.751). 시기에 따라 변하는 feature를 다룬 의도와 맞는 결과다. test에서는 feature 57개 ensemble이 0.638, 149개 ensemble이 0.641로 차이가 거의 없다.

![그림 12. 왼쪽: LightGBM 기본 설정과 regularization을 적용한 설정(feature 57개), ensemble(feature 149개)의 CV PR-AUC와 test PR-AUC. 오른쪽: ensemble의 test PR-AUC를 43번째 time step 전후로 나눈 값.](figures/fig12_final_model.png){width=92%}

| 설정 | 구간 | PR-AUC | ROC-AUC | F1 | precision | recall |
|:-----------|:----------------|------:|-------:|------:|--------:|------:|
| tuning 전 (최종) | test 전체 (35~49) | 0.641 | 0.914 | 0.488 | 0.378 | 0.690 |
|  | 35~42 | 0.783 | 0.944 | 0.624 | 0.509 | 0.807 |
|  | 43~49 | 0.048 | 0.756 | 0.026 | 0.017 | 0.053 |
| tuning 후 | test 전체 (35~49) | 0.647 | 0.915 | 0.483 | 0.371 | 0.693 |
|  | 35~42 | 0.784 | 0.943 | 0.617 | 0.503 | 0.796 |
|  | 43~49 | 0.051 | 0.766 | 0.061 | 0.040 | 0.136 |

: 표 9. ensemble의 test 결과

최종 모델의 test 결과는 표 9에, 단계별 CV와 test PR-AUC는 그림 12에 정리했다.

- **PR-AUC.** CV PR-AUC는 0.677(기본 설정), 0.726(regularization), 0.780(ensemble)으로, test PR-AUC는 0.585, 0.631, 0.641로 차례로 올랐다. test 성능 향상은 대부분 regularization 덕분이다. feature 가공과 ensemble로 test에서 더 오른 폭은 0.010이고, time step 단위로 다시 뽑은 bootstrap 95% 신뢰구간은 −0.058~0.064이다. 구간이 0을 포함하므로 test만으로는 feature 가공과 ensemble의 효과를 확인했다고 할 수 없다. 단독 LightGBM(feature 149개)과의 차이 0.009도 신뢰구간이 −0.016~0.036으로 0을 포함한다. 이 단계의 근거는 test보다 CV에 있다. CV PR-AUC가 0.726에서 0.780으로 올랐고, 그 차이는 학습 구간에서 멀어질수록 커졌다(그림 10의 오른쪽).
- **precision.** test에 threshold를 적용했을 때 precision은 0.378로 낮다. threshold를 정한 time step 15~34의 불법 비율은 16.4%인데 test의 불법 비율은 6.5%여서, 같은 threshold를 적용하면 test에서는 너무 많은 거래를 불법으로 판정하게 된다.
- **점수가 높은 거래.** 점수 순으로 100건을 뽑으면 94건, 500건을 뽑으면 458건이 불법이다(그림 20). 심사자가 조사할 순서를 정하는 용도에 맞는다. 다만 이 성능은 43번째 time step 이전에 한정된다. 43~49 구간에서 따로 뽑으면 상위 100건 중 불법은 1건뿐이다.
- **43~49 구간.** 최종 모델은 이 구간에서 실패한다. PR-AUC 0.048은 같은 구간의 무작위 기준선(불법 비율 0.025)의 두 배에 못 미친다. 6.8절에서 다룬다.

![그림 20. 왼쪽: ensemble의 precision-recall curve. 점선은 구간마다 무작위로 순서를 매겼을 때의 precision(불법 비율)이다. 오른쪽: 점수가 높은 거래부터 k건을 뽑았을 때의 precision@k.](figures/fig20_pr_curve.png){width=100%}

| 구간 | 맞힌 불법 (TP) | 잘못 판정한 합법 (FP) | 놓친 불법 (FN) | 맞힌 합법 (TN) |
|:------|----:|----:|----:|----:|
| test 전체 (35~49) | 747 | 1,232 | 336 | 14,355 |
| 35~42 | 738 | 712 | 176 | 8,357 |
| 43~49 | 9 | 520 | 160 | 5,998 |

: 표 15. ensemble의 confusion matrix (threshold 0.319)

test에서 더 높은 값을 낸 feature 묶음도 있었다. 원래 값 대신 직전 time step 기준의 백분위를 넣은 묶음은 기본 설정 LightGBM의 test PR-AUC가 0.688이었다. 그러나 이 묶음의 CV PR-AUC는 0.675로, 기본 설정 LightGBM으로 비교한 feature 묶음 여섯 가지 가운데 가장 낮아 고르지 않았다. test 점수로 골랐다면 6.2절과 같은 문제가 생겼을 것이다.

## hyperparameter tuning과 불균형 처리

ensemble의 두 모델을 CV PR-AUC로 tuning했다(그림 13). LightGBM은 탐색 공간이 넓어 randomized search로 31개 설정을, scorecard는 조합이 적어 grid search로 18개 설정($C$ 6가지 × 구간 수 3가지)을 비교했다. 탐색 범위는 표 13과 같다. 두 모델은 따로 조정했다. 한 모델의 후보를 다른 모델의 기존 설정과 짝지어 평가하고, 모델별로 가장 좋은 설정을 합쳤다. CV PR-AUC가 0.01 이상 오를 때만 설정을 바꾸기로 미리 정해 두었다.

| hyperparameter | 후보 |
|:--------------------|:------------------------------------------------------------|
| LightGBM `num_leaves` | 7, 15, 31, 63 |
| `min_child_samples` | 20, 40, 100, 200 |
| `reg_lambda` | 0, 1, 5, 10 |
| `learning_rate` | 0.02, 0.03, 0.05, 0.1 |
| `n_estimators` | 150, 300, 500 |
| `colsample_bytree` | 0.3, 0.5, 0.8 |
| scorecard $C$ | 0.01, 0.02, 0.05, 0.1, 0.2, 0.5 |
| 분위수 구간 수 | 5, 8, 12 |

: 표 13. 탐색 범위. LightGBM은 값마다 같은 확률로 뽑은 30개와 기존 설정 1개, scorecard는 모든 조합 18개를 비교했다.

![그림 13. 왼쪽: 설정 49개의 CV PR-AUC. 가운데: tuning 전후의 CV와 test. 오른쪽: 불균형 처리 방법별 CV PR-AUC.](figures/fig13_tuning.png){width=100%}

- **tuning.** 모델별 최고 설정을 합치자 CV PR-AUC가 0.780에서 0.790으로 0.009 올랐다. 미리 정한 기준 0.01에 못 미쳐 tuning 전 설정을 최종 모델로 유지했다. 이 보고서에서 최종 모델은 tuning 전 설정의 ensemble을 가리킨다. 참고로 tuning 후 설정의 test PR-AUC는 0.647이었다(표 9). 최종 모델과의 차이는 0.006이고 bootstrap 95% 신뢰구간은 −0.005~0.020이다.
- **불균형 처리.** 다섯 가지 방법의 CV PR-AUC를 비교했다. class weight `balanced` 0.780, 음성 대 양성 비율의 제곱근을 가중치로 준 설정 0.776, undersampling 1:3 0.776, 가중치 없음 0.774, undersampling 1:1 0.771이다. class weight가 가장 높지만 차이는 0.01 이내다.
- **threshold를 정하는 방식.** 확률 threshold(CV F1 0.678), time step마다 상위 $k$%를 불법으로 판정하는 방식(0.631), 과거 불법 비율만큼 판정하는 방식(0.548)을 비교해 확률 threshold를 유지했다.

설정 49개 가운데 CV 점수가 가장 높은 것을 고르면 그 점수에는 우연히 높게 나온 부분이 섞이므로, 이 정도 상승은 우연과 구별하기 어렵다. 실제로 실행 환경에 따라 판정이 달라졌다. 팀이 처음 실행한 컴퓨터에서는 같은 설정으로 0.779에서 0.793으로 0.014 올라 기준을 넘었고, test PR-AUC는 0.640으로 같았다. 이 환경에서도 행렬 계산 kernel만 바꾸면 오른 폭이 0.0094에서 0.0118로 기준을 넘는다(1장). 오른 폭이 기준 바로 근처에 있어 작은 계산 차이로도 판정이 뒤집힌다. 또 tuning 후 설정은 tuning 전 설정의 regularization을 일부 되돌린 것이다(`reg_lambda` 5.0에서 0, leaf당 최소 40건에서 20건).

## label이 없는 거래의 활용

전체 거래의 77%에는 label이 없다. 이 거래를 unsupervised anomaly detection과 self-training에 활용해 보았다.

**unsupervised anomaly detection.** label 없이 학습한 detector 8종의 결과는 그림 14와 같다. BIRCH가 0.299로 가장 높고 나머지는 0.18 아래다. 8종 모두 anomaly score의 방향이 예상과 반대였다. score가 낮은 거래, 곧 다른 거래와 가까이 모여 있는 거래일수록 불법이었다. 그림 4에서 본 "불법 거래는 좁은 띠에 모여 있다"는 관찰과 같은 결과다. score의 방향과 hyperparameter는 validation 구간(31~34)의 label로 골랐으므로 엄밀한 의미의 unsupervised는 아니다.

![그림 14. unsupervised detector 8종의 test PR-AUC (seed 3개 평균).](figures/fig14_unsupervised.png){width=78%}

**self-training.** train label의 일부만 공개하고 나머지를 label이 없는 거래로 취급해, 기본 설정의 LightGBM만 쓴 경우와 self-training을 더한 경우를 비교했다(그림 15). 비교할 설정은 앞선 탐색의 test 결과를 본 뒤에 골랐다. 탐색에 쓰지 않은 seed 3개를 더해 seed 6개로 평균했다. 이렇게 하면 seed에 따른 변동은 줄지만, 같은 test로 설정을 고른 데서 생기는 낙관적 편향은 남는다(7.2절). 우열은 time step 단위로 다시 뽑은 bootstrap 95% 신뢰구간이 0을 포함하는지로 판단했다.

![그림 15. 공개한 train label의 비율에 따른 test PR-AUC.](figures/fig15_label_efficiency.png){width=88%}

- label이 1%(299건)일 때 self-training이 PR-AUC를 0.489에서 0.544로 0.055 올렸다. 신뢰구간은 0.033~0.076이다.
- label이 5%일 때는 차이가 없다(0.594 대 0.593). 10%일 때는 self-training이 0.011 높지만 신뢰구간이 0을 포함한다.
- label을 5%만 써도 100%를 쓴 LightGBM(0.593, seed 6개 평균)과 같은 수준이 된다. 10%일 때는 0.624로 100%보다 0.031 높게 나왔지만 이 차이도 신뢰구간이 0을 포함한다. 같은 시기의 label은 더 모아도 test 성능이 오르지 않는다.

label이 매우 적을 때만 pseudo-label이 도움이 된다. label이 충분해지면 pseudo-label이 더하는 정보는 줄고, 틀린 pseudo-label을 다시 학습하는 위험만 남는다. 6.4절의 ensemble에 self-training(확률 0.9 이상을 불법, 0.02 이하를 합법으로 한 번 붙인 설정)을 적용했을 때도 CV PR-AUC가 0.780에서 0.756으로 내려갔다.

## graph 정보의 활용

거래 사이의 연결은 graph feature와 GNN으로 활용했다. 두 방식 모두 과거 방향, 곧 이 거래에 돈을 보내 준 이전 거래와의 연결만 썼다.

**graph feature.** 이전 거래 쪽의 연결 수와 이전 거래들의 feature 평균을 계산해 feature 57개에 더했다. LightGBM의 test PR-AUC가 0.585에서 0.606으로 올랐다(그림 16의 왼쪽). 이 feature의 일부는 4.5절의 가공 feature에 포함되어 ensemble에 쓰였다.

**GNN.** GraphSAGE와 GAT를, 같은 feature로 학습한 같은 크기의 MLP와 비교했다. 세 모델은 연결 정보를 쓰는지만 다르므로, MLP와의 차이가 곧 graph 정보의 효과다. GNN이 학습한 128차원 표현(embedding)을 원래 feature에 붙여 LightGBM에 넣는 방식도 시험했다. GNN은 time step 1~34의 graph만으로 학습했고, hyperparameter는 tuning하지 않았다.

![그림 16. 왼쪽: graph feature를 더한 LightGBM. 오른쪽: feature 묶음별 GNN과 결합 모델의 test PR-AUC (seed 10개 평균).](figures/fig16_graph.png){width=100%}

- **GNN만으로는 MLP보다 낫지 않았다.** 거래 자체 feature 21개에서 GraphSAGE는 0.456으로 MLP의 0.451과 차이가 거의 없고, 거래 시점 feature 57개에서는 0.487로 MLP의 0.527보다 낮다. GAT는 세 feature 묶음 모두에서 MLP보다 낮다. edge를 양방향으로 두어 이후 거래까지 이웃에 넣었던 비교 실험에서는 feature 21개의 GraphSAGE가 0.516까지 올랐다. 이 결과로 보면 graph에서 얻는 이득은 대부분 거래 시점에는 쓸 수 없는 방향에서 나온다.
- **GAT의 embedding을 LightGBM에 붙이면 올랐다.** feature 21개에서 0.422가 0.605로(seed 10개 모두), feature 57개에서 0.587이 0.617로(seed 10개 중 9개) 올랐다. 연결 정보 없이 학습한 MLP의 embedding을 같은 방식으로 붙이면 21개에서 0.370, 57개에서 0.589이므로, 상승분은 연결 정보에서 나온 것이다. GAT는 단독으로는 가장 낮았지만 embedding으로는 가장 높았다. 21개에서의 0.605는 이전 거래 집계 36개를 더한 LightGBM(0.587)과 비슷한 수준이다. embedding이 이전 거래 집계 feature와 비슷한 정보를 담는다고 볼 수 있다.
- **feature 165개에서는 어떤 embedding을 붙여도 낮아졌다.** MLP 0.736, GraphSAGE 0.682, GAT 0.702로 모두 LightGBM의 0.808보다 낮다. 연결 정보가 없는 MLP에서도 낮아지므로 graph의 문제가 아니다. embedding과 LightGBM을 같은 label로 학습한 영향으로 보인다(7.2절).

feature 57개에서 embedding이 더한 0.030은 graph feature가 더한 0.021과 비슷한 크기다. 과거 방향의 graph 정보는 도움이 되지만 개선 폭이 작고, GNN이 LightGBM을 대신하지는 못했다. ensemble에는 GNN을 넣지 않았다. 이 절의 LightGBM 0.587은 seed 10개의 평균이어서 표 7의 0.585(seed 3개)와 조금 다르다.

## 43번째 time step 이후

**성능의 하락.** 최종 ensemble은 35~42 구간의 불법 914건 중 738건(80.7%)을 찾았지만, 43~49 구간에서는 169건 중 9건(5.3%)만 찾았다(그림 17의 왼쪽). feature 57개의 LightGBM(0.093)과 BIRCH(0.023)도 이 구간의 PR-AUC가 0.1 아래다.

![그림 17. 왼쪽: 최종 ensemble의 구간별 recall. 가운데와 오른쪽: 판정 결과를 거래의 모양별로 센 값. other는 두 모양에 속하지 않는 거래다.](figures/fig17_errors.png){width=100%}

**오류의 유형.** 그림 17의 가운데와 오른쪽은 최종 ensemble의 판정을 거래의 모양별로 나눈 것이다.

- false positive 1,232건 중 800건(65%)이 입력 1개·출력 2개인 거래다. 한 곳에 보내고 잔돈을 돌려받는 모양으로, 합법 거래에도 흔하다.
- 35~42 구간에서 찾은 불법 738건 중 623건이 입력 1개·출력 1개인 거래다.
- 43~49 구간에서 놓친 불법 160건 중 142건은 위의 두 모양에 속하지 않는다. 그중 141건은 입력이 2개 이상이고 출력이 2개 이하인 거래다.

**분포의 변화.** 43번째 time step을 전후로 불법 거래의 구성이 바뀌었다(그림 18). 입력 1개·출력 1개인 거래 가운데 불법 비율은 35~42 구간의 89.3%에서 0.0%로 떨어졌다. 입력이 1개인 거래로 넓혀 보아도, 불법 거래 중 이 유형의 비율이 91.1%에서 11.8%로 줄었다. 학습 데이터와 예측 대상의 분포가 달라지는 distribution shift다. 불법 비율 자체가 9.2%에서 2.5%로 줄었고(prior shift), 같은 모양의 거래가 불법일 확률도 달라졌다(concept shift). 모델이 과거 거래에서 배운 불법 거래의 모양은 이제 맞지 않는다.

![그림 18. 왼쪽: 입력 1개·출력 1개인 거래 가운데 불법의 비율. 오른쪽: 불법 거래 중 입력이 1개인 거래의 비율과, 입력이 1개인 거래 가운데 불법의 비율.](figures/fig18_shift_cause.png){width=100%}

**재학습의 효과.** time step $t$의 거래를 판정할 때 $t - 1$까지의 label이 모두 확보되어 있다고 가정하고, time step마다 그때까지의 label로 다시 학습했다(식 (20)). $f_{\le t-1}$은 time step 1부터 $t-1$까지의 거래로 학습한 모델이다. 먼저 feature 57개와 기본 설정의 LightGBM으로 실험했고, 결과는 그림 19와 같다. 지표는 time step마다 따로 구한 PR-AUC의 평균이어서, 구간 전체를 합쳐 구한 표 9의 값과는 직접 비교할 수 없다.

$$
\hat p_t(\mathbf{x}) = f_{\le t-1}(\mathbf{x}) \tag{20}
$$

![그림 19. 왼쪽: 한 번만 학습한 LightGBM과 time step마다 다시 학습한 LightGBM의 time step별 PR-AUC. 오른쪽: 43~45 구간의 label을 학습에 더했을 때 46~49 구간의 PR-AUC (오차 막대는 seed 6개의 standard error).](figures/fig19_retraining.png){width=100%}

- 43~49 구간의 time step별 PR-AUC 평균이 0.175에서 0.439로 올랐다. 35~42 구간도 0.743에서 0.876으로 올랐다.
- 폐쇄 직후인 43~45 구간은 다시 학습해도 성능이 낮다. 새 유형의 label이 아직 거의 없기 때문이다. 한 번만 학습한 모델과의 차이는 47번째 time step부터 벌어진다.
- 새 label의 양에 따른 효과도 확인했다. 1~42의 label만 쓰면 46~49 구간의 PR-AUC는 0.212이고, 43~45의 label 418건을 더하면 0.271, 4,182건을 모두 더하면 0.460이다.
- 43~49 구간은 time step마다 불법 거래가 2~56건뿐이어서 time step별 PR-AUC의 변동이 크다.

최종 ensemble도 같은 방식으로 다시 학습했다(그림 21). feature와 설정은 그대로 두고 학습 데이터만 늘렸다. time step별 PR-AUC 평균은 43~49 구간에서 0.081에서 0.162로, 35~42 구간에서 0.737에서 0.800으로 올랐다. 방향은 같지만 43~49 구간의 회복 폭은 feature 57개 LightGBM보다 훨씬 작다. 한 번만 학습했을 때의 값도 이 구간에서는 feature 57개 LightGBM(0.175)보다 낮다. 최종 ensemble은 분포가 바뀌기 전의 time step 1~34에서 고른 feature와 강한 regularization을 쓴다. 이 선택은 분포가 앞으로도 변하지 않는다고 가정한 것이어서 새 유형을 적은 수의 label로 빨리 배워야 하는 상황에서는 불리했을 수 있다. 원인을 따로 검증하지는 않았다.

위의 값은 label이 다음 time step 전에 모두 확보된다고 가정한 것이다. 실제로는 불법 여부를 확정하는 데 시간이 걸린다. label이 한 step 더 늦어 $t-2$까지만 쓸 수 있으면 최종 ensemble의 43~49 구간 평균은 0.143이다.

![그림 21. 최종 ensemble을 한 번만 학습했을 때와 time step마다 다시 학습했을 때의 time step별 PR-AUC. 초록 점선은 label이 한 step 더 늦게 오는 경우다.](figures/fig21_retrain_ensemble.png){width=88%}

새 label 없이 쓸 수 있는 방법 6종(사전확률 보정 4종, 그룹별 순위 변환, feature 제거)도 시험했다. 43~49 구간의 PR-AUC를 0.33까지 올린 방법이 있었지만 그 방법을 쓰자 35~42 구간이 0.13으로 내려갔고, test 전체에서 아무것도 적용하지 않은 모델보다 나은 방법은 없었다.

# 결론

## 정리

1. **학습 데이터가 실제 조건과 다르면 성능을 보장할 수 없다.** 거래 시점에 알 수 없는 feature를 빼자 LightGBM의 PR-AUC는 0.808에서 0.585로 내려갔다. 43번째 time step 이후에는 불법 거래의 유형이 바뀌어, 시험한 모든 모델이 실패했다.
2. **모델은 test가 아니라 validation으로 골라야 한다.** test F1이 가장 높았던 깊이 2의 decision tree는 time series cross-validation에서는 LightGBM보다 낮았다. test 기간의 구성이 이 tree의 규칙에 유리해서 test F1이 높게 나왔다.
3. **tuning보다 재학습이 중요했다.** regularization, feature 가공, ensemble로 test PR-AUC를 0.585에서 0.641로 올렸지만, 그 뒤 hyperparameter tuning으로 CV 점수가 오른 폭은 미리 정한 기준에 못 미쳤다. 분포가 바뀐 구간의 성능을 다른 구간의 손해 없이 회복한 방법은 최근 label로 다시 학습하는 것뿐이었다. 43~49 구간의 time step별 PR-AUC 평균이 feature 57개 LightGBM은 0.175에서 0.439로 올랐다. 최종 ensemble은 0.081에서 0.162로 오르는 데 그쳐, 변화 전의 성능을 기준으로 고른 모델이 변화 뒤의 회복에도 유리한 것은 아니었다.

## 한계

- **test set을 여러 번 보았다.** 여러 실험을 같은 test set으로 평가했고, 일부 방향은 앞선 test 결과를 알고 정했다. time step 1~34는 학습과 validation에 이미 썼고 test도 이미 여러 번 썼으므로 최종 검증을 하지 못했다. 보고한 수치는 낙관적일 수 있다. 다만 PR-AUC로 본 주요 모델의 순위는 time series cross-validation과 test에서 같은 방향이었다.
- **test 기간이 하나다.** threshold에 의존하는 지표는 그 기간의 불법 비율과 구성에 크게 좌우된다.
- **dataset 자체의 leakage가 남아 있다.** feature가 전체 데이터를 기준으로 표준화되어 있고[2], label은 주체 단위로 붙어 있어 같은 주체의 거래끼리는 독립이 아니다.
- **가공 feature의 일부는 같은 time step의 다른 거래를 본다.** 상대 수준은 같은 time step의 중앙값을, coin age는 같은 time step의 가장 최근 block height를 기준으로 쓴다. time step 하나는 3시간 이내의 거래이므로, 그 안에서 나중에 일어난 거래의 정보가 일부 들어간다. 실제 운용에서는 직전 block들의 값으로 바꿔야 한다. 상대 수준을 직전 time step의 중앙값과 비교한 값으로 바꾼 ensemble(feature 145개)도 test PR-AUC가 0.651로 낮아지지 않았다.
- **확률 보정 실험은 test 거래의 feature를 본다.** 6.8절에서 새 label 없이 시험한 방법 가운데 사전확률 보정과 순위 변환은 채점하는 time step의 거래 묶음을 label 없이 사용한다. 그 time step의 거래가 모두 모인 뒤에야 쓸 수 있는 방법이다.
- **GNN embedding을 붙인 LightGBM은 두 단계를 같은 label로 학습했다.** embedding이 학습 label에 맞춰져 있어 LightGBM이 embedding을 과신할 수 있다.
- **label이 있는 거래에서만 평가했다.** label은 출처가 확인된 거래에만 붙어 있어서, label이 없는 거래에서의 성능은 다를 수 있다.
- **43번째 time step의 변화가 다크마켓 폐쇄 때문이라는 것은 원 논문[1]의 해석이다.** 이 보고서에서는 변화의 시점과 내용을 확인했을 뿐 원인을 검증하지 않았다.

## 향후 과제

주소 누적 통계는 성능에 가장 크게 기여하는 묶음이다(그림 5). 이 보고서에서는 미래 정보가 섞여 있어 제외했지만, 비트코인 원장 전체로 "거래 시점까지의" 주소 통계를 다시 계산하면 거래 시점 feature로 쓸 수 있다. 재학습 주기와 threshold 재조정 방식을 운용 규칙으로 정하는 일도 남아 있다.

# 구현 코드

## 파일 구성

제출 코드의 구성은 표 10과 같다.

| 파일 | 내용 |
|:--------------------------------|:-------------------------------------------------------------|
| `common.py` | 공통 module. 데이터 load, 시간 분할, feature 묶음, 평가, 결과 기록 |
| `download_elliptic.py` | 데이터 download와 행 수 검증 |
| `build_feature_semantics.py` | feature 의미 표[2]를 받아 `feature_semantics.csv`로 저장 |
| `graph_features.py` | 과거 방향의 graph feature 계산 (4.5절, 6.7절) |
| `eda_plots.py` | 탐색적 분석 그림 |
| `e1_rules.py`, `e2_baseline.py`, `e3_graph_features.py` | 규칙·decision tree, 모델 비교(6.1절), graph feature(6.7절) |
| `x1_feature_scope.py` | feature 묶음별 성능(4.2절) |
| `feature_engineering.py`, `fe_experiment.py`, `forward_cv.py` | 모양·백분위 feature의 비교 실험, regularization, time series cross-validation(4.4절, 6.2~6.3절) |
| `run_setting_b_all.ipynb` | ensemble의 feature 가공, 모델 비교, 결합, test 채점, tuning, 오류 분석(4.5절, 6.4~6.5절, 6.8절). 8.3절에서 설명한다 |
| `ensemble_model.py`, `post_analysis.py` | notebook의 ensemble을 module로 옮긴 것과, 이를 쓰는 추가 분석(4.2절, 6.1절, 6.4~6.5절, 6.8절). notebook과 예측이 같은지 먼저 확인한다 |
| `determinism_check.py` | 실행 조건에 따른 수치의 차이(1장) |
| `blend_extras.py`, `blend_tuned_test.py` | notebook 5~6단계의 원본. 실행할 필요가 없다 |
| `e6b_improved.py`, `detectors_e6b.py`, `prep.py` | unsupervised detector 8종(6.6절) |
| `e7_semi_supervised.py`, `e7c_search.py`, `e7c_confirm.py`, `eval_reliability.py` | self-training 등 semi-supervised 방법과 seed 6개 비교, bootstrap 신뢰구간(6.6절) |
| `x3_gnn.py`, `x6_gat_embedding.py` | MLP, GraphSAGE, GAT의 정의와 embedding 결합(6.1절, 6.7절) |
| `e8_shift_recovery.py`, `e9_minority_fix.py`, `shift_analysis.py`, `theory_checks.py` | 43번째 time step 이후의 재학습, 확률 보정, 변화 분석(6.8절) |
| `report_checks.py`, `final_report_figures.py` | 이 보고서의 보조 수치와 그림 |
| `results/`, `figures/`, `report/figures/` | 결과 CSV와 그림 |
| `run_all.sh` | 위의 script를 순서대로 실행한다 |
| `tests/` | unsupervised·semi-supervised 실험과 결과 표의 test (pytest 필요) |

: 표 10. 제출 코드의 구성

## 공통 module

모든 실험은 `common.py`의 같은 함수로 데이터를 나누고 지표를 계산한다(표 11). 결과는 한 줄씩 `results/results.csv`에 기록한다.

```python
from common import load_dataset, split, feature_cols, evaluate, log_result

df = load_dataset(labeled_only=True)        # y: 1 = 불법, 0 = 합법
train, val, test = split(df)                # time step 1~30 / 31~34 / 35~49
cols = feature_cols(df, "time")             # "time" = 거래 시점 57개, "all" = 165개
metrics = evaluate(test["y"], prob, 0.5)    # precision, recall, f1, pr_auc
log_result("E2", "LightGBM", "time", seed, metrics)
```

| 함수 | 역할 |
|:--------------------|:------------------------------------------------------------|
| `load_dataset` | feature와 label을 합친 표를 만든다. feature 열 이름은 `local_0`~`local_92`, `agg_0`~`agg_71`이다 |
| `split` | time step으로 train, validation, test를 나눈다 |
| `feature_cols` | feature 묶음의 열 이름을 돌려준다. 거래 자체는 `local_0`~`local_20`, 이전 거래 집계는 `agg_0`~`agg_35`다 |
| `evaluate` | 불법 class 기준의 precision, recall, F1, PR-AUC를 계산한다 |
| `tune_threshold` | F1이 가장 높은 threshold를 찾는다 |
| `z_to_count` | 표준화된 개수 feature를 실제 개수로 되돌린다 |

: 표 11. `common.py`의 주요 함수

## ensemble을 만드는 코드

ensemble은 `run_setting_b_all.ipynb`에서 만든다. 4단계가 모델 구성과 test 채점, 5단계가 tuning과 오류 분석, 6단계가 tuning 후 설정의 test 채점이다. 핵심 함수는 표 12와 같다.

| 함수 | 입력 → 출력 | 대응 절 |
|:--------------------|:--------------------------------------------------|:--------|
| `build_features` | 전체 거래와 edge → 가공 feature. 개수·금액의 복원, coin age, 상대 수준, 이전 거래 요약을 계산한다. label은 받지 않는다 | 4.5절 |
| 안정성 점검 cell | time step 1~34의 feature → 제외할 feature 목록(`UNSTABLE`). $\lvert\rho\rvert$와 $\eta^2$를 계산한다 | 4.5절 |
| `run_cv` | 모델을 만드는 함수와 feature 목록 → fold별 검증 예측. fold마다 seed별로 학습해 평균한다 | 4.4절 |
| `score` | fold별 예측 → 거리 구간별 PR-AUC와 F1, 그 평균 | 4.4절 |
| `oof`, `tune_threshold` | fold별 예측 → 각 fold의 다음 4 step 예측을 이은 값(time step 15~34)과, 거기서 F1이 가장 높은 threshold | 6.4절 |
| `fit_blend` | 학습 데이터와 feature 목록 → scorecard와 LightGBM(seed 5개)을 학습하고 두 확률의 평균을 내는 함수 | 6.4절 |
| `tuning`, `imbalance`, `threshold_methods` | CV 예측 → 설정별 CV 점수 표(`results/blend_*.csv`) | 6.5절 |

: 표 12. `run_setting_b_all.ipynb`의 주요 함수

scorecard는 scikit-learn의 pipeline이다. `KBinsDiscretizer`가 feature를 분위수 구간으로 나눠 one-hot으로 바꾸고, `LogisticRegression`이 그 값으로 학습한다. 이전 거래가 없어 값이 비는 feature는 scorecard에는 $-1$로 채워 넣고, LightGBM에는 비어 있는 그대로 넣는다.

## 실행 순서

모든 단계는 `run_all.sh`가 순서대로 실행한다. 단계별 log는 `logs/`에, 걸린 시간은 `logs/timing.tsv`에 남는다.

```bash
bash run_all.sh                    # 핵심 경로
bash run_all.sh --full --gpu       # 전부
python -m pytest tests             # 실험 code와 결과 표의 test
```

하나씩 실행할 때는 `PYTHONHASHSEED=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OMP_THREAD_LIMIT=8`을 먼저 정하고 아래 순서를 따른다.

```bash
python download_elliptic.py        # 데이터
python build_feature_semantics.py  # feature 의미 표 (저장소에 있으면 건너뛴다)
python x1_feature_scope.py         # 4.2절: feature 묶음별 성능
python e2_baseline.py              # 6.1절: logistic regression, random forest, LightGBM
python e3_graph_features.py        # 6.7절: graph feature
python e1_rules.py                 # 규칙과 decision tree (e2, e3 결과를 읽는다)
python fe_experiment.py            # 6.3절: regularization (인자 없음)
python forward_cv.py               # 4.4절, 6.2~6.3절: time series CV (인자 없음)
jupyter nbconvert --to notebook --execute run_setting_b_all.ipynb   # 6.4~6.5절
python post_analysis.py            # 6.4~6.5절, 6.8절: 최종 모델의 추가 분석
# --full
python e6b_improved.py --setting B # 6.6절: unsupervised
python e7_semi_supervised.py       # 6.6절: semi-supervised
python e7c_search.py --stage 1
python e7c_confirm.py
python e8_shift_recovery.py        # 6.8절: 재학습
python e9_minority_fix.py          # 6.8절: 확률 보정
python shift_analysis.py           # 6.8절: 분포 변화
python e7c_search.py --stage 2 \
    --base-config '{"kind":"sup","base":"small","half_life":20,"unsup":true}'
python e7c_search.py --stage 2 \
    --base-config '{"kind":"sup","base":"team","half_life":null,"unsup":false}'
python eval_reliability.py         # 6.6절: bootstrap 신뢰구간
python theory_checks.py            # 6.8절: 분포 변화
# --gpu
python x3_gnn.py                   # 6.7절: 양방향 edge의 GraphSAGE (비교용)
python x6_gat_embedding.py         # 6.1절, 6.7절: MLP, GraphSAGE, GAT
# 마지막
python report_checks.py            # 보고서의 보조 수치
python final_report_figures.py     # 보고서의 그림
```

`--setting B`는 거래 시점 feature 57개를 쓰라는 인자다. `base`는 LightGBM의 설정으로, `team`은 6.1절의 기본 설정이고 `small`은 tree 300개, leaf 15개, leaf당 최소 5건, `reg_lambda` 1.0이다. `half_life`가 $h$이면 $h$ step 전의 거래마다 sample weight를 절반으로 줄이고, `null`이면 가중치를 똑같이 둔다. `unsup`은 PCA 복원 오차와 BIRCH 거리를 feature로 더할지를 정한다.

# 참고 문헌 {-}

[1] M. Weber, G. Domeniconi, J. Chen, D. K. I. Weidele, C. Bellei, T. Robinson, and C. E. Leiserson, "Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics," *KDD Workshop on Anomaly Detection in Finance*, 2019.

[2] M. Šafář, J. Pluskal, V. Veselý, and O. Ryšavý, "The enemy of reproducibility is opacity: What's inside the Elliptic bitcoin dataset (and why it is wrong)," *Forensic Science International: Digital Investigation*, vol. 57, 302124, 2026.

[3] J. Davis and M. Goadrich, "The Relationship Between Precision-Recall and ROC Curves," *Proc. International Conference on Machine Learning (ICML)*, 2006.

[4] Y. Elmougy and L. Liu, "Demystifying Fraudulent Transactions and Illicit Nodes in the Bitcoin Network for Financial Forensics," *Proc. ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD)*, 2023.

[5] L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, *Classification and Regression Trees*. Wadsworth, 1984.

[6] L. Breiman, "Random Forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.

[7] J. H. Friedman, "Greedy Function Approximation: A Gradient Boosting Machine," *The Annals of Statistics*, vol. 29, no. 5, pp. 1189–1232, 2001.

[8] G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu, "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.

[9] T. Zhang, R. Ramakrishnan, and M. Livny, "BIRCH: An Efficient Data Clustering Method for Very Large Databases," *Proc. ACM SIGMOD International Conference on Management of Data*, 1996.

[10] W. L. Hamilton, R. Ying, and J. Leskovec, "Inductive Representation Learning on Large Graphs," *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.

[11] P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, and Y. Bengio, "Graph Attention Networks," *International Conference on Learning Representations (ICLR)*, 2018.
