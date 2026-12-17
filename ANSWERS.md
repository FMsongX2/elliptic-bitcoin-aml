# 코드로 확인한 답

줄 번호는 `final-repro` branch 기준이다.

**1. self-training과 unsupervised detector가 쓴 label 없는 거래의 time step 범위**

35~49의 거래는 학습에 섞이지 않았다.

- self-training의 3만 건(`e7c_search.py`의 `ST_UNLABELED_CAP = 30000`)은 fit 구간 안에서 뽑는다. test를 채점할 때는 time step 1~34, CV fold에서는 그 fold의 학습 구간이다. 여기에는 원래 label이 없는 거래와, label을 일부만 공개하는 실험에서 감춘 train 거래가 함께 들어간다. `e7_semi_supervised.py`의 상한은 6만 건이고 구간은 같다.
- unsupervised detector는 설정을 고를 때 time step 1~30, 최종 채점 때 1~34의 전체 거래로 학습한다. BIRCH의 1만 건은 이 구간에서 무작위로 뽑은 것이다. One-Class SVM은 1만 건, Kernel PCA는 5천 건, HDBSCAN은 2만 건을 뽑는다.
- notebook의 self-training(6.6절의 CV PR-AUC 0.756)은 fold마다 $t \le T$인 label 없는 거래만 쓴다.

test 구간의 거래를 label 없이 보는 곳이 두 군데 있다. 확률 보정과 상대 수준은 보고서 7.2절에 적었다.

- `e9_minority_fix.py`의 사전확률 보정(EM)과 순위 변환은 채점하는 time step의 거래 묶음을 label 없이 사용한다.
- feature 가공의 상대 수준은 같은 time step의 중앙값을 쓴다. 정수 복원(`z_to_count`, `level`)의 값 간격과 block height 눈금을 맞추는 일차식은 전체 거래로 구한다. 이 둘은 표준화를 되돌리는 계산이고 label은 쓰지 않는다.

**2. 표 7의 logistic regression**

`StandardScaler` 다음에 `LogisticRegression(max_iter=2000)`이다(`e2_baseline.py`의 `make_model`). clipping과 `class_weight`는 없고 $C = 1$이다. clipping이 없으므로 B6을 실행했다.

**3. random forest 설정**

`n_estimators=500, max_features=50`만 지정했다. 나머지는 기본값이므로 `max_depth=None`, `min_samples_leaf=1`, `class_weight=None`이다. 깊이 제한이 없다.

**4. self-training의 base LightGBM**

`class_weight`도 `scale_pos_weight`도 없다(`e7c_search.py`의 `"team"` 설정). 0.95와 0.05의 threshold는 가중치 없이 학습한 확률에 적용한다.

**5. 실험 명령의 인자**

| 인자 | 뜻 |
|---|---|
| `--setting B` | 거래 시점 feature 57개(거래 자체 21개, 이전 거래 집계 36개)를 쓴다 |
| `half_life` | 최근 거래에 큰 가중치를 준다. 거래의 time step이 $t$, 학습 구간의 마지막이 $t_{max}$일 때 sample weight는 $0.5^{(t_{max}-t)/h}$. `null`이면 가중치가 같다 |
| `unsup` | PCA 복원 오차와 BIRCH 거리를 feature 2개로 더한다 |
| `base: "small"` | tree 300개, leaf 15개, learning rate 0.05, leaf당 최소 5건, `reg_lambda` 1.0 |
| `base: "team"` | 6.1절의 LightGBM 기본 설정(tree 500개, leaf 31개, learning rate 0.05) |

**6. MLP, GraphSAGE, GAT의 학습 설정**

세 모델이 같다. Adam, learning rate 0.01에서 cosine으로 0까지 감소, weight decay 5e-4, 300 epoch, early stopping 없음, full batch(time step 1~34의 graph 전체를 한 번에 넣는다). layer 2개, hidden 128, dropout 0.3이고 입력은 ±10으로 자른다. GAT는 head 4개(각 32차원)다. 불법 class에 준 가중치는 없고, seed 10개를 평균한다. edge는 과거 방향만 쓴다(`x3_gnn.py`의 GraphSAGE만 양방향).

**7. LightGBM randomized search의 탐색 범위**

| hyperparameter | 후보 |
|---|---|
| `num_leaves` | 7, 15, 31, 63 |
| `min_child_samples` | 20, 40, 100, 200 |
| `reg_lambda` | 0, 1, 5, 10 |
| `learning_rate` | 0.02, 0.03, 0.05, 0.1 |
| `n_estimators` | 150, 300, 500 |
| `colsample_bytree` | 0.3, 0.5, 0.8 |

값마다 같은 확률로 독립적으로 뽑은 30개와 기존 설정 1개, 모두 31개다(난수 seed 0). scorecard는 $C \in \{0.01, 0.02, 0.05, 0.1, 0.2, 0.5\}$와 구간 수 $\{5, 8, 12\}$의 모든 조합 18개다.

**8. fold T=14의 CV F1**

T=14보다 앞선 fold가 없으므로 F1 계산에서 빠진다. F1은 T=18, 22, 26, 30의 평균이다. PR-AUC에는 T=14도 들어간다. 거리 구간별로 평균하는 fold는 1~4 step이 5개, 5~8 step이 4개(T=14, 18, 22, 26), 9~15 step이 3개(T=14, 18, 22)다. T=14에서 16 step 이상 떨어진 거래(time step 30~34)는 채점하지 않는다.

**9. BTC 환산**

거래 ID로 Elliptic++의 `txs_features.csv`와 합친 뒤(양쪽에 다 있는 202,804건) feature 8개마다 일차식을 하나씩 맞췄다. 이번에 원본 파일로 다시 계산했고, 8개 모두 R² = 1.00000000이며 가장 큰 오차가 1e-11 BTC 아래였다. notebook에 적힌 기울기와 절편을 그대로 넣어도 오차가 같다. Elliptic++ 파일은 계수를 구할 때만 필요하다. 계수가 코드에 적혀 있어 재현에는 쓰지 않는다.

**10. 안정성 점검의 빈 구간**

후보 174개에서 남긴 149개는 |ρ| ≤ 0.135, η² ≤ 0.097에 모두 들어온다. 뺀 25개 가운데 22개는 |ρ| ≥ 0.229이고, 나머지 3개(`p_peel_chain`, `anc_chain_1in`, `anc_depth`)는 |ρ|는 작지만 η² ≥ 0.180이다. 따라서 |ρ| 기준은 0.135~0.228, η² 기준은 0.097~0.180 사이 어디에 두어도 빠지는 feature가 같다. "뺀 feature는 모두 |ρ|가 크다"는 초안의 문장은 맞지 않아 고쳐 썼다.
