# edits.py가 읽어 실행한다. e(위치, 기존 문장, 새 문장)

# ======================================================================= 초록
e("초록", "regularization으로 test PR-AUC가 0.631로 올랐고, 시기에 따라 수준이 변하는 feature를 가공해 만든 feature 149개와 scorecard·LightGBM ensemble로 0.640을 얻었다.",
  f"regularization으로 test PR-AUC가 0.631로 올랐고, 시기에 따라 수준이 변하는 feature를 가공해 만든 feature 149개와 scorecard·LightGBM ensemble로 {f(b.loc[W,'PR-AUC'])}을 얻었다. "
  f"이 모델이 점수를 가장 높게 준 test 거래 100건 가운데 {int(topk.loc[(W,100),'hits'])}건이 불법이었다. hyperparameter tuning으로 오른 CV 점수는 미리 정한 기준에 못 미쳐 tuning 전 설정을 유지했다.")
e("초록", "이 구간의 time step별 PR-AUC 평균이 0.175에서 0.439로 회복됐다.",
  f"이 구간의 time step별 PR-AUC 평균이 0.175에서 0.439로 회복됐다. 최종 ensemble은 같은 방식으로 다시 학습해도 {f(ret['43~49']['static'])}에서 {f(ret['43~49']['retrain_lag1'])}로 조금만 회복됐다.")

# ======================================================================= 1장 (C1)
i = open(Path(__file__).resolve().parents[0].parent / "final_report.md", encoding="utf-8").read().replace("\r\n", "\n")
ch1 = i[i.index("# 실행 환경과 라이브러리 버전"):i.index("# 서론")]
new1 = f"""# 실행 환경과 라이브러리 버전

보고서의 모든 수치는 표 1의 환경 한 곳에서 냈다. 같은 코드라도 라이브러리 버전이 다르면 결과가 달라진다. 거래 시점 feature 57개로 학습한 LightGBM의 test PR-AUC는 표 1의 버전에서 0.585이고, numpy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1을 설치한 환경에서는 0.599였다. 수치를 재현하려면 표 1의 버전을 그대로 설치해야 한다.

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
bash run_all.sh            # 데이터 download부터 4.2절, 6.1~6.5절의 수치와 그림까지 (약 {timing['core_min']}분)
bash run_all.sh --full     # 6.6절, 6.8절의 실험까지 (약 {timing['full_hours']}시간)
bash run_all.sh --gpu      # 6.7절의 GNN까지. requirements-gnn.txt와 GPU가 필요하다 (약 {timing['gpu_min']}분 추가)
```

- **데이터**: Elliptic dataset[1]은 용량(약 680MB)과 license(CC BY-NC-ND 4.0) 때문에 제출물에 넣지 않았다. `download_elliptic.py`가 PyTorch Geometric의 공개 mirror에서 원본 CSV 3개를 받아 거래, edge, label 수를 검증한다. 인터넷은 이 단계에서만 필요하다.
- **결정성**: `run_all.sh`는 난수 seed, thread 수, hash seed를 고정한다. ensemble과 6.6절, 6.8절의 LightGBM에는 `deterministic=True`와 `force_row_wise=True`를 주었다. notebook을 두 번 실행해 출력된 수치가 모두 같은 것을 확인했다.
- **컴퓨터에 따른 차이**: 팀이 ensemble을 처음 만든 컴퓨터에서는 같은 설정의 test PR-AUC가 0.640, threshold가 0.326이었다. 이 환경에서는 {f(b.loc[W,'PR-AUC'])}과 {f(b.loc[W,'임계값'])}이다. {DET_SENTENCE}
- **scorecard의 구간**: `KBinsDiscretizer`의 분위수 계산 방식은 `quantile_method="averaged_inverted_cdf"`로 지정했다. scikit-learn 1.9에서 기본값이 바뀌는 인자여서, 적어 두지 않으면 버전에 따라 구간이 달라진다. {SK_SENTENCE}
- **실행 순서**와 파일별 역할은 8장에 정리했다.

"""
e("1장 전체 (C1)", ch1, new1, show_old="\"실행 환경과 라이브러리 버전\" 장 전체", show_new="\n".join(x for x in new1.split("\n") if x.startswith(("보고서의 모든", "- **"))))

# ======================================================================= 2~4장
e("2.1절 끝 (C2)", "2. 모델은 **과거의 거래로 학습해 미래의 거래**를 판정한다.\n",
  "2. 모델은 **과거의 거래로 학습해 미래의 거래**를 판정한다.\n\n이 모델은 불법 여부를 확정하는 용도가 아니라, 심사자가 조사할 거래의 순서를 정하는 용도를 가정한다. 그래서 모델 비교에는 순위의 품질을 보는 PR-AUC를 쓰고(4.3절), 운용 관점의 지표로 상위 $k$건 가운데 불법의 비율(precision@k)을 함께 보고한다.\n")
e("4.2절 끝 (C3)", "0.808은 실제 운용에서 얻을 수 없는 값이다.\n",
  f"0.808은 실제 운용에서 얻을 수 없는 값이다.\n\n{F1_SENTENCE}\n")
e("4.3절", "F1, precision, recall은 보조 지표로만 보고한다.",
  "F1, precision, recall은 보조 지표로만 보고한다. 최종 모델에는 점수가 높은 거래부터 $k$건을 조사했을 때의 불법 비율인 precision@k를 더했다.")
e("4.5절 1단계", "금액은 Elliptic++[4]의 원래 금액과 맞춰 구한 일차식으로 BTC 단위로 환산했다.",
  "금액은 같은 거래의 원래 금액이 공개된 Elliptic++[4]와 거래 ID로 맞춰 구한 일차식으로 BTC 단위로 환산했다. 금액 feature 8개 모두 일차식이 원래 값과 정확히 맞았다($R^2 = 1$).")
S = P["stability"]
eta_min = min(v["eta2"] for v in S["dropped_only_by_eta2"].values())
e("4.5절 3단계 (C4)", "원래 57개 중에서는 block height 3개와 수수료 수준 관련 feature 등 11개가 해당한다(그림 7의 오른쪽).",
  "원래 57개 중에서는 block height 3개와 수수료 수준 관련 feature 등 11개가 해당한다(그림 7의 오른쪽). "
  f"결과는 기준값에 민감하지 않다. 남긴 feature는 모두 $|\\rho| \\le {f(S['kept_max_rho'])}$, $\\eta^2 \\le {f(S['kept_max_eta2'])}$에 모여 있고, 뺀 feature는 $|\\rho| \\ge {f(S['dropped_by_rho_min_rho'])}$이거나 $\\eta^2 \\ge {f(eta_min)}$이다. 두 무리 사이의 빈 구간 어디에 기준을 두어도 빠지는 feature는 같다.")

# ======================================================================= 5장
e("5.3절, 식 (11) 뒤 (C5)", "$$\n\\hat p(\\mathbf{x}) = \\frac{1}{B} \\sum_{b=1}^{B} \\hat p_b(\\mathbf{x}) \\tag{11}\n$$\n",
  "$$\n\\hat p(\\mathbf{x}) = \\frac{1}{B} \\sum_{b=1}^{B} \\hat p_b(\\mathbf{x}) \\tag{11}\n$$\n\n"
  "tree 하나의 예측 분산을 $\\sigma^2$, 두 tree 예측의 상관을 $\\rho$라 하면 $B$개를 평균한 예측의 분산은 $\\rho\\sigma^2 + (1-\\rho)\\sigma^2/B$다. tree를 늘리면 둘째 항만 줄어들고 첫째 항은 그대로 남는다. 분할마다 feature의 일부만 후보로 두는 것은 tree 사이의 상관 $\\rho$를 낮춰 첫째 항까지 줄이기 위해서다.\n",
  show_old="(식 (11) 뒤에 추가)", show_new="tree 하나의 예측 분산을 σ², 두 tree 예측의 상관을 ρ라 하면 B개를 평균한 예측의 분산은 ρσ² + (1−ρ)σ²/B다. tree를 늘리면 둘째 항만 줄어들고 첫째 항은 그대로 남는다. 분할마다 feature의 일부만 후보로 두는 것은 tree 사이의 상관 ρ를 낮춰 첫째 항까지 줄이기 위해서다.")
e("5.4절, 식 (12) 뒤 (C6)",
  "leaf의 출력값은 그 leaf에 속한 데이터의 gradient 합 $G$와 hessian 합 $H$로 식 (13)과 같이 정해지고, `reg_lambda`가 이 식의 $\\lambda$다. 이 보고서에서 조정한 hyperparameter는 표 5와 같다.\n\n$$\nw_{\\text{leaf}} = -\\frac{G}{H + \\lambda} \\tag{13}\n$$\n",
  """leaf 하나의 출력을 $w$라 하고, 그 leaf에 속한 거래 $i$에서 loss의 1차, 2차 미분을 $g_i$, $h_i$라 하자. log loss에서는 $g_i = \\hat p_i - y_i$, $h_i = \\hat p_i(1 - \\hat p_i)$다. loss를 현재 예측 근처에서 2차까지 전개하고 L2 penalty를 더하면 식 (21)이 된다. $G$와 $H$는 leaf에 속한 $g_i$와 $h_i$의 합이고, `reg_lambda`가 $\\lambda$다.

$$
\\sum_i \\left( g_i w + \\tfrac{1}{2} h_i w^2 \\right) + \\tfrac{1}{2}\\lambda w^2 = G w + \\tfrac{1}{2}(H + \\lambda) w^2 \\tag{21}
$$

이를 최소로 하는 $w$가 식 (13)이다.

$$
w_{\\text{leaf}} = -\\frac{G}{H + \\lambda} \\tag{13}
$$

이 값을 다시 넣으면 node 하나를 둘로 나눌 때 loss가 줄어드는 양은 식 (22)와 같다. 아래 첨자 $L$, $R$은 나눈 뒤의 왼쪽과 오른쪽 node를 가리킨다.

$$
\\text{gain} = \\frac{1}{2} \\left[ \\frac{G_L^2}{H_L + \\lambda} + \\frac{G_R^2}{H_R + \\lambda} - \\frac{G^2}{H + \\lambda} \\right] \\tag{22}
$$

거래가 적은 leaf는 $H$가 작아 $\\lambda$의 영향을 크게 받고, 이 값이 작아진다. 따라서 $\\lambda$와 `min_child_samples`를 키우면 적은 수의 거래에만 맞는 분할이 만들어지기 어렵다. 6.3절에서 regularization이 가까운 미래보다 먼 미래의 점수를 더 크게 올린 것도 이와 맞는 결과다. 이 보고서에서 조정한 hyperparameter는 표 5와 같다.
""", show_new="leaf 하나의 출력을 w라 하고, 그 leaf에 속한 거래 i에서 loss의 1차, 2차 미분을 g_i, h_i라 하자. log loss에서는 g_i = p̂_i − y_i, h_i = p̂_i(1 − p̂_i)다. loss를 현재 예측 근처에서 2차까지 전개하고 L2 penalty를 더하면 Σ_i (g_i w + ½ h_i w²) + ½ λ w² = G w + ½ (H + λ) w²이고, 이를 최소로 하는 w가 식 (13)이다. node 하나를 둘로 나눌 때 loss가 줄어드는 양은 ½ [G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ)]이다. 거래가 적은 leaf는 H가 작아 λ의 영향을 크게 받고, 이 값이 작아진다. 따라서 λ와 min_child_samples를 키우면 적은 수의 거래에만 맞는 분할이 만들어지기 어렵다. 6.3절에서 regularization이 가까운 미래보다 먼 미래의 점수를 더 크게 올린 것도 이와 맞는 결과다.")
e("5.5절 (C8)", "dropout 0.3과 weight decay로 규제했고, Adam optimizer로 log loss를 최소화했다.",
  "dropout 0.3과 weight decay $5\\times10^{-4}$으로 규제했고, Adam optimizer로 log loss를 최소화했다. learning rate는 0.01에서 시작해 cosine 곡선을 따라 0까지 줄였고, 학습 데이터 전체를 한 번에 넣어 300 epoch을 학습했다. early stopping은 쓰지 않았다.")
e("5.9절 끝 (C9)", "이를 다시 8개 cluster로 묶어 사용했다.",
  "이를 다시 8개 cluster로 묶어 사용했다. detector는 label이 없는 거래까지 포함해 time step 1~34의 전체 거래로 학습했고, 1만 건도 이 구간에서 무작위로 뽑았다. test 구간의 거래는 학습에 넣지 않았다.")
e("5.10절 (C9)", "label이 없는 거래는 무작위로 뽑은 3만 건을 사용했다.",
  "label이 없는 거래는 time step 1~34에서 무작위로 뽑은 3만 건을 사용했고, test 구간의 거래는 넣지 않았다. base model인 LightGBM에는 class weight를 주지 않았으므로 0.95와 0.05는 보정하지 않은 확률에 적용한 기준이다.")
e("5.11절 끝 (C8)", "이후 거래까지 이웃으로 두면 4.2절에서 뺀 미래 정보를 다시 쓰게 된다.",
  "이후 거래까지 이웃으로 두면 4.2절에서 뺀 미래 정보를 다시 쓰게 된다. layer 수, hidden unit, dropout과 학습 설정은 5.5절의 MLP와 같고, GAT의 head 4개는 각각 32차원이다. time step 1~34의 graph 전체를 한 번에 넣어 학습했다.")

# ======================================================================= 6.1
e("6.1절 표 7 아래 (C5, C7)", "- 원래 feature를 그대로 넣은 logistic regression이 가장 낮다. 다만 linear model 자체가 맞지 않는다는 뜻은 아니다. 가공 feature 149개를 구간으로 나눠 넣은 logistic regression(scorecard)은 6.4절에서 같은 feature의 LightGBM과 비슷한 CV 점수를 냈다.",
  f"{RF_SENTENCE}\n{LR_SENTENCE}")
lr_val = csv("results.csv")
lr_val = lr_val[(lr_val["experiment"] == "E2") & (lr_val["model"] == "LogReg") & (lr_val["feature_set"] == "time")]["pr_auc"].iloc[0]
e("표 7", "| logistic regression | linear | 표준화 후 학습, $C = 1$ | 0.208 |", f"| logistic regression | linear | 표준화 후 학습, $C = 1$ | {f(lr_val)} |")

e("표 7 (GNN 재실행)", "dropout 0.3 | 0.530 |", f"dropout 0.3 | {f(x6[('time','mlp','head')])} |")

# ======================================================================= 6.2
e("6.2절 (C3)", "test F1이 0.709로 LightGBM의 0.545보다 높다(그림 9의 왼쪽).",
  f"test F1이 0.709로 LightGBM의 0.545보다 높다(그림 9의 왼쪽). LightGBM의 threshold는 0.5로 두었다. 4.2절처럼 CV 예측에서 정한 threshold를 써도 {f(same.loc[57,'F1'])}로 같다.")

# ======================================================================= 6.4
e("표 8", "| threshold | CV의 예측(time step 15~34)에서 F1이 가장 높은 값: 0.326 | 같은 방식: 0.316 |",
  f"| threshold | CV의 예측(time step 15~34)에서 F1이 가장 높은 값: {f(b.loc[W,'임계값'])} | 같은 방식: {f(t.loc[W,'임계값'])} |")
leaf = list(P["leaf_sensitivity_cv"].values())
e("6.4절 단일 모델 (A4)", "CV PR-AUC는 LightGBM 0.770, scorecard 0.757이다. LightGBM은 6.3절보다 약한 regularization을 썼고, leaf 수를 7개에서 31개까지 바꿔도 CV PR-AUC는 0.767~0.772로 거의 같았다.",
  f"CV PR-AUC는 LightGBM {f(cv_lg)}, scorecard {f(cv_sc)}이다. LightGBM은 6.3절보다 약한 regularization을 썼고, leaf 수를 7개에서 31개까지 바꿔도 CV PR-AUC는 {f(min(leaf))}~{f(max(leaf))}로 거의 같았다.")
stack = csv("m_blend_validation.csv", index_col=0)["PR-AUC 평균"]
sd = abs(stack["스코어카드 + LightGBM | 스태킹"] - stack["스코어카드 + LightGBM | 평균"])
gain1 = before - max(cv_lg, cv_sc)
abl_rows = "\n".join(f"| {r['features'] if i in (0, 1, 4) else ''} | {'LightGBM (6.3절의 regularization)' if i == 0 else r['model']} | " + " | ".join(f(r[k]) for k in H + ['PR-AUC 평균', 'test']) + " |"
                     for i, r in abl.iterrows())
e("6.4절 ensemble (A4, B2)", "- 두 모델의 예측을 평균하자 0.779로 단일 모델보다 0.01가량 높아졌다. stacking은 단순 평균과 차이가 0.002 안팎으로 거의 없었다.",
  f"""- 두 모델의 예측을 평균하자 {f(before)}으로 단일 모델보다 0.01가량 높아졌다. stacking은 단순 평균과 차이가 {f(sd)}로 거의 없었다.

표 14는 feature 가공과 ensemble의 몫을 나눠 본 것이다. 두 모델의 설정은 ensemble의 것으로 고정하고 feature 묶음과 모델만 바꿨다.

| feature | 모델 | 1~4 | 5~8 | 9~15 | CV 평균 | test |
|----:|:------------------|----:|----:|----:|----:|----:|
{abl_rows}

: 표 14. feature 묶음과 모델에 따른 CV PR-AUC(거리 구간별 값과 평균)와 test PR-AUC. 선택은 CV로 했고, test는 설정을 고정한 뒤에 계산했다.

{ABLATION_TEXT}""")
e("그림 12 설명 (B8)", "![그림 12. 왼쪽: LightGBM 기본 설정(feature 57개)과 ensemble(tuning 전)의 CV PR-AUC와 test PR-AUC.",
  "![그림 12. 왼쪽: LightGBM 기본 설정과 regularization을 적용한 설정(feature 57개), ensemble(feature 149개)의 CV PR-AUC와 test PR-AUC.")


def row9(name, d):
    out = []
    for k, (p, lab) in enumerate([("35~49", "test 전체 (35~49)"), ("35~42", "35~42"), ("43~49", "43~49")]):
        r = d.loc[p]
        out.append(f"| {name if k == 0 else ''} | {lab} | {f(r['PR-AUC'])} | {f(r['ROC-AUC'])} | {f(r['F1'])} | {f(r['Precision'])} | {f(r['Recall'])} |")
    return "\n".join(out)


old9 = i[i.index("| tuning 전 | test 전체 (35~49) | 0.640"):i.index("\n\n: 표 9.")]
k_rows = " ".join(f"{int(topk.loc[(W,k),'hits'])}건" for k in (50, 100, 200, 500, 1000))
e("표 9", old9, row9("tuning 전 (최종)", b) + "\n" + row9("tuning 후", t))
d0, c0, r0 = ci(0)
e("6.4절 (C10)", "CV PR-AUC는 0.677(기본 설정), 0.726(regularization), 0.779(ensemble)로, test PR-AUC는 0.585, 0.631, 0.640으로 차례로 올랐다. test 성능 향상은 대부분 regularization 덕분이다. feature 가공과 ensemble이 test에서 더한 것은 0.009이고, 효과는 주로 학습 구간에서 멀어져도 점수가 덜 떨어지는 데서 나타났다(그림 10의 오른쪽).",
  f"CV PR-AUC는 0.677(기본 설정), 0.726(regularization), {f(before)}(ensemble)으로, test PR-AUC는 0.585, 0.631, {f(b.loc[W,'PR-AUC'])}로 차례로 올랐다. test 성능 향상은 대부분 regularization 덕분이다. feature 가공과 ensemble이 test에서 더한 것은 {d0}이고, time step 단위로 다시 뽑은 bootstrap 95% 신뢰구간은 {c0}이다. {CI_SENTENCE} 이 단계의 근거는 test보다 CV PR-AUC의 상승(0.726에서 {f(before)})과, 학습 구간에서 멀어질수록 차이가 커지는 모양이다(그림 10의 오른쪽).")
e("6.4절 (C14)", "- **precision은 낮다.** test의 precision은 0.375다. threshold를 정한 time step 15~34의 불법 비율은 16.4%인데 test의 불법 비율은 6.5%여서, 같은 threshold를 적용하면 test에서는 너무 많은 거래를 불법으로 판정하게 된다. 불법 여부를 한 번에 확정하는 용도보다는, 점수가 높은 거래부터 조사하는 용도에 맞는 모델이다.",
  f"- **threshold를 적용한 precision은 낮다.** test의 precision은 {f(b.loc[W,'Precision'])}다. threshold를 정한 time step 15~34의 불법 비율은 16.4%인데 test의 불법 비율은 6.5%여서, 같은 threshold를 적용하면 test에서는 너무 많은 거래를 불법으로 판정하게 된다.\n"
  f"{TOPK_SENTENCE}")
e("6.4절", "PR-AUC 0.047은 이 구간의 무작위 기준선(불법 비율 0.025)의 두 배에 못 미친다. 6.8절에서 다룬다.\n",
  f"PR-AUC {f(b.loc['43~49','PR-AUC'])}은 이 구간의 무작위 기준선(불법 비율 0.025)의 두 배에 못 미친다. 6.8절에서 다룬다.\n\n"
  "![그림 20. 왼쪽: ensemble의 precision-recall curve. 점선은 구간마다 무작위로 순서를 매겼을 때의 precision(불법 비율)이다. 오른쪽: 점수가 높은 거래부터 k건을 뽑았을 때의 precision@k.](figures/fig20_pr_curve.png){width=100%}\n\n"
  "| 구간 | 맞힌 불법 (TP) | 잘못 판정한 합법 (FP) | 놓친 불법 (FN) | 맞힌 합법 (TN) |\n|:------|----:|----:|----:|----:|\n"
  + "\n".join(f"| {lab} | " + " | ".join(f"{int(conf.loc[p, c]):,}" for c in ("TP", "FP", "FN", "TN")) + " |" for p, lab in [("35~49", "test 전체 (35~49)"), ("35~42", "35~42"), ("43~49", "43~49")])
  + f"\n\n: 표 15. ensemble의 confusion matrix (threshold {f(b.loc[W,'임계값'])})\n")

# ======================================================================= 6.5 (C11-나)
e("6.5절 (C8)", "두 모델은 따로 조정했다.", "탐색 범위는 표 13과 같다. 두 모델은 따로 조정했다.")
e("6.5절 (C8)", "CV PR-AUC가 0.01 이상 오를 때만 설정을 바꾸기로 미리 정해 두었다.\n",
  """CV PR-AUC가 0.01 이상 오를 때만 설정을 바꾸기로 미리 정해 두었다.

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
""")
d1, c1, r1 = ci(1)
e("6.5절 tuning (C11-나)", "- **tuning.** 모델별 최고 설정을 합치자 CV PR-AUC가 0.779에서 0.793으로 올랐다. 기준을 넘었으므로 설정을 표 8의 \"tuning 후\" 열로 바꾸고 test를 한 번 더 채점했다. test PR-AUC는 0.640으로 그대로였다(표 9). 이 보고서에서 최종 모델은 tuning 후 설정의 ensemble을 가리킨다.",
  f"- **tuning.** 모델별 최고 설정을 합치자 CV PR-AUC가 {f(before)}에서 {f(after)}로 {f(after-before)} 올랐다. 미리 정한 기준 0.01에 못 미쳐 tuning 전 설정을 최종 모델로 유지했다. 이 보고서에서 최종 모델은 tuning 전 설정의 ensemble을 가리킨다. 참고로 tuning 후 설정의 test PR-AUC는 {f(t.loc[W,'PR-AUC'])}였다(표 9). 최종 모델과의 차이는 {d1}이고 bootstrap 95% 신뢰구간은 {c1}이다.")
e("6.5절 불균형 (A4)", "class weight `balanced` 0.779, undersampling 1:3 0.773, 음성 대 양성 비율의 제곱근을 가중치로 준 설정 0.772, undersampling 1:1 0.772, 가중치 없음 0.766이다. class weight가 가장 높지만 차이는 0.013 이내다.", IMB_TEXT)
e("6.5절 threshold (A4)", "확률 threshold(CV F1 0.676), time step마다 상위 $k$%를 불법으로 판정하는 방식(0.628), 과거 불법 비율만큼 판정하는 방식(0.546)을 비교해 확률 threshold를 유지했다.", THR_TEXT)
tail65 = i[i.index("CV에서 오른 점수가 test로 이어지지 않았다."):i.index("\n\n## label이 없는 거래의 활용")]
e("6.5절 끝 (C11-나)", tail65,
  f"설정 49개 가운데 CV 점수가 가장 높은 것을 고르면 그 점수에는 우연히 높게 나온 몫이 섞이므로, 이 정도 상승은 우연과 구별하기 어렵다. 판정이 실행 환경에 따라 달라진 것도 같은 사실을 보여 준다. 팀이 처음 실행한 컴퓨터에서는 같은 설정으로 0.779에서 0.793으로 0.014 올라 기준을 넘었고, test PR-AUC는 0.640으로 같았다. 이 환경에서도 행렬 계산 kernel만 바꾸면 오른 폭이 {f(det_base['gain'],4)}에서 {f(OLD_KERNEL['gain'],4)}로 기준을 넘는다(1장). 오른 폭이 기준 바로 근처에 있어 작은 계산 차이로도 판정이 뒤집힌다. tuning 후 설정은 tuning 전 설정의 regularization을 일부 되돌린 것(`reg_lambda` 5.0에서 0, leaf당 최소 40건에서 20건)이기도 하다.")

# ======================================================================= 6.6
e("6.6절 (C12)", "비교할 설정은 앞선 탐색의 test 결과를 본 뒤에 골랐으므로, 탐색에 쓰지 않은 seed 3개를 더해 seed 6개의 결과를 평균했다.",
  "비교할 설정은 앞선 탐색의 test 결과를 본 뒤에 골랐다. 탐색에 쓰지 않은 seed 3개를 더해 seed 6개로 평균했지만, 이는 seed에 따른 흔들림을 줄일 뿐이다. 같은 test로 설정을 고른 데서 생기는 낙관적 편향은 남는다(7.2절).")

pair = csv("eval_paired.csv").set_index(["a", "b"])["diff"]
e("6.6절 self-training (A6)", "10%일 때는 self-training이 0.012 높지만", f"10%일 때는 self-training이 {f(pair[('ST 10%', 'LGBM 10%')])} 높지만")
e("6.6절 끝 (A4)", "CV PR-AUC가 0.779에서 0.758로 내려갔다.", f"CV PR-AUC가 {f(before)}에서 {f(st_cv)}로 내려갔다.")

# ======================================================================= 6.7 (GNN 재실행)
e("6.7절 (GNN 재실행)", "거래 자체 feature 21개에서 GraphSAGE는 0.455로 MLP의 0.452와 차이가 없고, 거래 시점 feature 57개에서는 0.492로 MLP의 0.530보다 낮다.",
  f"거래 자체 feature 21개에서 GraphSAGE는 {f(x6[('tx','sage','head')])}로 MLP의 {f(x6[('tx','mlp','head')])}과 차이가 거의 없고, 거래 시점 feature 57개에서는 {f(x6[('time','sage','head')])}로 MLP의 {f(x6[('time','mlp','head')])}보다 낮다.")
e("6.7절 (GNN 재실행)", "이전 실험에서는 feature 21개의 GraphSAGE가 0.519까지 올랐다.", f"비교 실험에서는 feature 21개의 GraphSAGE가 {f(x3[('tx','sage')])}까지 올랐다.")
e("6.7절 (GNN 재실행)", "같은 방식으로 붙이면 21개에서 0.362, 57개에서 0.588이어서,", f"같은 방식으로 붙이면 21개에서 {f(x6[('tx','mlp','raw+emb')])}, 57개에서 {f(x6[('time','mlp','raw+emb')])}여서,")
e("6.7절 (GNN 재실행)", "MLP 0.737, GraphSAGE 0.682, GAT 0.702로", f"MLP {f(x6[('all','mlp','raw+emb')])}, GraphSAGE {f(x6[('all','sage','raw+emb')])}, GAT {f(x6[('all','gat','raw+emb')])}로")

# ======================================================================= 6.8
e("6.8절 성능의 하락 (A4)", "ensemble(tuning 후)은 35~42 구간의 불법 914건 중 725건(79.3%)을 찾았지만, 43~49 구간에서는 169건 중 22건(13.0%)만 찾았다(그림 17의 왼쪽).",
  f"최종 ensemble은 35~42 구간의 불법 {pos['35~42']}건 중 {tp['35~42']}건({tp['35~42']/pos['35~42']:.1%})을 찾았지만, 43~49 구간에서는 {pos['43~49']}건 중 {tp['43~49']}건({tp['43~49']/pos['43~49']:.1%})만 찾았다(그림 17의 왼쪽).")
e("그림 17 설명", "![그림 17. 왼쪽: ensemble(tuning 후)의 구간별 recall. 가운데와 오른쪽: ensemble(tuning 전)의 판정 결과를 거래의 모양별로 센 값.",
  "![그림 17. 왼쪽: 최종 ensemble의 구간별 recall. 가운데와 오른쪽: 판정 결과를 거래의 모양별로 센 값.")
e("6.8절 오류의 유형", "그림 17의 가운데와 오른쪽은 ensemble(tuning 전)의 판정을 거래의 모양별로 나눈 것이다.", "그림 17의 가운데와 오른쪽은 최종 ensemble의 판정을 거래의 모양별로 나눈 것이다.")
e("6.8절 오류의 유형 (A4)", "- false positive 1,234건 중 818건(66%)이 입력 1개·출력 2개인 거래다.", f"- false positive {fp_all:,}건 중 {fp_12}건({fp_12/fp_all:.0%})이 입력 1개·출력 2개인 거래다.")
e("6.8절 오류의 유형 (A4)", "- 35~42 구간에서 찾은 불법 731건 중 621건이 입력 1개·출력 1개인 거래다.", f"- 35~42 구간에서 찾은 불법 {int(early['TP'].sum())}건 중 {int(early.loc['1in1out','TP'])}건이 입력 1개·출력 1개인 거래다.")
e("6.8절 오류의 유형 (A4)", "- 43~49 구간에서 놓친 불법 159건 중 141건은 위의 두 모양에 속하지 않는다. 그중 140건은 입력이 2개 이상이고 출력이 2개 이하인 거래다.",
  f"- 43~49 구간에서 놓친 불법 {int(late['FN'].sum())}건 중 {int(late.loc['other','FN'])}건은 위의 두 모양에 속하지 않는다. 그중 {int(late.loc['other','FN_2in_le2out'])}건은 입력이 2개 이상이고 출력이 2개 이하인 거래다.")
e("6.8절 재학습 (C13)", "이 실험은 feature 57개와 기본 설정의 LightGBM으로 했고, 결과는 그림 19와 같다.", "먼저 feature 57개와 기본 설정의 LightGBM으로 실험했고, 결과는 그림 19와 같다.")
r42, r49 = ret["35~42"], ret["43~49"]
e("6.8절 재학습 (C13, B4)", "재학습 결과는 label이 다음 time step 전에 모두 확보된다고 가정한 값이다. 실제로는 불법 여부를 확정하는 데 시간이 걸리므로 회복은 이보다 늦다. 새 label 없이",
  f"{RETRAIN_TEXT}\n\n![그림 21. 최종 ensemble을 한 번만 학습했을 때와 time step마다 다시 학습했을 때의 time step별 PR-AUC. 초록 점선은 label이 한 step 더 늦게 오는 경우다.](figures/fig21_retrain_ensemble.png){{width=88%}}\n\n새 label 없이")

# ======================================================================= 7장
e("7.1절 결론 3 (C15)", "regularization, feature 가공, ensemble로 test PR-AUC를 0.585에서 0.640으로 올렸지만, 그 뒤 hyperparameter tuning은 CV 점수만 높였고 test 점수는 거의 달라지지 않았다. 분포가 바뀐 구간의 성능을 다른 구간의 손해 없이 회복한 방법은 최근 label로 다시 학습하는 것뿐이었다(feature 57개 LightGBM의 time step별 PR-AUC 평균 0.175에서 0.439).",
  f"regularization, feature 가공, ensemble로 test PR-AUC를 0.585에서 {f(b.loc[W,'PR-AUC'])}로 올렸지만, 그 뒤 hyperparameter tuning으로 오른 CV 점수는 미리 정한 기준에 못 미쳤다. 분포가 바뀐 구간의 성능을 다른 구간의 손해 없이 회복한 방법은 최근 label로 다시 학습하는 것뿐이었다. 43~49 구간의 time step별 PR-AUC 평균이 feature 57개 LightGBM은 0.175에서 0.439로 올랐다. 최종 ensemble은 {f(r49['static'])}에서 {f(r49['retrain_lag1'])}로 오르는 데 그쳐, 변화 전의 성능을 기준으로 고른 모델이 변화 뒤의 회복에도 유리한 것은 아니었다.")
e("7.2절", "실제 운용에서는 직전 block들의 값으로 바꿔야 한다.",
  f"실제 운용에서는 직전 block들의 값으로 바꿔야 한다. 상대 수준을 직전 time step의 중앙값과 비교한 값으로 바꾼 ensemble(feature {strict['피처'].replace('개','')}개)도 test PR-AUC가 {f(strict['PR-AUC'])}로 낮아지지 않았다.")
e("7.2절 (C9)", "- **GNN embedding을 붙인 LightGBM은",
  "- **확률 보정 실험은 test 거래의 feature를 본다.** 6.8절에서 새 label 없이 시험한 방법 가운데 사전확률 보정과 순위 변환은 채점하는 time step의 거래 묶음을 label 없이 사용한다. 그 time step의 거래가 모두 모인 뒤에야 쓸 수 있는 방법이다.\n- **GNN embedding을 붙인 LightGBM은")

# ======================================================================= 8장
e("표 10", "| `blend_extras.py`, `blend_tuned_test.py` | 위 notebook의 5~6단계를 script로 옮긴 것. 원래의 notebook 파일과 그 출력을 읽으므로 단독으로는 실행되지 않는다. 재현은 notebook으로 한다 |",
  "| `ensemble_model.py`, `post_analysis.py` | notebook의 ensemble을 module로 옮긴 것과, 이를 쓰는 추가 분석(4.2절, 6.1절, 6.4~6.5절, 6.8절). notebook과 예측이 같은지 먼저 확인한다 |\n| `determinism_check.py` | 실행 조건에 따른 수치의 차이(1장) |\n| `blend_extras.py`, `blend_tuned_test.py` | notebook 5~6단계의 원본. 실행할 필요가 없다 |")
e("표 10", "| `tests/` | unsupervised·semi-supervised 실험과 결과 표의 test (pytest 필요) |", "| `run_all.sh` | 위의 script를 순서대로 실행한다 |\n| `tests/` | unsupervised·semi-supervised 실험과 결과 표의 test (pytest 필요) |")
old84 = i[i.index("## 실행 순서\n"):i.index("# 참고 문헌 {-}")]
e("8.4절 (C16)", old84, f"""## 실행 순서

모든 단계는 `run_all.sh`가 순서대로 실행한다. 단계별 log는 `logs/`에, 걸린 시간은 `logs/timing.tsv`에 남는다.

```bash
bash run_all.sh                    # 핵심 경로
bash run_all.sh --full --gpu       # 전부
python -m pytest tests             # 실험 code와 결과 표의 test
```

실행 내용은 다음과 같다. 하나씩 실행할 때는 `PYTHONHASHSEED=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OMP_THREAD_LIMIT=8`을 먼저 정한다.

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
python e7c_search.py --stage 2 \\
    --base-config '{{"kind":"sup","base":"small","half_life":20,"unsup":true}}'
python e7c_search.py --stage 2 \\
    --base-config '{{"kind":"sup","base":"team","half_life":null,"unsup":false}}'
python eval_reliability.py         # 6.6절: bootstrap 신뢰구간
python theory_checks.py            # 6.8절: 분포 변화
# --gpu
python x3_gnn.py                   # 6.7절: 양방향 edge의 GraphSAGE (비교용)
python x6_gat_embedding.py         # 6.1절, 6.7절: MLP, GraphSAGE, GAT
# 마지막
python report_checks.py            # 보고서의 보조 수치
python final_report_figures.py     # 보고서의 그림
```

인자의 뜻은 다음과 같다. `--setting B`는 거래 시점 feature 57개를 쓴다는 뜻이다. `base`는 LightGBM의 설정으로, `team`은 6.1절의 기본 설정이고 `small`은 tree 300개, leaf 15개, leaf당 최소 5건, `reg_lambda` 1.0이다. `half_life`가 $h$이면 $h$ step 전의 거래마다 sample weight를 절반으로 줄이고, `null`이면 가중치를 똑같이 둔다. `unsup`은 PCA 복원 오차와 BIRCH 거리를 feature로 더할지를 정한다.

""", show_old="\"실행 순서\" 절 전체 (명령 목록)", show_new="모든 단계는 `run_all.sh`가 순서대로 실행한다. 명령 목록을 실제로 실행한 순서로 바꾸고, `fe_experiment.py`와 `forward_cv.py`(인자 없음), `post_analysis.py`를 넣고, `--base-config` 인자(`base`, `half_life`, `unsup`)의 뜻을 적었다.")
