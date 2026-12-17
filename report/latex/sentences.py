# 값을 확인한 뒤 쓴 문장. edits.py가 읽어 실행한다
IMB_TEXT = (f"class weight `balanced` {f(IMB['클래스 가중 balanced (현재)'])}, 음성 대 양성 비율의 제곱근을 가중치로 준 설정 {f(IMB['가중 √(음성/양성) = 2.8'])}, undersampling 1:3 {f(IMB['언더샘플링 1:3'])}, "
            f"가중치 없음 {f(IMB['가중 없음'])}, undersampling 1:1 {f(IMB['언더샘플링 1:1'])}이다. class weight가 가장 높지만 차이는 0.01 이내다.")
THR_TEXT = (f"확률 threshold(CV F1 {f(THM['확률 임계값 (현재)'])}), time step마다 상위 $k$%를 불법으로 판정하는 방식({f(THM['time step별 상위 k%'])}), "
            f"과거 불법 비율만큼 판정하는 방식({f(THM['고정 경보율 (과거 불법 비율)'])})을 비교해 확률 threshold를 유지했다.")

IP = P["input_precision"]["default"]
OLD_KERNEL = det.loc["OpenBLAS Nehalem (SSE) kernel"]
DET_SENTENCE = (f"두 컴퓨터의 차이가 어디에서 생겼는지 하나로 좁히지는 못했다. 이 환경 안에서 thread 수와 LightGBM의 histogram 계산 방식을 바꿨을 때는 수치가 모두 같았지만, OpenBLAS가 CPU에 맞춰 고르는 계산 kernel을 구형 CPU용(Nehalem)으로 바꾸자 가공 feature의 소수점 끝자리가 달라졌고 "
                f"CV PR-AUC가 {f(det_base['cv_before'])}에서 {f(OLD_KERNEL['cv_before'])}로, threshold가 {f(det_base['threshold'])}에서 {f(OLD_KERNEL['threshold'])}로 바뀌었다. tree는 값의 순서로 분할을 정하므로 작은 차이도 다른 분할로 이어질 수 있다. "
                f"feature 57개의 LightGBM도 입력의 정밀도만 float64에서 float32로 바꾸면 test PR-AUC가 {f(IP['float64'])}에서 {f(IP['float32'])}로 달라진다. 0.01 안팎의 PR-AUC 차이는 이 정도의 흔들림을 감안해 읽어야 한다. GPU로 학습한 GraphSAGE와 GAT는 같은 컴퓨터에서 다시 실행해도 test PR-AUC(seed 10개 평균)가 최대 0.006 달라졌다.")
SK_SENTENCE = f"방식을 적어 둔 scorecard의 test PR-AUC는 1.7.2와 1.9.1에서 {sk['explicit']['test_pr_auc'][0]:.4f}로 같았다."
F1_SENTENCE = (f"기존 연구의 F1과도 비교했다. time series cross-validation의 예측에서 threshold를 정하면(4.4절) feature 165개 LightGBM의 test F1은 {f(same.loc[165,'F1'])}로, 기존 연구가 보고한 F1 0.8 안팎과 같은 수준이다. "
               f"거래 시점 feature 57개에서는 {f(same.loc[57,'F1'])}이다.")
NM = json.loads((R / "report_checks.json").read_text(encoding="utf-8"))["non_monotonic"]
C57, RFS = P["cv_57"], P["rf_sqrt"]["mean"]
RF_SENTENCE = (f"- random forest(0.431)는 깊이 4의 decision tree(0.483)보다 낮다. 분할마다 57개 중 50개를 후보로 두어 tree들이 거의 같은 분할을 고르므로 tree 사이의 상관이 높고, 평균으로 줄어드는 분산이 작다(5.3절). "
               f"실제로 후보를 $\\sqrt{{57}} \\approx 7$개로 줄이면 test PR-AUC는 {f(RFS)}로 오르고, CV PR-AUC도 {f(C57['rf_50'])}에서 {f(C57['rf_sqrt'])}로 오른다. CV에서는 regularization을 적용한 LightGBM의 0.726(6.3절)보다 여전히 낮다. "
               f"test 값만 보면 최종 ensemble({f(b.loc[W,'PR-AUC'])}, 6.4절)보다도 높다. 표 7의 순위는 표에 적은 설정에서의 순위이며, random forest라는 방법 자체의 한계로 읽을 수 없다. 이 값은 test를 본 뒤에 한 사후 분석이어서 모델 선택에는 쓰지 않았다.")
LR_SENTENCE = (f"- 원래 feature를 그대로 넣은 logistic regression이 가장 낮다. 표준화된 feature에는 값이 매우 큰 거래가 있지만(5.5절) 이것이 낮은 점수의 주된 원인은 아니다. 입력을 $\\pm 10$으로 잘라도 test PR-AUC는 {f(P['lr']['clip10'])}으로 오르지 않았다(CV에서도 {f(C57['lr'])}에서 {f(C57['lr_clip10'])}로 거의 같다). "
               f"같은 feature 57개를 분위수 구간으로 나눠 넣은 logistic regression(scorecard)은 {f(A[(57,'scorecard')]['test'])}이다(표 14). 학습 구간에서 feature 값을 10개 구간으로 나눠 보면, 구간을 4개 이상으로 나눌 수 있는 {NM['usable']}개 중 {NM['non_monotonic']}개에서 불법 비율이 가운데 구간에서 양 끝보다 뚜렷하게 높거나 낮다. 원래 값을 그대로 넣은 선형 모델은 이런 모양을 feature마다 기울기 하나로 나타내야 하므로 불리했을 것으로 보인다.")
g57, g149 = A[(57, "ensemble")], A[(149, "ensemble")]
ABLATION_TEXT = (f"CV에서는 feature 가공의 몫이 크다. 같은 ensemble에서 feature를 57개에서 149개로 바꾸면 CV 평균이 {f(g57['PR-AUC 평균'])}에서 {f(g149['PR-AUC 평균'])}로 오르고, 오른 폭은 1~4 step 뒤에서 거의 없고 9~15 step 뒤에서 가장 크다"
                 f"({f(g57[H[2]])}에서 {f(g149[H[2]])}). 시기에 따라 변하는 feature를 다룬 의도와 맞는 결과다. test에서는 이 차이가 거의 나타나지 않는다. feature 57개 ensemble이 {f(g57['test'])}, 149개 ensemble이 {f(g149['test'])}이다.")
CI_SENTENCE = "구간이 0을 포함하므로 test만으로는 feature 가공과 ensemble의 효과를 확인했다고 할 수 없다. 단독 LightGBM(feature 149개)과의 차이 " + ci(2)[0] + "도 신뢰구간이 " + ci(2)[1] + "로 0을 포함한다."
h = lambda p, k: int(topk.loc[(p, k), "hits"])
TOPK_SENTENCE = (f"- **점수가 가장 높은 거래는 대부분 불법이다.** 점수 순으로 100건을 뽑으면 {h(W,100)}건, 500건을 뽑으면 {h(W,500)}건이 불법이다(그림 20). 심사자가 조사할 순서를 정하는 용도에 맞는다. "
                 f"다만 이 성능은 43번째 time step 이전에 한정된다. 43~49 구간에서 따로 뽑으면 상위 100건 중 불법은 {h('43~49',100)}건뿐이다.")
RETRAIN_TEXT = (f"최종 ensemble도 같은 방식으로 다시 학습했다(그림 21). feature와 설정은 그대로 두고 학습 데이터만 늘렸다. time step별 PR-AUC 평균은 43~49 구간에서 {f(r49['static'])}에서 {f(r49['retrain_lag1'])}로, "
                f"35~42 구간에서 {f(r42['static'])}에서 {f(r42['retrain_lag1'])}으로 올랐다. 방향은 같지만 43~49 구간의 회복 폭은 feature 57개 LightGBM보다 훨씬 작다. 한 번만 학습했을 때의 값도 이 구간에서는 feature 57개 LightGBM(0.175)보다 낮다. "
                "최종 ensemble은 분포가 바뀌기 전의 time step 1~34에서 고른 feature와 강한 regularization을 쓴다. 앞으로 변하지 않을 것을 가정한 이 선택이, 새 유형을 적은 수의 label로 빨리 배워야 하는 상황에서는 불리했을 수 있다. 원인을 따로 검증하지는 않았다.\n\n"
                f"위의 값은 label이 다음 time step 전에 모두 확보된다고 가정한 것이다. 실제로는 불법 여부를 확정하는 데 시간이 걸린다. label이 한 step 더 늦어 $t-2$까지만 쓸 수 있으면 최종 ensemble의 43~49 구간 평균은 {f(r49['retrain_lag2'])}이다.")
