#!/usr/bin/env bash
# 보고서의 수치와 그림을 처음부터 다시 만든다.
#
#   bash run_all.sh            핵심 경로: 4.2절, 6.1~6.5절, 6.7절의 graph feature, 추가 분석, 그림
#   bash run_all.sh --full     6.6절과 6.8절의 실험까지
#   bash run_all.sh --gpu      GNN 실험까지 (requirements-gnn.txt와 GPU 필요). --full과 함께 쓸 수 있다
#
# PYTHON=/경로/python 으로 interpreter를 바꿀 수 있다. 단계별 log는 logs/, 소요 시간은 logs/timing.tsv에 남는다.
set -euo pipefail
cd "$(dirname "$0")"

FULL=0; GPU=0
for a in "$@"; do
  case "$a" in
    --full) FULL=1 ;;
    --gpu) GPU=1 ;;
    *) echo "모르는 option: $a (가능: --full, --gpu)" >&2; exit 2 ;;
  esac
done

PY="${PYTHON:-python}"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OMP_THREAD_LIMIT=8 MPLBACKEND=Agg PYTHONUTF8=1
mkdir -p logs models results figures report/figures
TIMING=logs/timing.tsv
printf "step\tseconds\n" > "$TIMING"

step() {  # step 이름 명령...
  local name=$1; shift
  local t0=$SECONDS
  echo "[$(date +%H:%M:%S)] $name: $*"
  if ! "$@" > "logs/$name.log" 2>&1; then
    echo "실패: $name. logs/$name.log의 끝부분:" >&2
    tail -20 "logs/$name.log" >&2
    exit 1
  fi
  printf "%s\t%d\n" "$name" $((SECONDS - t0)) >> "$TIMING"
  echo "           $((SECONDS - t0))초"
}

# ---- 데이터
step data "$PY" download_elliptic.py
step semantics "$PY" build_feature_semantics.py

# ---- 핵심 경로
step x1_feature_scope "$PY" x1_feature_scope.py
step e2_baseline "$PY" e2_baseline.py
step e3_graph_features "$PY" e3_graph_features.py
step e1_rules "$PY" e1_rules.py
step fe_experiment "$PY" fe_experiment.py
step forward_cv "$PY" forward_cv.py
export SKIP_FE_FCV=1   # notebook이 위의 두 script를 또 실행하지 않게 한다
step notebook "$PY" -m nbconvert --to notebook --execute run_setting_b_all.ipynb \
  --output run_setting_b_all_executed.ipynb --ExecutePreprocessor.timeout=-1
step post_analysis "$PY" post_analysis.py

# ---- 6.6절, 6.8절
if [ "$FULL" = 1 ]; then
  # 두 script는 결과 CSV에 이미 있는 실행을 건너뛴다. 처음부터 다시 계산하도록 지운다.
  rm -f results/e6b_B_grid.csv results/e7_runs.csv results/e7c_runs.csv results/e7c_preds.joblib
  step e6b_improved "$PY" e6b_improved.py --setting B
  step e7_semi_supervised "$PY" e7_semi_supervised.py
  step e7c_stage1 "$PY" e7c_search.py --stage 1
  step e7c_confirm "$PY" e7c_confirm.py
  step e8_shift_recovery "$PY" e8_shift_recovery.py
  step e9_minority_fix "$PY" e9_minority_fix.py
  step shift_analysis "$PY" shift_analysis.py
  step e7c_stage2_small "$PY" e7c_search.py --stage 2 \
    --base-config '{"kind":"sup","base":"small","half_life":20,"unsup":true}'
  step e7c_stage2_team "$PY" e7c_search.py --stage 2 \
    --base-config '{"kind":"sup","base":"team","half_life":null,"unsup":false}'
  step eval_reliability "$PY" eval_reliability.py
  step theory_checks "$PY" theory_checks.py
fi

# ---- 6.7절 GNN
if [ "$GPU" = 1 ]; then
  step x3_gnn "$PY" x3_gnn.py
  step x6_gat_embedding "$PY" x6_gat_embedding.py
fi

# ---- 보조 수치와 그림
step report_checks "$PY" report_checks.py
step final_report_figures "$PY" final_report_figures.py

echo "끝. 총 $((SECONDS / 60))분. 단계별 시간은 $TIMING"
