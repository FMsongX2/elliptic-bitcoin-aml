#!/usr/bin/env bash
# 최종 보고서 원고(final_report.md)를 Word 문서로 만든다.
# 제출용 final_report.pdf는 final_report.docx를 Word에서 열어 PDF로 저장한 것이다. 이 script는 PDF를 덮어쓰지 않는다.
#
# 실행: bash report/build.sh           final_report.docx (pandoc 필요)
#       bash report/build.sh --latex   final_report_latex.pdf도 만든다. Word 없이 조판을 확인하는 용도다
#                                      (tectonic, 글꼴 Nanum Myeongjo와 Nanum Gothic 필요)
set -euo pipefail
cd "$(dirname "$0")"

# docx.lua가 수식 번호를 넣고, reference.docx가 용지·쪽 번호·code 글자 크기를 정한다 (make_reference_docx.py).
pandoc final_report.md -o final_report.docx --number-sections \
  --reference-doc=reference.docx --lua-filter=docx.lua -M abstract-title=초록
echo "built final_report.docx"

if [ "${1:-}" = "--latex" ]; then
  pandoc final_report.md -o final_report_latex.pdf \
    --pdf-engine=tectonic --number-sections -H header.tex \
    -V documentclass=article -V papersize=a4 -V geometry:margin=25mm -V fontsize=10.5pt \
    -V CJKmainfont="Nanum Myeongjo" -V CJKsansfont="Nanum Gothic" -V CJKmonofont="Nanum Gothic" \
    -V colorlinks=true
  echo "built final_report_latex.pdf"
fi
