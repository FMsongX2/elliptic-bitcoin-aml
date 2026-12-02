#!/usr/bin/env bash
# 최종 보고서를 PDF와 Word 문서로 만든다. 수식은 LaTeX로 조판한다.
# 필요: pandoc, tectonic, 글꼴 Nanum Myeongjo와 Nanum Gothic
# 실행: bash report/build.sh [원고.md]   (기본 final_report.md)
set -euo pipefail
cd "$(dirname "$0")"
src="${1:-final_report.md}"
out="${src%.md}"

pandoc "$src" -o "$out.pdf" \
  --pdf-engine=tectonic --number-sections -H header.tex \
  -V documentclass=article -V papersize=a4 -V geometry:margin=25mm -V fontsize=10.5pt \
  -V CJKmainfont="Nanum Myeongjo" -V CJKsansfont="Nanum Gothic" -V CJKmonofont="Nanum Gothic" \
  -V colorlinks=true

pandoc "$src" -o "$out.docx" --number-sections
echo "built $out.pdf $out.docx"
