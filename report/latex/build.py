"""보고서 PDF를 만든다.

  report/final_report.md           원래 원고 (고치지 않는다)
  report/latex/edits.py            수정 목록 (위치, 기존 문장, 새 문장)
  report/latex/edits_style.py      문체만 고치는 목록 (im-not-ai 기준)
  → report/final_report_revised.md 수정한 원고
  → report/latex/main.tex          LaTeX 원고
  → report/final_report_latex.pdf  보고서
  → REPORT_EDITS.md                수정 목록을 사람이 읽는 표로 쓴 것

실행: python report/latex/build.py   (LuaLaTeX과 luatexko 필요. Overleaf에서는 compiler를 LuaLaTeX으로 고르고 main.tex을 연다)
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import md2tex  # noqa: E402
import edits_style  # noqa: E402
from edits import EDITS, TABLE_SPEC  # noqa: E402

src = (HERE.parent / "final_report.md").read_text(encoding="utf-8").replace("\r\n", "\n")
md = src
for e in EDITS:
    if e.get("old"):
        n = md.count(e["old"])
        if n != 1:
            raise SystemExit(f"기존 문장이 {n}번 나온다 [{e['where']}]: {e['old'][:70]}")
        md = md.replace(e["old"], e["new"])
md = edits_style.apply(md)
(HERE.parent / "final_report_revised.md").write_text(md, encoding="utf-8")

front, body = re.match(r"---\n(.*?)\n---\n(.*)", md, re.S).groups()
abstract = re.search(r"abstract: \|\n(.*)", front, re.S)[1]
paras = [p.strip() for p in abstract.split("\n\n") if p.strip()]
md2tex.TABLE_SPEC.update(TABLE_SPEC)
tex = "\n".join([
    "\\input{preamble}",
    "\\title{\\sffamily 거래 시점 정보를 활용한\\\\[3pt] 비트코인 불법 거래 탐지}",
    "\\author{\\normalfont\\sffamily\\bfseries 1팀\\quad 박제영\\quad 서종우\\quad 심규민\\quad 양하정\\\\[2pt] \\normalfont\\sffamily\\small 기계학습 팀 프로젝트 최종 보고서\\quad 2026년 12월}",
    "\\begin{document}", "\\maketitle", "\\thispagestyle{plain}",
    "\\begin{abstract}", "\n\n".join(md2tex.inline(p) for p in paras), "\\end{abstract}", "",
    "{\\sffamily\\bfseries\\color{cardinal}차례}\\vspace{-6pt}",
    "\\begin{multicols}{2}\\setlength{\\parskip}{0pt}\\linespread{1.0}\\selectfont\\hypersetup{linkcolor=black}\\setcounter{tocdepth}{2}\\makeatletter\\@starttoc{toc}\\makeatother\\end{multicols}", "\\clearpage", "",
    md2tex.convert(body), "\\end{document}", ""])
(HERE / "main.tex").write_text(tex, encoding="utf-8")

for _ in range(3):
    run = subprocess.run(["lualatex", "-interaction=nonstopmode", "main.tex"], cwd=HERE, capture_output=True, text=True, errors="replace")
log = (HERE / "main.log").read_text(encoding="utf-8", errors="replace")
problems = re.findall(r"^! .*|^LaTeX Warning: (?:Reference|Citation).*|^Overfull \\hbox \((?:[2-9]\d|\d{3,})\.\d+pt.*|^Missing character.*", log, re.M)
print("\n".join(sorted(set(problems))[:40]) or "경고 없음")
shutil.copy(HERE / "main.pdf", HERE.parent / "final_report_latex.pdf")

# 최종 번호: 원고의 번호 → LaTeX이 매긴 번호
aux = (HERE / "main.aux").read_text(encoding="utf-8")
num = {k: {m[0]: m[1] for m in re.findall(rf"\\newlabel\{{{k}:(\d+)\}}\{{\{{(\d+)\}}", aux)} for k in ("fig", "tab", "eq")}


def final(s):
    s = re.sub(r"그림 (\d+)", lambda m: f"그림 {num['fig'].get(m[1], m[1])}", s)
    s = re.sub(r"표 (\d+)(?!개|건)", lambda m: f"표 {num['tab'].get(m[1], m[1])}", s)
    s = re.sub(r"((?:그림|표) \d*[013678])와", r"\1과", re.sub(r"((?:그림|표) \d*[2459])과", r"\1와", s))
    return re.sub(r"식 \((\d+)\)", lambda m: f"식 ({num['eq'].get(m[1], m[1])})", s)


cell = lambda s: s.strip().replace("|", "\\|").replace("\n", "<br>")
rows = ["# 보고서 수정 목록", "",
        "`report/final_report_latex.pdf`에 모두 반영되어 있다. 기존 문장은 34쪽짜리 `final_report.pdf`의 번호로, 새 문장은 LaTeX 보고서의 번호로 적었다.",
        "이 파일은 `report/latex/build.py`가 `report/latex/edits.py`에서 만든다.", "",
        "## 그림·표·식 번호", "", "| 종류 | 기존 번호 → 새 번호 |", "|---|---|"]
for k, name in (("fig", "그림"), ("tab", "표"), ("eq", "식")):
    old = len(re.findall({"fig": r"!\[그림 \d+\.", "tab": r"^: 표 \d+\.", "eq": r"\\tag\{\d+\}"}[k], src, re.M))
    rows.append(f"| {name} | " + ", ".join(f"{a if int(a) <= old else '추가'} → {b}" for a, b in sorted(num[k].items(), key=lambda t: int(t[1]))) + " |")
rows += ["", "## 문장", "", "| 위치 | 기존 문장 | 새 문장 |", "|---|---|---|"]
rows += [f"| {e['where']} | {cell(e.get('show_old', e.get('old', '')))} | {cell(final(edits_style.soft(e.get('show_new', e['new']))))} |" for e in EDITS]
rows += ["", "## 문체만 고친 문장", "", "내용과 수치는 그대로 두고 표현만 고쳤다. 위 표의 새 문장에는 이미 반영되어 있어, 기존 보고서에 있던 문장만 적는다.", "", "| 기존 | 새 문장 |", "|---|---|"]
rows += [f"| {cell(a)} | {cell(final(b))} |" for a, b in edits_style.STYLE if a in src]
(ROOT / "REPORT_EDITS.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
