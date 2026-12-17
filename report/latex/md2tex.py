"""수정한 원고(final_report_revised.md)를 main.tex로 바꾼다. 이 원고가 쓰는 문법만 다룬다.

그림, 표, 식, 장·절 번호는 LaTeX의 \\ref로 바꿔 자동으로 매기고, 번호 뒤의 조사도 luatexko의 자동 조사로 바꾼다.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE_SPEC = {}                       # 표 번호 → tabularx 열 지정 (build.py가 채운다)
JOSA = "은|는|이|가|을|를|과|와|으로|로"


def refs(s):
    def josa(j):
        return f"\\{j}{{}}" if j else ""
    s = re.sub(rf"그림 (\d+)({JOSA})?(?![가-힣\d])", lambda m: f"그림~\\ref{{fig:{m[1]}}}{josa(m[2])}", s)
    s = re.sub(r"그림 (\d+)", lambda m: f"그림~\\ref{{fig:{m[1]}}}", s)
    s = re.sub(rf"표 (\d+)({JOSA})?(?![가-힣\d])", lambda m: f"표~\\ref{{tab:{m[1]}}}{josa(m[2])}", s)
    s = re.sub(r"표 (\d+)(?!개|건)", lambda m: f"표~\\ref{{tab:{m[1]}}}", s)
    s = re.sub(r"식 \((\d+)\)", lambda m: f"식~(\\ref{{eq:{m[1]}}})", s)
    s = re.sub(r"(\d\.\d)~(\d\.\d)절", lambda m: f"\\ref{{sec:{m[1]}}}--\\ref{{sec:{m[2]}}}절", s)
    s = re.sub(r"(?<![\d.{:])(\d\.\d)절", lambda m: f"\\ref{{sec:{m[1]}}}절", s)
    s = re.sub(r"(?<![\d.])(\d)장", lambda m: f"\\ref{{ch:{m[1]}}}장", s)
    return s


def inline(s):
    keep = []

    def stash(t):
        keep.append(t)
        return f"\x00{len(keep) - 1}\x00"
    s = re.sub(r"`([^`]+)`", lambda m: stash("\\cd{" + re.sub(r"([_/])(?=\w)", r"\1\\allowbreak{}", esc(m[1]).replace("\\_", "\x01")).replace("\x01", "\\_\\allowbreak{}").replace("~", "\\textasciitilde{}") + "}"), s)
    s = re.sub(r"\$([^$]+)\$", lambda m: stash("$" + m[1] + "$"), s)
    s = re.sub(r"((?:\[\d+\])+)", lambda m: stash("~\\cite{" + ",".join("r" + x for x in re.findall(r"\d+", m[1])) + "}"), s)
    s = esc(s)
    s = refs(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\\textit{\1}", s)
    s = re.sub(r'"([^"]+)"', r"“\1”", s)
    s = s.replace("→", "$\\rightarrow$").replace("±", "$\\pm$").replace("×", "$\\times$").replace("√", "$\\surd$")
    s = re.sub(r"(?<=\x00)~(?=\x00)", "--", s)
    s = re.sub(r"(?<=[\d%])~(?=[\d−])", "--", s)
    s = re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m[1])], s)
    s = re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m[1])], s)
    return s


def esc(s):
    return s.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%").replace("#", "\\#").replace("_", "\\_").replace("{", "\\{").replace("}", "\\}") if "\\" in s else \
        s.replace("{", "\\{").replace("}", "\\}").replace("&", "\\&").replace("%", "\\%").replace("#", "\\#").replace("_", "\\_")


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def table(lines, caption, num):
    head, align, body = cells(lines[0]), cells(lines[1]), [cells(x) for x in lines[2:]]
    spec = TABLE_SPEC.get(num) or "".join("r" if a.endswith(":") else "Y" for a in align)
    out = ["\\begin{table}[htbp]", "\\centering\\small", f"\\caption{{{inline(caption)}}}\\label{{tab:{num}}}",
           f"\\begin{{tabularx}}{{\\linewidth}}{{{spec}}}" if ("Y" in spec) else f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
           " & ".join(f"\\thead{{{inline(h)}}}" for h in head) + " \\\\", "\\midrule"]
    for i, r in enumerate(body):
        if i and r[0] and num in MIDRULE:
            out.append("\\midrule")
        out.append(" & ".join(inline(c) for c in r) + " \\\\")
    out += ["\\bottomrule", "\\end{tabularx}" if ("Y" in spec) else "\\end{tabular}", "\\end{table}", ""]
    return out


MIDRULE = {"1", "9"}


def convert(md):
    lines, out, i = md.split("\n"), [], 0
    sec = [0, 0]
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            j = i + 1
            while not lines[j].startswith("```"):
                j += 1
            out += ["\\begin{codebox}", "\\begin{code}"] + lines[i + 1:j] + ["\\end{code}", "\\end{codebox}", ""]
            i = j + 1
        elif ln.startswith("# 참고 문헌"):
            out.append("\\begin{thebibliography}{11}\\footnotesize\\linespread{1.0}\\selectfont\\setlength{\\itemsep}{1pt}")
            for m in re.finditer(r"^\[(\d+)\] (.+)$", "\n".join(lines[i:]), re.M):
                out.append(f"\\bibitem{{r{m[1]}}} " + inline(m[2]))
            out.append("\\end{thebibliography}")
            break
        elif ln.startswith("## "):
            sec[1] += 1
            out += [f"\\subsection{{{inline(ln[3:])}}}\\label{{sec:{sec[0]}.{sec[1]}}}", ""]
            i += 1
        elif ln.startswith("# "):
            sec = [sec[0] + 1, 0]
            out += [f"\\section{{{inline(ln[2:])}}}\\label{{ch:{sec[0]}}}", ""]
            i += 1
        elif ln.startswith("$$"):
            j = i + 1
            while not lines[j].startswith("$$"):
                j += 1
            body = "\n".join(lines[i + 1:j])
            n = re.search(r"\\tag\{(\d+)\}", body)[1]
            body = re.sub(r"\s*\\tag\{\d+\}", "", body)
            out += ["\\begin{equation}" + f"\\label{{eq:{n}}}", body, "\\end{equation}", ""]
            i = j + 1
        elif ln.startswith("|"):
            j = i
            while lines[j].startswith("|"):
                j += 1
            k = j
            while not lines[k].strip():
                k += 1
            m = re.match(r": 표 (\d+)\. (.+)", lines[k])
            assert m, lines[k]
            out += table(lines[i:j], m[2], m[1])
            i = k + 1
        elif ln.startswith("!["):
            m = re.match(r"!\[그림 (\d+)\. (.+)\]\(figures/(.+?)\.png\)\{width=(\d+)%\}", ln)
            assert m, ln
            out += ["\\begin{figure}[htbp]", "\\centering", f"\\includegraphics[width={int(m[4]) / 100:.2f}\\linewidth]{{../figures/{m[3]}.pdf}}",
                    f"\\caption{{{inline(m[2])}}}\\label{{fig:{m[1]}}}", "\\end{figure}", ""]
            i += 1
        elif re.match(r"(- |\d+\. )", ln):
            env = "itemize" if ln.startswith("- ") else "enumerate"
            out.append(f"\\begin{{{env}}}")
            while i < len(lines) and re.match(r"(- |\d+\. )", lines[i]):
                out.append("  \\item " + inline(re.sub(r"^(- |\d+\. )", "", lines[i])))
                i += 1
            out += [f"\\end{{{env}}}", ""]
        else:
            out.append(inline(ln))
            i += 1
    return "\n".join(out)
