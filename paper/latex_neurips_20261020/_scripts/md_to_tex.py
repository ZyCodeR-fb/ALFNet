"""Convert the Chinese v6 draft (Markdown) into the LaTeX section files.

Run from the repository root:

    python paper/latex_neurips_20261020/_scripts/md_to_tex.py [--draft MD] [--out DIR]

The Markdown draft is the editing source; sections/*.tex are regenerated from it and
then uploaded to Overleaf. Re-running overwrites sections/, so merge any edits made
directly in Overleaf back into the draft first.
Citations [n] are mapped to BibTeX keys, figures/tables to \ref labels, display
equations to numbered equation environments, *text* to \\emph, and HTML/pipe tables to the generated
tabular files under tables/. HTML comments (author notes) become LaTeX comments.
"""
import os
import re
import sys

ROOT = os.getcwd()
BASE = os.path.join(ROOT, "paper", "latex_neurips_20261020")
DRAFT = os.path.join(BASE, "drafts", "manuscript_v6_cn.md")
OUT = os.path.join(BASE, "sections")
for flag in ("--draft", "--out"):
    if flag in sys.argv:
        value = os.path.abspath(sys.argv[sys.argv.index(flag) + 1])
        if flag == "--draft":
            DRAFT = value
        else:
            OUT = value

CITE = {
    1: "yin2025xxltraffic", 2: "zhou2025mogernn", 3: "roth2022forecasting", 4: "mei2023uncertainty", 5: "gupta2023frigate", 6: "lei2025stfit", 7: "yu2024ginar", 8: "yu2025merlin", 9: "marisca2024graph", 10: "che2018recurrent", 11: "chen2021trafficstream", 12: "wang2023pattern", 13: "liu2026general", 14: "wang2026cold", 15: "zhao2026structure", 16: "wang2024stone", 17: "ma2025robust", 18: "cini2022filling", 19: "zhang2023crossformer", 20: "perez2018film", 21: "wang2023graph", 22: "li2018diffusion", 23: "wu2021inductive", 24: "zheng2023increase", 25: "xu2025kits", 26: "su2024spatial", 27: "su2026generalising", 28: "prabowo2024traffic", 29: "liu2025spatiotemporal", 30: "liu2023pristi", 31: "cui2020graph", 32: "wang2023traffic", 33: "zuo2023graph", 34: "huang2026masmamba", 35: "yu2025ginarplus", 36: "chen2025expand", 37: "yu2018spatio", 38: "wu2019graph", 39: "bai2020adaptive", 40: "cini2023taming", 41: "shao2022spatial", 42: "jiang2023pdformer", 43: "lee2024testam", 44: "yun2024flexmoe", 45: "guo2019attention", 46: "fofanah2026pimcst", 47: "zou2026meta", 48: "wu2021satcn", 49: "xie2026unistok",
}
FIG = {
    1: ("fig:intro-support", "figures/introduce.pdf", r"\textwidth"),
    2: ("fig:arch", "figures/ALFNet.pdf", r"\textwidth"),
    # 2026-12-05 redesign of Section 4 and the appendix (notes/EXPERIMENT_LAYOUT_REDESIGN_20261205_CN.md):
    # figures 3-5 and A1 from scripts/plot_paper_figures_20261205.py; the hyper-parameter figure moved to the
    # appendix (A3); the partition figure was removed.
    3: ("fig:condition", "figures/fig3_phase_gain_20261205.pdf", r"\textwidth"),
    4: ("fig:trajectory", "figures/fig4_response_20261205.pdf", r"\textwidth"),
    5: ("fig:layout", "figures/fig5_layout_20261206.pdf", r"\textwidth"),  # full 4 x 4 again since 2026-12-06
    6: ("fig:ratio", "figures/fig6_ratio_test.pdf", r"\textwidth"),
    7: ("fig:cases", "figures/fig7_cases_4ds_test.pdf", r"\textwidth"),
    "A1": ("fig:app-traj-diff", "figures/figA1_paired_diff_20261205.pdf", r"\linewidth"),
    "A2": ("fig:app-router", "figures/figA1_router_gates.pdf", r"\linewidth"),
    "A3": ("fig:app-hparam", "figures/fig5_hparams_val.pdf", r"\linewidth"),
}
TAB = {1: ("tab:main_speed", "tables/main_speed"), 2: ("tab:main_flow", "tables/main_flow"),
       3: ("tab:mixed", "tables/main_mixed"), 4: ("tab:ablation", "tables/ablation_lifeavg")}
# appendix: the text is in the draft (sections "附录A", "附录B", "附录C"). Since 2026-12-05 the appendix has no
# result tables (the former Tables A1-A10 are still written by make_appendix.py as a record, not shown).
APP_TAB = {}
APP_TAB_FILE = {}
APP_TAB_NO_RESIZE = set()
APP_FIG = {n: FIG[f"A{n}"][0] for n in (1, 2, 3)}
PIPE_TABLES = ["tables/datasets", "tables/settings"]  # Section 4.1, Appendix A.1


def fit(path):
    """Shrink a table to the line width only when it is wider (2026-12-05); never enlarge a narrow table."""
    return (f"\\sbox0{{\\input{{{path}}}}}\\ifdim\\wd0>\\linewidth\\resizebox{{\\linewidth}}{{!}}{{\\usebox0}}"
            f"\\else\\usebox0\\fi")


FILES = {"摘要": "abstract", "1": "introduction", "2": "related_work", "3": "method",
         "4": "experiments", "5": "conclusion"}
SECTION_LABEL = {"1": "sec:intro", "2": "sec:related", "3": "sec:method", "4": "sec:exp", "5": "sec:conclusion"}


def cite(match):
    keys = []
    for part in re.split(r"\s*,\s*", match.group(1)):
        if "–" in part:
            a, b = map(int, part.split("–"))
            keys += [CITE[i] for i in range(a, b + 1)]
        else:
            keys.append(CITE[int(part)])
    return r"~\citep{" + ",".join(keys) + "}"


def protect_math(text):
    """Split text into (is_math, chunk) pieces on $...$ (display math handled earlier)."""
    out, pos = [], 0
    for m in re.finditer(r"\$[^$]+\$", text):
        out.append((False, text[pos:m.start()]))
        out.append((True, m.group(0)))
        pos = m.end()
    out.append((False, text[pos:]))
    return out


def inline(text):
    pieces = []
    for is_math, chunk in protect_math(text):
        if is_math:
            pieces.append(chunk)
            continue
        chunk = chunk.replace("%", r"\%").replace("→", r"$\to$")
        chunk = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", chunk)
        chunk = re.sub(r"(?<![\\*])\*([^*]+?)(?<!\\)\*(?!\*)", r"\\emph{\1}", chunk)
        chunk = chunk.replace("\\*", "*")
        chunk = re.sub(r"\s*\[(\d+(?:\s*[,–]\s*\d+)*)\]", cite, chunk)
        chunk = re.sub(r"第([2-5])节", lambda m: "第\\ref{" + SECTION_LABEL[m.group(1)] + "}节", chunk)
        chunk = re.sub(r"(?<![\d.])([2-5])\.([1-8])(?![\d%\\])",
                       lambda m: "\\ref{sec:" + m.group(1) + "_" + m.group(2) + "}", chunk)
        chunk = re.sub(r"表A([1-9]\d?)–A([1-9]\d?)", lambda m: "表\\ref{" + APP_TAB[int(m.group(1))] + "}--\\ref{"
                       + APP_TAB[int(m.group(2))] + "}", chunk)
        chunk = re.sub(r"表A([1-9]\d?)(?![\d])", lambda m: "表\\ref{" + APP_TAB[int(m.group(1))] + "}", chunk)
        chunk = re.sub(r"图A([1-9])(?![\d])", lambda m: "图\\ref{" + APP_FIG[int(m.group(1))] + "}", chunk)
        chunk = re.sub(r"图([1-9])(?![\d])", lambda m: "图\\ref{" + FIG[int(m.group(1))][0] + "}", chunk)
        chunk = re.sub(r"表([1-4])(?![\d])", lambda m: "表\\ref{" + TAB[int(m.group(1))][0] + "}", chunk)
        chunk = re.sub(r"式\((\d+)\)", lambda m: "式~\\eqref{eq:" + m.group(1) + "}", chunk)
        pieces.append(chunk)
    return "".join(pieces)


def convert_block(lines, pipe_counter):
    out, i = [], 0
    pending_caption = None
    while i < len(lines):
        line = lines[i]
        if line.startswith("<!--"):
            comment = line
            while "-->" not in comment and i + 1 < len(lines):
                i += 1
                comment += " " + lines[i]
            out.append("% " + comment.replace("<!--", "").replace("-->", "").strip())
            i += 1
            continue
        if line.startswith("$$"):
            body = []
            i += 1
            while not lines[i].startswith("$$"):
                body.append(lines[i])
                i += 1
            i += 1
            text = "\n".join(body)
            tag = re.search(r"\\tag\{(\d+)\}", text)
            text = re.sub(r"\s*\\tag\{\d+\}", "", text).strip()
            label = f"\\label{{eq:{tag.group(1)}}}" if tag else ""
            out += ["\\begin{equation}" + label, text, "\\end{equation}"]
            continue
        if line.startswith("!["):
            # figure; caption is the next non-empty paragraph starting with **图N
            j = i + 1
            notes = []
            while j < len(lines) and not lines[j].startswith("**图"):
                if lines[j].startswith("<!--"):
                    notes.append(lines[j].replace("<!--", "").replace("-->", "").strip())
                j += 1
            cap = lines[j]
            n = re.match(r"\*\*图(A?\d)", cap).group(1)
            label, path, width = FIG[n if n.startswith("A") else int(n)]
            m = re.match(r"\*\*图A?\d\u3000(.+?)\*\*\s*(.*)", cap)
            caption = "\\textbf{" + inline(m.group(1)) + "}" + inline(m.group(2))
            # 2026-12-05: "tbp" for every figure. The former "hbp" of the phase heatmap blocked the figure queue
            # once Tables 1-2 grew (two-line cells), pushing Figures 3-7 behind the conclusion.
            placement = "tbp"
            out += [f"\\begin{{figure}}[{placement}]", "\\centering"]
            out += ["% " + note for note in notes]
            out += [f"\\includegraphics[width={width}]{{{path}}}",
                    f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{figure}"]
            i = j + 1
            continue
        if line.startswith("**表"):
            pending_caption = line
            i += 1
            continue
        if line.startswith("<table>"):
            while not lines[i].startswith("</table>"):
                i += 1
            i += 1
            n = re.match(r"\*\*表(A?\d+)", pending_caption).group(1)
            m = re.match(r"\*\*表A?\d+\u3000(.+?)\*\*\s*(.*)", pending_caption)
            caption = "\\textbf{" + inline(m.group(1)) + "}" + inline(m.group(2))
            if n.startswith("A"):
                k = int(n[1:])
                body = f"\\input{{tables/{APP_TAB_FILE[k]}}}"
                placement = "htbp" if k in (9, 10) else "p"
                out += [f"\\begin{{table}}[{placement}]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{APP_TAB[k]}}}",
                        "\\small", body if k in APP_TAB_NO_RESIZE else f"\\resizebox{{\\linewidth}}{{!}}{{{body}}}",
                        "\\end{table}"]
                pending_caption = None
                continue
            label, path = TAB[int(n)]
            body = fit(path)
            out += ["\\begin{table}[tbp]", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
                    "\\centering", "\\small", "\\setlength{\\tabcolsep}{3pt}", body, "\\end{table}"]
            pending_caption = None
            continue
        if line.startswith("|"):
            while i < len(lines) and lines[i].startswith("|"):
                i += 1
            path = PIPE_TABLES[pipe_counter[0]]
            pipe_counter[0] += 1
            out += ["\\begin{center}", "\\small", fit(path), "\\end{center}"]
            continue
        heading = re.match(r"^(#{2,3}) (?:([\dABC])(?:\.(\d))? )?(.+)$", line)
        if heading:
            level, major, minor, title = heading.groups()
            if level == "###":
                if (major, minor) == ("A", "6"):
                    # Keep the compact A9 with its study, ahead of the figures from Appendix B.
                    out += [r"\clearpage", r"\suppressfloats[t]"]
                out.append(f"\\subsection{{{inline(title)}}}\\label{{sec:{major}_{minor}}}")
            i += 1
            continue
        out.append(inline(line))
        i += 1
    return out


def main():
    text = open(DRAFT, encoding="utf-8").read()
    text, _, tail = text.partition("## 参考文献")  # the appendix follows the reference list
    if "\n## 附录" in tail:
        text += tail[tail.index("\n## 附录") + 1:]
    head_comment = re.match(r"\s*# .*?\n\n(<!--.*?-->)", text, flags=re.S)
    chunks = re.split(r"^(## .+)$", text, flags=re.M)
    os.makedirs(OUT, exist_ok=True)
    pipe_counter = [0]
    written, appendix = [], []
    for idx in range(1, len(chunks), 2):
        heading = chunks[idx][3:].strip()
        body = chunks[idx + 1].strip("\n").split("\n")
        number = heading.split(" ")[0]
        name = FILES.get(number, FILES.get(heading))
        if heading.startswith("附录"):  # "附录A 标题": both appendix sections go to one file
            letter, title = heading[2], heading.split(" ", 1)[1]
            appendix += [f"\\section{{{title}}}\\label{{app:{letter}}}"] + convert_block(body, pipe_counter) + [""]
            continue
        if name is None:
            continue
        lines = []
        if number == "5":
            # 2026-12-06 (R42): Section 4 figures must precede the conclusion. When figures are still deferred,
            # end the page so they are placed first; a remaining figure then sits above the conclusion heading.
            # \newpage rather than \clearpage keeps the conclusion text on the page under that figure.
            lines.append("\\makeatletter\\ifx\\@deferlist\\@empty\\else\\newpage\\fi\\makeatother")
        if number in SECTION_LABEL:
            title = heading.split(" ", 1)[1]
            lines.append(f"\\section{{{title}}}\\label{{{SECTION_LABEL[number]}}}")
        lines += convert_block(body, pipe_counter)
        content = "\n".join(lines).strip() + "\n"
        content = re.sub(r"\n{3,}", "\n\n", content)
        # A display equation belongs to the sentence before it; text that explains
        # the equation ("其中…") continues the same paragraph.
        content = re.sub(r"\n\n(\\begin\{equation\})", r"\n\1", content)
        content = re.sub(r"(\\end\{equation\})\n\n(?=其中|softmax|该损失|这一步|\$\\mathcal\{L\})",
                         r"\1\n", content)
        with open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        written.append(name)
    if appendix:
        content = re.sub(r"\n{3,}", "\n\n", "\n".join(appendix).strip() + "\n")
        with open(os.path.join(OUT, "appendix.tex"), "w", encoding="utf-8", newline="\n") as handle:
            handle.write("% Generated by _scripts/md_to_tex.py from the draft; tables by _scripts/make_appendix.py.\n" + content)
        written.append("appendix")
    if pipe_counter[0] != len(PIPE_TABLES):
        sys.exit(f"expected {len(PIPE_TABLES)} pipe tables, converted {pipe_counter[0]}")
    print("wrote", ", ".join(written))


if __name__ == "__main__":
    main()
