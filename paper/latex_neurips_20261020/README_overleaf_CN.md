# ALFNet 论文 LaTeX 工程：Overleaf 更新与协作说明

本文件与 `CHANGES_FOR_ADVISOR_CN.md` 只供作者本人查看，**不上传 Overleaf**，不与导师共享。

当前版本是**中文工作稿**，使用 NeurIPS 2026 官方样式的 preprint 模式（显示作者）。与导师定稿后再整篇译为英文。

## 1. 更新已有的 Overleaf 项目

Overleaf 项目已经建立并分享给导师。平时在现有项目中按文件更新，需要完整压缩包时见第 4 节。

1. 在 Overleaf 左侧文件树中进入对应文件夹，点 **Upload**，选择本地文件；同名文件会被覆盖。
2. 每次修改后需要上传的文件见第 4 节；没有变化的文件不必上传。
3. **覆盖前先看一眼导师是否在 Overleaf 里直接改过正文。** 上传会覆盖同名文件中的全部内容；如果导师改过，先在 Overleaf 的 History 中查看改动，把需要保留的内容合并回本地 md 稿，再重新生成并上传。
4. 编译器保持 **XeLaTeX**，Main document 为 `main.tex`。

本机已安装用户级 TeX Live，可在本工程目录运行以下命令，用与 Overleaf 相同的 XeLaTeX 引擎检查整稿。输出为 `build/main.pdf`。

```bash
FONTCONFIG_FILE="$HOME/.texlive-alfnet/fontconfig/fonts.conf" latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

## 2. 文件结构

| 路径 | 内容 | 是否上传 Overleaf |
|---|---|---|
| `main.tex` | 导言区（NeurIPS 样式、ctex 中文、natbib 数字编号）、标题、作者占位、各节 `\input` | 是 |
| `neurips_2026.sty` | NeurIPS 2026 官方样式，未修改 | 是 |
| `sections/*.tex` | 摘要、引言、相关工作、方法、实验、结论与附录，由 Markdown 稿生成 | 是 |
| `tables/*.tex` | 由脚本从冻结结果文件生成的表格主体 | 是 |
| `figures/` | LaTeX 实际引用的定稿 PDF，导出时保留矢量内容和可选文字。图 1 是引言图 `introduce.pdf`，图 2 是架构图 `ALFNet.pdf` | 是 |
| `imgs/*.png` | Markdown 正文及附录的插图预览，使用相对于稿件的 `../imgs/文件名.png` 路径 | 否 |
| `imgs/figure_design/`、`imgs/Reference_Image/` | 前者存放设计草图和中间素材，后者存放参考资料 | 否 |
| `references.bib` | 正文和附录的参考文献库 | 是 |
| `drafts/manuscript_v6_cn.md` | **编辑源头**：中文 v6 Markdown 稿 | 否 |
| `tables/provenance.json` | 每张表的数据来源路径与 SHA256 | 否 |
| `_scripts/` | `md_to_tex.py` 从 Markdown 生成各节 LaTeX，`make_tables.py` 生成并检查表格，`make_overleaf_zip.py` 可打包完整工程 | 否 |
| `notes/`、`review_round1/`、`ALIGNMENT_MATRIX_CN.md`、本文件、`CHANGES_FOR_ADVISOR_CN.md` | 对应矩阵、修改记录、引用核对、架构图核对清单、模拟评审 | 否 |
| `_template_neurips2026/` | 官方模板原件，含正式投稿必需的 `checklist.tex` | 否 |

## 3. 与导师协作

1. 讨论用 Overleaf 的**评论**功能（选中文字后添加评论）。
2. 导师若直接在 Overleaf 改正文，请把改动告诉我或下载 Source，我把它合并回 md 稿，再重新生成 tex；否则下次上传会覆盖这些改动。
3. **仓库中的 md 稿与结果文件始终是可追溯的源头。** 正文表格由 `_scripts/make_tables.py` 生成，附录表格由 `_scripts/make_appendix.py` 生成。两者均从冻结结果取值。

## 4. 重新生成与上传（只在仓库中执行）

```bash
python paper/latex_neurips_20261020/_scripts/make_tables.py --check
```

```bash
python paper/latex_neurips_20261020/_scripts/md_to_tex.py
```

第一条只读取已保存的结果文件，重新写出 `tables/` 并与 md 稿中的表 1、表 2 逐格比对；第二条由 md 稿重新生成 `sections/*.tex`。

图3与表A9使用长时域实验的独立结果。在仓库根目录运行 `python paper/latex_neurips_20261020/results_horizons_20261128/plot_horizon_figure.py` 可生成论文 PDF 插图和 Markdown PNG。运行 `python paper/latex_neurips_20261020/_scripts/make_appendix.py --horizons-only --write-md` 可从同一份冻结汇总重建表A9，再运行上面的章节生成命令。更新 Overleaf 时，新资产为 `figures/horizon_forecast.pdf` 和 `tables/app_horizons.tex`，与改动的章节一同上传。

替换一幅图时，将出版用 PDF 放在 `figures/`，把同版 PNG 放在 `imgs/` 供 Markdown 预览。需要更新文件名时，同时修改 Markdown 的图片路径和 `_scripts/md_to_tex.py` 对应的 PDF 路径，然后重新生成章节。向已有的 Overleaf 项目上传改动的 PDF 和章节文件。

需要完整压缩包时，在仓库根目录执行 `python paper/latex_neurips_20261020/_scripts/make_overleaf_zip.py`。脚本从 `main.tex` 的章节和表格引用中收集实际使用的图片，并在创建压缩包前检查对应 PDF 是否存在。

## 5. 尚未包含的内容

- 作者、单位、邮箱（`main.tex` 中的占位）；
- 致谢与资助声明（`main.tex` 中已留注释的 `ack` 环境）；
- NeurIPS Paper Checklist：正式投稿必需，原件在 `_template_neurips2026/checklist.tex`，导师阅读版暂未加入；
- 英文版：定稿后整篇翻译，届时去掉 ctex 设置，改回 pdfLaTeX。
