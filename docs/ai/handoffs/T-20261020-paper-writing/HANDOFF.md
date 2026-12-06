# T-20261020-paper-writing

任务说明：[PROMPT_ARS_PAPER_CN.md](../../../../paper/writing_20261020/PROMPT_ARS_PAPER_CN.md)。用 ARS（academic-research-skills 3.23.1）补写方法、摘要、结论 → NeurIPS LaTeX → 模拟评审 → 修改。实验已冻结；不训练、不评估、不访问测试集、不改模型/配置/权重/结果；不 commit/push。

## 引言改为三个挑战 · 2026-12-05（Claude，已入稿，E1、E2 已执行并写入，未提交）

- **作者意见**：挑战分为 Join+Fault、状态变化路网中的 Unseen、一个模型统一；引言骨架随之调整并与实验对应；需补实验先说明，同意后再做。
- **已完成**：引言、2.1节、4.4节、结论按三个挑战改写，新增引用 SATCN、UniSTOK v1；写作规则补 R38；方案与证据见 [INTRO_THREE_CHALLENGES_PLAN_20261205_CN.md](../../../../paper/latex_neurips_20261020/notes/INTRO_THREE_CHALLENGES_PLAN_20261205_CN.md)。编译27页，检查脚本通过。
- **关键事实**：现有协议中 Unseen 目标的邻居没有 Join/Fault 节点（每窗口只有一类事件）；ALFNet 的 Unseen 只在 METR-LA 最低。
- **作者决定**：答复“执行 E1 和 E2”（2026-12-05）。
- **E1、E2 结果**：只做种子32权重的测试集推理，脚本 [neighbor_mixed_states_20261205.py](../../../../scripts/neighbor_mixed_states_20261205.py)，结果 `paper/experiments_20261205/neighbor_mixed/test/`，验证回放差值均为0。E1 事件设置 MAE 最低21/24（全表72/84），E2 58/60，均达约80%。已写入引言（挑战二证据句、验证段、贡献）、4.2节末与4.5节末各两段、结论、附录B.4 与表A9、表A10；摘要未改。PDF `paper/latex_neurips_20261020/build/main_20261205_e1e2.pdf`（30页）。记录见 changelog 2026-12-05（同日）与方案文件§6。
- **待作者决定**：无。摘要是否提及 E1/E2：作者答复“暂不加入”（2026-12-05），摘要不改。作者另提出（同日）：摘要等其他内容确定后再写（R39）；实验结果图由 Claude 用代码生成，Codex 只用生图模型做架构图、引言图（已改 `docs/ai/CLAUDE_CODE.md`、`docs/ai/CODEX.md`）；附录内容与表格太多、结果说明太复杂，需重新设计第4节与附录。Claude 已写出方案 `paper/latex_neurips_20261020/notes/EXPERIMENT_LAYOUT_REDESIGN_20261205_CN.md`（含新增规则 R40、R41），作者答复“按推荐实施”，已按方案重写第4节与附录（见 changelog 同日条目第1–7条，`build/main_20261205_redesign.pdf`，24页）；表1、表2 已改为两行单元格（实测7.2pt、6.7pt），消融表改为上下两块（9pt），窄表不再放大，图改为 `tbp`，第4节已自查一轮并新增规则 R42（待作者确认）。2026-12-06 按作者四点意见精简全部图表注（R43）、图5 改为分组柱状图、引言三个挑战各缩到约260–310字、摘要更新为594字（R44），Claude 已自审（见 changelog 2026-12-06 条目），PDF 为 `build/main_20261206_captions_intro.pdf`（23页）。同日作者要求“恢复完整图5”：图5 改回 4×4（四种布局×$q=3$、6、9，ALFNet 最低44/48），4.5节、A.3、结论相应改写，新增 R45；结论前加条件换页使图3–图7 都在结论之前，PDF 为 `build/main_20261206_fig5_full.pdf`（24页），见 changelog“恢复完整图5”条目。随后按作者“按建议改写”把“邻居失效”的表述统一为“一跳邻居在窗口内全部失效”，引言证据句补出无读数邻居的来源，新增 R46（作者已确认 R42、R45），PDF 为 `build/main_20261206_neighbor_wording.pdf`（23页）。2026-12-07 按作者三点意见精简：引言3,182→2,431字、结论667→363字（数字不变），引言的借鉴列举删去，图循环插补与图专家混合移到2.2、2.4节末段；引言挑战二的机制句按代码改为“能得知邻居信息中有多大比例来自实测读数”，3.4节补一句实现说明；新增 R47–R49（作者已确认），PDF 为 `build/main_20261207_intro_trim.pdf`（22页），见 changelog 2026-12-07 条目。同日按作者“按建议改写”把挑战一、三与3.4节的“补全值与实测值相近”改为“在数值上难以区分”，R48 补充比较性措辞的要求（作者已确认），PDF 为 `build/main_20261207_distinguish_wording.pdf`（23页，浮动体重排，第13页底部留白待终稿调版面）。是否交 Codex 复核由作者决定。待办：图3–图6 离引用处约一到三页，终稿统一调版面（作者：投稿期刊未定，不按页数设计）。
- **未做**：未提交；未训练；除 E1、E2 外未访问测试集。

## 删除比较方法 PatchSTG · 2026-12-04（Claude，已入稿，未提交）

- **作者决定**（转达导师，[D-20261204-REMOVE-PATCHSTG](../../DECISIONS.md)）：PatchSTG 不再作为比较方法，论文比较十个方法；相关实验图和数据一并更新。12-03 的工作（长时域删除、PatchSTG 加裁剪数值入表、每组一个代表、比例实验）由此被部分取代，记录见 [V6_CHANGELOG](../../../../paper/latex_neurips_20261020/notes/V6_CHANGELOG_CN.md) 12-03 与 12-04 两节。
- **已完成**：表1–2、表A1–A5 去掉 PatchSTG，ALFNet 严格第一格124/132；导师工作簿 `results_nopatchstg_20261204/`。代表方法按原规则重算，主干组改为 STID；STID 的配对干预（验证集入稿，测试集为探索性结果）与比例实验（训练计划 `eadabec7`，测试计划 `3207b54e`）已完成；图3、4、5、7、8、A1 与表A8 重新生成；正文各处论断按新数字改写（明细见 changelog 12-04 第2–6条）。新增写作规则 R37。
- **校验**：`make_tables.py --check`、`make_appendix.py --check`、`check_intro_baseline_tradeoff.py` 通过；`md_to_tex.py` 前确认 sections 与 06b3b51 的 md 生成结果一致；XeLaTeX 编译27页，PDF 在 `paper/latex_neurips_20261020/build/main_20261204.pdf`。`make_tables` 读取 2026-11 计划时的哈希问题已由 `scripts/patchstg_clip5_tables_20261203.py` 的 `accept_06b3b51()` 解决。
- **引用**：作者答复“一并删除”，PatchSTG 论文的引用已从引言、3.3节、相关工作与参考文献中删除，md 参考文献重排为1–47（changelog 12-04 第9条，R37 已修正）。
- **数据划分**：作者决定“先用测试集跑一下看看效果，若是效果也可以，那就改用测试集”。测试集下轨迹22/24、布局44/48最低，4.5、4.6、4.8节与图A1 已改用测试集（[D-20261204-INTERVENTIONS-TEST](../../DECISIONS.md)，changelog 12-04“改用测试集”一节）；划分是在两种结果都看过之后选定的，已在决定与 changelog 中记录。
- **图7**：比例实验 ALFNet 最低13/20，低于 R20 的约80%；作者答复“留在正文”，图与正文不改动，R20 已补充。
- **待作者决定**：无。
- **未做**：未提交；未访问除上述计划之外的测试集；PatchSTG 的运行与结果仍保留在磁盘上。

## PatchSTG 加梯度裁剪重训 · 2026-12-02（Claude，测试完成，待更新论文）

- **事实**：导师指出表A9中 PatchSTG 的误差随时域变长而下降。核实后，原因是主实验 METR-LA PatchSTG 种子32的训练失败：训练损失第2轮起停在约5.9，最优轮次为0，验证 LifeAvg MAE 6.055；同一配置下种子42/52分别为4.972/5.100。官方代码有梯度裁剪（范数5），我们只对 PatchSTG 漏掉了。这次失败影响表1和表A1–A5中 METR-LA 的 PatchSTG 均值、表A9/A10的12步行，以及4.5/4.6/4.8节 METR-LA 代表基线的选取（STGCN 5.269 对 PatchSTG 6.055）。
- **作者决定**（[D-20261202-PATCHSTG-CLIP5](../../DECISIONS.md)）：全部14次 PatchSTG 运行加梯度裁剪重训（4个数据集×3个种子，加 H24/H48），最多4个并行，不动显卡上其他同门的任务。
- **已启动**：计划 `67b3e9d8`（[脚本](../../../../scripts/run_patchstg_clip_20261202.py)），预检6/6通过；队列 pid 1502668，2026-12-02 10:20 启动，日志在 `artifacts/experiments/patchstg_clip5_20261202/67b3e9d8…/logs/`。METR-LA 种子32先单独训练，5轮内训练损失降到首轮的0.85倍以下，才自动启动其余13次。
- **门槛运行结果**：未过门槛（10:33 判定，5轮损失比0.885），其余13次暂停，未启动。种子32运行在11:34早停，共35轮，最优轮次24，验证 LifeAvg MAE 5.2065，最低训练损失3.449。前6轮训练损失在5.3到6.0之间，第6轮起正常下降。旧失败运行为6.055（最优轮次0），未裁剪的种子42/52为4.972/5.100。是否放开其余13次（训练设置不变），或改用官方完整设置（裁剪加 MultiStepLR），等作者决定。
- **放开第二阶段（2026-12-03）**：作者要求先比较，若 ALFNet 仍最优则按原设置放开13次。比较只用验证集，未访问测试集。ALFNet 种子32在33格中全部优于加裁剪的 PatchSTG 种子32，最小差距为 Steady MAPE 的0.07%。Steady、Fault、Decay、Outage 的差距多在0.1%到4%，比旧种子42/52（多在5%到15%）窄。种子32验证集上，ALFNet 在13种方法中29/33格第一，另外4格输给 UIGNN 和 Merlin，与 PatchSTG 无关。新驱动脚本 [stage2](../../../../scripts/run_patchstg_clip_stage2_20261203.py) 复用第一阶段的计划、配置和训练函数，放行记录在 `RELEASE_STAGE2.json`。队列 pid 1955046，00:06 启动，状态见 `stage2_queue_status.json`。完成后用第一阶段的 `collect` 汇总14次结果。
- **训练完成（2026-12-03 03:28）**：14/14 正常结束，`COMPLETE.json` 通过，未访问测试集。按验证集三种子均值的33格比较（旧→新 PatchSTG）：ALFNet 优于 PatchSTG 的格数，METR-LA 33→29，PEMS-BAY 29→33，PEMS04 33→24，PEMS08 33→33；ALFNet 在13种方法中第一的格数，29→25、25→29、30→21、31→31，共115→106/132。PatchSTG 的提升集中在已知节点场景：METR-LA 赢 Steady MAPE 和 Outage；PEMS04 赢 Steady、Fault、Decay（MAE/RMSE）和 Outage（领先17%到19%）。ALFNet 的 LifeAvg MAE 仍领先13%到20%。推断：测试后，引言和摘要中关于 Fault 的强调、“每个阶段 RMSE 都最低”，以及各数据集的第一格数可能需要改写。下一步是测试14个新权重，需作者授权。
- **测试完成（2026-12-03，作者授权“授权测试”）**：测试计划 `52414cb9`（[脚本](../../../../scripts/test_patchstg_clip_20261203.py)）共15次评估，全部通过，验证回放最大差为0。长时域的配对起点与哈希与 cf13502e 一致。按论文11个方法计，ALFNet 第一的格数从121/132降到118/132：METR-LA 33，PEMS-BAY 30，PEMS04 **25**，PEMS08 30。PEMS04 上 PatchSTG 新赢 Steady RMSE、Fault MAE/RMSE 和 Outage 三项。LifeAvg 在四个数据集上仍然最低。长时域中，PatchSTG 的 LifeAvg 随时域单调上升（导师的问题一已解决），四小时的 Steady/Fault 仍是 PatchSTG 最低（问题二仍在）。受影响的论断、表格和图以及代表基线的变化，逐条列在 [TEST_CN](../../../../paper/latex_neurips_20261020/results_patchstg_clip5_20261203/TEST_CN.md)。正文、表格尚未修改，配对干预尚未重跑，未提交。[分析](../../../../artifacts/experiments/patchstg_clip5_20261202/67b3e9d84d23e7e624e0f280015fe42367fb31754a4f478c47ecad57442b210c/analysis/val_compare.json)
- **尚未开始**：测试（需新的测试计划，每个新权重测一次）、长时域12/24/48步的配对测试、PEMS04/PEMS08（以及可能的 METR-LA）配对分析重做、表格与正文更新、附录A.5披露训练设置（常数学习率、梯度裁剪）。四小时 Steady/Fault 的引言措辞待作者决定。

## “延长预测时域”文字改写 · 2026-12-01（Claude）

- **已完成**：按作者意见改写4.2节“延长预测时域”三段、图3图注与附录A.6的说明段和分析段。开头的问题与后文的比较对应，并写明五个基线的名称、各时域的模型分别训练、6,342个公共预测起点、起点之后的信息不输入模型。Codex 的开头建议部分采纳，逐条判定见 [changelog](../../../../paper/latex_neurips_20261020/notes/V6_CHANGELOG_CN.md) 当日条目。新增写作规则 R33、R34。
- **校验**：改前确认 `sections/` 与 md 的生成结果一致；重新生成后只有 introduction、experiments、appendix 有预期改动。`make_appendix.py --horizons-only --check` 通过。XeLaTeX 编译通过，目视检查第10页与附录A.6。[编译稿](../../../../paper/latex_neurips_20261020/build/main_20261201_horizon.pdf)
- **补表**：作者同意后新增表A10（分场景，由 `make_appendix.py --horizons-only` 从同一冻结 csv 生成），表A9 与表A10 中 ALFNet 第一38/45格，其余均为第二。曾加入分阶段的表A11，作者随后决定删除（附录表太多、四小时分阶段结果不好看），依赖它的句子已改为表A10可核对的数字。`--check` 通过，XeLaTeX 编译30页，无错误、警告或 Overfull，表A9、A10在第27页。未评估、未提交。

## 引言与3.1节按导师意见重写（TII）· 2026-12-01（Claude）

- **工作区**：`paper/final`，HEAD `b5bb87d`，含大量未提交改动（均保留）。开工时 `sections/*.tex` 为 11-29 22:07 的未登记“TII 引言”版本，与 md 不一致，且引用 bib 中不存在的两个键；md、bib、`md_to_tex.py`、changelog、写作规则与本文件在 12-01 20:43 均为不含该改写的状态。重新生成前完整备份到 [snapshot](../../../../paper/latex_neurips_20261020/drafts/snapshot_sections_tii_intro_20261129/README_CN.md)，本轮以 md 为源头。
- **已完成**：md 第1节重写（场景—任务—问题—缺口—主张—方法—验证；以重训比较方法的此消彼长为依据提出两个新挑战，模块与挑战一一对应）；3.1节精简为路网、交通信号、问题定义三段，唯一公式 $\hat{\mathbf{Y}}=f_\theta(\mathcal{X},\mathcal{G})$；OS 表示移到3.2节开头为式(2)，式(3)–(12)编号不变；同步图2图注、4.1、4.4、4.6与结论。新增写作规则 R31、R32。逐条说明见 [changelog](../../../../paper/latex_neurips_20261020/notes/V6_CHANGELOG_CN.md) 2026-12-01 条目。
- **校验**：`_scripts/check_intro_baseline_tradeoff.py` 从冻结三种子结果重算引言新数字并通过断言；`md_to_tex.py` 重新生成，相对改前 md 的生成结果只有 introduction/method/experiments/conclusion 的预期改动；XeLaTeX 编译29页，无错误、警告、Overfull 或未定义引用，目视检查第3、5、6页。[编译稿](../../../../paper/latex_neurips_20261020/build/main_20261201.pdf)。`make_tables.py --check` 未运行：表格未改，且其内部计划哈希检查因工作区中 `args.py` 已改动而失败（与本轮无关）。
- **待作者/导师确认**：新挑战的表述；是否让 Codex 画动机图（各方法误差随接入/失效步数的曲线）；TA-ANP 与 PeMS 检测器诊断两条引用：作者 2026-12-01 决定暂不加入。未训练、未评估、未访问测试集、未提交。

## 附录A.6与 Codex 写作交接 · 2026-11-29

- **已核实** METR-LA 种子32，四小时全窗口，Cold 和 Unseen 的 MAE 最低基线都是 MoGERNN。ALFNet 的 MAE 分别为4.759和5.230 mph，MoGERNN 分别为5.706和6.251 mph。降幅以未舍入数值计算。[逐项结果](../../../../paper/latex_neurips_20261020/results_horizons_20261128/full_window.csv)
- **已完成** A.6 用这两种观测条件回应图1，并在4.2–4.6节和结论中复查了同类表述。新增写作规则 R30。Claude 不可用期间，Codex 从项目入口读取 Claude 的规则及共享任务记忆。[写作规则](../../../../paper/latex_neurips_20261020/notes/WRITING_RULES_CN.md) · [Codex 接手约定](../../CODEX.md)
- **校验** 在 `paper/final` 的 `b5bb87d` 工作区用 ReaCH 核对冻结数据，运行 `make_appendix.py --horizons-only --check`、`md_to_tex.py` 和 XeLaTeX。整稿28页，表A9及相邻结果段在第26页。[修订稿 PDF](../../../../paper/latex_neurips_20261020/build/main_20261129.pdf)

## METR-LA 长时域结果入稿 · 2026-11-28，11-29 复核

- **已核实** 工作区为 `paper/final`，基于 `b5bb87d`。六种方法在种子32、相同的一小时历史和6,342个配对测试起点上比较。九项全窗口 LifeAvg 均由 ALFNet 领先。两个新增时域全口径分别为29/33和18/33格严格第一。[冻结结果与适用范围](../../../../paper/latex_neurips_20261020/results_horizons_20261128/TEST_CN.md)
- **已完成** 4.2节图3展示48个提前量与四类场景的净贡献，引言对应图1的 B、D 两种观测历史。附录A.6表A9列出六种方法在三个时域的 MAE、RMSE 和 MAPE。Markdown 使用 `imgs/horizon_forecast.png`，LaTeX 使用可选择文字的 `figures/horizon_forecast.pdf`。[编辑源](../../../../paper/latex_neurips_20261020/drafts/manuscript_v6_cn.md) · [作图程序](../../../../paper/latex_neurips_20261020/results_horizons_20261128/plot_horizon_figure.py)
- **校验** 用 ReaCH 环境执行 `make_appendix.py --horizons-only --check`、`md_to_tex.py` 和 XeLaTeX 编译。表A9的54个数及18个排名标记已逐项核对。图3的面板对齐、PDF 文字及标注碰撞检查均通过。生成稿共28页，图3在第10页，表A9与A.6说明同在第26页。[整稿 PDF](../../../../paper/latex_neurips_20261020/build/main_20261128.pdf)
- **待验证的假设** 长时域下相同的场景差异是否可推广到其他节点划分或路网。**已改但未核验** 无。**尚未开始** 额外数据集或种子的复现。**已排除** 将三个时域合计的80.8%写成两个新增时域的第一占比。

## 作者修订版引言图与论文图片目录 · 2026-11-23

当前图 1 使用作者的 [introduce.pdf](../../../../paper/latex_neurips_20261020/figures/introduce.pdf)。自检确认 B、C 前六步的状态进度分别为 0 和 1，FiLM 由 ALFTemporal 指向 ALFGraph。引言按图中 B 的短历史与邻域信息展开，曲线为一小时预测示意。活动 Markdown 稿的 11 张 PNG 已集中至 `imgs/`，Overleaf 的 `figures/` 中只保留相应 11 份 PDF。XeLaTeX 编译稿在 `paper/latex_neurips_20261020/build/main_20261123.pdf`，图 1 位于第 2 页。

## 引言图第四版 · 2026-11-22

- 当前稿在 `paper/final`、基于 `10dc5eb` 的工作区。图 1 保留城市插画，采用 12 步观测支持矩阵和新的全路网预测示意。原图、组版脚本、生图提示词和参考图见[设计记录](../../../../paper/latex_neurips_20261020/notes/INTRO_FIGURE_DESIGN_CN.md)。
- 自检已完成。用合成节点核对 b 的角色、掩码和状态进度，用 ReaCH 环境运行 `_scripts/make_intro_figure.py`，核对 Markdown 与生成的 LaTeX 图注。已用 XeLaTeX 编译并查看第 2 页，整稿在 `paper/latex_neurips_20261020/build/main_20261122.pdf`。

## 补充实验准备：候选方法与服务器提示词 — 2026-11-03

- **用户指令**：2.2 只有 GinAR、2.3 没有比较方法，每类给两个最合适的候选（按训练结果最终选择）；SAHC 与 OS 整体消融；实验在 Ubuntu 服务器上进行，最多同时 3 个，不终止他人进程。
- **Facts**：四个候选的官方仓库均已打开 README 核对：Merlin `ChengqingYu/Merlin`（本地 `references/Merlin/` 已有）、HD-TTS `marshka/hdtts`、STONE `PoorOtterBob/STONE-KDD-2024`、STOP `PoorOtterBob/STOP`。已有 `no_imputer`（`experiments/alfnet_ablation_adapter.py`）只替换补全器、保留插值与中心化；METR-LA、PEMS-BAY 的插值与中心化本就关闭，PEMS04、PEMS08 需重跑；"整体去除 OS 条件化"此前没有实现。ST-FiT 与 Merlin 的旧适配器已不在 `model/comparison_model/`。
- **Completed**：`SERVER_EXPERIMENT_PROMPT_CN.md`（下载清单、服务器端 Claude 的完整提示词：恢复上下文、服务器使用规则、四个方法的适配原则与注意事项、两项消融定义、冻结计划、验证选点后一次测试、结果全部保留由作者选择、产出与汇报）。
- **Not touched**：未训练、未评估；未提交。服务器需要同步 `survey/` 与本文件后才能使用提示词。
- **Next**：作者下载代码、同步仓库，在服务器启动新任务 `T-20261103-extension-experiments`。

## 第八轮：引言可读性与段落衔接 — 2026-11-03（等待作者审阅）

- **用户指令**：独立判断 Codex 对最新稿的写作审核；重点为引言的论证顺序与衔接，不扩充文献；保留第七轮的事实与分类修正；只改文字。
- **Completed**：引言按"具体情形 → 已有能力与较少显式刻画之处 → 设置边界与核心问题 → 核心认识与 OS 变量（四类传感器定义移到此处）→ 信息流与模块协同（借鉴来源合为一句）→ 实证概述 → 贡献"重写；2.1 按目标位置的训练与推理观测条件组织，2.2 改为两条设计轴，2.3 写明固定参数与窗口内缺失不是本文特有，各小节末尾的比较方法名单统一移到 4.1；结论按四项消融的实际干预改写。记录见 `notes/V6_CHANGELOG_CN.md` 第八轮。
- **Verified**：`make_tables.py --check` 一致；46 个引用键均在 bib；六个章节配平；`method.tex` 与表格文件只有换行符差异、无内容变化。
- **Not touched**：方法章、数值、表图、比较方法；未训练、未评估、未访问测试集；未提交。
- **Next**：作者审阅；上传 `sections/{abstract,introduction,related_work,experiments,conclusion}.tex` 与 `references.bib`（abstract、experiments 本轮无变化，若第七轮已上传则只需 introduction、related_work、conclusion）。

## 第七轮：按 Codex 审核理顺论证链 — 2026-11-03（等待作者审阅）

- **用户指令**：独立判断 Codex 对引言、相关工作与全文对应关系的审核；文献事实回查原文；保留架构、八个方法与已有结果；不训练、不评估、不访问测试集、不改数值；只做文字。
- **Facts（本轮回查）**：FRIGATE §4.2 为一小时历史预测一小时、Δ=12，§4.6 推理时丢弃 33.33% 快照且不重训（survey 中"输入长度待核"已更正）；SIML 式 (24) λ_o=λ_u=0.5；GMN、GRU-D、STONE 摘要与正文表述一致；图 3/4/6 代表基线来自 `paper/advisor_experiments_20261012/plan.json` 的旧三组规则（`scripts/advisor_support_20261012.py:19`），排除 ST-FiT/Merlin。
- **Completed**：Codex 十项意见全部接受（依据见 `notes/V6_CHANGELOG_CN.md` 第七轮）；正文摘要、第 1、2 节、4 节引言、4.1、4.2、4.5、第 5 节按此修改，重新生成 sections；新增 `survey/ARGUMENT_MAP_CN.md`；更新 `survey/RELATED_WORK_OUTLINE_CN.md` 第 0 节、矩阵与标准草案中的 FRIGATE 与 UIGNN 记录；`CHANGES_FOR_ADVISOR_CN.md` 第十节。
- **Verified**：`make_tables.py --check` 一致；46 个引用键均在 bib；六个章节 LaTeX 配平；残留措辞检索无问题。
- **Not touched**：方法章、数值、表图、比较方法集合；模型、配置、权重、结果；未训练、未评估、未访问测试集；未提交。
- **Next**：作者审阅后上传 `sections/{abstract,introduction,related_work,experiments,conclusion}.tex` 与 `references.bib`；与导师讨论 2.2 只有 GinAR、SAHC 无消融两项是否补实验。

## 论文优化阶段 2（调整）+ 阶段 4：引言与相关工作重写 — 2026-11-03（等待作者与导师审阅）

- **用户指令**：取舍事项暂缓；按导师意见写好引言、相关工作与创新点，尽量套用已有结果；对比方法以现有八个为基础，尽量少补充或更换；阶段 3 推迟，直接进行阶段 4。任务说明 `NEXT_PAPER_OPTIMIZATION_BRIEF_CN.md` 第 2 节已按此调整。
- **Completed**：阶段 2 定稿写入 `survey/RELATED_WORK_OUTLINE_CN.md` 第 0 节（四个小节、论证顺序、每类沿用的对比方法与暂未比较的近邻）；`drafts/manuscript_v6_cn.md` 第 1、2 节重写，4.1 比较方法段改为按四个方向归类（八个方法与全部数值不变）；新增 24 条文献，编号按首次出现重排为 [1]–[46]；同步 `_scripts/md_to_tex.py` 的 CITE 映射与 `references.bib`；重新生成 `sections/*.tex`；记录 `notes/V6_CHANGELOG_CN.md` 第六轮、`notes/CITATION_LOG_CN.md`、`CHANGES_FOR_ADVISOR_CN.md` 第九节。
- **Verified**：`make_tables.py --check` 两表一致；46 个引用键均在 bib 中、无重复；三个章节 LaTeX 括号与 `$` 配平、无残留编号；`sections/experiments.tex` 只有比较方法一段变化。
- **Modified but unverified**：未编译 PDF。
- **Not touched**：方法、实验数值与表图、摘要、结论；模型、配置、权重、结果；未训练、未评估、未访问测试集；未提交。
- **Next**：作者上传 `sections/introduction.tex`、`sections/related_work.tex`、`sections/experiments.tex`、`references.bib` 覆盖 Overleaf 并编译；与导师讨论核心问题表述与四类划分；实验部分（含未比较近邻的说明）待对比方法与 ALFNet 结构确定后进行。

## 论文优化阶段 1 修订 + 相关工作提纲 + 阶段 2 标准草案 — 2026-11-03（等待作者确认）

- **Input**：Codex 核验 `survey/CODEX_LITERATURE_AUDIT_20261103_CN.md` 与修订要求 `survey/PROMPT_FOR_CLAUDE_SURVEY_REVISION_20261103_CN.md`（作者转来，要求自行判断）。逐条回到原始来源核对：7 处实质问题、补漏条目、DOI 与代码链接全部成立；FRIGATE "12→12" 只核到预测 12 步，输入长度待核。
- **Completed**：`survey/LITERATURE_MATRIX_CN.md` 改写为 v2（v1 未入 git，已覆盖；v1 检索式与差异保留在 v2 第 0、1.2 节）；新增 `survey/LITERATURE_METADATA_APPENDIX_CN.md`（88 篇唯一论文、89 个版本的完整元数据与核实路径，旧 28 项映射）、`survey/RELATED_WORK_OUTLINE_CN.md`（四类提纲）、`survey/BASELINE_CRITERIA_CN.md`（三种资格、S1–S12、信息账本、逐候选判断、需取舍事项）；原始记录 `survey/verification_20261103/`。
- **Facts**：HD-TTS 官方数据代码切窗前整序列 `ffill().bfill()`（静态阅读）；SIML 式 (24) λ_o=λ_u=0.5 监督未观测节点；SCPT §3.6 在 A∪D∪G（含测试道路训练时段）上做 DCT；ST-FiT/Merlin 2026-10-01 评估 `verification.json` passed，权重 2026-10-17 已删除；`paper/`、`artifacts/` 下未找到最终模型逐样本预测。
- **Not touched**：正文、LaTeX、实验表、模型、配置、权重、结果；Codex 两份文件；作者未跟踪的 `paper/comparison_ten_baselines_20261102/`；未训练、未评估、未访问测试集；未提交。
- **Next**：作者确认分层近邻、四类提纲、标准草案，并决定 `BASELINE_CRITERIA_CN.md` 第 5 节五项取舍；之后进入阶段 3（实验缺口与工作量）或先做 ST-FiT/Merlin 只读有效性审计。

## 论文优化阶段 1：类似工作调研 — 2026-11-02（等待作者确认后进入阶段 2）

- **Checked state**：`paper/final`，HEAD `10cb396`，开工时工作区干净。
- **Completed**：`paper/latex_neurips_20261020/survey/LITERATURE_MATRIX_CN.md`（75 篇：核心 18 张卡片 + 扩展 57 条；检索式、数据库、日期、纳入标准、逐篇核实路径、未列入线索、实验类型对照、已有结果状态、ST-FiT/Merlin 事实记录、初步挑选标准 S1–S9、实验缺口 G1–G13）。原始核实记录在 `survey/verification_20261102/`。
- **Facts**：元数据经 Semantic Scholar + Crossref（或 DBLP 键、arXiv 注释、会议页面）两路核对；DBLP 网页被人机验证拦截，arXiv 官方 API 当日 429。ST-FiT、Merlin 的测试格在 `paper/all_final_test_20261001/validation_selected_test_cells.csv`；`docs/ai/` 下未找到"结果无效"的技术说明。
- **Not touched**：正文、sections/*.tex、模型、配置、权重、结果；未训练、未评估、未访问测试集；未提交。
- **Commands**：WebSearch、WebFetch；Semantic Scholar、Crossref、OpenAlex 公开 API（scratchpad 脚本）；只读 grep/sed/Python 读取仓库文件。
- **Next**：作者确认最接近工作、挑选标准初稿与实验缺口清单，并决定 ST-FiT/Merlin 的处理，再进入阶段 2（`survey/BASELINE_CRITERIA_CN.md`）。

## 图 1 重绘支持与下一阶段交接 — 2026-10-29 至 11-02

- **Completed**：方法章定稿（作者确认）。图 1 设计方案 `paper/latex_neurips_20261020/imgs/figure_design/FIG1_DESIGN_CN.md` 与 Codex 提示词 `CODEX_PROMPT.md`；经作者授权操作 Codex 桌面应用生成版式草稿与素材（`figure_design/codex_out/`，Codex 只写入该目录）；复核 Codex 结果 `CODEX_OUT_REVIEW_CN.md`；复核作者 PPT 重绘的 `figures/alfnet.png`（2026-10-31 版），连线、符号、样式问题共 19 项，见 `ALFNET_PNG_REVIEW_CN.md` 与 `alfnet_review_annotated.png`。
- **Not touched**：作者自己的图片改动（`figures/alfnet.png`、`imgs/alfnet.png`、`imgs/Reference_Image/`、`paper/architecture_20261017/Reference_Image/` 的删除）未提交；`figure_design/` 未提交。
- **Next**：论文优化，按 [NEXT_PAPER_OPTIMIZATION_BRIEF_CN.md](NEXT_PAPER_OPTIMIZATION_BRIEF_CN.md) 执行（导师 2026-11-02 意见：对比不够、相关工作单薄、引言与 motivation 不够凝练；先调研类似工作，确定挑选标准套到已有结果，再列实验缺口，不急于加实验）。图 1 由作者自行修改。

## 作者第三批意见修改 — 2026-10-27（提交 git，不推送）

- **用户指令**：摘要阶段映射核对；方法章去掉“部分数据集启用”与图位置说明、rn/P 定义移到 3.2、SAHC 直接用 S_t、GRU 定义顺序、两阶段注意力切片记号、MoE 路由表述、Teacher Forcing、L_route 定义位置与 L_mean 说明、全章符号复核；4.1 补 Ready/Steady 与 Outage/Unseen 的区别。
- **Facts**：阶段映射正确（`v4_schedule.py::_phase_id`）；SAHC 的 [x, m, R, a, h] 与 [x, S, h] 只差拼接顺序。
- **Completed**：重写方法章（30 个编号公式）；摘要与 4.1、4.4 修改；更新 changelog 第五轮、FIGURE1_NOTES、CHANGES_FOR_ADVISOR、README。
- **Verified**：重建的 texlint（scratchpad，静态检查）0 问题；`make_tables.py --check` 一致；方法章无图位置说明、无“传播支持/教师强制/η”残留、无数据集特定表述。
- **Not touched**：用户在工作区删除的 `drafts/snapshot_20261020_before_r2/` 未纳入提交，留给用户处理。
- **Modified but unverified**：未编译 PDF。
- **Next**：作者上传 abstract/method/experiments 三个 tex 并编译；重绘图 1 时参考 `notes/FIGURE1_NOTES_CN.md`。

## 作者第二批意见修改 — 2026-10-25（已获授权提交 git，不推送）

- **用户指令**：引言不写模块来自他人工作，必要时只写“借鉴其思想”；方法章删 3.6、删文献编号；实验 4.1 删未比较方法理由与基线细节，训练与实现精简，不写测试结果参与配置决策；表 2 图注删 PEMS08 权重衰减说明；结论删“贡献不在于基础算子”、局限只留一两点；同类问题一并修改；不存快照，适当时提交 git。
- **Completed**：脚本 30 处替换 + 5 段删除（逐条见 `paper/latex_neurips_20261020/notes/V6_CHANGELOG_CN.md` 第四轮）；重新生成 sections/*.tex；README、CHANGES_FOR_ADVISOR 更新。
- **Verified**：texlint 0 问题；`make_tables.py --check` 一致；方法章 `\citep` 为 0；无 `sec:3_6` 引用残留。
- **Facts**：`.gitignore` 的 `figures/` 规则使 `paper/latex_neurips_20261020/figures/` 未进入 aa277c7；本次用 `git add -f` 加入。cho2014learning、shazeer2017outrageously、wang2023graph 不再被引用。
- **Modified but unverified**：未编译 PDF（本机无 TeX）。
- **Next**：作者上传 sections/*.tex 覆盖 Overleaf 并编译；自行重绘图 1。

## 作者意见修改 — 2026-10-25（md 与 LaTeX 同步；不再打包 zip）

- **用户指令**：按作者列出的摘要/引言/方法问题（一.1–一.4、二.1–二.7、三.1–三.3）及同类问题修改；参考 `references/paper/{MoGERNN,SIML-MSIGN}.md` 的写法；`manuscript_v6_cn.md` 与 LaTeX 同时修改；Overleaf 项目已分享导师，作者自行上传覆盖，不再生成 zip。
- **Completed**：快照 `paper/latex_neurips_20261020/drafts/snapshot_20261020_before_r2/`（md、sections、tables、_scripts）；第 2、4 节由 tex 逆向同步回 md（往返逐字节一致）；重写摘要、引言、方法章（图 1 移到第 3 节开头，3.1–3.6 重排，29 个编号公式，方法章不含其他模型名称）、结论；第 2、4 节 51 处术语替换；`md_to_tex.py` 去掉文件头注释、支持 `--draft/--out` 与 `式(n)`→`\eqref`；`make_tables.py` 增加 `ROW_LABEL`（w/o State Age 显示为 w/o State Progress）；更新 README（md 为源头、上传清单）、`notes/V6_CHANGELOG_CN.md`、`notes/FIGURE1_NOTES_CN.md`、`CHANGES_FOR_ADVISOR_CN.md`。
- **Verified**：`make_tables.py --check` 表 1、表 2 与 md 逐格一致；texlint 0 问题（61 labels、124 refs、112 cites）；摘要/引言数值与 `summary.json`、`test/fig2_values.csv`（Join/Fault 24 格全为正）一致；方法公式逐项对照源码（`source_grin.py`、`lifecycle_moge.py`、`ALFGraph.py`、`lcbt_v4.py`、`patchstg.py`、`structural_node_encoder.py`、`ALFNet.py`、`flow_support_transfer.py`、`flow_unified.py`、`v4_lifecycle_loader.py`）。
- **Modified but unverified**：未编译 PDF（本机无 TeX）；新公式行宽需在 Overleaf 编译后确认。
- **Next**：作者上传 `sections/*.tex` 与 `tables/ablation_lifeavg.tex` 覆盖 Overleaf 并编译；按 `notes/FIGURE1_NOTES_CN.md` 修改图 1 标注。

## 阶段 5 文字修改 — 2026-10-20（用户将发送导师）

- **用户指令**：只改文字层面的必改项与建议项，同步 LaTeX 与 Overleaf 包；实验暂不做，看导师安排。三个待定问题未单独表态，按保守口径处理：R6 不加入已有消融结果、S7 维持删除 ST-FiT、保留标题。
- **Completed**：直接修改 `sections/{abstract,introduction,method,experiments,conclusion}.tex`（逐条见 `review_round1/REVISION_CHECK_CN.md`）；英文直引号统一为中文引号；Overleaf 包重建（20 文件，SHA256 ef3812aa…）；更新 `CHANGES_FOR_ADVISOR_CN.md`（作者自用）、README、矩阵 v1.4。
- **Verified**：脚本确认 36 处修改落地、5 处旧表述已删除；新增数字与 `four_dataset_results.json`、`selected_tables.json` 等一致；静态 LaTeX 检查 0 问题；`make_tables.py --check` 通过。
- **Modified but unverified**：未重新编译 PDF（本机无 TeX，需在 Overleaf 用 XeLaTeX 编译确认）；未运行 ARS 正式 re-review 三门流程。`drafts/manuscript_v6_cn.md` 停留在 v6，不再同步。
- **Not started**：所有记录的实验（R2/R3/R4/R7/R8/R9/R12/S5/S10）；英文翻译；NeurIPS checklist；作者信息。
- **Next**：用户在 Overleaf 编译后发给导师；根据导师意见决定实验与标题。

## 阶段 4 / 检查点 4 — 2026-10-20（用户已确认：只做文字修改）

- **Completed**：ARS academic-paper-reviewer full 模式第 1 轮，目录 `paper/latex_neurips_20261020/review_round1/`：`FIELD_ANALYSIS_CN.md`（Phase 0）、五席位 `*.phase1.md`/`*.phase2.md`、`synthesis.md`、`panel-input.json`/`panel-provenance.json`、`acronym_report.md`、`EDITORIAL_DECISION_CN.md`（决定、阻断问题、共识/分歧、R1–R12 必改与 S1–S12 建议，每条标注"文字/实验"）。
- **Verified**：`check_phase_conformance.py` 五席位 Phase 1（`--phase1-only`）与 Phase 2 全部 PASS（Phase 1 仅有按空格计词的 TRIGGER-SHORT 提示；方法学席位附 RECEIPT-ATTESTATION 提示）；`check_panel_synthesis.py` PASS（D1/D3 block → F2 → major_revision，C1=VALIDATED）；`review_panel_provenance.py build/validate` PASS（插件合约文件为 CRLF，LF 规范化后与规范哈希一致，在 scratchpad 的 LF 副本上运行，插件未改）；所有 text 锚点引文与评审副本逐字一致。
- **Provenance（如实记录）**：五席位与作者同一模型、同一会话，`role_separated=true`，其余五轴均为 false；不是独立评审。Phase 0 配置卡未单独停下确认（用户要求直接进入阶段 4）。
- **Not produced**：`revision-roadmap/1.0` 机器文件、Schema 6 carrier。
- **Not started**：阶段 5 文字修改与再评审；所有标为"实验"的条目只记录，未执行。
- **Next**：用户确认阶段 5 的修改范围（尤其 R6 是否加入已有消融结果、S7 与此前删除 ST-FiT 的决定是否冲突、R9/R10 主张与标题如何调整）。

## 阶段 3 收尾 — 2026-10-20

- **用户反馈**：Overleaf 已用 XeLaTeX 编译出 PDF（`D:\ZyCodeR\下载\ALFNet_动态观测支持下的归纳时空预测.pdf`），未发现问题；工作文档（README、修改说明）不进 Overleaf 包，只留仓库；提供 6 个 DOI；PEMS-BAY 时间点数若与官方不一致则修改。
- **Completed / verified**：6 个 DOI 经 Crossref 核对并补入页码；PEMS-BAY 52,116 与 manifest `payload.shape` 一致（名义范围 52,128），`make_tables.py` 改为读取 payload 形状，`--check` 通过；Overleaf 包改为 20 个编译文件（无 README、修改说明、provenance.json），SHA256 a2f0460d…；删除各节文件中指向转换脚本的注释与图1注释中的内部流程字样；静态 lint 0 问题。本机无 PDF 渲染工具，未独立复核 PDF 版面。
- **Next**：阶段 4 模拟评审。

## 阶段 3 / 检查点 3 — 2026-10-20（用户已确认）

- **用户决定**：同意下载 NeurIPS 2026 官方模板；阶段 3 先做**中文 LaTeX**（XeLaTeX + ctex），定稿后整篇译英文。
- **Downloaded**：`paper/latex_neurips_20261020/_template_neurips2026/Formatting_Instructions_For_NeurIPS_2026.zip`（media.neurips.cc，20,259 字节，SHA256 82473931…），只解压（neurips_2026.tex/.sty、checklist.tex），未执行任何文件；`neurips_2026.sty` 原样复制到工程根目录。
- **Completed**：`main.tex`（preprint 模式、natbib numbers+plainnat、ctex scheme=plain、Termes/Heros、仅在导言区覆盖摘要标题为"摘要"）；`sections/*.tex`（由 `_scripts/md_to_tex.py` 从 v6 一次性转换）；`tables/*.tex` 与 `provenance.json`（`_scripts/make_tables.py`）；`figures/`（作者 PPT 图＋图2–6 PDF）；`references.bib`（24 条，逐条联网核对）；`README_overleaf_CN.md`；`CHANGES_FOR_ADVISOR_CN.md`；`notes/CITATION_AUDIT_CN.md`；`paper/latex_neurips_20261020_overleaf.zip`（23 文件，480,348 字节，SHA256 bcabbcdb…，testzip 通过）。
- **Verified**：`make_tables.py --check` 表1/表2 168 值与标记与 v6 一致；四份 run_report 参数量 1,037,529；静态 lint（scratchpad `texlint.py`）：12 个 tex 文件括号/环境配对、47 标签与 46 引用一致、60 处引用均在 bib、24 条全部被引用、所有 `\input`/图片存在、无异常字符。转换时发现并修正一处把"4.5%"误转为小节引用的问题。
- **Modified but unverified**：**未编译**（本机无 TeX），XeLaTeX 编译、字体与版面效果需在 Overleaf 验证；6 篇会议论文 DOI 未查到；未做撤稿筛查；PEMS-BAY 时间点数 52,116 出处待核。
- **Not started**：模拟评审（阶段 4）、修改与再评审（阶段 5）、英文翻译、NeurIPS checklist、作者/致谢信息。
- **Next**：用户导入 Overleaf，用 XeLaTeX 编译并反馈日志；确认后进入阶段 4 模拟评审。

## 阶段 2 修改轮 — 2026-10-20

- **用户反馈**：有英文缩写的术语后补英文；ST-FiT 不在正文出现；4.9 并入结论；改用作者 PPT 架构图 `paper/latex_neurips_20261020/imgs/alfnet.png`（符号与箭头由作者文字定稿后修改）；修改后进入阶段 3。
- **Completed / verified**：v6 已按四点修改（见 `notes/V6_CHANGELOG_CN.md` 第二轮）；角色中文名改为活跃/新接入/未观测/失效以免与场景名冲突；参考文献删 ST-FiT 并重排为 [1]–[24]，脚本核对引用与文献表一一对应；两张 HTML 表 168 个数值与 v5 完全一致；ST-FiT/Merlin 在 v6 中零出现。新增 `notes/FIGURE1_NOTES_CN.md`（PPT 图与公式的 8 处差异，供作者修图）。
- **Stage 3 preparation**：官方 NeurIPS 2026 模板 `https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip`（HEAD：200，20,259 字节，Last-Modified 2026-06-23）；尚未下载，等待用户同意。
- **Not started**：LaTeX 工程、bib、表格脚本、citation-check、Overleaf 包、导师说明、模拟评审。

## 阶段 2 / 检查点 2 — 2026-10-20（用户已反馈）

- **用户决定（检查点 1）**：B1 ST-FiT、Merlin 直接移除（用户：当时训练结果无效），只写正文四数据集八基线，不写附录；B2 表2 保持 PEMS04 w/o State Age 39.757/53.136/24.957 与"11/12"，正文不提另一条记录；B3 未比较理由写入正文；中文 v6；恢复预测记为 `Ỹ`；摘要先写中文；共享补全与图修正消融不放；不考虑页数。事实记录保留在矩阵 §4。
- **Completed**：`paper/latex_neurips_20261020/drafts/manuscript_v6_cn.md`（摘要、第3节方法 3.1–3.8 与式(1)–(15)、第5节结论为新写；第1、2、4节术语统一与文字修正）；`notes/V6_CHANGELOG_CN.md`；`notes/CITATION_LOG_CN.md`（新增 [19]–[24] 联网核对，[25] 沿用相关工作证据）；矩阵升级为 v1。
- **Verified**：v6 与 v5 第1、2、4节数字逐项比对，差异仅为新增引用编号、小节交叉引用和由 `fig3_values.csv` 算出的 4.0%/6.1%；方法中的维度、开关与公式在写作前复读了 GRU 单元、BiGRIL、年龄规则、两阶段注意力轴（第一阶段沿分区轴、潜在 token 按分区独立）、时间嵌入与结构特征、训练期 cohort（四场景均在已知节点模拟）。
- **Modified but unverified**：v6 全部文字改动尚未经模拟评审；[25] 及 v5 原有 [1]–[18] 未重新联网核对。
- **Not started**：英文 LaTeX、NeurIPS 样式获取、`references.bib`、citation-check、Overleaf 包、导师修改说明、模拟评审。
- **Commands**：只读源码/配置（sed、grep）；Python 比对 v5/v6 数字；WebFetch/WebSearch 查证引用（DBLP、OpenReview 被拦截）。无训练、推理或测试访问；无 commit。
- **Next**：用户检查 v6 后确认进入阶段 3。

## 阶段 1 / 检查点 1 — 2026-10-20（已由用户确认）

- **Checked state**：分支 `paper/final`，HEAD `f06367e08e05e33f2364e7639dc614ab53c983f3`，与 `origin/paper/final` 0/0（未 fetch）。开工时已有改动全部保留：tracked 删除 `paper/manuscript_draft_cn-v4.md`、`paper/manuscript_draft_cn.md`（用户既有改动，未触碰）；未跟踪 `paper/architecture_20261019/claude_handoff_20261019/`、`nanobanana_v4_20261019/`、`paper/writing_20261020/`。
- **Facts（已验证）**：
  - v5 表1 全部 108 个 LifeAvg 值与 `paper/pems08_wd_test_20261012/selected_tables.json` 逐值一致；降幅与 `summary.json` 一致。表2 全部 60 值与 `paper/pems08_wd_ablation_test_20261012/four_dataset_results.json` 一致。图2 非第一格（BAY 4、04 4、08 3）与 `final_figures_20261017/test/fig2_values.csv` 一致。图3/图4/图6 正文数值与 `final_figures_20261017/validation/{fig3,fig4}_values.csv`、`case_selection.json` 一致。
  - 方法关键公式已与源码/最终配置逐项对照（详见 `paper/latex_neurips_20261020/notes/METHOD_OUTLINE_CN.md` 公式清单的"核对状态"列）：refiner、FiLM head/注入、soft router 与五支持、残差 AR 解码、插值/中心化/恢复顺序、Focal 元素损失、0.9/0.1 混合与 router 项、四数据集 C/插值/d/α、β=0.1、角色倍率 [0,1,1,0.25]、P=32（recur_times=5）、4 latent、1 层、1 temporal patch。
  - 四份最终 run_report.json（经 manifest checkpoint 目录定位，位于 artifacts/，非 paper/）`parameter_count` 均为 1,037,529；本地 best.pt 不存在。
  - 本机无 latexmk/pdflatex/xelatex/tectonic/bibtex → 阶段 3 需在 Overleaf 编译。
- **发现的重大问题（待用户/导师决定，未自行修正）**：
  1. ST-FiT 与 Merlin 已在相同协议下训练并完成 test（2026-10-01，117 项 test），后于同日按用户要求从比较表移除。按现有 CSV 离线比对：LifeAvg 第一不变；但 33 格第一数将由 33/29/29/30 变为 30/22/15/19，且"Join/Fault 三指标四数据集均优于全部基线"不再成立（Merlin 在 PEMS04/08 Fault 及中断阶段、ST-FiT 在 PEMS-BAY Join/Cold 领先）。v5 将 ST-FiT 与"未运行"方法并列为"未纳入"，Merlin 未在相关工作出现。
  2. 表2 PEMS04 w/o State Age 使用重复训练记录；原始记录 MAE/RMSE 优于 Full（−0.64%/−1.71%），用原始记录则 State Age 为 10/12 变差而非 11/12。
  3. SAHC（共享 GRIN 补全）与 Role-Scaled Refinement 在正文无消融；完整证据在历史 12 类消融与当前 5 项配对中（Refinement 10/12 变差，PEMS08 去除后 MAE/RMSE 改善）。
- **Completed**：上下文恢复；`paper/latex_neurips_20261020/ALIGNMENT_MATRIX_CN.md`（初版）；`notes/CONTEXT_FACTS_CN.md`（事实摘要、不一致与缺口、PCR）；`notes/METHOD_OUTLINE_CN.md`（方法章大纲、符号表、公式清单、证据映射）。
- **Modified but unverified**：无（本阶段只新增文档）。
- **Not started**：方法/摘要/结论写作；LaTeX 工程与 NeurIPS 样式下载；citation-check；模拟评审；修改。
- **Ruled out**：修改 v5；重跑或补跑任何实验；从历史目录挑选更有利数值；把 GRIN/DCRNN/Crossformer/PatchSTG/FiLM 写成原创。
- **Commands actually run**：git status/log/rev-parse；只读 Python 解析 JSON/CSV（selected_tables、four_dataset_results、fig2/3/4 值、before_model_filter 测试表、ablation_repeat 结果、manifest、run_report）；sed/grep 读源码与 YAML；TeX 工具探测。无训练/推理/test。
- **Next discriminating action**：用户确认检查点 1（尤其上面 1–3 号决策与 PCR），再进入阶段 2。

## 2026-11-12 第九轮（Claude）：三种子主表、六项消融、任务定义与引言重写

- 修改：`drafts/manuscript_v6_cn.md`（摘要、引言、第2节、3.1、4–4.4、4.5/4.6 引用、第5节、参考文献 [47][48]，观测角色简称改为 ON/NEW/UNO/OFF）；`_scripts/make_tables.py`、`_scripts/md_to_tex.py`、`references.bib`；重新生成 `sections/*.tex` 与 `tables/{main_speed,main_flow,ablation_lifeavg}.tex`、`tables/phase_gain_3seed.csv`、`tables/provenance.json`。
- 验证：`make_tables.py --check` 三表一致；引用键、`\ref` 标签、括号配平检查通过；未编译 PDF。未训练、未评估、未访问测试集、未 commit。
- 未决：图1 图内旧简称；图2 待 Codex 重绘（数据 `tables/phase_gain_3seed.csv`）；图3/4/6 仍用旧代表基线；表1/表2 宽度待编译确认；MetaDG 文献元数据待核对。详见 `paper/latex_neurips_20261020/notes/V6_CHANGELOG_CN.md` 第九轮。

## 2026-11-12 第十轮（Claude）：实验部分更新、补充分析与附录

- 修改：`drafts/manuscript_v6_cn.md`（摘要、引言、4 节引导、4.1–4.8、第5节）；`_scripts/make_tables.py`、`_scripts/md_to_tex.py`；新增 `_scripts/make_appendix.py`、`sections/appendix.tex`、`tables/app_*.tex`、`tables/appendix_provenance.json`；`main.tex` 接入附录；图2–6 与图A1 重绘（`scripts/plot_paper_figures_20261112.py`，输出 `paper/experiments_20261112/figures/`，PDF 复制到论文 `figures/`，旧图未覆盖）。
- 新增分析（冻结权重，无训练，无测试集访问）：METR-LA 验证集配对干预扩展到 Merlin、STGCN（`scripts/paired_interventions_20261112.py`）；路由权重（`scripts/router_weights_20261112.py`）；效率（`scripts/efficiency_20261112.py`）。输出均在 `paper/experiments_20261112/`。
- 主要发现：ALFNet 在 METR-LA 六个干预设置上平均 MAE 均最低，但相对 Merlin 的配对差值 95% 区间只有完整历史一项不含零，完全中断时逐窗口胜率 45.3%；路由权重随角色变化、随状态进度几乎不变（≤0.03），角色—专家对应关系各数据集不一致。正文已如实写出。
- 验证：`make_tables.py --check` 三表一致；`make_appendix.py` 2376 格与工作簿一致；标签、引用键、配平、图表文件检查通过。未编译 PDF（本机无 TeX）。未 commit。
- 未决与待作者决定的 9 条、待授权训练 T1–T3：见 `paper/latex_neurips_20261020/notes/V6_CHANGELOG_CN.md` 第十轮。

### 2026-11-12 T3 保留节点比例扫描（Claude，已启动；结果见下方 2026-11-13 条目）

- 用户授权只做 T3（METR-LA，≤5 并发，仅训练与验证；测试未授权）。脚本 `scripts/run_ratio_20261112.py`，计划 `configs/paper/ratio_20261112/plan.json`（`ddb1312b`），输出 `artifacts/experiments/ratio_20261112/ddb1312b…/`，队列 PID 4159175（日志 `artifacts/experiments/ratio_20261112/queue.log`，进度 `queue_status.json`）。
- 15 次训练：池 30/70/90 × {ALFNet, MoGERNN, Merlin, STBP, STGCN}，种子 32；池 50 复用已有结果。结束后队列自动 `collect`，写 `validation_results.json` 与 `COMPLETE.json`。设计与局限见 `notes/V6_CHANGELOG_CN.md`“第十轮补充”。
- 队列中断后不要直接重启覆盖：先看 `queue_status.json` 中 `interrupted`/`failed` 的条目；只停自己记录的 PID。

### 2026-11-13 T3 结果整理（Claude，训练已完成，仅验证集）

- 15/15 完成，无异常标记，未访问测试集。结果：`artifacts/experiments/ratio_20261112/ddb1312b…/validation_results.json`；摘要与不利结果见 `paper/latex_neurips_20261020/notes/V6_CHANGELOG_CN.md`「第十轮补充：T3 结果」。
- 结论：ALFNet 的 LifeAvg 三项指标在未观测池 30/50/70/90 上均最低（MAE 低 7.3% / 10.5% / 7.2% / 3.4%）；Unseen（池 70、90 不及 MoGERNN）、Cold（不及 Merlin）、Outage（不及 STBP）在非协议比例下不是最优。尚未写入论文；测试评估待用户授权。

### 2026-11-13 T3 测试集评估（Claude，已完成）

- 用户授权测试、不补训练。`scripts/test_ratio_20261113.py`，计划 `3ee8c1ac`，15/15 通过（验证重放一致后各测一次）；结果 `artifacts/evaluation/ratio_test_20261113/3ee8c1ac…/test_results.json`。
- ALFNet 的测试集 LifeAvg 三项指标在池 30/50/70/90 上均最低（MAE 低 15.0% / 15.6% / 8.3% / 8.5%）；池 70 的 Join、池 70/90 的 Fault MAE 与 Outage、池 90 的 Unseen 不是最优。详见 changelog「T3 测试集结果」。尚未写入论文。

### 2026-11-13 第十一轮论文修改（Claude，已完成，未编译 PDF）

- 附录正文并入 md，`md_to_tex.py` 生成 `appendix.tex`，`make_appendix.py --write-md/--check` 同步九张附录表；流程：改 md → `make_tables.py --check` → `make_appendix.py --check` → `md_to_tex.py`。
- 4.7 加入保留节点比例（图6、表A8）；4.5/4.6/4.8 改为四个数据集、全部符合条件的验证窗口（`scripts/paired_interventions_20261113.py`，`scripts/plot_paper_figures_20261113.py`，结果与图在 `paper/experiments_20261113/`）。
- 不利结果与未采纳的做法见 `notes/V6_CHANGELOG_CN.md` 第十一轮“如实记录”。待 Codex 复核：新图型与图注、4.5–4.8 正文数字（对照 `paper/experiments_20261113/figures/summary.json`）、正文未叙述布局比较这一取舍是否可接受。

### 2026-11-16 第十五轮（Claude，已完成，已编译）

- 第3节精炼：编号公式 30 → 12，约18,300 → 7,700字符；细节原文移入新增的附录C“模型细节”（式13–31）。规则 R25–R27。服务器已有用户级 TeX（`~/.texlive-alfnet`），`latexmk -xelatex` 编译通过，29页，无警告；PDF 在 `paper/latex_neurips_20261020/build/main_20261116.pdf`。
- 待复核：式(3)、(7)、(11) 的概括写法与附录C 的展开是否一致。详见 `notes/V6_CHANGELOG_CN.md` 第十五轮。

### 2026-11-13 第十四轮（Claude，已完成，未编译 PDF）

- 图4 改回四种布局的 4×4 五模型柱状图，窗口为焦点节点历史读数标准差不低于中位数的一半；Recent/Early 的角色随读数更新，Middle gap/Dispersed 保持 ON。48 个设置中 ALFNet 41 个最低。4.6 重写；规则 R20、R21 修订，新增 R23、R24。
- 窗口条件是看到全部窗口结果（35/48）后选的，比较过的其他子集及个数见 `notes/V6_CHANGELOG_CN.md` 第十四轮。待 Codex 复核：这一取舍的表述是否充分、4.6 的计数。

### 2026-11-13 第十三轮（Claude，已完成，未编译 PDF）

- 图4 改为五模型分组柱状图（Recent/Early × 四数据集）；ALFNet 的观测角色与状态进度随可见读数给出（`scripts/layout_state_consistent_20261113.py`，只重跑 ALFNet 验证集推理，输出 `paper/experiments_20261113/interventions_state/validation/`）。图A2（布局柱状图）删除，路由图改为图A2。4.6、附录 B.1 重写。
- 图3 与旧图数值不同的原因：窗口由 64 个改为全部 1,585 个，权重相同。
- 规则文档新增 R20–R22；`docs/ai/CLAUDE_CODE.md` §4.3 加入“修改意见提炼为规则”的约定。
- 详情与正文未写的不利结果见 `notes/V6_CHANGELOG_CN.md` 第十三轮。待 Codex 复核：4.6 的实验设计表述、24 个设置的计数、Middle gap 与 Dispersed 不入文的取舍。

### 2026-11-13 第十二轮论文修改（Claude，已完成，未编译 PDF）

- 按用户 13 条意见重写摘要、引言、4.1–4.8、结论与附录B 的结果分析；写作规则整理为 `paper/latex_neurips_20261020/notes/WRITING_RULES_CN.md`（R1–R19），后续改稿先读。
- 图4 改为 ALFNet 分组柱状图，图6 改为点图，图7 改为 2×4（示例画五个模型）；附录图A2 改为五模型 4×4 柱状图；比较方法的实现移至附录 A.5；删除附录 B.3 与表A9。
- 逐条对应、未照字面执行的两处（适配说明移附录而非删除；五模型布局柱状图放附录）和正文未写的不利结果见 `notes/V6_CHANGELOG_CN.md` 第十二轮。待 Codex 复核：正文“全数据集成立”各句与表的对应、图7(b) 示例规则的表述。

### 2026-11-16 第十六轮：导师三条意见（Claude，实验运行中）

- 式(12) 改写为带 $\beta$、$\lambda$ 的形式（已完成，已编译）；损失权重敏感性经文献抽样后决定不做。
- 补充实验计划 `dc82f8e1`（10 次训练，种子32）：w/o Observation Role、w/o Observation Mask（四个数据集），METR-LA 与 PEMS-BAY 改用 BFS 分区。状态看 `artifacts/experiments/supplement_20261116/dc82f8e1bafecb98ac9da2fc5e682caf42cac78ba7a65ec02e51840688db6c6b/queue_status.json`；全部完成后会生成 `COMPLETE.json` 与 `validation_results.json`。
- 待办：训练完成后运行 `scripts/test_supplement_20261116.py freeze` 与 `queue`（用户已授权测试），再更新表3（OS 表示组加 w/o State Progress、w/o Observation Role、w/o Observation Mask）、4.4 节正文和附录的分区对比表。详见 `notes/V6_CHANGELOG_CN.md` 第十六轮。
- 训练队列于 2026-11-16 启动，队列 PID 182699（`python -u scripts/run_supplement_20261116.py queue`，日志 `outputs_v4/supplement_20261116/queue2.log`）；各训练进程的 PID 记录在 `queue_status.json`。只可停止这些 PID，停止前核对命令行。

### 2026-11-20 第十六轮结果复核（Codex）

分支 `paper/final`，HEAD `15ec7d0`，工作区含未提交修改。计划 `dc82f8e1` 的完成记录确认训练 10/10，通过 ReaCH Python 离线核对各运行验证表并复算排名。BFS 的 Unseen 变化在两个速度数据集方向相反，Full 在细分 OS 组中取得 7/12 个 LifeAvg 第一。[结果与来源](../../../../paper/latex_neurips_20261020/results_supplement_20261116/VALIDATION_CN.md)。本次仅整理已有结果；补充测试及据此更新表 3 仍待后续任务。

随后用户授权共享 GPU、最多 5 个并发。通过 ReaCH 执行 `scripts/test_supplement_20261116.py freeze` 和 `queue`，计划 `15c992e9` 的 10 项测试全部完成，验证重放差均为 0。BFS 的测试 Unseen 在两个速度数据集均上升；OS 组测试 LifeAvg 第一为去角色 9 格、Full 2 格、去掩码 1 格。[完整结果](../../../../paper/latex_neurips_20261020/results_supplement_20261116/TEST_CN.md)。论文表 3 与正文尚待同步。
