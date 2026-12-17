# Changelog

## T8 音乐工作室 2.3.1 · 2026-12-17

- 首页状态卡自动检查工作室正式版。可手动重新检查，确认后校验更新包、备份程序并在原端口重启。
- 有任务时阻止升级，新版本启动失败时尝试恢复旧版。保留项目、音色、模型和作品。
- 现有 2.x 用户先用本版代码包手动升级一次。工作室和 ComfyUI 节点使用独立的更新渠道。

## T8 音乐工作室 2.3.0 · 2026-12-16

- 支持原版 YuE2-3B 和 goldhub 4.6B v2 目录权重。原工作流默认使用 3B。
- 生成、翻唱、训练、检查点和风格 LoRA 校验底模身份。可用 ABC 在两种底模间重新演唱。
- 根据可用显存分阶段加载。修复部分 Windows 版 PyTorch 未编译 FlashAttention 时的推理失败。
- 在原工作室的 YuE2 引擎旁切换底模。更新包保留用户模型和项目，完整版增加 4.6B v2。

## T8 音乐工作室 2.2.1 · 2026-12-15

- 在训练工作台和 RVC 训练项目旁新增「训练指南」。ACE 指南会根据 ABC、Music 或 DiT 显示对应的素材要求、参数建议和试听方法。
- 使用说明新增分组示例、训练排查和新歌词对照方法。支持从 2.2.0 就地升级和回退。

## T8 音乐工作室 2.2.0 · 2026-12-15

- ACE 支持逐首添加对齐的 ABC 条件，微调末尾 1、4 或 8 层，秩最高 64。
- 可保存多份权重、按验证表现早停，并在歌曲创作中分别调节音乐和声学 LoRA。

## T8 音乐工作室 2.1.1 · 2026-12-15

- ACE Music 和 DiT 支持使用完整混音录音训练，需另装个人非商业研究用的编码组件。保留离线存档和 ABC 训练。
- 盲听支持整曲及原录音对照，可检查 A、B 两版的实际时长。单曲最长 600 秒。
- 更新包支持 2.1.0，保留原项目、素材和已训练的适配器。

## T8 音乐工作室 2.1.0 · 2026-12-14

- 训练工作台新增 ACE Flash LoRA，支持授权录音转谱、ABC 训练对和完整 ACE 存档。
- 增加同种子盲听、参考录音、检查点选择、训练报告、创作加载和独立 BF16 模型导出。
- 可从 v2.0.10 升级，保留原有 YuE2 和 RVC 功能。

## T8 音乐工作室 2.0.10 · 2026-12-12

- 修复任务历史只显示第一版歌曲、部分完成状态不明确及旧版时长字段导致列表无法打开的问题。支持逐版下载及从历史记录下载已有的转谱和编曲文件。
- 刷新列表时保留未变化任务的试听、分轨和日志状态。普通任务和 ACE 任务都能在其他作品播放时更新进度。
- 修复长名称和多版本卡片造成的页面横向溢出。可见播放器按需读取时长，带特殊字符的文件名可传递给 MIDI 编辑器。


## T8 音乐工作室 2.0.9 · 2026-12-12

- 修复 MIDI 撤销或重做时歌名、歌词和参数回退，空音高被写成 0，新增和弦超出默认试听范围等问题。支持 Shift 再次点击取消选择。
- 钢琴卷帘只绘制可见部分，横向滚动时固定琴键，改善窄屏音名显示。修复重载失败仍显示旧文档和错误下载入口的问题。
- 新建、复制、入库、旋律转 ABC 防止重复提交。发送到已有乐谱前确认替换，检查期间发生编辑时拦截过期的生成或转换结果。

## T8 音乐工作室 2.0.8 · 2026-12-12

- 修复 ABC 首尾空行导致无法翻页、连续点击重复提交和跨项目返回后按钮卡住的问题。乐谱导听会预读时长，窄屏下可看清创作方式，关闭弹窗后键盘焦点回到原按钮。
- 填回 ACE 参数保留自动时长、种子 0 和小数 BPM。分开保存 vLLM 的草稿加速选择，提交前校验时长、BPM 和 AB3 步数。
- 上传原曲期间若 ACE 转谱不可用，提示重新提交，避免自动改用其他引擎执行。
- 仅支持按小节重做时隐藏时间控件，校验小节切点。旧记录的音频或谱面路径失效时保留可用操作并提示。

## T8 音乐工作室 2.0.7 · 2026-12-12

- 修复歌曲风格训练的公共歌词被重置、隐藏文本误提交和跨页验证集划分被改动的问题。缺少逐首文本时定位到对应歌曲。窄屏可以完整显示设置和试听控件。
- 校验训练参数，保留曲风和歌词用于检查点试听。存储空间不足时提示并保留本页修改。素材读取失败时拦截旧请求。
- 防止连点重复提交训练和试听，修复检查点列表乱序返回、切换记录残留状态和空验证损失显示成零的问题。更新包支持从 v2.0.6 及已有版本升级。

## T8 音乐工作室 2.0.6 · 2026-12-12

- 修复刷新训练素材时丢失参数、勾选保存失败后界面未还原、切换项目带入待上传文件的问题。导入期间锁定目标，预览失败或改动目录后需重新预览。
- 从资产库发送参考音色后直接显示试听区。修复换声按钮状态、音高预设、无音高模型切换和窄屏长文件名显示。上传期间更换素材会中止旧提交。
- 在任务入队前检查说话人编号、步数、半音和检索参数。合并重复的试听确认提示。支持从 v2.0.5 及已有版本升级。

## T8 音乐工作室 2.0.5 · 2026-12-12

- 修复从资产库发送的 MIDI 被当成空文件的问题。重新编曲显示所选音轨并支持更换、移除和混合上传，防止重复提交或误用旧素材。
- 切换项目保留共享显存设置。修复修改乐谱后仍沿用旧歌词和种子的问题，原计划暂时无法核实时保留草稿。
- 助手发送、撤销和校验支持防重复操作，取消后忽略迟到结果，缩小窗口时可直接看到确认按钮。修复 ACE 恢复有效参数后仍有校验错误的问题。
- 统一任务排队位置、停止和导出状态。更新包兼容 v2.0.4 及既有版本。

## T8 音乐工作室 2.0.4 · 2026-12-12

- 项目列表支持超过 100 个项目，任务记录可筛选已归档项目。新建、归档和恢复前检查草稿保存状态，修复重复导出和项目操作失败无提示的问题。
- 素材编辑合并保存名称、标签和内容，检测其他窗口的修改。新增素材加入项目失败时提示保留位置，修复小窗口中编辑按钮难找的问题。
- 资产库的百分号和下划线按字面搜索。资产库与任务记录在切换筛选后清除勾选，读取失败后支持重试。清理范围遵循任务状态筛选。
- 更新包支持从 v2.0.3 及既有兼容版本升级。

## T8 音乐工作室 2.0.3 · 2026-12-12

- 统一项目、历史、上传预览和 MIDI 试听的播放控制。切换页面会暂停原页面的内嵌音频，底部播放器按实际状态显示暂停、结束或错误。
- 为本地 FLAC 提供按范围读取的 WAV 试听，修复短曲拖动至尾部时播放失败的问题。下载与导出保留原文件。
- 修正 MIDI 小数拍校验、停止后意外起播、续播后的循环起点、文档名称和版本显示。窄屏可直接操作各轨道。
- 同一任务导出期间拦截重复提交。旧版升级范围扩展至 v2.0.2。

## T8 音乐工作室 2.0.2 · 2026-12-12

- 修正项目版本卡片和分页在窄屏、长标题下被裁切的问题。输入项目名称后可按回车保存。
- 缩短刷新页面时可能丢失最后一次编辑的时间窗口。只保存修改过的草稿，保存冲突在当前页面提示。
- 曲风示例、历史作品及文本资产在覆盖已编辑内容前请求确认。导入歌词同步退出纯器乐模式，使用训练好的 YuE2 曲风模型同步切换引擎。
- 更换乐谱后忽略过期校验结果。读取失败的素材不能填入编辑区。修复损坏的收藏设置导致示例无法使用的问题。
- 程序更新包支持 v1.6.14、v2.0.0 及 v2.0.1。升级、回退同时维护安装目录的文件清单。

## T8 音乐工作室 2.0.1 · 2026-12-12

- 修正窄屏导航与按钮排版，明确区分两种引擎的种子、渲染和改编操作。
- 补齐实时阶段、暂停、部分成功和未完成片段的提示。修复重复日志、重复续作提示和空示例操作。
- 异常恢复时复核存档。排队暂停后不再启动隐藏进程，恢复失败后可从有效的原存档再试。
- 复用候选时按该版参数回填并默认生成一首。修正精度切换、草稿持久化、未保存设置校验和乐谱覆盖提示。
- 升级包支持 v1.6.14 和 v2.0.0，沿用原有离线组件。

## T8 音乐工作室 2.0.0 · 2026-12-12

- 歌曲创作与编曲页可选择 YuE2 或 ACE Flash。支持多候选、生成中试听、暂停续作和按秒或谱面重做。
- 乐谱页支持五线谱、钢琴卷帘、导听、ABC、MIDI 与 MusicXML。改编可选两种转谱方式。
- 音色转换和 MIDI 编辑器可以接收 ACE 作品。加强中文路径下的 RVC 索引读写，修复末尾极短音导致整段转谱失败。
- 提供离线组件自检、单独的项目存档清理和本地升级回退。节点发布版本保持独立。

## 1.6.14 - 2026-11-05

- 修复 PATH 缺少 WindowsPowerShell 目录时，启动器报“系统找不到指定的文件”、退出码 4 的问题，改用 Windows 系统目录中的完整路径；兼容 32 位启动器通过 Sysnative 调用系统 PowerShell。
- 同步修复 BAT 启动、安装、模型设置、停止服务和 Python 更新/遗留任务处理中的 PowerShell 路径，不修改用户的全局 PATH；缺少系统组件时给出明确提示。
- 同步发布修复后的 C# 源码与 EXE；Windows 回归覆盖空 PATH、中文空格目录、重复启动、BAT、x86 和更新覆盖后的再次启动，防止后续更新恢复旧实现。
- 修复 Windows 短路径或相对安装路径在更新/回滚时被误判为超出目录，保留规范化后的边界检查。

## 1.6.13 - 2026-10-31

- “旋律与音色”新增“每次随机”：勾选或输入 0 时，为每次新的旋律重制与参考音色翻唱选择安全随机种子，避免连续重复；固定数字继续用于复现。
- 实际种子随任务保存，页面显示最近提交的数字并支持一键填回复现，参考音色结果也显示原歌曲生成种子。
- 随机模式与最近实际种子按项目保存，切页、切换项目和刷新可恢复。切换随机选项不会重新启用运行中的参考音色任务按钮。
- 本次仅调整该工作台页面的种子选择；直接换声、API 与 ComfyUI 的固定种子语义保留，不需要新增模型或运行环境依赖。

## 1.6.12 - 2026-10-26

- 在生成与精确恢复乐谱时提前校验运行时模型身份，避免 VAE 不一致到语义生成完成后才报错。
- 区分运行时缺少哈希与实际权重不一致，报错显示文件位置、期望与实际 SHA-256，以及保留原乐谱重新生成的恢复步骤。
- 增加“检查修复VAE模型.bat”：识别自定义模型目录，正常权重不重复下载，异常时校验固定版本下载并备份旧文件；工作台运行中拒绝替换。

## 1.6.11 - 2026-10-20

- 修复扒谱 ABC 的弱起补齐和原曲开头空白造成的整体位移；默认根据原始识别时间重建音频对齐版，原节拍整理版另存为 `score.notation.abc`，原时间 MIDI 保留。
- 避免把变速原曲的音符直接放进平均速度的拍点中，减少 ABC 随播放时间累积的偏移；ABC 仍受音符网格精度和模型识别精度限制。
- 三轨 MIDI 使用实际检测拍点拟合稳定曲目的 BPM，避免仅用速度估计频点带来的误差；自由速度曲不强行拟合。
- MIDI 编辑器新增可撤销的按毫秒位移、按范围与强度校正起音，并区分保留音频时间的谱面 BPM 校正和播放变速。
- 扒谱结果新增原时间 MIDI、两种 ABC 下载和进入 MIDI 编辑器校对的入口，编辑器保留原音频对照与保存历史。

## 1.6.10 - 2026-10-11

- 资产回收站显示具体训练快照、训练记录、任务、草稿和 MIDI 文档引用，并提供管理入口。
- 训练工作台新增训练记录与快照管理入口，可定位训练并停止运行任务。
- MIDI 文档支持归档后彻底删除编辑历史，释放素材引用；保留已保存的 MIDI 资产、歌曲与生成结果。
- 清理弹窗适配桌面、平板和手机；取消删除保持内容不变。

## 1.6.9 - 2026-09-30

- ABC 原生子集校验失败时显示双声部 group、精确行号、期望标记与实际行内容；`V:Ins` 等仅缺空格的情况给出直接修正提示。
- 乐谱计划页新增免费本地“校验当前 ABC”入口，失败后自动选中出错行，避免提交生成任务后才发现格式问题。
- 修正重新编曲草稿覆盖全局显存加载方式的问题，低显存设置现在会在四个创作页面同步并在刷新后保持。
- README 补充 awesome-YuE 社区生态清单链接与致谢。

## 1.6.8 - 2026-09-20

- 修复 MuLaCover 低显存单批次分支重复取出已弹出的张量，避免触发 `KeyError` 并确保动态显存保护实际生效。

## 1.6.7 - 2026-09-20

- Add a visible VRAM status and cleanup action. The action clears allocator blocks owned by the service process, reports before/after NVIDIA memory, and leaves running isolated workers untouched unless the user explicitly cancels them.
- Pass memory budget and loading mode through MuLaCover remix requests and resume actions. MuLaCover now adapts batch size to the current free VRAM, lowers CFG only in low-memory single-batch mode, and sizes KV caches to the requested song duration instead of always allocating the full 8192-token cache.
- Record the selected memory policy in MuLaCover metadata and improve OOM recovery guidance in the WebUI.

## 1.6.6 - 2026-09-19

- Add the requested Bilibili, YouTube, API signup, RunningHub, portable package and Hugging Face profile links to the studio header, public README and distribution documentation.
- Keep the social and distribution links visible on narrow screens through the existing responsive wrapping layout.



## 1.6.5 - 2026-09-19

- Make the public MuLaCover manifest portable by replacing local absolute paths with model-root-relative paths.
- Pin the installer to the final Hugging Face model tree after the manifest privacy fix.

## 1.6.4 - 2026-09-19

- Mirror the complete YuE2 style-training `regularizer-safe-v1` cache in `t8star/YuE2-Comfy`, including codec, offsets and metadata.
- Add the root `MULACOVER_MODEL_MANIFEST.json` to the model repository so MuLaCover provenance and checksums are available after a clean download.
- Pin the installer to the verified Hugging Face commit containing the new model structure.
- Document the shared model tree and the three root manifests in the installation instructions.

## 1.6.3 - 2026-09-19

- Make the MIDI workspace use the full available width instead of leaving large side gutters.
- Move the MuLaCover generation panel below the editor at medium window widths so the piano roll remains usable.
- Add a real horizontal scroll area for long and zoomed piano-roll timelines.
- Give audio-to-MIDI start, end and BPM inputs equal flexible widths so the BPM field is never clipped.

## 1.6.2 - 2026-09-19

- Keep the most recent audio selection when earlier uploads or asset reads finish late in the same MIDI document.
- Reject generation preparation when the editor switches documents during a check, confirmation or snapshot response; retained fixed inputs remain available.
- Export a requested MIDI role without expanding unrelated tracks or imposing their voice limits on the requested file.
- Synchronize BPM and editor controls during undo/redo, and keep a valid active track when undo removes a newly added chord track.
- Remove only exact matching failed-draft recovery snapshots after the owning page saves successfully, preserving other pages' different unsaved edits.
- Add real-service browser checks for source ordering, document switches, actual tempo export, active-track transposition and shared-storage cleanup, plus a single-role export regression.

## 1.6.1 - 2026-09-19

- Prevent repeated audio-to-MIDI submissions while a document save is pending; failed submissions unlock retry.
- Reset the saved source clip range and recognition BPM when choosing new music, keeping refresh behavior consistent with the displayed range.
- Restore the original melodic channel when changing a percussion track back to melody or chords, including channel-bearing controller messages.
- Keep failed drafts independent across browser tabs; recovering one snapshot removes only matching backups and retains other unsaved edits.
- Name the source-audio player for assistive navigation and add real-browser regressions for role changes, source persistence, slow-save submissions and shared-storage recovery.

## 1.6.0 - 2026-09-19

- Add a project-scoped MIDI editor with real note/chord editing, role mapping, local WebAudio audition, undo, transposition, touch controls, standard MIDI export and persistent drafts.
- Add independent audio-to-melody/chord/drums MIDI extraction using only transcription weights, with real progress, partial-result persistence, cancellation, retry and raw-event cache reuse.
- Generate MuLaCover songs from immutable edited MIDI snapshots, retain prior completed audio across later extraction/failure/cancellation, and connect outputs to the asset library and existing voice conversion.
- Preserve original PPQ, tempo and controller events in normal MIDI exports; explicitly confirm quantized model copies without modifying the original material.
- Recover independent unsaved snapshots across reloads, separate conflict-copy operations from failed saves, protect published source references and add paginated document/archive/cache management.
- Guard finite audio exports and apply one global peak gain before PCM24 saving to avoid clipping model outputs.
- Validate actual portable native startup, generation, independent transcription, source artifact hashes and preservation of existing user projects/settings. The user confirmed both controlled 30-second samples sound normal; this listening acceptance is separate from waveform checks and limited to those samples.

## 1.5.12 - 2026-09-18

- Prevent duplicate paid assistant submissions before configuration/draft saves complete; wait before project changes and continue tracking submitted jobs when draft persistence fails.
- Constrain asset purge to its approved preview, scan past protected trash batches and expose occupied waveform or zero-byte GC retries.
- Preserve retryable job control records during partial Windows/manual or policy cleanup; reject directory junctions and mark partially cleaned results unavailable.
- Discard stale training-project and style-model reads, align resized asset pages, open active training assets and persist model handoffs.
- Translate the instrumental checkbox into explicit native no-vocal text conditions and the instrumental lyric marker (Issue #12); this remains model guidance.
- Add optional MuLaCover style conditioning using the upstream empty-tag behavior (Issue #13), preserving legacy drafts and API defaults without promising identical arrangements.

## 1.5.9 - 2026-09-17

- Shorten atomic checkpoint staging directories and JSON temporary filenames so deeply nested reference-cover jobs fit the legacy Windows path limit without sacrificing complete-checkpoint publication or unique concurrent writes.
- Keep final checkpoint names and manifests compatible with existing jobs; clean temporary JSON files when serialization or replacement fails.
- Add storage regressions for the reported 262-character path, near-limit directories, cancellation and concurrent JSON writers, including the Windows CI job.
- Fix the unanchored model-data ignore rule that omitted MuLaCover codec and torchtune Python sources from GitHub/Registry/code ZIPs; validate required sources in readiness and release archives (Issue #9).

## 1.5.8 - 2026-09-16

- Fix project asset pagination when one revision has multiple project roles, reject ambiguous voice booleans and empty pitch controls, and localize malformed request errors.
- Keep invalid ABC recovery guidance visible, add copy confirmation, remove late assistant initialization overwrites, and make mobile asset pagination, keyboard entry and repeated control names accessible.
- Exit the Windows launcher after a successful start so in-app updates can replace it; publish Registry packages only from immutable version tags whose complete Quality workflow passed.
- Exclude development-only CI/tests from code update ZIPs, keep runtime verification read-only, and pin all release actions to reviewed commit SHAs.

## 1.5.7 - 2026-09-16

- Replace blocking browser alerts, confirmations and text prompts with accessible in-studio dialogs for project, model, cleanup and update actions.
- Restore the latest project-scoped AI creation even after any number of later model connection tests by filtering tests before pagination.
- Align the stable release tag with a fully passing Linux/browser and Windows launcher/update CI run.

## 1.5.6 - 2026-09-16

- Serialize job status updates across the service and worker so a last-moment cancel can no longer overwrite a committed result.
- Recover the active job and project-scoped assistant result beyond the recent-task window; show the real queue total and hide non-exportable housekeeping tasks from export actions.
- Page through every training run and project asset instead of silently stopping at 200 or 500 records; keep project tracks and linked assets bounded to 8 and 10 items per page.
- Disable AI actions until the selected API credential or local GGUF is ready, surface model-list failures, disambiguate trained style models, and improve technical audio-component errors.
- Add keyboard skip navigation, clearer mobile labels and compact non-project headers, plus Windows launcher version metadata and CI coverage.

## 1.5.5 - 2026-09-16

- AI 创作助手的新安装默认使用 32K 输出预算，云端与兼容接口允许设置到 262,144 Token，覆盖 220K 需求；实际可用值仍由模型和渠道限制。
- 切换本地 GGUF 时独立恢复保守的 4K 输出预算，避免云端大额度超过本地上下文；界面同时说明费用和模型限制。

## 1.5.4 - 2026-09-16

- RVC 切片、音高提取、HuBERT 特征和训练轮次现在把实时 `x/y` 进度写入后台任务，离开页面后仍可在任务中心查看。
- 完整包构建器强制包含 MuLaCover、HeartCodec、Qwen3 Embedding、SymbolicTranscriptor、示例模型与原生 ComfyUI MuLaCover 节点包，避免发布缺功能的“完整包”。

## 1.5.3 - 2026-09-16

- Keep asset-library and completed-job audio on the server during cross-workspace handoff instead of downloading the whole file into browser memory and uploading it again.
- Add native ComfyUI nodes for YuE2 style training, trained LoRA selection and strength, RVC voice loading, RVC training and RVC song conversion.
- Allow completed YuE2 training output to connect directly to song generation and completed RVC training output to connect directly to RVC conversion.
- Preserve manual uploads while clearly tracking server-side audio and MIDI references across previews, transcription, RVC import, MuLaCover and voice conversion.

## 1.5.2 - 2026-09-16

- Require verified, separated vocals for RVC training and reject unreviewed or mixed material before GPU work starts.
- Restrict YuE2 style training to complete songs or works of at least five seconds and derive train/validation lineage from immutable server metadata.
- Persist project-scoped YuE2 training and MuLaCover drafts, restore archived projects, preview training sources and keep completed model controls stable while refreshing.
- Restore the latest result for every project panel from the complete job store while returning compact task summaries without large stage-history arrays.
- Archive generated ABC and MuLaCover MIDI files into the asset library and stream large job files with HTTP range support.
- Recover stale updater transactions after a crashed process and include RVC and MuLaCover model setup in the unified installer.
- Add a four-step first-run guide, correct mobile training layout and validate desktop, tablet and phone workflows in the browser smoke suite.

## 1.5.1 - 2026-09-16

- Accept `127.0.0.1`, `localhost` and IPv6 loopback aliases for browser POST requests when the port matches, preventing valid local pages from being rejected as cross-site requests.
- Continue rejecting non-loopback origins, browser-extension origins and loopback pages on another port.

## 1.5.0 - 2026-09-15

- Add a project-scoped MuLaCover remix workspace for audio or MIDI conditioning, editable lyrics and structured style tags, transposition, deterministic seeds, live stages, playback, MIDI export and one-click handoff to voice conversion.
- Run MuLaCover in the existing unified Python 3.12 runtime with lazy, sequential component loading, cooperative cancellation and GPU cleanup.
- Add pinned model download and integrity checks for MuLaCover, HeartCodec, Qwen3 Embedding and the symbolic transcriptor.
- Publish the separate `Comfyui-Mulacover-T8` native node package for in-process ComfyUI workflows without an HTTP bridge.

## 1.4.21 - 2026-09-15

- Restore the previously hidden creator and project links in the compact studio header.
- Add direct, visible links to the GitHub source, ComfyUI Registry node, Hugging Face model repository, Bilibili creator page and YouTube channel.
- Prevent older training-record requests from overwriting a newer model-manager refresh during rapid workspace switching.

## 1.4.20 - 2026-09-15

- Add a completed YuE2 model manager with three models per page, model details, equal-size actions and direct use, download, folder and path controls.
- Export completed YuE2 training tasks as a usable `.safetensors` model package with a provenance manifest.
- Hide export actions for internal tasks that do not produce files and label YuE2 training exports clearly.
- Limit task history to ten records per page while preserving filters and navigation.

## 1.4.19 - 2026-09-15

- Let every YuE2 training song use a manually entered style, a saved style asset, or the shared fallback style.
- Add a persistent completed-model panel with completed and selected steps, losses, rank, size, local path, model download, folder access and one-click use in song creation.
- Identify byte-identical duplicate imports by both visible filenames before rejecting a train/validation split.

## 1.4.18 - 2026-09-15

- Persist each paid AI Assistant checkpoint as soon as it reaches the browser, so later ABC work cannot hide already generated lyrics or style text.
- Restore the latest project-scoped Assistant task from the durable job store after workspace switches, reloads, and browser restarts, even when the draft did not record its job ID.
- Recheck the current Assistant task whenever its workspace opens while preserving deliberate user edits.

## 1.4.17 - 2026-09-15

- Migrate older assistant drafts from the former downstream ABC default while preserving deliberate downstream choices saved by the new draft format.
- Make YuE2 quick training (200 steps) the default and align its underlying advanced parameters with that preset.
- Force training text fields to left-to-right, left-aligned entry so English style prompts cannot unexpectedly type from the right edge.
- Preserve an invalid paid ABC response in the result and allow sending it unchanged to the score-planning prompt, with a visible validation warning at both ends.
- Add a real Seedance ABC-generation acceptance check to the release verification record.

## 1.4.16 - 2026-09-15

- Change the Seedance provider default to `bytedance/doubao-seed-2.1-turbo` and expose an explicit Custom model choice with a dedicated model-ID input.
- Generate ABC by default for new AI Assistant drafts and add a one-click “补写 ABC” action to results created with downstream score planning.
- Let every YuE2 training song use pasted lyrics, a linked lyrics asset, the optional shared fallback, or an explicit instrumental flag.
- Replace silent native form blocking with an inline validation and background-preprocessing status beside the training action.

## 1.4.15 - 2026-09-15

- Scope YuE2 training songs to the current project and refresh them whenever the training workspace opens, removing the stale empty list seen after adding assets.
- Add “添加歌曲”, guided asset-library and direct-import paths; explain that an audio asset becomes trainable after it is added to the current project.
- Skip byte-identical files during automatic updates, avoiding Windows launcher replacement failures when the unchanged native launcher is temporarily locked.

## 1.4.14 - 2026-09-15

- Make AI provider readiness visible before creation, with a direct API Key setup button and the selected provider's registration link.
- Detect expired session-only credentials after restart, automatically expand channel settings, and prevent credential-less assistant jobs from entering the queue.
- Add one-click API Key recovery to credential failure results, preserving keyboard focus and responsive layout across desktop, tablet and phone widths.

## 1.4.13 - 2026-09-15

- Gate RVC output from the separated source-vocal envelope so instrumental leakage cannot become sustained synthetic tones.
- Save and restore Korean and other UTF-8 symbolic plans independently of the Windows system locale.

## 1.4.12 - 2026-09-15

- Complete the requested YuE2 training schedule but publish the checkpoint with the lowest song-disjoint validation loss.
- Record both completed steps and the selected checkpoint step in model metadata.

## 1.4.11 - 2026-09-15

- Train YuE2 style LoRAs with reproducible 30-second semantic windows so long songs remain practical on 24GB GPUs.
- Evaluate fixed start, middle and end windows while keeping song-disjoint validation groups.

## 1.4.10 - 2026-09-15

- Keep full-bundle build manifests location-independent and remove local build paths from verification logs.
- Document all eight model directories, including the RVC and YuE2 style-training resources mirrored on Hugging Face.

## 1.4.9 - 2026-09-15

- Put Seed-VC and RVC octave controls directly in the reference-cover workflow, with clear female-song-to-male-voice and male-song-to-female-voice presets.
- Preserve independent Seed-VC and RVC pitch choices, explain the effect of non-octave shifts, and show the selected pitch in completed-result descriptions.
- Reject boolean values in numeric voice parameters before a task enters the queue.

## 1.4.8 - 2026-09-15

- Raise the contrast of rose section markers, primary buttons, completed workflow stages and completed history states to meet WCAG AA for normal-size text.
- Keep backend-reported task progress visible while users switch workspaces or scroll, with direct access to the full task details.
- Recheck the complete desktop and mobile workbench, fresh-start guidance, keyboard dialog flow, persistent asset membership and code-only update package.

## 1.4.7 - 2026-09-15

- Give every generated, historical, comparison, stem, RVC, training-preview and global audio player a distinct accessible name.
- Give the read-only asset-content field an accessible name and remove unsupported selection semantics from ordinary workspace buttons.
- Hide raw technical errors in partially completed multi-candidate result summaries, while retaining full details in task logs.
- Extend real-browser accessibility checks to audio players, open-dialog contents, navigation semantics and partial-result failures.

## 1.4.6 - 2026-09-15

- Show whether each asset's current revision is already linked to the selected project, instead of leaving an idempotent “Add to project” action that appears to do nothing.
- Keep “Add to project” available when an asset has a newer revision than the revision pinned in the project.
- Extend real-browser regression coverage with a mixed set of linked and unlinked assets.

## 1.4.5 - 2026-09-15

- Keep every asset-card action inside its card at desktop widths, including the fourth “Add to project” action.
- Reset the page position when switching workspaces and immediately remove stale result banners from unrelated pages.
- Give dynamic asset dialogs accessible names and replace browser-default required-field messages with Chinese guidance.
- Summarize technical failures consistently on live and history pages while preserving full details in task logs.
- Treat completed update records from older releases as idle, and extend real-browser regression coverage with seeded projects, assets and a completed playable result.

## 1.4.4 - 2026-09-14

- Add an always-visible “All workspaces” menu to phone and tablet layouts, with current-workspace highlighting and full keyboard/dialog semantics.
- Run a real Chromium UI smoke suite in GitHub Quality at desktop, tablet and phone viewports. Validate navigation, project focus, empty-filter recovery, disabled task actions, accessible control names, unique DOM ids, page overflow and console errors.
- Upload desktop, tablet, phone and phone-menu screenshots plus the browser/service report as CI artifacts for every Quality run.
- Exclude source-control, virtual-environment, package-cache and other development-only directories when applying an update from an unpacked source tree; retry short Windows file locks and keep rollback idempotent.

## 1.4.3 - 2026-09-14

- Remove the duplicate desktop navigation and compact the header on phone and tablet layouts so the active workspace appears earlier.
- Keep the current project visible below 1024 px and provide a direct shortcut back to the project selector.
- Clarify update and storage-cleanup actions, require confirmation before retention cleanup, disable task cancellation when no task is running, and summarize technical failures with details available on demand.
- Add recovery actions for empty filtered asset and task lists, accessible names for previously ambiguous controls, and stronger contrast for supporting text.

## 1.4.2 - 2026-09-14

- Bind uploads, submissions, drafts, results and errors to the project that started them, even when the user switches projects before an asynchronous request finishes.
- Keep YuE2 training, checkpoint previews and auxiliary jobs in separate UI channels; preserve pause/resume controls and send the exact selected checkpoint model into song creation.
- Import ABC score assets into an editable score-plan draft and keep generated previews associated with their originating project.
- Make the full workbench usable at narrow desktop and tablet widths with a scrollable top navigation, visible active workspace, stacked controls and automatically collapsed model settings.
- Prevent stale project, asset and history requests from replacing newer selections. Clarify the local/API assistant description and the 1600-step training preset.
- Keep the GitHub updater archive code-only. It excludes Python, models, GGUF files, user data and the private roadmap.

## 1.4.1 - 2026-09-14

- Make model settings reachable from every workbench page and simplify mobile navigation, tap targets, assistant setup and YuE2 training presets.
- Keep project-scoped assistant, creation, score and cover drafts isolated across initial selection, switching, archiving, refresh and failed draft loads; assistant tasks now retain their project scope.
- Add asset paging, editing, text revisions and direct transfer into song creation, score planning, reference-voice cover and RVC training while keeping training inputs independent from asset filters.
- Require per-song lyrics or an explicit instrumental marker, preserve per-song style/lyrics choices, and reject duplicate audio blobs across training and validation splits.
- Add training-run and checkpoint selectors, integrity-bound previews for paused checkpoints, accurate missing validation metrics and visible polling failures.
- Add project rename/archive/remove actions, dynamic workflow progress, master-version selection and a verified audio-plus-manifest project export.
- Add type, project, status and text filters to paged task history; refresh the active project after completed jobs and keep unrelated results off the current page.
- Add the missing favicon and responsive/accessibility fixes. GitHub updater artifacts remain code-only and contain no Python runtime, models, GGUF files or user data.

## 1.4.0 - 2026-09-14

- Redesign the standalone WebUI as a connected music workbench while preserving the established light blue-gray and berry palette.
- Add projects and a content-addressed asset library for songs, vocals, instrumentals, reference voices, lyrics, scores, works and trained models, with waveform previews and revision-pinned project links.
- Add YuE2 AR LoRA song-style training from immutable train/validation snapshots, pinned Mothersuperior v4 tokenizer/NAR resources, MERT features, loss charts, safe pause/resume and a model library.
- Pair trained AR adapters with the pinned v4 NAR companion during direct generation, record full model provenance, and generate playable short checkpoint previews inside the training page.
- Require a recorded rights confirmation for YuE2 training snapshots and auto-promote completed audio and model outputs into the current project and asset library.
- Keep generation, transcription, Seed-VC, RVC, YuE2 training and local GGUF in the single verified CPython 3.12.10 runtime; code-only updates still exclude Python, models and user data.

## 1.3.1 - 2026-09-14

- Allow ComfyUI users to select realistic memory budgets below 12 GiB or above 24 GiB.
- Resume failed generation with the current memory budget instead of silently reusing the failed value.
- Choose VAE decode tiles from the smaller of physical VRAM and the configured budget, with validated explicit overrides.
- Reject experimental FP8 on HIP/ROCm and report CUDA/HIP accelerators without NVIDIA-only wording.
- Warn before replacing local code, require repository quality checks, and fail Registry publishing when a version is not accepted.
- Include the merged HIP/ROCm decode and Seed-VC compatibility fixes from PR #2.

## 1.3.0 - 2026-09-12

- Unify generation, transcription, Seed-VC, RVC and GGUF under CPython 3.12.10 / Torch 2.10.0 + CUDA 12.8; keep sequential subprocess model release.
- Add an RVC training workbench with material preview/review, separation, preflight, progress/logs, cancellation/resume, paired checkpoints, indexes and a versioned voice library.
- Add validated storage migration for training projects/cache, datasets and voices, preserving original backups and resumable migration state.
- Convert existing songs directly or compare Seed-VC and RVC sequentially using a verified shared Demucs cache. Preserve playable successful candidates when the other backend fails.
- Migrate legacy runtimes transactionally during updates, verify new service startup, and roll back code/runtime on failure. Retire the old code-only patch installer.
- Package optional prebuilt/local SM120 FlashAttention wheels; standalone flash_attn is not enabled in song generation.
- Verify GPU/CPU compatibility, long repeated-audio conversion, checkpoint recovery and browser workflows. Voice-quality benchmarks and physical low-VRAM GPU support are not claimed.

## 1.2.2 - 2026-09-12

- Add a visible update control to the WebUI status card and automatically check the stable GitHub Release channel when the page opens.
- Download and validate the project-bound update manifest and code archive before installation, including the release URL, archive root, size limits, and SHA256.
- Install updates through a separate process, preserve models, runtimes, local LLM files, works, uploads, drafts, settings, logs, and caches, then restart the same local port.
- Back up every replaced file and automatically restore the previous code if the updated service cannot start.

## 1.2.1 - 2026-09-12

- Add channel-specific default models: `bytedance/doubao-seed-evolving` for ZhenZhen Affordable AI Shop and `gemini-3.5-flash` for ZhenZhen AI Workshop.
- Add searchable provider model choices and a bounded OpenAI-compatible `/models` refresh. A failed LIST request keeps the defaults and manual model-ID input available.
- Add the two provider registration links beside the channel settings so users can obtain the matching API key without searching elsewhere.

## 1.2.0 - 2026-09-11

- Add a standalone AI creation tab with the T8 project's pinned YuE2 skill rules, API provider options and isolated local GGUF support; no new ComfyUI nodes.
- Edit, save and transfer lyrics, style and validated ABC between tabs, with revision checks, overwrite review, undo and result restoration after refresh.
- Preserve completed text on failures; resume only failed stages and reuse successful responses. Keep API credentials out of jobs and prevent repeated submissions from creating duplicate paid tasks.
- Add a pinned Windows GGUF runtime installer, verified resumable downloads, packaged CUDA dependencies and metadata/shard checks without importing Torch into the LLM worker.
- Preserve assistant drafts and local models during updates; use the memory-saving generation default when importing an external score into the plan page.
- Verify the Seedance API, imported-score audio generation, browser workflows and error recovery. Local Qwen 27B lyrics/style generation passes; constrain response fields to avoid placeholder/wrong-field output. Reject over-budget prompts without truncating lyrics.
- Make the local GGUF directory optional and add a separate model download link. API users do not need local LLM weights. Local ABC quality remains model-dependent; invalid scores preserve text and can fall back to YuE2 planning.

## 1.1.6 - 2026-09-11

- Preview the source song and reference voice immediately after file selection, with native playback, seeking, duration and file replacement controls.
- Keep players outside file-input overlays, release replaced file URLs, pause the other upload preview, and show a helpful message for unsupported browser audio formats.
- Verify WAV/FLAC playback, replacement, seeking, cleanup and narrow-screen layout in the browser. This release does not change inference backends.

## 1.1.5 - 2026-09-11

- Bound NAR attention query tiles on CUDA, select supported fused kernels explicitly, and fall back to bounded math with limited OOM retries. Enable AR offload by default without truncating songs or changing BF16, seeds, CFG, or solver steps.
- Save verified plan, semantic and latent checkpoints; resume failed generation and exact-plan rendering without repeating completed stages.
- Run reference-cover generation and conversion as a persistent backend workflow with sequential GPU workers, cancellation, stage progress and resource logs.
- Save and verify voice separation/conversion checkpoints; preserve a visible result or failure card across browser refreshes and provide recovery buttons.
- Show completed audio, duration and a direct download above the current page's form. Persist its page association and selected tab, restore older cover results, and preserve the player during polling.
- Add regressions for attention correctness, OOM bounds, cancellation, checkpoint integrity, workflow ordering, page refresh and mobile failure display.

## 1.1.4 - 2026-09-11

- Add an in-page model directory setting with the active path, bundled-default reset, folder opener, model layout guidance, and a direct Hugging Face link.
- Apply the configured model root consistently to generation, transcription, score rendering, reference-voice conversion, provenance, verification, and model downloads.
- Add a command-line model path configurator and prepare code-only GitHub Release assets with checksums and a machine-readable update manifest that preserves models and user data.

## 1.1.3 - 2026-09-11

- Restore the vendored YuE2 inference package in standalone archives so generation and reference-voice cover flows can start.
- Show the final worker exception in failed jobs and add in-page task-log viewing plus buttons that open the managed log and output directories.
- Reject jobs before queueing when their generation, transcription, or voice-conversion capability is incomplete, with a specific repair message.

## 1.1.2 - 2026-09-11

- Automatically switch from another idle YuE2 installation that already owns port 8189 after verifying the exact service process and executable path.
- Refuse to switch while the other installation has a running or queued task, and identify the protected task in the launcher message.

## 1.1.1 - 2026-09-11

- Add a native `YuE2-T8.exe` launcher for the standalone Windows bundle, while keeping the batch launcher as a compatibility entry point.
- Keep launcher windows open after both successful and failed starts so the service URL or failure reason remains visible.
- Show localized runtime checks, service startup progress, stale-service guidance, and log locations instead of silently closing.

## 1.1.0 - 2026-09-11

- Add local zero-shot reference-voice covers with Demucs vocal separation, Seed-VC conversion, and 48 kHz stereo remixing.
- Add the `YuE2 参考音色翻唱` ComfyUI node and a fourth front-end workflow using separate source-song and reference-voice inputs.
- Add an isolated Python 3.11 voice runtime, offline model verification, detailed capability checks, and local-only worker stages.
- Redesign the WebUI cover page as two integrated choices: melody remake or reference voice, with novice guidance and advanced voice controls.
- Validate the WebUI layout, a 30-step live service conversion, and a real ComfyUI `/prompt` execution.

## 1.0.7 - 2026-09-11

- Move live task progress into the page flow above the active workspace and remove the large fixed overlay and duplicate creation status card.
- Keep the current task, stage steps, queued task order, task summaries, and cancellation controls visible in one compact section.
- Add the creator credit and direct GitHub, Hugging Face model, Bilibili, and YouTube links to the local WebUI.

## 1.0.6 - 2026-09-11

- Replace the ambiguous single-job drawer with a live task center that identifies the current task and lists every queued task in execution order.
- Show localized task types, human-readable stages, source, style summary, elapsed/submitted time, and task-specific cancellation controls.
- Lock submit buttons immediately, reflect queued/running/cancelling state in place, and restore active tasks from the server after page refresh.
- Deduplicate identical active requests server-side and remove cancelled queued work from the logical queue immediately.
- Separate runtime readiness from GPU workload, remove the misleading fake progress bar, and add responsive and reduced-motion task-center styles.

## 1.0.5 - 2026-09-11

- Bind staged inference to the exact manifest-recorded files and recursively verify plan, semantic, and latent lineage while preserving compatibility with 1.0.4 manifests.
- Protect queued and running job dependencies from retention, serialize reads and exports with cleanup, and publish exports atomically with collision-safe names.
- Reject non-loopback Host headers, acquire a per-installation instance lock and bind the service port before job recovery, and make CUDA/BF16 self-check failures explicit.
- Pin model source identities in code, make provenance comparison insensitive to unrelated manifest formatting, and reject placeholder runtime files.
- Preserve transcription errors, prevent missing ABC from silently becoming a new composition, and add transcription manifests with source-audio and output hashes.
- Refresh the local WebUI with the light pink, blue, and slate palette used by the T8star IndexTTS 2.5 integration.

## 1.0.4 - 2026-09-11

- Add independent semantic, latent, and decode manifests with file hashes, pinned model sources, runtime weight identities, and stage-to-stage lineage verification.
- Add configurable automatic retention for terminal jobs, uploads, and logs, plus manual cleanup and storage reporting in the WebUI.
- Rotate service logs and keep exported artifacts outside automatic retention.
- Re-run full song generation, transcription, and staged semantic/synthesis/decode validation on the current release.

## 1.0.3 - 2026-09-10

- Block job-ID path traversal in file and artifact export APIs.
- Preserve cancellation through VAE decoding and terminate the complete worker process tree when stopping the service.
- Use collision-free atomic status writes and accurate token counters.
- Validate model bundle hashes and every installer subprocess; handle missing and per-protocol Windows proxy settings.
- Detect stale or conflicting local services, preserve successful candidates on a later candidate failure, and fix WebUI multi-job tracking.
- Validate full model layouts and reject unsupported batched transcription input.

## 1.0.2 - 2026-09-10

- Use the current `comfy node install yue2-t8` CLI command in the README.

## 1.0.1 - 2026-09-10

- Pin the installer to the verified `t8star/YuE2-Comfy` model bundle commit.
- Fix Registry links and Windows launcher packaging.

## 1.0.0 - 2026-09-10

- Initial Comfy Registry release.
- Add 11 nodes for song generation, editable ABC plans, transcription, cover generation, staged inference, artifact export, and cancellation.
- Add an isolated Windows runtime so the YuE2 dependencies do not replace ComfyUI's Torch installation.
- Add the local WebUI, shared single-GPU scheduler, example workflows, and resumable model setup.
