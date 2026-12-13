# ACE Music V1 Flash · 节点使用手册

[简体中文](README.md) · [English](README.en.md) · [ACE Music](https://acemusic.ai) · [模型下载](https://huggingface.co/t8star/ACE-Music-V1-Flash-Comfy)

## 先跑通一首

1. 拖入 [01 快速生成](examples/01-quick-start.json) 或 [17 中文演唱](examples/17-chinese-vocal.json)。也可以双击画布搜索 `AMF_Generate`，添加「ACE Music · 音乐生成」。
2. 第一栏写风格和乐器，第二栏写歌词。纯器乐可留空歌词。末尾的 ABC 框可留空。快速模板默认生成 6 秒，种子 42。
3. 将音频端口接到 ComfyUI 的「预览音频」和「保存音频（高级）」。模板已连好线，点击右上角「运行」即可。首次加载和编译可能需要几分钟。完成后在节点内播放，文件保存在 ComfyUI 输出目录的 `audio` 子目录。
4. 点击「会话 ID」文本预览的复制图标，或直接连接「查找歌曲」。只想回听时打开 09，避免再次生成。12 展示如何用导出节点的路径触发释放。

## 安装到已有 ComfyUI

**从 1.0 升级**　关闭 ComfyUI，先备份原插件中的 `.runtime`。建议把旧插件文件夹移出 `custom_nodes`，再放入新版。将原有 `.runtime` 放回同一绝对路径，或通过 `AMF_HOME` 使用现有环境。不要同时加载两份插件。刷新浏览器后打开新版模板。旧版仅放置单个生成节点的工作流需接入预览或保存才能执行。

1. 按照[安装说明](README.md)通过管理器或 Git 安装，节点目录位于 `ComfyUI/custom_nodes/`。确认该目录的下一层能直接看到 `__init__.py`。使用支持 V3 扩展的 ComfyUI。本机测试版本为 0.48.0。
2. 先查看[权重许可](licenses/ACE-Music-Community.txt)。在插件目录打开终端，用可运行 pip 的常规 Python 3.10+ 执行下列命令。示例使用 Windows NVIDIA 与 INT8。

```powershell
python setup.py --install --backend vllm --download --precision int8 --verify --notation
```

3. 重启 ComfyUI 并刷新页面。节点在 `audio/ACE Music Flash` 下。导入 [11 环境检查](examples/11-diagnostics.json) 并运行，在右侧「预览任意」文本框查看 `installed` 和 `model.ready`。
4. 只安装过 INT8 时，工作流 12 所用的 Transformers 还需要 BF16。可用 `python setup.py --download --precision bf16 --verify` 补齐。

安装器复用 uv 或引导安装至本目录，通过 `engine/uv.lock` 建立 Python 3.13 推理环境。Windows 的 PyTorch 与 vLLM 共用锁定依赖。ComfyUI 自身的 Torch 无需重装。基础权重磁盘占用约为 INT8 8.63 GiB、BF16 9.83 GiB，另需预留运行环境、编译缓存、可选模型和曲库空间。压缩包不含权重。

| 任务 | 在插件目录执行 |
|---|---|
| 只装引擎，稍后用 `--download` 下载权重 | `python setup.py --install` |
| 已有本地权重，只验证 | `python setup.py --verify --precision int8` |
| 额外安装低显存权重 | `python setup.py --download --precision int4 --verify` |
| 为指定精度准备 vLLM 草稿模型 | `python setup.py --download --prepare-drafter --precision int8` |
| 谱面预览、导出 MIDI 和 MusicXML | `python setup.py --notation`。从旧版升级也需再运行一次，新增 Verovio 与 resvg-py |
| 参考音频自动转谱 | `python setup.py --transcription`，另装 Python 3.11 CPU 环境和两套非商用模型 |

**检查指定模型**　打开 [11 环境检查](examples/11-diagnostics.json)，把「加载模型」的运行配置输出连到「环境检查」新增的可选输入。加载方式选 `on demand`，就能在加载模型前核对目录、设备和精度。报告中的 `config_source` 为 `node` 时检查连线配置，未接线时按当前运行配置（`active`）或已保存设置（`settings`）检查。`readiness` 表示当前执行器状态，`model.ready` 表示所选文件通过了本次检查。

**复用已加载的模型**　同一组配置可以重复运行。CPU 模式下调整 GPU 编号，或在 Transformers 下修改 vLLM 专用的 KV 缓存、显存比例和草稿长度，都可以沿用当前进程。更换模型、有效推理参数或完整预热方式时，请先等生成队列空闲。要按最新空闲显存重新选择自动配置，先运行「释放模型」。

**vLLM 草稿缓存**　「环境检查」会核对选定精度对应的准备记录、配置文件和权重结构。开启校验后还会读取整个草稿权重计算 SHA-256。若报告提示缓存缺失或损坏，请按照 `model.hint` 的命令重新准备。也可以关闭「草稿模型」后生成。仅处理已有音频时无需先准备草稿缓存。

快速检查会读配置文件、权重文件头并核对文件大小。打开「完整校验」会额外读取整个文件计算哈希，耗时取决于磁盘速度。模型目录选择 `auto` 时会跳过缺失、结构损坏的候选。指定了具体目录或 `AMF_MODELS` 时会在该目录报告问题，保留原文件。

**已有模型**　将完整的 HF 目录放在 `ComfyUI/models/ace_music_v1_flash/` 下，或用 `AMF_MODELS` 指向含 `config.json`、`dit/`、`decoder/`、`lm/` 或 `lm-int8/` 等的根目录。命令行安装器默认使用 `.runtime/models`。指定外部路径时，安装与启动 ComfyUI 应设置相同的环境变量。设置在各自进程启动时读取。`--models` 和 `AMF_MODELS` 指向的目录会被严格使用，目录为空时将报告缺失文件。未指定目录时，自动选择会在注册的目录中查找文件齐全且大小匹配的权重组合。完整哈希检查仍需 `--verify`。

```powershell
$env:AMF_MODELS="D:\Models\ACE-Music-V1-Flash"
python setup.py --verify --precision int8
```

仅在显式请求下载时获取权重。取消后保留 `.amf-part`，再次执行会尝试续传。遇到已有文件校验不符，命令会报告路径并停止，请保留旧版并另选目录。`AMF_Diagnostics` 可查看当前环境、模型检查结果和日志。

## 节点与工作流

| 节点 | 用途与操作 | 工作流号 |
|---|---|---|
| `AMF_Load` | 选择模型、设备、精度和显存策略。按需加载、立即加载、完整预热或校验后预热 | 02、12 |
| `AMF_Sampling` | BPM、调性、拍号、求解器、三阶段采样、流式和并发 | 02、06 |
| `AMF_Prompt` | 200 条多语示例、收藏、关键词和标签。示例编号留空随机，收藏编号留空取最近匹配项 | 06 |
| `AMF_Generate` | 描述与歌词直接生成、先写谱再生成、配合外部 ABC | 01、02、04、06、12、17 |
| `AMF_Queue` | 等待引擎就绪并提交，返回会话 ID 列表，生成在后台继续 | 13 |
| `AMF_Control` | 查询、暂停、恢复、停止或等待会话 | 14 |
| `AMF_Plan` | 仅生成编曲计划，可另存 JSON | 10 |
| `AMF_WriteScore` | 仅生成 ABC，不产生音频 | 03 |
| `AMF_ScoreEditor` | 第一栏填修改后的 ABC，清空后使用原始值。可接上游 ABC | 04、15 |
| `AMF_Transcribe` | 输入 AUDIO 或会话 ID。优先取已有谱，音频转谱有缓存 | 05 |
| `AMF_Cover` | 按谱换编曲，可继承或覆盖歌词与时长 | 05 |
| `AMF_Resume` | 恢复暂停的会话，等待结果 | 07 |
| `AMF_Retake` | 按秒数或原谱小节前缀另开版本，可改种子 | 08 |
| `AMF_ReadSession` | 从曲库读取已有结果，不重新采样 | 09、14 |
| `AMF_Export` | WAV、FLAC、MP3、ABC、MIDI、MusicXML 或 JSON | 02、03、06、10、12、14 |
| `AMF_Artwork` | 生成曲目封面或接入 IMAGE 替换，输出 IMAGE | 09 |
| `AMF_Diagnostics` | 查看运行时、模型、校验结果和日志 | 11 |
| `AMF_Release` | 释放当前用户的插件推理进程，忙时拒绝。可把导出路径连到 after | 12 |
| `AMF_History` | 按关键字、状态、序号查找并直接输出会话 ID、描述、歌词和谱面 | 07、08、09 |
| `AMF_Library` | 列出、重命名、评分、管理歌单和工作区、查看收藏、导入兼容存档 | 16 |
| `AMF_ScorePreview` | 按页输出五线谱或钢琴卷帘 IMAGE、合成导听 AUDIO 和总页数 | 15 |

**参考音频**　打开 [05 转谱与改编](examples/05-transcribe-cover.json)，在「加载音频」上传 [AMF-Riff.wav](examples/input/AMF-Riff.wav)，也可以用 ComfyUI 自带的 `RecordAudio` 录音节点接入。音频转谱需另装可选依赖。已有 ABC 时可直接接入 04 或 Cover。改编依据乐谱重新生成，不提供原唱声线克隆。重复执行相同的 AUDIO 输入时，默认工作区中音频完整、未添加歌词的同一参考录音可复用。手动导入和每次改编生成的作品各自独立。

从 1.1.6 起，原生 `AUDIO` 输入按浮点格式传递，单声道复制到左右两路，双声道保持顺序，统一转换到 48 kHz。升级后同一段旧参考音频首次重新接入时，可能生成一条新记录，因为缓存依据文件内容识别。原始会话 ID 仍可使用。

**乐谱**　[15 乐谱预览](examples/15-sheet-and-audio.json) 可在不加载音乐权重的情况下运行。用 ABC 文本调整音符，点击运行后，原生图像预览显示五线谱或钢琴卷帘，原生音频预览可听简易合成导音。卷帘每页 30 秒，页码从 1 开始。选择页码只改变图像，导听保留整首乐谱和末尾休止，最长 600 秒。图片用于查看，音符修改在 ABC 文本框完成。生成正式音频请用 04。

在「编辑 ABC 乐谱」的修改栏填入新谱，清空即可恢复原谱。一次预览一首曲子。把「总页数」接到原生「预览任意」即可查看当前视图的页数。五线谱保留反复记号，钢琴卷帘和导听按演奏顺序展开。内置乐谱工具支持分行 `V:` 和行内 `[V:…]` 声部、变速、和弦延音与整小节休止。没有声明版本的谱面按 ABC 2.1 解析，旧谱的小节内升降记号可能和之前听起来不同。

![乐谱节点的实际运行结果](samples/ComfyUI-Score.png)

**历史与分支**　[07 恢复](examples/07-resume.json) 默认选择最新暂停任务。[08 重做](examples/08-retake.json) 使用 `retake_2s`，从第 2 秒重做。它只选超过 2 秒、音频长度完整且有非空检查点的已完成或已停止生成曲目。若要从短曲重做，请改用 `complete`，输入原曲 ID 并调小切点。[09 重开](examples/09-reopen.json) 使用 `audio`，跳过纯乐谱、计划和音频文件缺失或长度不符的记录。

**重做切点**　选择 `time` 时，模型以 0.08 秒为一步，保留不超过输入时间的完整步数。例如输入 2.32 秒，保留原来的 111,360 个双声道采样帧。输入 2.31 秒则保留到 2.24 秒。选择 `bar` 时，请从原曲 ABC 第一行复制到需要保留的小节线。只复制到完整的 `K:` 调号行可以从第一小节重写。Windows 换行和末尾空行可以直接粘贴。若要改动原谱已有的音符，请使用 04 编辑乐谱或 05 改编。

**恢复检查**　恢复与离线重做前，插件会核对原始音频、生成状态、会话和检查点。若提示存档损坏，请从同一份备份中恢复该歌曲目录的原始录音与对应存档。检查失败会保留原记录和文件。

在「查找歌曲」输入 ID、标题、描述、歌词或种子。查找跨行歌词时，可以用空格代替换行。匹配序号从 1 开始，每页 20 首，填 21 就能查看第二页并选中第 21 首。`newest` 和 `oldest` 按更新时间排列，`liked` 优先显示高评分曲目。换了筛选条件后如提示序号超出范围，将序号改回 1。没有匹配时，节点只输出提示，不会触发下游读歌和试听。

**整理曲库**　运行 [16 管理曲库](examples/16-library.json) 的 `list` 操作查看工作区和歌单编号。将编号填入「查找歌曲」的对应输入框，同时填写时只选同时符合两个条件的歌。使用 `move` 移动歌曲，目标工作区填 `default` 时移回默认工作区。`rate` 的 1、0、-1 分别表示喜欢、清除评分和不喜欢。重复提交相同的标题、工作区或评分不会改变最近更新排序。已在歌单中的歌曲重复加入时保留原位置。删除工作区会将歌曲移回默认工作区，保留更新时间和歌单关系。

**旧版存档**　先备份曲库。把兼容的旧版本目录保留在当前用户曲库的 `versions/<32 位会话 ID>/` 下。打开 [16 管理曲库](examples/16-library.json)，选择 `import_legacy` 并运行。导入会读取 `state.npz`、`audio.f32` 和可选的 `events.jsonl`，无需启动模型。每条记录按旧检查点的修改时间排列。曲库中已经存在的 ID 不会覆盖。

结果中的 `imported` 是新导入的 ID，`existing` 是已有记录数，`recovered` 列出日志恢复说明，`skipped` 列出损坏或不兼容存档的原因。缺失的音频数据无法从日志恢复。恢复了索引后，可以打开 09 回听或用 07 继续兼容的暂停任务。

**批量控制**　用 13 号工作流提交多首歌后，每首都有独立的会话 ID。将其中一个 ID 填入「控制任务」。`pause` 会保留进度，`wait` 只等这首歌完成、暂停、停止或失败。同批其他歌仍在生成时，`resume` 会把这首歌重新排队，等当前批次结束后再继续。状态显示 `queued` 表示已经排队，可以用 `status` 查询。需要接收恢复后的音频时，使用 07 号模板，或在重新排队后用 14 号模板等待并导出。`stop` 结束该任务，停止后无法直接恢复。

**长曲**　13 提交后台任务，从文本预览复制 ID。14 粘贴 ID 后默认等待并导出。若只要暂停、恢复、停止或查询，单独放置 `AMF_Control`，其状态输出接「预览任意」。普通前台任务占据 ComfyUI 队列，需即时中断时用宿主的停止按钮。生成中可以用 `AMF_ReadSession` 接 `PreviewAudio`，每次运行取最新已提交音频片段。它不会自动连续播放。恢复需要原模型和会话检查点。时间重做会对齐模型帧。重做成品的 JSON 中，`request.retake.seconds` 是输入切点，`fork.seconds` 是实际切点。`source` 为上一级会话 ID。`request.seed` 保留请求种子，随机模式下实际值见 `options.seed`。

**提示词筛选**　打开 06，按语言代码筛选，例如 `zh`、`en`、`ja` 或 `instrumental`。示例编号 `51` 和 `051` 等效。选 `saved` 时可填收藏编号，填 `*` 会随机选取符合条件的收藏。关键词可搜名称、描述、歌词、编号、语言、类别和风格。追加标签可用中英文逗号分隔，已有标签不会重复追加。相同描述和歌词可以按不同语言、类别或风格分开收藏。保存时统一换行，原收藏不会被批量改写。

**导出成品**　将会话 ID 接入 `AMF_Export`，选好格式并运行。使用 [14 等待并导出](examples/14-wait-and-export.json) 可以在生成完成后试听并保存。文件名由前缀、会话 ID 和随机后缀组成，输出端返回完整路径。前缀只用于文件名，留空使用 `ACE`。不支持的符号会替换为下划线，前导点会去掉，过长的前缀会截短。工作流重复执行会保留上一次导出的成品。

打开元数据选项时，主文件旁会保存同名 `JSON`，包含导出时的歌曲信息、请求参数、种子和当时已有的谱面。单独选择 `json` 格式只写一个文件。分享前请检查其中的歌词、描述和本机路径。命令行导出会创建缺失的父目录，目标文件已存在时会停止并保留原件。

**节点执行规则**　音乐生成、写谱、改编、读取、预览等处理节点需要接到下游输出节点。没有接线的生成节点不会随别的任务执行。需要保存自定义提示词时请把提示词输出接到原生文本预览或生成节点。`AMF_Queue`、`AMF_Control`、`AMF_Library`、`AMF_Export`、`AMF_Diagnostics`、`AMF_Release` 是可直接执行的操作节点。不要把不想运行的操作节点放在同一张已启用的画布上。

## 参数速查

| 字段 | 含义 |
|---|---|
| `duration`、`max_duration` | 秒，0 为自动或使用默认限制，界面最大 600。实际长度以样本数除以 48000 为准 |
| `seed`、`batch`、`concurrency` | -1 随机。固定种子逐首加 1，超过 4294967295 时回到 0。每批 1–8 首，并发请求 1–4。后端按容量分组，结果按输入顺序输出 |
| `caption`、`lyrics`、`score` | 描述和歌词合计最多 4096 字符，模板也占上下文。歌词可带分段标签。给定 ABC 后由谱引导 |
| `bpm`、`keyscale`、`timesignature` | 0 或留空为自动。例如 96、C major、4 |
| `plan_*`、`abc_*`、`music_*` | 分别设置温度、top-k、top-p、重复惩罚和窗口。采样节点给出默认值 |
| `sampler`、`steps`、`cfg_scale` | ab3、euler、euler16、euler50。步数 0 采用默认值。当前非 MLX 音频后端需 CFG=1 |
| `loop_depth`、`redo`、`score_batch` | 模型循环深度 1–3，默认 2。接缝重算 12/16/32，写谱批次 4/8 |
| `staged`、`low_vram`、`decoder_half`、`split_vocab` | 分阶段、低显存、半精度解码、拆分词表。最后一项可能限制并发 |
| `kv_mib`、`gpu_share`、`audio_gib` | KV 缓存、vLLM 显存比例与音频预算，0 交给运行时。显存紧张先将批次、并发降至 1，再尝试分阶段 |
| `runtime`、`precision`、`drafter` | Transformers 用 BF16。vLLM 可按硬件选择量化格式。启用草稿前为所选精度准备缓存。其他平台状态见验证报告 |

## 脚本和 HTTP

`tools/amf_cli.py` 仅需 Python 标准库。下列命令使用本机启动脚本端口，普通 ComfyUI 默认 8188。多用户模式在子命令前加 `--user` 和 Comfy-User ID。

```powershell
$base="http://127.0.0.1:8297"
python tools/amf_cli.py --url $base info
python tools/amf_cli.py --url $base submit examples/input/request.json --wait
python tools/amf_cli.py --url $base list --query jazz
python tools/amf_cli.py --url $base export <会话ID> flac result.flac
python tools/amf_cli.py --url $base release
```

将尖括号及内容替换为实际完整 ID。还可使用 `upload`、`score`、`get`、`events`、`pause`、`resume`、`stop`、`wait`、`retake`、`diagnostics` 和 `history`。导出目标应为新文件。

- 调用原生队列时，读取 `examples/api/*.json`，将对象包在 `{"prompt": ...}` 中 POST 到 `/api/prompt`，随后 GET `/api/history/{prompt_id}`。画布 JSON 位于上一级目录。
- 插件专用前缀为 `/api/amf/api/`。GET `info`、`diagnostics`、`settings`，POST `model/wake`、`shutdown`。POST `sessions` 接受 [单曲请求](examples/input/request.json)，返回 `id` 与 `batch`。
- GET `sessions/{id}` 与 `sessions/{id}/events?since=0` 查询状态和事件，每页最多 256 条。若 `more` 为真，下次请求用 `next_since` 作为 `since`，即使任务已经结束也可继续取完余下事件。GET `sessions/{id}/pcm?start=0&end=48000&mix=preview` 获取一秒小端 float32 交错双声道，区间左闭右开。单次最多 32 秒。
- POST `sessions/{id}/pause`、`resume`、`stop` 传空 JSON 对象。POST `sessions/{id}/retake` 传 `{"seconds":30,"seed":456}` 或 `abc_prefix`。GET `sessions/{id}/flac` 等下载相应资产。

**性能测试与报告**　通过本机 API 操作，沿用当前 ComfyUI 用户的曲库。性能测试可能加载模型并占用显存，先等生成队列空闲。

- GET `profile/options` 查看可用设备与曲目。POST `profile` 传 `{}` 运行默认四曲，传 `{"full":true}` 请求全量测试。自定义 `selection` 使用返回的设备 ID、曲目 ID、精度、模式和并发数。请传 JSON 布尔值，字符串 `"false"` 或空选择对象会被拒绝。
- GET `profile?id=<报告ID>` 查看进度。POST `profile/stop` 传 `{"id":"<报告ID>"}` 请求停止。等状态离开 `running` 再启动模型或提交生成。重启后遗留的未完成报告将显示 `interrupted`，已保存的样本仍可查看。
- GET `profile/history` 按开始时间列出历史记录，GET `profile/report.md?id=<报告ID>` 下载 Markdown。GET `profile?id=reference` 读取随包提供的参考数据。给当前报告的查询追加 `&compare=<基准ID>&compact=1` 可查看精简比较。曲目集或配方不兼容时不会给出差值。

## 数据与排错

- `AMF_HOME` 指定隔离环境根目录，默认在插件的 `.runtime`。`AMF_PYTHON` 可指向自管执行器 Python。`AMF_UV` 指向现有 uv。`AMF_SHEETSAGE2` 指向转谱环境根目录。
- `AMF_DATA` 指定曲库根目录，普通安装默认在 ComfyUI 用户目录的 `__amf` 下。每个用户有自己的 SQLite 索引、会话、PCM、检查点和 `engine.log`。旧版导入读取当前曲库中兼容的 `versions/<id>/` 存档。请先备份再迁移。
- `AMF_Export` 写到 ComfyUI 输出目录下的 `ACE-Music`，默认附带 JSON。原生 SaveAudio 遵循宿主路径和编码。导出母带与流式试听的增益可能不同。单独保存导出文件无法代替完整会话备份。
- 升级后首次读取母带或导出音频时会重新生成旧缓存。若原始 PCM 缺失或长度不符，请从备份恢复该会话。`report_errors` 列出读取性能报告时遇到的问题，损坏的报告保留在曲库的 `profiles` 目录。
- 封面损坏时会尝试使用自动封面，并保留用户上传的原文件。连接新的 IMAGE 到封面节点即可更换。重复提交相同的封面会复用当前文件，曲库中的更新时间保持不变。
- 加载慢时先查环境检查节点报告中的日志。若显存不足，释放本插件的模型，检查其他显存占用，再降低预算或更换精度。工作流 12 需要 BF16 和较多系统内存。跨后端和批次不保证逐样本复现。
- 本地 API 沿用 ComfyUI 用户上下文。请只在可信环境使用。宿主输出目录和历史记录可能携带作品信息，请勿公开。一个曲库目录只能由一个插件实例持有。
- 卸载时先停止任务、释放引擎、关闭 ComfyUI。备份曲库、作品及需要保留的 `.runtime`，再移除自定义节点目录。设在插件目录外的模型和数据独立保留。

## 许可

ACE Music v1 Flash is licensed under the ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc. All Rights Reserved.

插件和随附引擎的代码许可、修改范围与第三方声明见 [LICENSE](LICENSE)、[NOTICE](NOTICE) 和 [致谢](licenses/ACKNOWLEDGEMENTS.md)。使用模型须另行阅读 [ACE Music 社区许可](licenses/ACE-Music-Community.txt)。可选 [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) 和 [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong) 权重标注 CC BY-NC 4.0，请仅在其许可范围内使用。
