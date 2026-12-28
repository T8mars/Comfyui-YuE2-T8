# ComfyUI YuE2 T8

[中文](#中文说明) · [English](#english) · [4.6B v2 · BF16](https://huggingface.co/t8star/YuE2-RS-FTW-4.6B_v2-Comfy) · [3B / VAE](https://huggingface.co/t8star/YuE2-Comfy) · [ComfyUI Registry](https://registry.comfy.org/nodes/yue2-t8)

本项目已收录于社区维护的双语项目清单 [awesome-YuE](https://github.com/RevolutionLA/awesome-YuE)，感谢其维护者整理 YuE / YuE2 生态资源。

## 先听四小节 · YuE2-3B

[![YuE2 生成的纯器乐片段，播放线沿 E♭、B♭/D、Cm7、A♭ 四个和弦移动](https://raw.githubusercontent.com/T8mars/Comfyui-YuE2-T8/main/.github/showcase/four-bars.gif)](https://github.com/T8mars/Comfyui-YuE2-T8/raw/refs/heads/main/.github/showcase/four-bars.mp4)

**[▶ 有声 MP4 · 14 秒](https://github.com/T8mars/Comfyui-YuE2-T8/raw/refs/heads/main/.github/showcase/four-bars.mp4)**　·　[ABC 乐谱](.github/showcase/four-bars.abc)　·　[下载 MIDI](https://github.com/T8mars/Comfyui-YuE2-T8/raw/refs/heads/main/.github/showcase/four-bars.mid)　·　[工作流 02 · 先计划再渲染](workflows/02_先计划再渲染.json)

这是 YuE2-3B 生成的纯器乐开头。动画按 67 BPM 标出乐谱中的 17 个旋律音，底部波形来自生成音频。把 MIDI 导入工作室，可以分轨查看旋律和根据和弦标记配出的和弦。

## ComfyUI 节点与独立整合包

| [ComfyUI · 4.6B v2 歌曲生成](workflows/07_4.6B_v2歌曲生成.json) | [T8 音乐工作室 · 双引擎整合包](https://github.com/T8mars/Comfyui-YuE2-T8/tree/studio) |
| :--- | :--- |
| [![模型加载、歌曲生成和预览音频三个节点，右侧显示生成结果](https://raw.githubusercontent.com/T8mars/Comfyui-YuE2-T8/main/.github/showcase/comfyui-46.png)](.github/showcase/comfyui-46.png) | [![工作室的歌曲创作页，可选择 YuE2 底模、填写风格和歌词](https://raw.githubusercontent.com/T8mars/Comfyui-YuE2-T8/main/.github/showcase/studio-yue2.png)](.github/showcase/studio-yue2.png) |
| 把 JSON 拖进画布，选择模型并填写歌词。运行后在右侧试听。 | 在「歌曲创作」选择 YuE2 或 ACE Flash。可在「训练工作台」管理训练。 |

## 完整版整合包

完整版整合包：[夸克网盘下载](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face 旧版 v1.5.4](https://huggingface.co/t8star/YuE2-Comfy/resolve/main/bundles/Yue2-T8-Onekey-v1.5.4-Windows-NVIDIA.rar?download=true) · [SHA-256](https://huggingface.co/t8star/YuE2-Comfy/resolve/main/bundles/Yue2-T8-Onekey-v1.5.4-Windows-NVIDIA.rar.sha256?download=true)

Windows / NVIDIA 完整包包含运行环境与模型。新版双引擎整合包完整解压后，双击 `T8 音乐工作室.exe`，也可运行 `整合包启动.bat`。上图展示的是双引擎版。以下启动文件和校验值适用于旧版 v1.5.4。

建议解压到较短目录（例如 `E:\YuE2`）。v1.5.9 已缩短检查点临时路径，修复旧版嵌套翻唱任务在最终文件路径正常时仍超过 Windows 260 字符限制的问题；若安装目录本身过深，第三方组件的最终文件仍可能受到系统路径限制。

旧版 v1.5.4 使用 `YuE2-T8.exe` 或 `启动本地整合包.bat`。可在 PowerShell 校验旧版压缩包。

```powershell
Get-FileHash .\Yue2-T8-Onekey-v1.5.4-Windows-NVIDIA.rar -Algorithm SHA256
```

正确 SHA-256 为 `dec9319a2bed3a810e4f810524537e94920142d13d0c9b688353ddfa0e372d9b`。

[GitHub Release](https://github.com/T8mars/Comfyui-YuE2-T8/releases) 仅提供代码与自动更新附件，不包含 Python 或模型。完整整合包从上方夸克网盘获取；模型和可选 GGUF 权重也可通过下方网盘单独下载。旧版升级涉及统一运行环境迁移时，更新器会按需另外下载依赖。

## 模型网盘

模型网盘：[夸克网盘下载](https://pan.quark.cn/s/6c40eac8af6c)

模型放置方式见下方“模型放置路径”。


## 本地 LLM 模型（可选）

本地 LLM 模型：[夸克网盘下载](https://pan.quark.cn/s/55eab3bb2d9b)。

用于独立 WebUI 的“AI 创作助手”生成歌词、曲风和可选 ABC。使用 API 无需下载。使用本地模式时，解压模型，在助手设置中填写存放 GGUF 的目录（例如 `E:\LLM`），保存后选择模型并测试连接；目录留空则使用模型根目录下的 `LLM` 文件夹。该下载独立于音乐模型包，不是运行 YuE2 的必选项。

## 中文说明

### 1.7.4 · Registry 安装修复与 RS-TW 生成

[下载节点代码](https://github.com/T8mars/Comfyui-YuE2-T8/releases/download/v1.7.4/Comfyui-YuE2-T8-v1.7.4-code.zip) · [模型放置路径](#模型放置路径)

通过节点管理器安装后，如果缺少中文工作流或提示 MuLaCover 推理源码不完整，请在 Registry 审核通过后更新到 1.7.4，或直接使用上方代码包。GitHub 版 1.7.3 已包含这些文件。

请同步更新 ComfyUI 中实际加载的节点与配套 YuE2 服务，更新后重启两者。旧工作流沿用原版 3B 和标准解码器，无需重新下载权重。

- **底模**　在模型加载节点的 `yue2_model` 选择 `YuE2-3B-RS-TW-2.0x0.75`。该模型仅用于生成，不能直接复用原版 3B 的计划或风格 LoRA。
- **解码器**　在 `vae_decoder` 选择 `rs_x3_v1` 或 `rs_x3_v2`。请保留原版 VAE，另行下载可选权重。x3 使用 FP32 解码，显存占用和耗时可能增加。

#### 纯器乐生成

在 **YuE2 生成歌曲** 或 **YuE2 生成乐谱计划** 节点打开 `instrumental`，也可以在本仓库配套页面的歌词框下勾选 **纯器乐**。建议选 `full` 或 `melody`，让模型自动作谱，并在曲风中写清主奏乐器。旧工作流默认关闭此项。

开启后会忽略歌词。对于新生成且能校验的双声部 ABC，系统将人声主旋律移到器乐声部，保留节拍和和弦位置。同一小节里有两条旋律时，器乐声部优先演奏主旋律。直接生成（`off`）只使用文字条件。手写或导入的 ABC、已有计划、断点和无法安全转换的乐谱保持原样。模型仍可能产生人声，可在成品中单独试听伴奏。

#### Linux 歌曲生成（实验性）

适用于仙宫等提供本地 GPU 的 Linux 环境。以下步骤只安装 YuE2 歌曲与乐谱生成所需的依赖，**在节点根目录执行**。保留 ComfyUI 自己的 Python。已有可用的 `runtime/bin/python` 时跳过创建步骤，已有匹配 GPU 的 PyTorch 时跳过安装 PyTorch 的命令。

```bash
python3.12 -m venv runtime
runtime/bin/python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
runtime/bin/python -m pip install -r requirements-generation.txt
runtime/bin/python -m pip check
runtime/bin/python -m app.yue2_app.check_generation
```

- 上面以 NVIDIA CUDA 12.8 对应的 PyTorch 为例。请按驱动和硬件选择构建版本。AMD 用户请保留适配的 HIP 环境，跳过 CUDA 安装命令。Windows 完整锁文件含平台专用 wheel，不能直接用于 Linux。
- 自检会显示实际解释器、PyTorch 和设备，验证生成组件、双声道 FLAC 读写与 BF16 运算。仅检查依赖时加 `--imports-only`，无需 GPU 或模型。自检不会下载模型或启动服务。
- 以原版为例，将 `YuE2-3B/`、`YuE2-Vae/` 和原版 `MODEL_MANIFEST.json` 放到节点的 `models/` 或配置的模型库。使用其他底模时，把下方命令中的 `YuE2-3B` 换成对应的底模目录名。

```bash
runtime/bin/python -m app.yue2_app.check_generation --model YuE2-3B
runtime/bin/python -m app.yue2_app.service
```

模型检查会读取所选底模和原版 VAE 全部权重核验 SHA-256，并测试中文分词。服务启动后在本机查看 [健康状态](http://127.0.0.1:8189/api/health) 中的 `ready.core_python` 和 `ready.capabilities.generation`。可由节点自动启动服务，另配同版本服务时给 ComfyUI 设置 `YUE2_SERVICE`。请保持回环监听，云端可通过私有隧道访问。

此清单不安装转谱、换声、训练和本地 LLM 依赖。FFmpeg 可从系统 PATH 读取。依赖检查通过后，仍需在目标 GPU 上实测生成。Linux 支持进度见 [#5](https://github.com/T8mars/Comfyui-YuE2-T8/issues/5)，Windows ROCm 见 [#1](https://github.com/T8mars/Comfyui-YuE2-T8/issues/1)。

### 1.7.2 · 分轨与生成耗时

下列结果卡功能位于本仓库配套的本地工作台。

- 生成结果下方展开 **本次生成耗时**，可查看实际加载方式及规划、AR、NAR、VAE 的耗时。“未触发截断”只表示未达到长度上限，仍需试听确认歌词完整性。
- 从助手草稿进入旋律重制时，纯器乐设置会正确传给模型。重新填写歌词即可切回演唱。

#### 提取伴奏与人声

在本仓库的歌曲生成或乐谱生成结果中，对需要的版本点 **提取伴奏与人声**。确认后单独运行 Demucs，试听或下载伴奏和人声 WAV。原曲保留在历史中，无需参考声音或换声模型。分轨需要模型库内的 Demucs、`VOICE_MODEL_MANIFEST.json` 与 FFmpeg，无可用 GPU 时分轨可用 CPU 运行。相同音频、模型及处理方式可复用缓存。

分轨是可选的后处理，可能残留人声，也可能损失乐器或混响。建议先对照原曲试听。

### 1.7.1 · ComfyUI 音频兼容性

更新后请**完全退出并重启 ComfyUI**。如果通过整合包单独复制了节点，请先更新 `custom_nodes` 中实际加载的 YuE2 节点。确认 `prestartup_script.py` 与 `nodes.py` 在同一目录。

- 在内置 GLSL 节点加载前预载 CFFI，避免部分环境中翻唱、转谱或音频回读时出现 `ffi_prep_closure` 错误。
- 空音频、非有限采样和无效输入采样率会在读写阶段提示。无需重新下载模型或额外安装音频补丁。

### 1.7.0 · 选择 3B 或 4.6B v2

1. 原工作流继续用 **YuE2-3B**。体验新底模可打开 [07 · 4.6B v2 歌曲生成](workflows/07_4.6B_v2歌曲生成.json)，也可在 **YuE2 模型服务** 的 `yue2_model` 下拉框选择 `YuE2-RS-FTW-4.6B_v2`。同一条生成链使用同一个模型服务输出。
2. 代码更新包不含权重。下载 [4.6B v2 BF16 目录版](https://huggingface.co/t8star/YuE2-RS-FTW-4.6B_v2-Comfy/tree/main)，将完整内容放在模型库的 `YuE2-RS-FTW-4.6B_v2` 文件夹中，与 [`YuE2-Vae`](https://huggingface.co/t8star/YuE2-Comfy/tree/main/YuE2-Vae) 并列。**仓库名带有 `-Comfy`，本地文件夹名不带这个后缀。** 保留原有 3B 模型。单文件 ComfyUI、INT8 和 GGUF 版本需要其他加载器。
3. 生成只需所选底模与原版 VAE。转谱、换声和风格训练另需对应资源。保留已有的 `MODEL_MANIFEST.json`。更新后重启 YuE2 服务和 ComfyUI。多套服务共用电脑时，请用 `YUE2_SERVICE` 指定对应版本的节点服务地址。

```text
models/
├── YuE2-Vae/
└── YuE2-RS-FTW-4.6B_v2/
    ├── config.json
    ├── generation_config.json
    ├── model.safetensors
    ├── qwen.tiktoken
    ├── weights_manifest.json
    └── yue2_generation_config.json
```

可在程序根目录执行 `runtime\python.exe scripts\verify_models.py --root . --yue2-model YuE2-RS-FTW-4.6B_v2` 核对底模与 VAE。新权重为 9,274,907,648 字节。首次使用会校验文件，机械硬盘读取大模型需要时间。

**可选 3B 合并权重**　[RS-TW 2.0 × 0.75](https://huggingface.co/goldhub/YuE2-RS-Finetunes/tree/1543b79caff4c7b9a951ec9dbd07f91cc2d84abc) 是 Ruach Studio 在 YuE2-3B 上微调后合并的 BF16 权重，同为 28 层，首期只用于生成，不接受原版 3B 的计划、中间文件和风格 LoRA。在模型库新建 `YuE2-3B-RS-TW-2.0x0.75` 文件夹，放入该固定版本的 [`YuE2-3B-RS-TW-2.0x0.75-BF16.safetensors`](https://huggingface.co/goldhub/YuE2-RS-Finetunes/resolve/1543b79caff4c7b9a951ec9dbd07f91cc2d84abc/YuE2-3B-RS-TW-2.0x0.75-BF16.safetensors)（改名为 `model.safetensors`，7,261,442,488 字节）、`config.json`、`qwen.tiktoken` 和 `yue2_generation_config.json`，再将 `yue2_model` 选为 `YuE2-3B-RS-TW-2.0x0.75`。不要替换 `YuE2-3B` 文件夹里的文件。许可为 CC BY-NC-SA 4.0。

**短歌试听**　歌曲创作的「高级设置」中可以填写歌曲时长上限（秒）。0 沿用模型默认值。短歌可先试 90 秒，减少预留的显存。歌曲可以提前结束，到达上限会截断，制作完整歌曲时请留足时间。 ComfyUI 的 YuE2GenerateSong 节点对应参数为 `max_seconds`。

**试听对比**　固定种子、歌词和曲风，比较强度 0（底模）、0.4 与 1.0。留意漏唱、额外歌词和意外重复，也要听完整结尾。验证损失最低的检查点用作默认候选，试听后再选适合歌曲的强度。

**显存与训练**　建议从 `auto` 开始，显存紧张时分阶段加载或使用较慢的 `cpu-offload`。在歌曲风格训练中选好底模再创建快照。只在同一底模上加载风格 LoRA 并使用直接生成（`cot=off`）。4.6B v2 使用自身的声学层。切换底模重唱时导出 ABC 新建任务，原计划、语义、潜变量和续训检查点绑定原底模。


YuE2 Music T8 把 YuE2-3B 和 4.6B v2 完整歌曲生成接入 ComfyUI，并提供一个可单独使用的本地 WebUI。节点通过 `127.0.0.1:8189` 调用隔离的推理 worker，不会替换或污染 ComfyUI 自带的 Torch 环境。1.1.0 新增 Seed-VC + Demucs 零样本参考音色翻唱；1.1.1 新增 Windows EXE 启动器；1.1.2 可在端口被另一套空闲 YuE2 占用时自动安全切换；1.1.3 修复独立整合包缺少 YuE2 推理源码的问题并提供页面日志；1.1.4 新增模型目录设置和无模型 GitHub Release 更新清单。

主要功能：

- 中文、英文歌词生成 48kHz 双声道歌曲；支持 `full`、`melody`、`off` 三种规划模式。
- 生成并保存 ABC 旋律/和弦计划，可精确恢复原始计划，也可编辑或导入 ABC 后重新生成。
- 一次生成 1–8 个连续种子候选；完整歌曲工件保留请求、配置、tokens、latents 与完整性清单，后续候选失败时仍保留已完成结果。
- 使用 SheetSage2 + MERT 把 WAV、FLAC、MP3、M4A、OGG、AAC 转为 ABC/MIDI，并生成翻唱。
- 输入 1–30 秒参考干声，把新生成歌曲的人声转换为参考音色，再与 Demucs 分离的伴奏混合为 48 kHz 双声道 FLAC。
- Seed-VC 与 RVC 翻唱区直接提供低八度、原调和高八度：女声原曲换男声音色通常先选 −12，男声原曲换女声音色通常先选 +12；也可输入 −12 到 +12 的整数半音。
- 共享单 GPU 队列、任务中心、逐项取消、任务历史与导出；任务中心会区分当前任务，显示真实等待总数、最近 100 项的来源、阶段、风格摘要与实际排队顺序。
- 自动清理过期或超出容量的任务、上传和日志；`exports` 中的重要成品永久保留，服务重启时会把中断任务明确标为失败。
- MuLaCover 重新编曲可从完整歌曲自动提取旋律、和弦与鼓组，或直接读取 MIDI；支持新歌词、结构化曲风、移调、固定种子、试听、MIDI 导出，并把成品继续发送到 Seed-VC/RVC 音色转换。
- 本地工作台新增 MIDI 编辑器：导入标准 MIDI Type 0/1，画音符、移动、改长度/力度、复制、撤销、和弦与移调，使用本机免费合成器试听，按项目自动保存。上传音乐可独立识别并导出旋律、和弦、鼓组 MIDI，不需要歌词、API Key 或完整 MuLaCover 生成权重。

### v1.6.0：MIDI 编辑器与独立音乐转 MIDI

左侧打开 **MIDI 编辑器**，可点击“打开练习示例”开始：点击空白画音符、拖动移动、拖右边改长度，选择后可改音高与力度，也可复制、撤销、添加和弦或升降八度。点击“试听”使用本机合成器，无需 API Key，也不占用 GPU；手机可触摸编辑，并切换“编辑与试听 / 生成歌曲”。

**从歌曲提取：** 点击“上传音乐 · 提取 MIDI”或“从资产库选择”，试听原曲、确认整首或时间范围，再点击提取。旋律、和弦、鼓组三类结果均可分别试听、编辑、下载，还可下载合并多轨或 ZIP。只需要 `SymbolicTranscriptor/` 下的 YourMT3 与五个和弦 checkpoint，无需歌词、曲风、API Key 或 MuLaCover 生成权重。默认处理整首，超过 15 分钟会明确要求选区，不会按生成时长静默截到 30 秒。

**从 MIDI 生成歌曲：** 确认轨道用途，填写歌词及至少一项曲风，再点击“生成带伴奏的完整歌曲”。默认 30 秒，需完整 MuLaCover、HeartCodec、Qwen Embedding 模型。提交会固定 MIDI 版本；运行期间继续编辑不会改变当前任务，刷新可恢复任务与成品，结果能保存到资产库并发送到 RVC/Seed-VC 换音色。

编辑、歌词、曲风、来源和视图按项目自动保存；保存失败保留本机备份，连续刷新仍可恢复为副本。文档每页 20 份，“文档与缓存管理”支持归档/恢复、彻底删除已归档文档及单独清理识别缓存。归档只收起文档，仍保护原素材；彻底删除文档及编辑历史后才释放引用，操作需再次确认，正在被任务或训练使用的文档不能删除。资产库中已保存的 MIDI、歌曲及已生成任务文件保留；保留的 MIDI 可重新导入编辑。

自动转谱可能有误差，默认旋律识别主唱；纯器乐可从真实候选乐器轨指定旋律，或手工修正。空轨明确标记，识别失败不会伪造空 MIDI；部分失败仍保存成功轨，ZIP 附状态说明，任务历史支持继续识别与打开结果。纠正识别 BPM 可利用原始时间事件，不重复运行模型。

普通 MIDI 导出保留原 PPQ、速度变化、控制事件和编辑时序；生成副本另行对齐模型的十六分网格，最多 5000 格，原文件不变。BPM、力度、试听乐器及控制事件不保证精确控制生成音频，识别和弦也不等同原伴奏全部配器。编辑器导出的三份标准 MIDI 可用于现有原生 ComfyUI MuLaCover 条件节点；ABC/YuE2 转换属于后续阶段。

### v1.6.14：修复部分电脑启动器找不到 PowerShell

当 Windows 的 PATH 没有包含 WindowsPowerShell 目录时，旧启动器可能报“系统找不到指定的文件”（退出码 4），即使服务和模型都正常。新版从 Windows 系统目录定位 PowerShell，EXE、备用 BAT 和更新调用同步修复，无需修改全局 PATH 或重新下载模型。

如果旧 EXE 已经无法打开，可从 [v1.6.14 Release](https://github.com/T8mars/Comfyui-YuE2-T8/releases/tag/v1.6.14) 单独下载 `YuE2-T8.exe`，替换整合包根目录中的同名文件，再启动工作台并“检查更新”。这会先修复启动入口；完整升级仍由更新包安装。请保留原目录的 runtime、models 和用户文件。

### v1.6.13：旋律与音色每次随机种子

在“旋律与音色”核对旋律的区域，勾选 **每次随机** 或把随机种子填为 **0**，每次新的旋律重制、参考音色翻唱都会自动选择安全随机种子，实际数字随任务保存。页面显示最近提交的种子，点击 **填回此种子复现** 可取消随机并填回该数字；重新输入其他非零整数也可固定生成条件。

随机模式与最近种子按项目保存，刷新和切换项目可恢复。这里只控制 YuE2 重新生成歌曲的种子，直接给已有歌曲换声保持原流程；API 和 ComfyUI 中的种子 0 仍是固定种子。本次无需新增模型或依赖。

### v1.6.12：VAE 提前校验与检查修复

修复“先谱再歌”遇到不匹配 VAE 时到语义生成后才报错的问题。现在在歌曲推理前校验模型身份，报错显示具体文件、期望与实际 SHA-256，以及恢复步骤；已有乐谱保留。

若提示 **YuE2-Vae 运行时权重与模型来源清单不一致**，升级后关闭工作台及使用同一模型目录的 ComfyUI，双击整合包根目录的 **检查修复VAE模型.bat**。工具使用当前设置中的模型目录，正常权重不下载；异常时只下载固定版本 VAE，核对大小和 SHA-256 后替换，并备份旧文件与清单。完成后重启，从原乐谱新建生成任务，旧失败任务的检查点不继续使用。详细说明见 [使用指南](USER_GUIDE.md#乐谱计划与编辑)。

本次无需新增模型或运行环境依赖；现有 VAE 文件校验通过时不需要重新下载。

### v1.6.11：扒谱时间对齐与 MIDI 节拍校正

修复扒谱 ABC 的弱起补齐、开头留白和变速段落导致的整体位移与累积偏移。默认下载音频对齐版 `score.abc`，同时保留原节拍整理版 `score.notation.abc` 和原时间 MIDI；ABC 仍有音符网格量化误差，识别出的错音仍需校对。

三轨 MIDI 改善稳定曲目的自动 BPM 估计。MIDI 编辑器新增“校正位移与节拍”：可按毫秒移动指定范围的音符、按网格与强度校正起音，并可撤销。调整 BPM 时可选择保留音频时间的谱面校正或播放变速。扒谱结果可直接进入编辑器，保留原音频对照，校正结果按项目自动保存。

本次不需要新增模型或运行环境依赖，可在整合包中“检查更新”安装。

### v1.6.10：训练快照与 MIDI 文档清理

资产回收站现在显示素材被哪一份训练快照、训练记录、MIDI 文档、运行任务或草稿使用，并提供对应的管理入口。训练页顶部新增“管理训练记录 / 清理快照”，可定位关联训练和停止任务；快照本身是固定素材清单，不是正在运行的任务。

MIDI 编辑器支持管理和彻底删除已归档文档及编辑历史。归档仍保护素材，确认彻底删除后才释放引用；正在被任务、草稿或训练使用的文档不能删除。已保存的 MIDI 资产、歌曲、生成输入与结果文件保留，已保存 MIDI 可以重新导入编辑。清理弹窗适配桌面和平板、手机，取消操作不会删除内容。

本轮已通过针对性单元测试与真实浏览器回归，覆盖引用定位、停止入口、取消删除、确认删除、引用释放以及删除编辑历史后重新打开已保存 MIDI。

### v1.6.9：ABC 报错定位与本地校验

乐谱计划页新增“校验当前 ABC”。校验完全在本地执行，不调用付费 API；失败时会显示第几个 Vocal/Ins 双声部块、精确行号、期望的标记和实际行内容，并自动选中出错行。例如 `V:Ins` 会明确提示原生子集要求写成 `V: Ins`，冒号后保留一个空格。这里检查的是 YuE2 官方原生双声部子集，不代表对整个 ABC 标准作通用判断。

### v1.6.8：MuLaCover 动态显存与显存清理

任务中心新增“显存可用”状态和“清理显存（不删文件）”按钮。按钮只清理当前服务进程的 CUDA 分配并显示清理前后状态，不会删除任务、资产或正在运行的独立 worker；任务完成、失败或取消后 worker 也会自动释放模型。

MuLaCover 重新编曲现在接收并保存显存预算与加载方式。自动模式会根据任务开始时的可用显存选择双批次或单批次；低显存保护使用单批次并将 CFG 降到 1.0，避免第二份条件张量把峰值推过显卡上限。KV 缓存按歌词提示长度和目标时长计算，不再每次固定申请完整 8192-token 缓存。任务结果和 `artifacts/mulacover/metadata.json` 会记录实际策略、缓存长度和观察到的显存，失败后可从任务中心按当前设置重新运行。

### v1.5.12：十轮交叉检查、清理重试与生成条件修复

- 助手提交任务期间立即锁定生成、测试和重试操作，快速双击不会重复创建付费任务；项目切换等待提交完成，草稿保存失败也会继续跟踪已创建任务。
- 彻底删除严格限定为预览中允许删除的资产；受保护素材超过 500 项也不会挡住后面的可清理素材。文件或波形缓存被占用后可继续重试，Windows 部分清理保留任务记录和明确说明。
- 切换项目和刷新模型列表时丢弃过期响应；训练添加歌曲直接打开正常资产库，屏幕尺寸改变后分页自动对齐。“用于歌曲创作”选中的风格模型也会保存到项目草稿。
- 纯器乐勾选现在实际转换为无演唱的模型文本条件和 `[instrumental]` 歌词标记，忽略原歌词并移除常见肯定人声提示。模型仍可能生成类似人声的声音，该选项不能硬性保证无人声（Issue #12）。
- 重新编曲新增默认“不主动指定曲风”模式，可不填主题、流派、乐器和情绪，也可切换指定曲风。参考提供旋律、和弦和鼓点；该模式不能保证完全复制原编曲或音色（Issue #13）。

### v1.5.14：低显存模型分批加载

歌曲创作、乐谱渲染和旋律重制的“高级设置”新增“模型加载方式”：默认“自动选择”，根据底模、预算、可用显存及缓存开销，选择整卡、分阶段或 CPU 分批加载。可手动选择“低显存 · CPU 分批加载”或“全部载入显卡”；跨页同步并保留选择，失败恢复和风格 LoRA 试听也使用当前设置。ComfyUI 的 YuE2 模型加载节点提供同名 `model_loading` 可选项，旧工作流默认自动选择。

分批加载使用整合包已有的 Accelerate，不需要额外 Python 或模型；会显著减慢生成，建议至少 32 GB 内存。显存预算包含 2 GiB 预留，例如填 8 时进程上限约 6 GiB；调低预算本身不会缩小模型。已在 RTX 5090 Laptop 上限制进程分配为 6 / 4 GiB，验证原始模型生成、声学合成和音频解码，固定输入的短片段与常规模式输出一致。该验证不代表已完成 RTX 3060 Ti 等原生 8 GB 显卡的长歌验收，长曲仍受缓存、其他程序占用和硬件速度影响。这个选项不控制 RVC 训练或直接换声；MuLaCover 重新编曲有自己的同名显存预算和低显存保护选项。

### v1.5.13：训练记录、检查点与快照清理

“训练工作台”新增“清理训练记录与快照 → 管理 / 清理”，记录和快照每页 10 项，可跨页选择。确认前显示删除范围、预处理缓存和检查点空间，以及共享快照、运行任务和草稿的保留原因。暂停训练需明确放弃继续训练；文件占用时留下可重试记录，防止从残缺缓存继续训练。清理保留原始音频、资产库已保存模型、歌曲结果及导出文件，删除没有其他关联训练的快照后，可继续清理之前被快照保护的素材。

### v1.5.11：资产回收站与任务批量清理

- 资产库顶部支持跨页勾选、移入回收站和恢复；回收站提供彻底删除所选、清空回收站，先预览数量、引用和可释放空间。
- 项目引用默认保留，确需删除时可明确选择同时从项目移出。训练快照、训练模型、运行任务及草稿使用的素材保持保护，共享文件只在最后一个资产删除后释放。
- 回收站删除预览显示具体引用名称，并可直接打开关联训练快照、训练记录、任务、页面草稿或 MIDI 文档。素材快照是固定清单，本身不会运行；在训练页顶部点击“管理训练记录 / 清理快照”，先停止关联任务、清理不用的训练记录，再清理无关联快照，最后回到回收站重试删除素材。
- “任务与版本”支持逐项或批量清理，以及按当前筛选清理失败/取消任务；确认前显示范围和空间，运行、排队、暂停及仍被使用的任务会保留。
- 任务清理保留资产库、模型、训练数据和已导出文件；资产移入回收站可恢复，彻底删除才释放空间。文件被占用时支持重试，删除最后一页内容后自动回到有效页。

### 本地整合包 API

启动整合包后，网页和 API 共用地址，默认是 `http://127.0.0.1:8189`；启动器设置其他端口时请使用网页地址栏中的端口。`GET /api/health` 检查服务与模型状态，`POST /api/jobs` 提交任务，`GET /api/jobs/{任务ID}` 查询进度与结果，`POST /api/jobs/{任务ID}/cancel` 取消任务。无需另外安装 ComfyUI 就能使用这些本地接口。

```powershell
Invoke-RestMethod http://127.0.0.1:8189/api/health
Invoke-RestMethod http://127.0.0.1:8189/api/jobs -Method Post -ContentType 'application/json' -Body '{"kind":"generate","request":{"style":"acoustic folk, piano","lyrics":"[Verse]\nHello again","cot":"off","seed":831001}}'
```

提交返回任务 ID，生成在后台排队执行。Python 调用示例见仓库的 `client.py`。

### v1.5.10：AI 助手模型列表刷新修复

- “保存设置 / 刷新模型”现在会保存地址与凭据，然后实际请求该渠道的模型 LIST；兼容接口未选择模型时会自动选择并保存列表首项。
- 模型列表可在刷新页面后恢复；手动填写的模型不会被刷新覆盖。列表与凭据按 API 地址隔离，切换地址后旧请求的结果不会覆盖当前列表。
- 接口不支持 `/models`、鉴权失败或列表为空时显示具体原因，保留设置和自定义模型入口；没有模型 ID 时不会开始付费创作或连接测试。
- 用真实浏览器与本地 HTTP 兼容接口验证保存、列表读取、刷新恢复、手动模型、404 回退和延迟响应；仅刷新列表不会发送聊天请求。

### v1.5.9：Windows 检查点临时路径修复

- 阶段临时目录由 `semantic.tmp-完整UUID` 改为短随机目录，JSON 临时文件也不再叠加目标名称、进程号和完整 UUID。
- 临时目录仍与最终检查点位于同一位置，写完全部文件后再整体提交；取消或失败不会暴露半成品，旧检查点与恢复格式保持兼容。
- 对用户反馈的 262 字符报错路径和接近上限的安装目录加入回归验证，不需要修改注册表才能解决这条报错。
- 修复 Issue #9：补齐被忽略规则误排除的 MuLaCover codec 与 torchtune Python 源码；缺源码时不再显示就绪，发布包也会强制检查必需文件。

### v1.5.8：十轮交叉审计与发布链修复

- 修复同一素材以多个角色加入项目后分页重复、遗漏歌曲的问题；音高输入为空、布尔参数类型错误和非法 JSON 会在排队前给出明确中文提示。
- 无效 ABC 仍完整保留并可发送，手动校验失败不会覆盖恢复说明；助手设置加载、项目切换与刷新恢复不再互相覆盖。
- 手机资产库每页 8 项并在列表顶部提供分页；重复按钮带上作品名称，首次 Tab 可进入“跳到主要内容”，训练资源检查失败也有明确重试入口。
- Windows 启动成功后会立即释放启动器文件，页面自动更新不再被 EXE 自锁；Comfy Registry 只从通过完整 CI 的版本标签发布，避免节点包和正式标签内容不一致。

### v1.5.7：交互收尾与任务恢复

- 项目改名、归档、更新、清理和音色管理统一使用工作台内弹窗，不再出现打断操作的浏览器原生提示框。
- AI 助手会在服务端先排除连接测试再查找当前项目的最新真实创作，连续测试模型也不会遮住歌词、曲风和 ABC 结果。
- Windows 启动器、更新器、Python、网页和浏览器回归均纳入同一条全绿发布检查。

### v1.5.6：十轮交叉检查与大数据量稳定性

- 修复任务刚完成时点击取消可能覆盖成品的并发竞态；完成状态和已提交结果不会再被旧状态回写。
- 任务中心可恢复最近 100 条之外的当前任务，并显示真实排队总数；AI 助手按当前项目恢复任务，未配置 API Key 或 GGUF 时直接禁用付费操作并给出入口。
- 训练记录、模型与训练素材不再受 200/500 条静默截断；项目音乐版本每页 8 项、项目素材每页 10 项，训练模型继续每页 3 项。
- 新增键盘“跳到主要内容”、更清楚的手机菜单与精确乐谱说明；启动器现在写入真实版本信息并由 Windows CI 验证。

### v1.5.5：长 ABC 输出预算

- AI 创作助手的新安装默认输出预算从 4K 提高到 32K；云 API 与兼容接口最高可填 262,144 Token，包含用户提出的 220K。
- 云端与本地 GGUF 分别记忆输出预算；切换到本地模型时默认回到 4K，避免超过本地上下文。最终输出能力和费用仍由所选模型与渠道决定。

### v1.5.4：后台进度与完整包交付收口

- RVC 素材切片、F0、HuBERT 特征和训练轮次都会向后台任务写入数字进度，切换页面后也能查看。
- 完整包构建会验证并带上 MuLaCover 全部四组模型、示例 RVC/YuE2 模型和原生 ComfyUI MuLaCover 节点包。

### v1.5.3：工作台与 ComfyUI 训练链路打通

- 从资产库或任务结果发送大音频时，浏览器只传递受校验的本地引用；服务端通过硬链接或本地复制交给任务，避免整首歌在浏览器内存中下载后再上传。
- “YuE2 生成歌曲”可选择已训练的歌曲风格 LoRA、设置 0–2 强度，也可直接连接“YuE2 训练歌曲风格”的输出；风格 LoRA 当前只用于已验证的直接生成模式。
- 新增 RVC 音色加载、训练和翻唱节点。训练项目、素材试听、说话人和训练参数先在本地工作台准备，节点会执行预检并把训练出的音色直接交给 RVC 翻唱。

### v1.5.2：训练、恢复与更新稳定性复查

- YuE2 训练只接受至少 5 秒的完整歌曲或作品，训练集和验证集使用服务端记录的歌曲来源，避免同一首歌的不同片段被误当作两首歌。
- RVC 素材必须明确标记为纯人声；含伴奏或尚未确认的素材会先引导分离，防止误训练产生啸叫和持续杂音。
- 项目草稿覆盖 AI 创作、YuE2 训练和 MuLaCover；页面切换后恢复各项目内容，归档项目也可直接恢复。
- 当前结果按项目和面板从完整任务库恢复，任务列表使用轻量状态，不再因历史阶段数组变大而拖慢页面。
- 训练素材可直接试听，完成模型显示步数、时间与来源；MIDI 和 ABC 任务结果自动进入资产库。
- 修复异常退出后更新器长期锁死的问题；统一安装流程会准备 RVC 与 MuLaCover 模型，代码更新仍不包含 Python、模型或用户数据。
- 手机端调整训练表单顺序并增加四步新手引导；桌面、平板和手机浏览器回归覆盖项目隔离、归档恢复与训练草稿。

### v1.5.0：MuLaCover 原生重新编曲

- 独立工作台新增“重新编曲”：参考歌曲或 MIDI、歌词和曲风都保存在当前项目草稿中，页面切换或刷新后可恢复。
- 任务按“提取旋律 → 编码曲风 → 生成 → 解码”显示真实后台阶段，可取消、重试、在当前页试听并导出旋律/和弦/鼓组 MIDI。
- MuLaCover、HeartCodec、Qwen3 Embedding 与转谱组件使用同一个 Python 3.12 运行时，按需顺序载入并在任务结束后释放显存。
- 独立的原生 ComfyUI 节点仓库为 [Comfyui-Mulacover-T8](https://github.com/T8mars/Comfyui-Mulacover-T8)，不依赖本工作台 HTTP 服务；两者可共用同一份模型目录。

### v1.4.9：翻唱音域快捷控制

- Seed-VC 的演唱音高从高级设置移到翻唱主流程，与 RVC 一样直接显示低八度、原调和高八度快捷按钮。
- “女歌男唱 · 低八度”对应 −12 半音，“男歌女唱 · 高八度”对应 +12 半音；选择会在当前浏览器分别记住。
- 八度调整只改变分离后的人声演唱音高，伴奏保持不变；非整八度可能与原伴奏不和谐，页面会明确提醒。

### v1.4.8：界面对比度与完整复查

- 加深章节编号、主操作按钮、流程完成状态和历史完成状态的颜色，小字号文字达到 WCAG AA 对比度要求。
- 运行或排队任务会显示常驻的后台进度卡；展示后端上报的百分比、数量或当前阶段，点击即可回到完整任务详情。
- 再次覆盖首次启动、新建项目、全部 9 个工作区、键盘弹窗、资产加入项目后的刷新状态，以及桌面、平板和手机布局。
- GitHub 自动更新包仍只包含代码，不包含 Python、模型、GGUF、本地资产或用户数据。

### v1.4.7：播放器与错误提示无障碍收尾

- 当前结果、历史、多候选、分轨、RVC、训练短试听和全局播放器都有清楚且可区分的读屏名称。
- 文本资产查看框补齐名称，工作区按钮使用正确的当前页面语义。
- 多候选任务部分成功时不再直接显示原始技术异常；完整详情仍保留在任务日志。
- 浏览器回归会直接检查音频播放器、动态弹窗内部控件、导航语义和部分结果错误摘要。

### v1.4.6：资产加入项目状态修复

- 资产当前版本已经加入所选项目时，按钮会稳定显示“已在项目”，不会再出现重复点击后看似无响应的情况。
- 资产建立新版本后仍可再次加入项目，项目继续固定到用户明确加入的具体版本。
- 浏览器回归同时覆盖已加入和未加入的资产卡；GitHub 自动更新包仍只包含代码。

### v1.4.5：资产操作、页面切换与失败提示收尾

- 资产卡的试听、发送、编辑和加入项目操作会自动换行，常见桌面宽度不再出现横向滚动或按钮被裁掉。
- 手机和平板从长页面切换工作区时回到新页面顶部；不相关页面不会短暂残留上一个页面的结果卡。
- 资产弹窗补齐读屏名称，普通必填项统一显示中文提示；当前创作页与历史页使用一致的友好错误摘要，完整技术信息仍可从任务日志查看。
- 浏览器回归现在会装入固定项目、四项素材和一条已完成音频，实际检查资产卡边界、三个动态弹窗、跨页滚动和当前页播放器。
- 旧版本遗留的“更新完成”记录不会再与当前版本状态冲突。GitHub 自动更新包仍只包含代码。

### v1.4.4：移动端全部功能菜单与浏览器回归

- 手机和平板顶部新增始终可见的“全部”入口，打开后可直接选择全部 9 个工作区，并标出当前页面；不再依赖用户发现横向滑动。
- GitHub Quality 新增真实 Chromium 回归，在桌面、平板、手机三档检查导航、项目焦点、空筛选恢复、按钮状态、控件名称、重复 ID、页面溢出和控制台错误。
- 每次质量检查都会保存桌面、平板、手机和手机菜单截图，以及浏览器与服务报告，便于发现后续样式回归。
- 更新同步会排除 `.git`、虚拟环境、测试缓存和 `node_modules` 等开发目录，并重试 Windows 短暂文件锁；正式自动更新包仍只包含版本化代码。

### v1.4.3：工作台导航与新手交互修复

- 桌面端只保留左侧工作台导航；手机和平板压缩页头和自检区，让当前功能更早进入首屏。
- 1024 px 及以下持续显示当前项目，并可一键返回项目选择，减少把生成结果放错项目的风险。
- 存储清理前明确说明范围并要求确认；没有正在执行的任务时禁用取消按钮；历史技术错误先显示易懂摘要，详情和日志仍可展开。
- 资产与任务筛选无结果时可一键清除筛选，并补齐搜索、乐谱编辑和上传控件的辅助名称与文字对比度。

### v1.4.2：项目竞态与窄窗口交互修复

- 上传、生成、转谱、翻唱、训练和助手任务始终归属发起时的项目；操作途中切换项目，不会再把结果、草稿或错误串到新项目。
- YuE2 训练、检查点试听与辅助任务分别显示；试听不会覆盖安全暂停/继续状态，发送到创作时使用用户明确选择的检查点模型。
- 资产库里的 ABC 乐谱可直接发送到可编辑的乐谱计划，试听结果保留在原项目；项目、资产和历史的慢请求不会覆盖较新的选择。
- 1024 px 及以下改为可横向浏览的顶部工作区导航，并自动把当前功能滚入视野；模型设置在切换页面后收起，表单和结果区不再被侧栏挤压。
- 发布包仍只有代码和自动更新清单，不包含 Python、音乐模型、GGUF、本地作品、用户数据或私有路线图。

### v1.4.1：工作台闭环与训练数据修复

- 项目、资产、创作和训练现在真正连通：资产可直接发送到原曲、参考音色、RVC、歌词、曲风与乐谱输入；文本可修订，资产和任务均可分页筛选。
- 项目草稿按项目隔离；切换、归档、刷新和读取失败不会串入其他项目。项目可重命名、归档、移出素材、选择主版本，并把音频与校验清单导出到 `exports`。
- YuE2 训练逐首绑定歌词、曲风或明确的纯器乐标记；后端禁止相同音频跨训练/验证集。暂停后可选择任意完整检查点试听，试听前核验训练身份、步数和全部文件哈希。
- 模型设置在所有页面可达；移动端只保留一套工作台导航并改善触控尺寸。历史任务支持状态、类型、项目和文字筛选。
- GitHub Release 仍只有代码自动更新包，不包含 Python、模型、GGUF 或用户数据；Windows / NVIDIA 完整包继续从页面顶部的夸克地址下载。

### v1.4.0：音乐工作台、资产库与 YuE2 风格训练

- 独立 WebUI 改为统一音乐工作台：项目、资产库、创作、乐谱、参考音色、AI 助手、训练和历史共用一套导航与当前项目。
- 资产库统一管理歌曲、作品、人声、伴奏、参考音色、歌词、曲风、乐谱和模型。音频导入后可立即播放、查看波形并固定版本加入项目；任务结果也会自动归档。
- “训练工作台”使用至少两首不同歌曲建立不可变训练/验证快照，要求确认素材使用权，使用 MERT 特征训练 YuE2 AR LoRA，并显示进度、训练/验证 loss、暂停与继续。
- 风格 LoRA 使用「直接生成」。3B 按需配对 v4 NAR，4.6B v2 使用内置声学层。训练完成后默认试听导出的检查点，也可手动选步数。用相同歌词、提示和种子对照强度 0 与 0.4，再决定是否增加强度。
- RVC 继续用于专用演唱音色训练，YuE2 LoRA 用于歌曲风格，两者在工作台内分工明确。所有功能继续共用一个 `runtime/python.exe`。

### v1.3.1：显存控制、恢复和发布门禁

- ComfyUI 与独立 WebUI 使用一致的可编辑显存预算，不再把节点输入限制在 12–24 GiB。
- 失败任务恢复时采用页面当前显存预算；VAE 分块同时服从物理显存和用户预算。
- ROCm/HIP 使用兼容的解码与 Seed-VC 路径，并禁止会产生错误结果的实验性 FP8；正式 ROCm 完整运行时仍需对应 AMD 设备验收。
- 自动更新前明确提示代码备份位置；GitHub PR 运行完整测试，Registry 未接受版本时发布任务会失败并显示真实状态。

### v1.3.0：统一运行环境与 RVC 训练工作台

- 所有本地功能共用 Python 3.12.10 / Torch 2.10.0 + CUDA 12.8，逐阶段子进程运行。
- “我的音色 / 训练”：导入素材、试听筛选、分离伴奏、训练、取消/续训、建索引、音色库预览与导入导出。没有 RVC 模型的用户可直接在页面训练。
- 翻唱页可直接转换已有歌曲，也可先由 YuE2 重制再转换；选择 Seed-VC、RVC 或同曲对比。对比共用分轨缓存，完成后当前页和历史页都保留可试听结果。
- RVC 显示所选音色的训练音域统计，并提供独立半音与八度选择、关闭检索对照。默认保留原调；低八度会改变演唱音高，对比模式下不影响 Seed-VC 的音高设置。
- 训练项目/缓存、素材和用户音色库可指定目录并校验迁移；原数据保留备份。更新器支持旧多环境迁移和失败回滚。

RVC 的训练和换声已做实际验证；少数样本不能证明所有音色效果，不能承诺 RVC 一定优于 Seed-VC。公开素材的对比指标和人工盲听状态见发布附件 [RVC_EVALUATION.md](https://github.com/T8mars/Comfyui-YuE2-T8/releases/download/v1.3.0/RVC_EVALUATION.md)。完整包附带已编译并验证的可选 FlashAttention 轮子；当前歌曲推理未接入独立 `flash_attn`，无需安装，也不宣称整曲提速。

### AI 创作助手（独立 WebUI）

“AI 创作助手”通过贞贞平价小屋、贞贞的 AI 工坊、OpenAI 兼容接口或本地 GGUF 生成歌词、曲风和可选 ABC。结果可编辑、保存和下载，再选择字段发送到“创作”“乐谱计划”或“旋律重制 / 参考音色”。发送只填入草稿，生成音频由目标页按钮启动；该功能不增加 ComfyUI 节点。

新任务默认由当前 LLM 同时生成歌词、曲风和 ABC；谱面未通过校验时，歌词、曲风和模型最后返回的 ABC 草稿都会保留，失败原因显示在 ABC 输入框上方，仍可下载、编辑、直接“重新生成 ABC”，或完整原样发送到“乐谱计划”的 ABC 提示词框。目标框会标明该谱尚未校验，点击生成时才再次拦截格式错误；下载的可执行请求 JSON 不会把它误标成有效谱面。已有的下游规划结果会显示“补写 ABC”，无需重新生成歌词和曲风。仍可手动选择把 ABC 留给 YuE2 下游规划。草稿保存在 `userdata/assistant`，升级时需要保留该目录。

API 密钥默认仅在本次服务会话有效，也可选择使用 Windows 当前用户加密保存。本地模型放在模型根目录的 `LLM` 下，或指定其他目录。v1.3.x 的音乐生成、转谱、Seed-VC、RVC 训练/推理和 GGUF 助手全部使用同一个 `runtime/python.exe`（Python 3.12.10），按任务启动子进程释放模型；没有第二套 Python。完整包已包含 GGUF 后端，`安装本地LLM.bat` 仅用于修复这一共享环境中的组件，不下载 GGUF 权重。模型加载成功不代表其乐谱生成质量通过验证。使用步骤见 [用户指南](USER_GUIDE.md#ai-创作助手)。

渠道会自动填入默认模型：贞贞平价小屋为 `bytedance/doubao-seed-2.1-turbo`，贞贞的 AI 工坊为 `gemini-3.5-flash`。兼容接口填写地址和 API Key 后，点击“保存设置 / 刷新模型”会从标准 OpenAI `/models` 接口获取账号可用的模型 LIST，结果显示在“模型选择”中；也可点“获取模型列表”再次读取。接口不提供列表时，选择始终保留的“自定义输入模型”并填写完整模型 ID，再保存即可。“测试模型连接”测试当前选定模型的聊天请求，可能产生费用，不用于发现模型列表。API Key 获取：[贞贞平价小屋](https://api.seedance.nz/sign-up?aff=5f4w) · [贞贞的 AI 工坊](https://ai.t8star.org/register?aff=dP7j)。

页面顶部会直接显示当前渠道是否可用。若 API Key 未配置或会话密钥已随服务重启失效，“AI 渠道与 API Key”会自动展开；也可以从顶部状态条或失败结果中的“设置 API Key”直接定位输入框。

YuE2 歌曲风格训练按当前歌曲项目读取素材。训练页的“添加歌曲”会打开带操作提示的资产库；把至少两首歌曲加入当前项目后，返回训练页即可分别指定训练集和验证集。空状态也提供资产库入口和直接导入按钮。

每首含人声训练歌曲都可以直接在歌曲卡片内粘贴本曲歌词，也可以选择当前项目中的歌词资产；每首歌的曲风也可手动填写、选择曲风资产或使用右侧公共曲风。按钮旁会显示缺少曲风、歌词、验证集或授权确认等具体原因，以及后台预处理进度。训练方案默认使用“快速试训 · 200 步”，选择其他方案时高级参数会同步变化。训练完成后，训练记录下方会持续显示模型步数、实际采用的最佳检查点、loss、rank、大小和本机位置，并提供下载、打开文件夹和发送到歌曲创作。

### 安装

Registry 版本审核通过后，可通过 ComfyUI Registry/Manager 安装：

```bash
comfy node install yue2-t8
```

也可以手动安装：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/T8mars/Comfyui-YuE2-T8.git
```

安装节点后，进入节点目录并运行一次 `install_runtime.bat`。脚本会下载模型、统一 Python 3.12.10 运行时与 RVC 底模、CUDA 12.8 Torch、FFmpeg 和离线乐谱渲染组件。完成后重启 ComfyUI。

要求：Windows 10/11、NVIDIA GPU、建议 24GB 显存、建议至少 60GB 可用磁盘空间用于安装、下载与迁移（训练素材、检查点和作品另计）。正常生成、转谱和参考音色转换均使用离线模式。

### 模型放置路径

[YuE2 4.6B v2](https://huggingface.co/t8star/YuE2-RS-FTW-4.6B_v2-Comfy) 单独下载。3B、VAE 及配套模型见 [t8star/YuE2-Comfy](https://huggingface.co/t8star/YuE2-Comfy)。安装脚本固定使用已验证的提交 [`94f6d64c`](https://huggingface.co/t8star/YuE2-Comfy/commit/94f6d64c1b53a1700e8f76c0c4faff8500be7780)，其中补齐了 YuE2 风格训练所需的 `regularizer-safe-v1` 缓存和可移植的 MuLaCover 清单。默认放到当前节点目录的 `models` 下；也可以在 WebUI 顶部展开“模型位置与安装说明”填写其他硬盘的绝对路径，或者双击 `configure_models.bat` 后再安装。当前路径保存在 `settings.json`。

```text
ComfyUI/custom_nodes/yue2-t8/models/YuE2-3B/model.safetensors
ComfyUI/custom_nodes/yue2-t8/models/YuE2-Vae/model.safetensors
ComfyUI/custom_nodes/yue2-t8/models/SheetSage2/model.safetensors
ComfyUI/custom_nodes/yue2-t8/models/MERT-v2-FullSong/model.safetensors
ComfyUI/custom_nodes/yue2-t8/models/SheetSage2/render_assets/
ComfyUI/custom_nodes/yue2-t8/models/Seed-VC/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth
ComfyUI/custom_nodes/yue2-t8/models/Demucs/955717e8.safetensors
ComfyUI/custom_nodes/yue2-t8/models/RVC/
ComfyUI/custom_nodes/yue2-t8/models/YuE2-training/
ComfyUI/custom_nodes/yue2-t8/models/MuLaCover/
ComfyUI/custom_nodes/yue2-t8/models/HeartCodec-oss/
ComfyUI/custom_nodes/yue2-t8/models/Qwen3-Embedding-0.6B/
ComfyUI/custom_nodes/yue2-t8/models/SymbolicTranscriptor/
ComfyUI/custom_nodes/yue2-t8/models/YuE2-training/regularizer-safe-v1/codec.npy
ComfyUI/custom_nodes/yue2-t8/models/YuE2-training/regularizer-safe-v1/offsets.npy
ComfyUI/custom_nodes/yue2-t8/models/YuE2-training/regularizer-safe-v1/metadata.json
ComfyUI/custom_nodes/yue2-t8/models/MODEL_MANIFEST.json
ComfyUI/custom_nodes/yue2-t8/models/VOICE_MODEL_MANIFEST.json
ComfyUI/custom_nodes/yue2-t8/models/MULACOVER_MODEL_MANIFEST.json
```

手动 Git clone 时，把上面的 `yue2-t8` 换成实际仓库目录名 `Comfyui-YuE2-T8`。不要把权重直接放入 ComfyUI 的 `checkpoints` 目录；代码需要保留十二个模型子目录、三个根清单以及各目录配置和清单。`YuE2-training` 约 500 MB，其中 `regularizer-safe-v1` 是训练预处理使用的固定缓存；MuLaCover 相关四个目录可运行 `scripts/download_mulacover_models.py --root <整合包目录>` 下载并按固定版本校验。原生 [Comfyui-Mulacover-T8](https://github.com/T8mars/Comfyui-Mulacover-T8) 的模型加载器也可直接填写这里的 `models` 绝对路径，避免重复保存大模型。

如果使用自定义目录，该目录本身就是上面路径中的 `models`：十二个子目录和相应清单必须直接位于其中。命令行安装也可使用：

```powershell
.\install_runtime.bat -ModelsDirectory "D:\AI\YuE2-models"
```

#### 可选：YuE2-VAE-RS x3 音频解码器

[YuE2-VAE-RS x3](https://huggingface.co/goldhub/YuE2-RS-Finetunes/tree/main/VAE-RS) v1 / v2 是 Ruach Studio 在 m-a-p YuE2-Vae 标准解码器基础上扩大三倍、用音乐继续训练的解码器，读取同一组潜变量，只替换最后一步音频解码。需要时把文件下载到模型库的 `YuE2-VAE-RS` 文件夹，不放入 `MODEL_MANIFEST.json`：

```text
models/YuE2-VAE-RS/YuE2-VAE-RS-x3_v1.safetensors
models/YuE2-VAE-RS/YuE2-VAE-RS-x3_v2.safetensors
```

也接受同名的 `-full` 文件（标准编码器加该解码器）。歌曲创作“高级设置”的“音频解码器”、ComfyUI YuE2 模型加载节点的 `vae_decoder` 和 API 的 `vae_decoder`（`standard`、`rs_x3_v1`、`rs_x3_v2`）选择解码器；默认 `standard` 与以前完全相同。任务开始和解码前都按固定 SHA-256 校验文件，半精度、缺张量或放错版本的文件会说明原因后拒绝。x3 只以 float32 解码，关闭 TF32，分块两侧各读 60 帧上下文；解码更慢、占用更多显存。权重为 CC BY-NC 4.0（署名 YuE2、m-a-p 与 Ruach Studio），加载代码 `vendor/yue2_vae_rs` 为 Apache-2.0，DOI [10.5281/zenodo.24167962](https://doi.org/10.5281/zenodo.24167962)。

#### 可选：YuE2-VAE-RS 256 解码链（U1 + D256）

[256 解码链](https://huggingface.co/goldhub/YuE2-VAE-RS-x3)由两个文件组成：U1 把 25 Hz、64 通道的 YuE2 潜变量扩展为 50 Hz、128 通道，D256 再解码为 48 kHz 立体声。它适用于这里的每个底模，包括 4.6B v2。两个文件放在单独的文件夹，不放入 `MODEL_MANIFEST.json`，保留原版 VAE：

```text
models/YuE2-VAE-RS-256/YuE2-VAE-RS-U1_v1_165K.safetensors
models/YuE2-VAE-RS-256/YuE2-VAE-RS-D256_v1_60K.safetensors
```

下载固定版本的 [U1](https://huggingface.co/goldhub/YuE2-VAE-RS-x3/resolve/4078932ea3ac00bebd8b70121b067462a397cb6d/VAE-RS/YuE2-VAE-RS-U1_v1_165K.safetensors)（39,327,328 字节）和 [D256](https://huggingface.co/goldhub/YuE2-VAE-RS-x3/resolve/4078932ea3ac00bebd8b70121b067462a397cb6d/VAE-RS/YuE2-VAE-RS-D256_v1_60K.safetensors)（813,032,752 字节），再将 `vae_decoder` 选为 `rs_256_v1`。缺少任何一个文件，或任何一个文件不完整，都显示未就绪。两个文件的 SHA-256 在任务开始和解码前各校验一次。U1 每次读取整首歌的潜变量；D256 分块解码，两侧各读 64 帧上下文，只以 float32 运行。12 GiB 及以下的显存预算自动使用 128 帧分块，解码约占 2.2 GiB 显存。耗时与 x3 相近，约为标准解码器的两倍。权重为 CC BY-NC 4.0（署名 YuE2、m-a-p 与 Ruach Studio），代码 `vendor/yue2_vae_rs256` 为 Apache-2.0。

### 社区训练示例

[CSD Korean Female v1](https://huggingface.co/t8star/YuE2-Comfy/tree/main/Community-Models/CSD-Korean-Female-v1) 提供一个可导入的 RVC 歌声音色包、一个 YuE2 AR 风格 LoRA、固定 NAR 配套文件和三段试听。RVC 使用 46 段共 68.5 分钟录音训练 100 轮；YuE2 LoRA 完成 800 步，并按歌曲隔离验证集后选用第 200 步的最低验证损失检查点。新版完整整合包已预装这两个训练示例。

素材来自 CSD v1.1 中一位未署名的韩国职业女歌手，不是高允贞。CSD 衍生模型和试听按 CC BY-NC-SA 4.0 提供，仅限非商业用途；固定 NAR 配套文件保持 Mothersuperior 的 CC BY-NC 4.0，RVC 包同时保留上游使用协议。请以模型目录内的逐文件清单、署名和许可文件为准。

### 更新

从 v1.2.2 开始，本地 WebUI 首页右上方的运行状态卡提供“检查更新”按钮，页面打开时也会自动检查稳定版。发现新版后点击“更新到 vX”，程序会从 [最新版本清单](https://github.com/T8mars/Comfyui-YuE2-T8/releases/latest/download/update-manifest.json) 下载代码包、验证来源与 SHA256、备份旧代码、安装并重启当前端口。更新保留模型、本地 GGUF、作品、上传、导出、日志、缓存、助手草稿和设置。首次升级到 v1.3.0 会准备并校验统一运行时，补齐 RVC 底模，旧服务退出后再切换代码与 Python；新版服务通过启动检查才清理旧运行时。失败时恢复旧代码与原运行时。运行或排队任务存在时不会开始更新。

GitHub 的 `*-code.zip` 是自动更新用代码包，不含模型和 Python；完整版包含统一运行时与基础模型，GGUF 权重另选。v1.2.2 起可用页面更新器。更早版本建议把新版完整版解压到新目录，设置已有模型路径后启动，保留原安装目录和作品。

不要只把 v1.3.0 代码覆盖到旧版多 Python 整合包：新版需要统一环境迁移。请使用页面更新器，或在新目录安装完整版。首次升级需联网下载缺失组件并留出新旧环境并存的临时空间；已通过校验的模型会复用。

1.1.5 修复 Windows 长曲声学合成的显存峰值，默认按查询分块并卸载闲置 AR 权重；参考音色翻唱改为后台持久任务，支持阶段保存和恢复。完成后当前页面直接显示播放器、时长及下载按钮，刷新或切换页面后仍保留最近作品。详见 [验证记录](VALIDATION.md)。

### 使用

节点位于 `YuE2 音乐` 分类。`workflows` 目录提供歌词创作、先计划再渲染、外部 ABC 重生成、参考音色翻唱、YuE2 歌曲风格训练和 RVC 训练翻唱六类工作流。Windows 整合包可双击 `YuE2-T8.exe` 启动；节点源码包可双击 `start_webui.bat`。启动窗口会保留并显示服务地址或失败原因。若 8189 已由另一套空闲 YuE2 占用，启动器会校验进程后自动切换；有运行或排队任务时不会中断。`stop_service.bat` 用于手动停止后台服务。

参考音色翻唱需要 1–30 秒清晰单人干声，推荐 5–25 秒、无伴奏、少混响。工作流先生成或接收歌曲，再分离歌声/伴奏、转换音色并重新混音。请只使用本人声音或已经取得明确授权的声音。

首次使用建议先运行“YuE2 模型服务”节点或 WebUI 右上角的自检。所有输出保存在节点目录下的 `outputs/jobs`，导出结果保存在 `exports`。失败任务可在 WebUI“任务与版本”页直接展开日志，或打开节点目录下的 `logs`；页面会显示 worker 的具体异常，不再只报告退出码。

存储策略首次启动时写入节点目录的 `retention.json`：完成任务默认保留 30 天、最多 100 个且总计不超过 100 GiB；上传保留 7 天且不超过 10 GiB；普通日志保留 30 天且不超过 2 GiB。服务每 6 小时自动执行，也可在 WebUI“任务与版本”页手动执行。把需要长期保存的结果导出到 `exports`；自动策略不会删除该目录。

### 节点

| 节点 | 功能 |
| --- | --- |
| YuE2 模型服务 | 检查运行时、模型与共享服务 |
| YuE2 生成歌曲 | 歌词、风格、ABC 到完整音频 |
| YuE2 生成乐谱计划 | 只生成可编辑 ABC 计划 |
| YuE2 渲染乐谱计划 | 精确恢复或编辑后重生成 |
| YuE2 音频转谱 | 音频到 ABC、MIDI、事件与乐谱图 |
| YuE2 生成翻唱 | 使用核对后的 ABC 与新风格生成 |
| YuE2 参考音色翻唱 | 使用 Seed-VC + Demucs 转换人声音色并重新混音 |
| YuE2 加载 RVC 音色 | 从本地音色库选择已训练或导入的 RVC 音色与说话人 |
| YuE2 RVC 翻唱 | 分离完整歌曲、用 RVC 转换人声并与原伴奏重新混音 |
| YuE2 训练 RVC 音色 | 对工作台中已试听、已通过预检的 RVC 项目执行训练并返回音色 |
| YuE2 训练歌曲风格 | 预处理并训练工作台中的 YuE2 AR LoRA，产物可直接连接生成节点 |
| YuE2 生成语义 Tokens | 高级分阶段推理 |
| YuE2 声学合成 | 语义 tokens 到声学 latent |
| YuE2 VAE 解码 | latent 到 48kHz 双声道音频 |
| YuE2 导出工件 | 把完整工件复制到 `exports` |
| YuE2 卸载/取消 | 查询或取消当前隔离 worker |

## English

### Watch and listen

**[▶ YuE2-3B instrumental · 14 seconds](https://github.com/T8mars/Comfyui-YuE2-T8/raw/refs/heads/main/.github/showcase/four-bars.mp4)** · [Animated score](.github/showcase/four-bars.gif) · [ABC](.github/showcase/four-bars.abc) · [MIDI](https://github.com/T8mars/Comfyui-YuE2-T8/raw/refs/heads/main/.github/showcase/four-bars.mid) · [Plan and render](workflows/02_plan_then_render.json)

The first four bars follow 17 melody notes at 67 BPM. The waveform comes from the rendered audio. The MIDI includes the melody and a chord track voiced from the ABC chord symbols.

| [ComfyUI · 4.6B v2 workflow](workflows/07_4.6B_v2_song.json) | [T8 Music Studio · standalone bundle](https://github.com/T8mars/Comfyui-YuE2-T8/tree/studio) |
| :--- | :--- |
| [![ComfyUI model loader, song generator and audio preview](https://raw.githubusercontent.com/T8mars/Comfyui-YuE2-T8/main/.github/showcase/comfyui-46.png)](.github/showcase/comfyui-46.png) | [![YuE2 model selection, style and lyrics in T8 Music Studio](https://raw.githubusercontent.com/T8mars/Comfyui-YuE2-T8/main/.github/showcase/studio-yue2.png)](.github/showcase/studio-yue2.png) |
| Drop the workflow into ComfyUI and listen in Preview Audio. | Select YuE2 or ACE Flash in the song editor. |

### 1.7.4 · Registry installation fixes and RS-TW generation

[Download the node code](https://github.com/T8mars/Comfyui-YuE2-T8/releases/download/v1.7.4/Comfyui-YuE2-T8-v1.7.4-code.zip). Update the installed ComfyUI node and the matching YuE2 service together, then restart both. Existing workflows keep the original 3B and standard decoder.

If a Manager install lacks Chinese workflows or reports missing MuLaCover source files, install 1.7.4 after Registry approval or use the code ZIP above. The GitHub 1.7.3 ZIP already contains these files.

- **Backbone**. Set `yue2_model` to `YuE2-3B-RS-TW-2.0x0.75` for generation. Keep plans and style LoRAs from the original 3B with their original backbone.
- **Decoder**. Keep the original VAE installed. Download the optional weights separately and select `rs_x3_v1` or `rs_x3_v2` in `vae_decoder`. The x3 decoders use FP32 and may need more VRAM and time.

#### Instrumental generation

Turn on `instrumental` in **YuE2 生成歌曲** or **YuE2 生成乐谱计划**, or check **纯器乐** under the lyrics in the WebUI. Leave ABC empty and use `full` or `melody` to plan a score. Name the lead instrument in the style prompt. Existing workflows keep the switch off.

Lyrics are ignored when enabled. For newly planned, structurally valid two-voice ABC, the instrumental part takes the lead melody, keeping the beat grid and chord positions. The lead takes priority in bars with competing notes. Direct generation (`off`) uses text conditioning only. Supplied scores, saved plans, resumed checkpoints and scores that fail validation stay unchanged. Vocal sounds can still occur.

#### Linux song generation (experimental)

In the node directory create a dedicated environment with `python3.12 -m venv runtime`. Use `runtime/bin/python` for every step. Install PyTorch for your GPU first, then run `runtime/bin/python -m pip install -r requirements-generation.txt` and `runtime/bin/python -m pip check`. Keep an existing compatible CUDA or HIP build. The Windows lock includes platform-specific wheels.

For an offline check, run `runtime/bin/python -m app.yue2_app.check_generation` to check imports, stereo FLAC I/O and BF16 on the GPU. Add `--imports-only` for a CPU check or `--model YuE2-3B` to also verify the chosen backbone, original VAE and tokenizer. The original 3B needs its `MODEL_MANIFEST.json` in the model directory. Start the loopback service with `runtime/bin/python -m app.yue2_app.service`. Training, transcription and voice conversion require extra dependencies. Testing on the target GPU is still needed.

### 1.7.2 · Stem export and generation timing

- In the accompanying WebUI, choose **提取伴奏与人声** on a completed take to preview and download separate accompaniment and vocal WAV files. The original mix stays in history. Separation requires Demucs, `VOICE_MODEL_MANIFEST.json` and FFmpeg. It can run on CPU when no GPU is available. Vocal bleed and lost ambience are possible.
- Melody remakes now preserve the instrumental setting from assistant drafts. Expand **本次生成耗时** to see the loading mode and time spent on planning, AR, NAR and VAE. A take can omit lyrics even without reaching a length limit.
### 1.7.1 · Audio compatibility in ComfyUI

**Restart ComfyUI completely after updating.** If you installed a separate copy from a portable bundle, update the YuE2 node that ComfyUI actually loads. Keep `prestartup_script.py` beside `nodes.py`.

- YuE2 now loads CFFI before the built-in GLSL nodes to prevent `ffi_prep_closure` errors in affected environments during covers, transcription and audio readback.
- The audio path checks for empty audio, non-finite samples and invalid input sample rates. Existing weights still work. No additional audio patch is required.

### 1.7.0 · Choose a YuE2 backbone

Existing workflows default to **YuE2-3B**. Open [07 · 4.6B v2 song](workflows/07_4.6B_v2_song.json) or set `yue2_model` on `YuE2ModelLoader`. Connect the same handle throughout a generation chain.

Download the [4.6B v2 BF16 directory](https://huggingface.co/t8star/YuE2-RS-FTW-4.6B_v2-Comfy/tree/main). Save the contents to `YuE2-RS-FTW-4.6B_v2/` beside [`YuE2-Vae/`](https://huggingface.co/t8star/YuE2-Comfy/tree/main/YuE2-Vae) in the model library. Omit the `-Comfy` suffix from the local folder name. Use the root BF16 `model.safetensors`, configuration files, `qwen.tiktoken` and `weights_manifest.json`. Keep the original bundle manifest. The code update excludes model weights. Single-file ComfyUI, INT8 and GGUF variants require other loaders.

An optional 3B merge, [RS-TW 2.0 × 0.75](https://huggingface.co/goldhub/YuE2-RS-Finetunes/tree/1543b79caff4c7b9a951ec9dbd07f91cc2d84abc) by Ruach Studio, is a separate 28-layer backbone for generation only. Plans, intermediate files and style LoRAs made with the stock 3B are refused. Create `YuE2-3B-RS-TW-2.0x0.75/` in the model library and add four files from that fixed revision: [`YuE2-3B-RS-TW-2.0x0.75-BF16.safetensors`](https://huggingface.co/goldhub/YuE2-RS-Finetunes/resolve/1543b79caff4c7b9a951ec9dbd07f91cc2d84abc/YuE2-3B-RS-TW-2.0x0.75-BF16.safetensors) renamed to `model.safetensors`, `config.json`, `qwen.tiktoken` and `yue2_generation_config.json`. Then set `yue2_model` to `YuE2-3B-RS-TW-2.0x0.75`. Leave the `YuE2-3B` folder as it is. The weights are CC BY-NC-SA 4.0.

Use `auto` for available GPU memory. The CPU offload fallback is slower. Choose the training backbone before taking a dataset snapshot. Use a matching style LoRA with `cot=off`. The 38-layer release uses its native acoustic layers. To compare models, reuse the ABC text in a new job. Plans, intermediate files and training checkpoints are model-specific.


YuE2 Music T8 integrates YuE2-3B and 4.6B v2 full-song generation with ComfyUI and includes a standalone local WebUI. Its local scheduler runs models in isolated Python workers, so installing the node does not replace ComfyUI's Torch packages. Version 1.1.4 adds a configurable model directory and code-only GitHub Release update metadata.

Install it with `comfy node install yue2-t8`, then run `install_runtime.bat` once from the node directory and restart ComfyUI. The installer downloads the default models from [t8star/YuE2-Comfy](https://huggingface.co/t8star/YuE2-Comfy) into `<node-directory>/models`; use the WebUI model settings or `configure_models.bat` to place them on another drive. Keep all twelve model subdirectories, including RVC, YuE2-training and the four MuLaCover components, with their configuration files. Windows and an NVIDIA GPU are required, with 24GB VRAM and at least 60GB free disk space recommended for installation and migration, plus storage for training data and outputs.

The node pack supports Chinese and English lyrics, editable ABC plans, multi-candidate generation, SheetSage2 transcription, melody remake, MuLaCover audio/MIDI remixing, Seed-VC and RVC voice conversion, YuE2 style LoRA and RVC training, staged inference, per-task cancellation, history, and artifact export. Training datasets and rights review are prepared in the local studio; native ComfyUI nodes run the checked project and can connect the resulting model directly to generation or voice conversion. MuLaCover results include playable audio and extracted melody, chord and drum MIDI, and can be sent directly to voice conversion. A separate native, in-process node package is available at [Comfyui-Mulacover-T8](https://github.com/T8mars/Comfyui-Mulacover-T8).

The model root is shared by the WebUI, ComfyUI nodes and native MuLaCover nodes. For all optional features, keep the original model directories (`YuE2-3B`, `YuE2-Vae`, `MuLaCover`, `HeartCodec-oss`, `Qwen3-Embedding-0.6B`, `SymbolicTranscriptor`, `SheetSage2`, `MERT-v2-FullSong`, `Demucs`, `Seed-VC`, `RVC`, and `YuE2-training`) plus `MODEL_MANIFEST.json`, `VOICE_MODEL_MANIFEST.json` and `MULACOVER_MODEL_MANIFEST.json`. YuE2 style training also requires `YuE2-training/regularizer-safe-v1/codec.npy`, `offsets.npy` and `metadata.json`; the installer is pinned to the verified model commit that contains these files.

Optional YuE2-VAE-RS x3 decoders (v1, v2, by Ruach Studio, CC BY-NC 4.0) decode the same latents with a larger decoder. Download them into `<models>/YuE2-VAE-RS/` and choose `vae_decoder` (`standard`, `rs_x3_v1`, `rs_x3_v2`) in the WebUI advanced settings, the ComfyUI model loader or the API; `standard` stays the default and is unchanged. Files are checked against pinned SHA-256 values when a job starts and again before decoding; float16, partial or swapped copies are refused with a reason.

The optional [YuE2-VAE-RS 256 chain](https://huggingface.co/goldhub/YuE2-VAE-RS-x3) (Ruach Studio, CC BY-NC 4.0) is two files: U1 lifts the 64-channel latents at 25 Hz to 128 channels at 50 Hz, and D256 decodes them to 48 kHz stereo. It works with every backbone here, 4.6B v2 included. Download [U1](https://huggingface.co/goldhub/YuE2-VAE-RS-x3/resolve/4078932ea3ac00bebd8b70121b067462a397cb6d/VAE-RS/YuE2-VAE-RS-U1_v1_165K.safetensors) (39,327,328 bytes) and [D256](https://huggingface.co/goldhub/YuE2-VAE-RS-x3/resolve/4078932ea3ac00bebd8b70121b067462a397cb6d/VAE-RS/YuE2-VAE-RS-D256_v1_60K.safetensors) (813,032,752 bytes) into `<models>/YuE2-VAE-RS-256/`, keep the original VAE, and set `vae_decoder` to `rs_256_v1`. It is ready only when both files are whole, and both are checked against pinned SHA-256 values. Budgets of 12 GiB or less use 128-frame tiles, which need about 2.2 GiB of VRAM. It takes about as long as x3, twice the time of the standard decoder.

The standalone v1.5 studio uses one CPython 3.12.10 runtime for music, transcription, Seed-VC, RVC, YuE2 style training and optional GGUF. Its project workspace and content-addressed asset library connect source songs, stems, lyrics, scores, generated versions, voices and trained models. YuE2 AR LoRA training uses immutable train/validation snapshots, pinned Mothersuperior v4 companion resources, loss tracking, resumable checkpoints and an in-page audio preview. Version 1.4.11 samples reproducible 768-token semantic windows (about 30 seconds) from complete songs, while validation checks fixed start, middle and end windows with song-disjoint groups. Trained adapters are currently enabled only for the validated direct-generation mode. The updater migrates legacy runtimes and rolls back a failed startup.

The [CSD Korean Female v1 examples](https://huggingface.co/t8star/YuE2-Comfy/tree/main/Community-Models/CSD-Korean-Female-v1) include an importable RVC singing voice, a YuE2 AR style LoRA, its pinned NAR companion and three audio demos. The matching complete local bundle has both trained examples preinstalled. The source is one unnamed professional Korean female singer documented by CSD, not Go Youn-jung. CSD derivatives are non-commercial CC BY-NC-SA 4.0; the unchanged NAR companion remains CC BY-NC 4.0 and the RVC package also retains its upstream agreement.

## Links

- Creator: By Bilibili creator T8star-Aix
- GitHub: https://github.com/T8mars/Comfyui-YuE2-T8
- Bilibili: https://space.bilibili.com/385085361
- YouTube: https://www.youtube.com/@T8star-Aix/
- API: https://api.seedance.nz/sign-up?aff=5f4w
- 在线 AI 应用 / Online AI apps: https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121
- ComfyUI 整合包 / Portable package: https://pan.quark.cn/s/264edb7e36bd
- Full portable bundle on Hugging Face: https://huggingface.co/t8star/YuE2-Comfy/resolve/main/bundles/Yue2-T8-Onekey-v1.5.4-Windows-NVIDIA.rar?download=true
- Hugging Face: https://huggingface.co/t8star
- [YuE2 4.6B v2 · BF16](https://huggingface.co/t8star/YuE2-RS-FTW-4.6B_v2-Comfy)
- [YuE2 3B, VAE and companion models](https://huggingface.co/t8star/YuE2-Comfy)
- Release validation: [VALIDATION.md](VALIDATION.md)

## License

YuE2 first-party inference code and model weights are licensed under CC BY-NC 4.0 and are for non-commercial use. Seed-VC source is GPL-3.0. Demucs, BigVGAN and other third-party components retain their own licenses; see `THIRD_PARTY_NOTICES.md`, `MODEL_LICENSE`, `vendor/seed-vc/LICENSE`, and `vendor/licenses`.

This integration vendors YuE2 inference code version 0.1.6 from commit `8e06871aa2e704d87ffb9bc71b5f5420f6813724` of https://github.com/multimodal-art-projection/YuE.
