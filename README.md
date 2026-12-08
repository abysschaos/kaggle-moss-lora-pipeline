# OpenMOSS MOSS-Image Dual-Track LoRA Training Pipeline

[![Latest Release](https://img.shields.io/github/v/release/abysschaos/kaggle-moss-lora-pipeline?color=blueviolet)](https://github.com/abysschaos/kaggle-moss-lora-pipeline/releases/latest)
[![License: Apache 2.0](https://img.shields.io/github/license/abysschaos/kaggle-moss-lora-pipeline?color=blue)](./LICENSE)
[![Base Model](https://img.shields.io/badge/Base%20Model-Base%20%7C%20Heal%20%7C%20SFT-green.svg)](https://huggingface.co/KBlueLeaf/MOSS-Image-heal)
[![Engine](https://img.shields.io/badge/Engine-KohakuMossTrainer-orange.svg)](https://github.com/KohakuBlueleaf/KohakuMossTrainer)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Kaggle%20T4-lightgrey.svg)](#快速开始-quickstart)

> 一套面向 **OpenMOSS MOSS-Image (5B Single-Stream DiT)** 的双轨 LoRA / DoRA / LoHa / LoKr 自动化训练与工程调度方案，基于 [KohakuBlueleaf/KohakuMossTrainer](https://github.com/KohakuBlueleaf/KohakuMossTrainer) 构建，全面兼顾 **Windows 消费级显卡（6GB~16GB VRAM）零黑框图形化极速炼丹** 与 **Kaggle / Colab 云端免费 GPU 自动化流水线**。

---

## 目录 (Table of Contents)

- [项目定位与核心特性](#项目定位与核心特性)
- [系统架构与双轨数据流](#系统架构与双轨数据流)
- [双轨硬件与效率对比](#双轨硬件与效率对比)
- [快速开始 (Quickstart)](#快速开始-quickstart)
- [详细使用指南](#详细使用指南)
- [配置项与环境变量](#配置项与环境变量)
- [ComfyUI 官方原生推理规范](#comfyui-官方原生推理规范)
- [项目目录结构](#项目目录结构)
- [核心技术文档体系](#核心技术文档体系)
- [更新计划 (Roadmap)](#更新计划-roadmap)
- [常见问题与排错指引](#常见问题与排错指引)
- [开发与贡献指南](#开发与贡献指南)
- [致谢与开源许可证](#致谢与开源许可证)

---

## 项目定位与核心特性

在消费级显卡（如 8GB VRAM 的 RTX 4060 / 4070 Laptop）或免费云端容器（Tesla T4 16GB）上微调 50 亿参数的 MOSS-Image 单流 DiT 与 9B Qwen3.5 文本编码器，容易遭遇联合加载显存溢出（>22 GB）、PyTorch 动态库脱节、Windows Triton 中文路径解码失败以及半精度残差尖峰溢出。本项目在不修改原生权重格式的前提下，将环境治理、三阶解耦调度、多子集配比与视觉化监控打包为开箱即用的双轨工程系统。

- **全谱系底模与显存弹性档位**：本地与云端双轨同步支持 `MOSS-Image-Base`、`MOSS-Image-heal` 与 `MOSS-Image-SFT` 三大变体自动探测，提供 `auto / 6g / 8g / 12g / 16g / 24g` 六档精准校准显存配置（`MAX_TOKENS = 4352 / 6144 / 8192 / 12288`，区分 `6g <=7G` 与 `8g <=10G` 并首次无配置时为 `<=10GB` 默认 `896px` 甜点分辨率）；支持 `--base_precision`、`--int8_compute`、`--compile_mode`（`off / block`）、`--step_release`、非 Heal 底模 `FP16_FIX="online"` 与 Dual-T4 DDP `DATA_BALANCE=True` 负载均衡。
- **三阶时序解耦、真·零拷贝复用与缺模拉取**：支持全盘动态盘符枚举（`A~Z`）、解析 ComfyUI `extra_model_paths.yaml` 共享库与 `HF_HOME` 缓存，自动跳过 `loras/` 目录并支持直接以标准 POSIX 绝对路径传给引擎，**彻底杜绝跨盘偷拷 15~25GB 模型占满 C 盘**；如果缺失核心底模，Tab 3 支持 **【⬇️ 拉取缺失底模】** 直连 Hugging Face 或国内镜像 `hf-mirror.com` 执行 `.part` 断点续传下载；按需路由 Qwen3.5-9B 至 CPU / `cuda-ring`（主机内存 ≥22GB 或 GPU ≥15GB 优先选用 BF16 文本编码器）。
- **零黑框 Windows 跨机自举与双解释器解耦**：开源 C# 启动器 [MossTrainerLauncher.cs](launcher/MossTrainerLauncher.cs) 与 [silent_launcher.pyw](scripts/silent_launcher.pyw) 执行 `Tkinter` 存在性校验与进程秒退 stderr 捕获，彻底杜绝精简版 `python_embeded` 导致的静默闪退，并拆分为 **GUI 解释器** 与 **GPU 训练解释器（`train_python`）**；整合包复用严格走隔离层 `runtime/overlay_site` 与 `PYTHONPATH`，零污染保护别人原有的 ComfyUI 环境；纯净新机支持调用 `uv` 自动包内安装自带 Tk 的 Python 3.12 并按 `nvidia-smi` 动态匹配 `cu130` / `cu128`（RTX 50 `sm120`）/ `cu126` 或 Intel Arc `xpu`（无独显轻薄本自动进入“纯云端轻量模式”免下 3GB PyTorch）。内建 **【🩺 硬件诊断 (Doctor)】**（接通 `kohakumoss-doctor` 排查 MSVC / SDK / `nvcc` 与清除失败内核缓存）、中文路径 Triton/Inductor 安全重定向，以及标题栏 **【🔄 检查更新】**（支持 Release Notes 预览、用户确认、SHA-256 验真、热替换与失败自动回滚）。
- **原生桌面控制台与 6-Tab 分区看板**：1 秒无第三方依赖编译为原生 `MOSS_LoRA_Trainer.exe`（或直接下载免配置的自包含便携包 `MOSS_LoRA_Trainer_vX.Y.Z_Windows.zip`）；采用 `core/` + `ui/` 解耦架构与深色 `6-Tab` 选项卡工作区，支持在 Tab 1 顶部一键切换 **【目标算力】**（`💻 本机显卡 / ☁️ Kaggle 双卡 T4 / ⚡ Kaggle 单卡 T4`），内置 **9 套黄金预设模板**（5 套画风类默认启用 **EDM2 Power EMA**，`pixel_style` 自动切入 **`RESAMPLE="nearest"`** 最邻近无损缩放，`character`/`multi_char`/`concept` 校准为单流宽 DiT 推荐的 `LoRA+=4.0`），并按双卡 `MAX_TOKENS=9216×2卡` 并发吞吐智能校准 `GradAcc`、$\sqrt{B}$ 学习率、防欠拟合最低步数下限与存盘间隔；内置 **【🗂️ 任务档案管理中心】**、原生实时 Loss / EMA 折线图与四维深度体检 **【🩺 一键体检图集】**。
- **零代码 Kaggle 云端四模图集直拉与双通道抗断链推进**：直接在本地 GUI 的【☁️ 云端遥控】完成 `kaggle.json` 凭据隔离保存与 **HF Access Token 本机标准路径 (`~/.cache/huggingface/token`) 安全持久化**，支持 **5 站临时外链 (`url`)**、**HF 私有仓库 (`hf`)**（留空自动建库及一键补装 `huggingface_hub`）、**Cloudflare R2 (`r2`)** 与 **Kaggle 私有 Dataset (`local`)**，云端容器剧本同步支持 `--kohakumoss_ref`、`sm60` (P100) 风险前置告警、T4 `tilelang` 可选加速探测、`MAX_RUN_MINUTES` 超时存盘、`--no-run` 交互式 Notebook 直推与零 API 手动上传导出包；Tab 5【🗂️ 任务档案】自动登记并展示每次推送的 Kaggle 项目网页，支持一键直达网页及云端/仅本地双模式删除。
- **全场景断点续炼与中途暂停存盘**：支持 `fresh / resume / init_from` 三大训练模式、双轨同步解析 `safetensors` 头部自动对齐已有架构（完整支持 `lora / loha / lokr / oft / tlora` 与 `TRAIN_NORMS`）、训练中途随时点击【暂停并存盘】安全退出并保留权重，以及每 10 秒后台增量同步导出产物与 `samples/` 预览图到专属目录与 ComfyUI `models/loras/`。
- **高阶适配器防过拟合、多粒度 JSONL 与蒸馏平滑体系**：双轨全面支持 **`lora / loha / lokr / oft / tlora`** 五大适配器与 **`adamw / adamw16 / adamw8bit_kernel / muon`** 四大优化器；支持 **EDM2 Power EMA (`--ema power`)**、**`train.jsonl` + `mix` (`CAPTION_VARIANTS=4`，含 `"short"` 与 `keep_first=1 / underscores=False`)**、`--background (white/gray/black)`、多子集 `loss_weight`、6G/8G 自动禁预览护盾及原底模 Teacher 蒸馏（Dual-T4 DDP 自动降级 `low / 6144`）。

---

## 系统架构与双轨数据流

```mermaid
flowchart LR
    U1["Windows 本地 GUI / CLI<br/>(MOSS_LoRA_Trainer.exe / train_local.py)"] --> P1["三阶解耦配置生成器<br/>(单图集或 --subsets_json 多子集)"]
    U2["Kaggle / Colab 云端<br/>(Notebook / train_moss.py)"] --> P1
    P1 --> P2["底层引擎与自愈补丁<br/>(KohakuMossTrainer + PAUSE 钩子 + objective 幂等修补)"]
    P2 --> S1["阶段 1: Qwen3.5-9B 文本离线提取<br/>(CPU 0 GiB 或 CUDA 并发)"]
    S1 --> S2["阶段 2: FLUX.2 VAE 潜空间提取<br/>(动态分桶 1024/896/768/512)"]
    S2 --> S3["阶段 3: 5B DiT Flow Matching 微调<br/>(LoRA/DoRA/LoRA+ + GradAcc/Mu)"]
    S3 --> O1["ComfyUI 原生即插权重<br/>(<lora_name>-comfy.safetensors)"]
    S3 --> O2["LyCORIS 全量架构权重<br/>(<lora_name>-lycoris.safetensors + training_summary.json)"]
```

---

## 双轨硬件与效率对比

| 评估维度 | 模式 A：云端 Kaggle / Colab 自动化 | 模式 B：Windows 本地消费级显卡极速模式 |
| :--- | :--- | :--- |
| **目标硬件** | **Kaggle GPU T4 x2 (16GB × 2)** / T4 x1 / Colab L4 / A100 | RTX 4070 / 4060 / 3060 / 2060 (6GB ~ 16GB VRAM) |
| **计算精度** | 物理架构检测 `sm>=80`（T4 自动 FP16 + 防溢出，L4/A100 用 BF16） | 原生硬件级 BF16（Turing 显卡自动平滑回退 FP16） |
| **显存档位与分辨率** | 支持 `auto / 6g / 8g / 12g / 16g`、`1024 / 896 / 768 / 512` 与 **Dual-T4 DDP** | GUI / CLI 自由切换显存档位、`896` 甜点分辨率与底模计算精度 |
| **底模变体支持** | `heal` / `base` / `sft` 全谱系，Dual-T4 DDP 自动优选 `int8`+`ckpt-resident` | 自动探测并直连现有本地 `Base` / `Heal` / `SFT` 文件 |
| **单步实测参考速度** | **Dual-T4 DDP: ~30.2 秒/step (并发 4×1024 图，约 7.5 秒/图)**；单卡 ~42s | ~7 - 9 秒 / step (RTX 40 系列, 提速约 4.5 倍) |
| **模型资产依赖** | 从 HuggingFace 按所选变体与量化规格高速拉取 | 优先零拷贝复用本机 ComfyUI 模型库，无需重复下载 |
| **标准入口** | [notebooks/kaggle_moss_lora_training.ipynb](notebooks/kaggle_moss_lora_training.ipynb) 或桌面 GUI【☁️ 云端遥控】/ `.\scripts\push_to_kaggle.ps1` | `MOSS_LoRA_Trainer.exe`（由 [build_exe.bat](build_exe.bat) 1 秒编译）或 [launch_ui.vbs](launch_ui.vbs) |

---

## 快速开始 (Quickstart)

> **路径避坑铁律**：Windows 本地运行请务必将仓库解压或克隆至**纯英文且无空格**的磁盘路径（如 `D:\kaggle_moss_lora_pipeline\`），避免 PyTorch C++ 算子或 Triton 解码发生路径异常。
> **第一次炼丹不知道按钮是干嘛的？** 直接点击阅读 **[📖 小白傻瓜式使用指南 (含全部按钮与参数大白话字典)](docs/beginner_guide.md)**，30 秒看懂从体检图集到出图避坑！

### 方式一：Windows 本地极速上手（3 步零黑框启动）

#### 1. 获取项目代码与发行工具
- **推荐下载便携压缩包**：前往 [GitHub Releases 最新稳定版 (v1.10.7)](https://github.com/abysschaos/kaggle-moss-lora-pipeline/releases/latest) 直接下载自包含纯净便携包 `MOSS_LoRA_Trainer_v1.10.7_Windows.zip`（含完整源码与预编译 `MOSS_LoRA_Trainer.exe`，可对照 `SHA256SUMS.txt` 校验），解压到纯英文目录后直接双击 `MOSS_LoRA_Trainer.exe` 即可（无环境时会自动引导补齐或复用现有整合包）。

#### 2. 环境就绪与原生启动器构建
- **若本机已安装 ComfyUI / 秋叶 / StabilityMatrix / Conda 整合包**：启动器与控制台会自动全盘扫描并将缺失训练包隔离装入 `runtime/overlay_site`（零污染不破坏他人原有整合包）。
- **若为全新纯净 Windows 系统**：双击 `MOSS_LoRA_Trainer.exe` 或 [install_windows.bat](install_windows.bat)（`.\scripts\install.ps1`），即使没有预装 Python 也会自动往包内拉取独立 `uv` + 自带 Tkinter 的 Python 3.12，按 `nvidia-smi` 动态匹配 `cu130` / `cu128`（RTX 50 系列） / `cu126` 或 Intel Arc `xpu`（无独显轻薄本支持免装 PyTorch 的纯云端轻量模式）。
- **自行打包自包含发布包**：开发者可运行 `.\scripts\package_release.ps1`，一步编译 `MOSS_LoRA_Trainer.exe` 并剔除私有数据打包为纯净 `MOSS_LoRA_Trainer_vX.Y.Z_Windows.zip`。

#### 3. 选择适合你的启动入口

| 启动入口 | 类型 | 核心定位与适用场景 | 是否弹黑框 |
| :--- | :--- | :--- | :--- |
| **`MOSS_LoRA_Trainer.exe`** | 原生 WinExe 启动器 | **日常桌面首选**：1 秒由源码透明编译，带多分辨率图标、可固定 Windows 任务栏、内置高速 PyTorch 直达通道 | 否（全链路静默） |
| [launch_ui.vbs](launch_ui.vbs) | Windows Script Host | **免编译备选**：未执行 `build_exe.bat` 时直接双击使用，后台静默拉起 `silent_launcher.pyw` 与 GUI | 否 |
| [launch_ui.bat](launch_ui.bat) | 批处理兼容入口 | 用于双击习惯或快捷脚本中转，自动转交 `launch_ui.vbs` 后立即关闭窗口 | 极短闪关 / 否 |
| [scripts/run_local.ps1](scripts/run_local.ps1) | 交互式 PowerShell CLI | **终端/无人值守调试**：快速检测显卡与默认图集后直接敲回车或输入 `custom` 跑 CLI | 是（终端模式） |

打开图形控制台后，界面按任务划分为左侧 **6 大选项卡**与右侧**实时监控看板**：在【📂 数据与续炼】选择图集并点一次【🩺 一键体检图集】（或启用多子集配平），在【🚀 快速训练】顶部一键套用 9 套实战模板（`艺术画风 / 单人角色 / 多人物配比 / 多画风配比 / 概念与动作 / LoKr 高还原画风 / 像素与极锐硬边 / 小图集防过拟合角色 / Muon 画风加速`）并点击【📐 一键对齐推荐步数】，随后点击【🚀 启动本地极速训练】即可在右侧实时观察 Loss / EMA 曲线，训练完成后权重自动归档到 `output/<lora_name>/` 并可同步至 `ComfyUI/models/loras/`。

---

### 方式二：Kaggle 云端免费部署（无需本地高性能显卡）

#### 首选方式：本地桌面端【☁️ 云端遥控】零代码四模图集直拉与双通道抗断链推进

不写一行代码、也不用打开繁琐的终端和网页上传表单，在 `MOSS_LoRA_Trainer.exe` 中切到 **`☁️ 云端遥控`** 选项卡（快捷键 `Ctrl+4`）四步即可全自动完成云端炼丹与成品回收：
1. **接入凭证**：点击【📥 导入 kaggle.json】（或填入 Kaggle 用户名与 API Key 后点保存），密钥仅写入本机 `~/.kaggle/kaggle.json`，随后可点【🔍 检测连通性】验证权限。
2. **选目标算力、超时存盘与图集来源（四选一）**：先在 Tab 1 顶部把【目标算力】切到 `☁️ Kaggle 双卡 T4`（软件会自动按双卡 4 图/步把预设 `GradAcc` 归 1、校准学习率与推荐步数，并按步数细化存盘与短步 EMA），再到 Tab 4 选定 `🔥 双卡 T4 DDP (推荐)` / `⚡ 单卡默认 GPU`、底模分支及**自动存盘时限(分)**（默认 `540` 分钟）；在 **【训练图集来源】** 按需选择：
   - **🔗 临时外链 (5站免配)**：无需任何第三方账号，自动按当前 `lora_name` 生成 `{lora_name}-data` 压缩包（`_direct.zip`）并按序尝试 `temp.sh / filebin.net / transfer.whalebone.io / ul.sto.care / tmpfiles.org` 候选节点，**成功上传 1 站即止**（失败自动顺延下一站，同时兼容手动 `|` 多镜像；已移除会触发 Kaggle 后端风控的 `x0.at`），云端容器开机直接 `curl` 拉入 `/tmp/`（`dataset_sources=[]`），免 Kaggle 数据集审核；
   - **🤗 HF 私有仓库**：支持勾选“开炼前自动上传本地图集至 HF 私有仓”或“仅直拉已有仓库”，长期复用最省心（100GB 免费私有空间）；
   - **☁️ R2 私有存储**：填入 Cloudflare R2 Account ID / Bucket / API 密钥并安全存至 `~/.kaggle/r2_credentials.json`，自动上传压缩包并签发 7 天 AWS4 预签名直链供 Kaggle 私有拉取；
   - **📦 Kaggle 私有集**：直接将图集上传为 Kaggle Private Dataset 并挂载。
3. **一键开炼或免排队交互式直推（带防过曝检查）**：点击绿色主按钮进入后台批处理队列一键启动（推送双卡前若检测到高曝光隐患会弹出自动重算/强推确认窗）；若遇账号占槽或后台 `QUEUED` 堵车（网页新建空白笔记本却可秒运行），直接点击 **【⚡ 免排队：推送为交互式 Notebook 并打开网页直接跑 (绕过后台排队)】**（`--no-run` Quick Save，自动切换至独立 `-nb` 后缀防与同名 `script` 撞型，并通过 `%%writefile` 明文隐藏单元写出脚本 + 实时流式输出）：打开预览页若看到 `Version 1 of 1` / `Runtime: 9s` / 黑色 **`Edit`** 按钮代表保存成功（尚未开始执行），先点击右上角黑色 **`Edit`** 进入编辑器，关掉左下角 `View Active Events` 占槽旧会话后再点顶部 **`Run All`** 即可在交互式 GPU 池开机；也可点击【📦 导出免 API 手动上传包】生成预填 `.ipynb` 与操作指南。
4. **日志监控、停机控制与按需一键拉回**：开启【⏱️ 自动轮询 (30s)】或点【📜 拉取云端日志】在右侧查看输出（遇到 `QUEUED` 时自动运行 `diagnose_kaggle_queue_blockers` 巡检同账号占槽任务与交互式 GPU 草稿并标出提醒）；云端采用 `/tmp` 冷热存储分离防 20 GB 爆盘，并支持超时早停/勾选 `--keep_cloud_resume` 时按需保住最新 1 份无损断点至 `/kaggle/working/resume_latest/`；待云端变成 `COMPLETE` 后可按 **【🎯 仅最终 ComfyUI 成品 / 📦 全部导出权重 / 🗂️ 完整原始输出】** 范围点击【3️⃣ 一键拉回成品权重】，通过 `--file-pattern` 跳过数 GB 优化器断点直拉纯净成品至 `output/<lora_name>/`、优选同步 `-comfy` 权重至 `ComfyUI/models/loras/`，并在右侧画出云端收敛 `Loss / EMA` 曲线！

#### 备选方式：纯网页端 Notebook 运行
1. 将本地图片与同名 `.txt` 自然语言标注打包为 ZIP（或使用桌面端导出的免 API 上传包），在 Kaggle 创建私有 Dataset（**+ Create -> New Dataset**）。
2. 新建 Notebook，开启 **GPU T4 x2**（或 `T4 x1`）与 **Internet on**，挂载私有数据集。
3. 导入仓库中的 [notebooks/kaggle_moss_lora_training.ipynb](notebooks/kaggle_moss_lora_training.ipynb)（或免 API 导出包里的预填 `.ipynb`），核对顶部的 `LORA_NAME`、`TRIGGER_WORD`、`ALGO`、`USE_DORA`、`SUBSETS_JSON` 后点击 **Run All**，完工后下载 `{LORA_NAME}_lora_results.zip`。完整图文说明见 [docs/kaggle_deployment_guide.md](docs/kaggle_deployment_guide.md)。

---

## 详细使用指南

### 1. 本地 CLI 标准调用示例 ([train_local.py](train_local.py))

```powershell
# 查看当前版本
python train_local.py --version

# 常规单人角色 + DoRA + 梯度累积 + 精细细节 Mu=0.35 + 896 甜点分辨率训练
python train_local.py `
    --data_dir "./dataset/my_char" `
    --lora_name "my_char_dora_v1" `
    --trigger_word "my_char" `
    --repeats 6 `
    --epochs 4 `
    --steps 400 `
    --rank 32 `
    --alpha 32.0 `
    --algo lora `
    --dora `
    --target_preset attn-mlp `
    --loraplus_ratio 2.0 `
    --grad_acc 2 `
    --timestep_mu 0.35 `
    --vram_preset 16g `
    --resolution 896 `
    --base_precision auto `
    --tune off `
    --overlong drop_tokens `
    --precision bf16 `
    --text_device cpu `
    --copy_to_comfy_loras
```

### 2. 多子集配比调用示例（多人物 / 多画风 / 概念均衡）

准备一个 JSON 配置文件（或直接传入 JSON 数组字符串），指定各子集名称、独立目录、专属触发词与独立重复倍率：

```json
[
  {"name": "char_alice", "path": "D:/datasets/alice", "trigger": "alice_char", "repeats": 6, "enabled": true},
  {"name": "char_bob",   "path": "D:/datasets/bob",   "trigger": "bob_char",   "repeats": 12, "enabled": true}
]
```

```powershell
python train_local.py `
    --subsets_json "./subsets.json" `
    --lora_name "duo_alice_bob" `
    --steps 800 `
    --rank 48 `
    --alpha 48.0 `
    --algo lora `
    --dora `
    --target_preset attn-mlp+text-refiner `
    --loraplus_ratio 2.0 `
    --copy_to_comfy_loras
```

> 本地 54 个 CLI 开关与云端 60 个 CLI / 环境变量参数全表，请参阅 [docs/parameter_configuration_reference.md](docs/parameter_configuration_reference.md)。

### 3. 断点续炼与已有 LoRA 继续微调

- **继续中断任务 (`resume`)**：`--train_mode resume --resume_from latest`（或指向具体 `step_XXXXXXXX` 目录），程序会自动顺延剩余步数。
- **基于已完成权重二次强化 (`init_from`)**：`--train_mode init_from --init_from "./output/my_lora/my_lora-comfy.safetensors"`，系统自动嗅探权重文件中的 `LoRA / LoHa / LoKr`、`DoRA`、`Rank / Alpha` 与 `PRESET` 对齐初始化。

---

## 配置项与环境变量

本仓库提供完整脱敏的环境变量模板 [.env.example](.env.example)，包含本地路径指针与云端全量环境开关。以下列出高频关键环境变量：

| 变量名 | 默认值 | 适用脚本 | 核心作用说明 |
| :--- | :--- | :--- | :--- |
| `COMFYUI_PYTHON` | 自动探测 | `MossTrainerLauncher` / `silent_launcher` / `run_local.ps1` | 显式指定本地 ComfyUI `python.exe` 绝对路径 |
| `COMFYUI_PATH` / `COMFYUI_MODELS` | 自动探测 | `train_local.py` | 指定本机 ComfyUI 根目录或 `models/` 路径，优先级高于全盘扫描 |
| `HF_TOKEN` | 空 | 云端 `train_moss.py` | 加速拉取 HuggingFace 权重并降低限流概率 |
| `MODEL_VARIANT` | `heal` | `train_moss.py` | 指定云端底层权重分支：`heal` / `base` / `sft` |
| `VRAM_PRESET` | `auto` | `train_moss.py` | 云端/本地显存档位：`auto` / `6g` / `8g` / `12g` / `16g` / `24g` |
| `ALGO` / `LOKR_FACTOR` / `USE_DORA` | `lora` / `8` / `false` | `train_moss.py` | 控制低秩算法（`lora`/`loha`/`lokr`/`oft`/`tlora`）、LoKr 因子及 DoRA |
| `TARGET_PRESET` / `LORAPLUS_RATIO` / `TRAIN_NORMS` | `attn-mlp` / `1.0` / `false` | `train_moss.py` | Transformer 注入层预设、LoRA+ 倍率与归一化层微调 |
| `RANK_DROPOUT` / `MODULE_DROPOUT` / `EMA` | `0.0` / `0.0` / `0.0` | `train_moss.py` | 三层防过拟合 Dropout 与 EMA 平均（支持 `"power"` EDM2 双尺度自适应平滑） |
| `OPTIMIZER` / `LR_SCHEDULER` / `WARMUP_STEPS` | `adamw` / `cosine` / `-1` | `train_moss.py` | 优化器（`adamw`/`adamw16`/`adamw8bit_kernel`/`muon`）与学习率曲线 |
| `GRAD_ACC` / `TIMESTEP` / `TIMESTEP_MU` | `1` / `moss` / `-0.45` | `train_moss.py` | 梯度累积步数与采样分布（`moss` 下 `-0.45` 画风 / `0.35` 角色） |
| `CAPTION_TEMPLATE` / `CAPTION_P_NL` / `CAPTION_VARIANTS` | `auto` / `0.75` / `4` | `train_moss.py` | 多粒度标注流（有 `train.jsonl` 自动走 `mix` + `short` 短句混合，锁定首触发词不洗牌不拆下划线） |
| `RESAMPLE` / `BACKGROUND` | `lanczos` / `white` | `train_moss.py` | 图像缩放插值（`pixel_style` 自动启用 `nearest` 防糊边）与透明 PNG 填充底色（可选 `gray` 防白底） |
| `TLORA_MIN_RANK` / `TLORA_ALPHA` | `1` / `1.0` | `train_moss.py` | T-LoRA 高噪最小保留秩数与时间步秩释放曲线指数 alpha（仅 `ALGO="tlora"` 生效） |
| `INT8_COMPUTE` / `COMPILE_MODE` / `STEP_RELEASE` | `false` / `off` / `none` | `train_moss.py` | INT8 GEMM 加速、Torch Block 编译与步间 CUDA 缓存释放策略 |
| `SAMPLE_EVERY` / `TEACHER_MODE` / `DISTILL_WEIGHT` | `0` / `none` / `0.05` | `train_moss.py` | 训练期预览间隔（6G/8G 自动强置 `0`）与原底模蒸馏防撞脸（`>=16G`，Dual-T4 DDP 自动降级 `low/6144` 防 OOM） |
| `BASE_PRECISION` / `TUNE` / `OVERLONG` | `auto` / `off` / `drop_tokens` | `train_moss.py` | 底模计算精度（含 `sm89+` 守卫）、Triton 调优与超长截断保护 |
| `TEXT_DROP` / `FLIP` / `SEED` / `SAVE_FORMAT` | `0.05` / `false` / `0` / `both` | `train_moss.py` | 空提示词丢弃、水平镜像（不对称服饰慎开）、种子与权重导出格式 |
| `GPUS` / `PARALLEL_MODE` / `MAX_TOKENS` | `auto` / `auto` / `0` | `train_moss.py` | 多卡控制（`T4 x2` 自动启用 DDP + `ckpt-resident` + `9216` Token 打包） |
| `SUBSETS_JSON` | 空 | `train_moss.py` | 多子集配比 JSON 数组或文件路径 |
| `HF_DATASET_REPO` / `HF_DATASET_SUBDIR` / `HF_DATASET_REVISION` | 空 / 空 / `main` | `train_moss.py` | 从 Hugging Face Dataset 仓库免本地上传直拉训练图集，支持指定仓内子目录与分支 |
| `MAX_RUN_MINUTES` | `540` | `train_moss.py` | 云端最大运行时长守护（分钟），到点自动触发优雅存盘与压缩打包防 12h 硬超时丢失；`0` 为关闭 |
| `KEEP_CLOUD_RESUME` | `False` | `train_moss.py` | 是否在 100% 跑完后也在 `/kaggle/working/resume_latest/` 额外留存最新 1 份完整断点（超时早停时自动保留） |

---

## ComfyUI 官方原生推理规范

将导出的 `<lora_name>-comfy.safetensors` 放置于 `ComfyUI/models/loras/` 目录下，使用标准 `Load LoRA` 节点加载（对于 DoRA / LoHa / LoKr 权重同样可由现代 ComfyUI 与 `LycorisLoader` 加载；训练器内部已强制锁定 `SAVE_FUSED_QKV = False` 保持紧凑键名）：

| 推理参数 | 官方推荐值 | 错误设定风险 |
| :--- | :--- | :--- |
| **LoRA Strength Model** | `0.6 ~ 0.8` | 过高易牺牲提示词泛化能力 |
| **CFG Guidance** | `3.0 ~ 3.5` | 严禁设为 `7.0+`，否则画面瞬间过饱和发黑 |
| **Sampler / Scheduler** | **Flow-matching Euler** + **Shift = 5.0** | 使用 Karras / DPM++ 易导致轨迹偏移或局部糊化 |
| **Steps** | `>= 50` 步 | 步数过低无法完成连续速度场积分 |
| **Negative Prompt** | **留空 (Empty)** | 填入传统负面套话会破坏无分类器引导动力学分布 |
| **Trigger Example** | 自然语言前导，如 `A digital anime illustration of ..., in the style of <trigger>` | 遵循 MOSS-Image 自然语言散文风格分布 |

更多 ComfyUI 节点与原理细节，请参阅 [docs/comfyui_inference_guide.md](docs/comfyui_inference_guide.md)。

---

## 项目目录结构

```text
kaggle_moss_lora_pipeline/
├── VERSION                                    # 单一版本信源 (1.10.7)
├── LICENSE                                    # Apache License 2.0 开源协议
├── CHANGELOG.md                               # Keep a Changelog 1.1.0 演进记录
├── README.md                                  # 项目主文档与全双轨操作指南
├── CONTRIBUTING.md                            # 研发规范、提交约定与自检清单
├── SECURITY.md                                # 安全策略与敏感文件隔离说明
├── .env.example                               # 本地与云端全量环境变量脱敏模板
├── .gitignore                                 # 严格过滤权重、个人配置、kaggle.json、缓存与构建产物
├── kernel-metadata.json                       # Kaggle CLI 推送元数据配置
├── requirements.txt                           # 云端辅助工具依赖清单
├── requirements-local.txt                     # 本地 Windows 辅助训练依赖清单
├── install_windows.bat                        # Windows 本地一键创建 venv 与 CUDA 依赖部署
├── build_exe.bat                              # 1 秒本地编译 MOSS_LoRA_Trainer.exe 批处理入口
├── launch_ui.vbs                              # 免编译 Windows 零黑框原生桌面启动器
├── launch_ui.bat                              # Windows 启动兼容入口 (转交 launch_ui.vbs 后秒关)
├── gui_local.py                               # 桌面控制台轻量兼容入口 (向下兼容 exe / vbs / bat)
├── core/                                      # GUI 无界面业务逻辑内核包
│   ├── __init__.py
│   ├── config_store.py                        # 配置持久化、多卡/XPU 探测与双解释器寻址
│   ├── env_manager.py                         # 跨 PC 全盘环境/模型库检索、extra_model_paths 解析、overlay 零污染复用、uv 自举与 Doctor 诊断
│   ├── kaggle_bridge.py                       # 零依赖 Kaggle/5站外链/HF私有仓/Cloudflare R2 桥接引擎
│   ├── model_downloader.py                    # Hugging Face / hf-mirror 国内镜像断点续传底模下载器
│   ├── presets.py                             # 9 套声明式场景预设与默认高阶参数字典
│   ├── task_profiles.py                       # 每 LoRA 独立任务档案（本地+云端全量管理、脱敏导出与续炼派生）
│   ├── trainer_runner.py                      # 参数校验、双解释器 CLI 构建、优雅暂停与进程树强杀
│   └── updater.py                             # GUI 一键版本检索、SHA-256 校验、热替换与失败自动回滚
├── ui/                                        # 6-Tab 桌面表现层组件包
│   ├── __init__.py
│   ├── theme.py                               # Catppuccin Mocha 暗色主题与 TNotebook/Treeview 样式
│   ├── widgets.py                             # 自适应折叠 ScrollableFrame、选择器与只读阅读弹窗
│   ├── monitor_panel.py                       # 右侧常驻 KPI 卡片、Loss/EMA 画布与终端控制台
│   ├── tab_train.py                           # Tab 1: 🚀 快速训练（9 预设 + 6G/8G 预览护盾 + 高阶/蒸馏/加速抽屉）
│   ├── tab_dataset.py                         # Tab 2: 📂 数据与续炼（单/多子集配平 + 体检 + Resume）
│   ├── tab_models.py                          # Tab 3: 📦 底模与框架（三核心底模探测 + 引擎同步）
│   ├── tab_cloud.py                           # Tab 4: ☁️ 云端遥控（Kaggle API 四步无代码工作台与导出包）
│   ├── tab_profiles.py                        # Tab 5: 🗂️ 任务档案（每 LoRA 独立本地+云端配置档案管理模板）
│   ├── tab_help.py                            # Tab 6: 📖 指南与工具（离线文档阅读器与一键体检）
│   └── app.py                                 # 主窗口编排控制器 (ModernLocalTrainerGUI)
├── train_local.py                             # Windows 消费级显卡本地训练执行引擎与图集体检器
├── train_moss.py                              # Kaggle / Colab 云端自动化训练执行引擎
├── tests/                                     # 自动化单元测试套件 (`unittest`)
│   ├── test_external_url_flow.py              # 5站外链/R2 SigV4预签名/HF上传/403抑制/failureMessage单元测试
│   ├── test_portability_and_updater.py        # 跨机环境/extra_model_paths/零拷贝/底模续传/热更新回滚单元测试
│   ├── test_presets_and_math.py               # 9套黄金预设/Power EMA/JSONL mix/预览与Teacher护盾单元测试
│   └── test_task_profiles.py                  # 每LoRA独立任务档案CRUD/脱敏/GUI切换脏检查单元测试
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.yml                     # 结构化 Bug 反馈表单
│   │   └── feature_request.yml                # 结构化功能建议表单
│   └── PULL_REQUEST_TEMPLATE.md               # PR 提交与自检核对清单
├── assets/
│   └── moss_trainer.ico                       # 16px~256px 6 档超采样应用图标
├── launcher/
│   └── MossTrainerLauncher.cs                 # 开源可审计 Windows C# WinExe 启动器源码
├── notebooks/
│   └── kaggle_moss_lora_training.ipynb        # Kaggle 纯网页端开箱即用 Notebook 模板
├── scripts/
│   ├── build_exe.ps1                          # 调用 .NET csc.exe 编译启动器 (支持 -EmitChecksum)
│   ├── generate_icon.py                       # 超采样应用图标生成工具
│   ├── silent_launcher.pyw                    # 零黑框全盘环境探测与 GUI 拉起脚本
│   ├── install.ps1                            # PowerShell 版环境自动安装脚本
│   ├── run_local.ps1                          # PowerShell 交互式 CLI 启动脚本
│   ├── detect_env.py                          # ComfyUI Python 环境轻量探测器
│   ├── push_to_kaggle.ps1                     # 一键推送任务至 Kaggle 云端后台
│   ├── pull_weights.ps1                       # 一键拉回 Kaggle 云端产出权重
│   ├── package_release.ps1                    # 一键编译 EXE 并生成纯净无隐私可分发便携包 ZIP 与双校验文件
│   └── sync_github_release.ps1                # GitHub 仓库元数据与 Releases/资产同步脚本
└── docs/
    ├── beginner_guide.md                      # 零基础小白傻瓜式指南 (30秒上手 + 全界面大白话字典)
    ├── local_installation_guide.md            # Windows 本地安装、底模下载与零拷贝复用指南
    ├── local_deployment_guide.md              # 消费级显卡 8GB 显存解耦与 BF16 原理白皮书
    ├── kaggle_deployment_guide.md             # Kaggle 纯网页端与 CLI 自动化操作手册
    ├── parameter_configuration_reference.md   # 本地 54 项与云端 53 项参数速查与 JSON 范例
    ├── hyperparameter_tuning_guide.md         # 画风/人物/多子集/LoKr/Dropout/Muon 与时间步调优指南
    ├── dit_flow_matching_guide.md             # 5B DiT 连续流匹配、Logit-Normal Mu 与 Token Packing 模型
    ├── comfyui_inference_guide.md             # ComfyUI 原生节点配置与 SLG 推理规范
    ├── troubleshooting_matrix.md              # 25 个迭代沉淀的排错矩阵与底层根因实录
    └── github_release_workflow_template.yml   # GitHub Actions 自动编译与 Release 工作流参考模板
```

---

## 核心技术文档体系

1. **[小白傻瓜式使用指南（零基础首选）](docs/beginner_guide.md)**：30 秒上手三步走、8 大预设挑选指南、全界面所有原有与新增按钮的大白话百科全书，以及常见翻车对症速查表。
2. [Windows 本地部署与环境安装完全手册](docs/local_installation_guide.md)：硬件门槛、一键虚拟环境部署、底模存放路径与现有 ComfyUI 资产零拷贝复用。
3. [消费级显卡显存控制与 BF16 深度指南](docs/local_deployment_guide.md)：详解三阶时序解耦、CPU 文本路由、显存挡位（`6g/8g/12g/16g`）与多分辨率权衡。
4. [Kaggle 云端部署与自定义训练完全手册](docs/kaggle_deployment_guide.md)：纯网页三步挂载、全参数内联脚本与 CLI 无头投递拉取流程。
5. [全量参数调节位置与 CLI / 环境变量速查手册](docs/parameter_configuration_reference.md)：精准对照 `train_local.py` 与 `train_moss.py` 全量开关、多子集 JSON 格式与默认配置文件生成位置。
6. [超参数调优与高阶适配器实战指南](docs/hyperparameter_tuning_guide.md)：涵盖画风 vs 人物差异、多子集配平、LoKr 全参、三层 Dropout、Muon/8-bit Kernel、EMA、多时间步采样与生物特征剪枝（Token Pruning）。
7. [5B DiT 与 Flow Matching 训练工程理论](docs/dit_flow_matching_guide.md)：连续流速度场微调、`4352 / 6144 / 8192` Token Packing 真实吞吐公式、`TIMESTEP_MU` 分布与 `int8` vs `fp8_compute` 量化机制。
8. [ComfyUI 官方原生推理规范与避坑指南](docs/comfyui_inference_guide.md)：CFG 3.0~3.5、Shift 5.0、SLG 跳层 22 与 `lora_unet_` 键名映射解析。
9. [全流程排障实录与错误矩阵](docs/troubleshooting_matrix.md)：涵盖 TorchVision C++ 算子脱节、PyTorch 2.11 `empty_host_cache` 兼容、Flow Matching 假性收敛等真实故障诊断与修复方案。
10. [完整版本变更日志](CHANGELOG.md)：严格遵循 Keep a Changelog 1.1.0 规范记录各版本演进与 Git 对比链接。

---

## 更新计划 (Roadmap)

以下规划项已列入项目迭代路线图（当前稳定版本为 `v1.10.7`）：

### 1. 已交付核心能力里程碑 (`v1.6.0 ~ v1.10.7`)
- **✅ 已在 `v1.10.7` 交付 — 任务档案便携分享全链路个人信息脱敏加固与隐私残留自检**：
  - 扩展 [`PORTABLE_STRIP_KEYS`](core/task_profiles.py) 覆盖 `hf_dataset_repo`、`hf_dataset_subdir`、`kaggle_dataset_slug`、`kaggle_kernel_slug` 与 `r2_prefix`，避免导出分享 JSON 模板时携带 Hugging Face 私有仓库用户名或 Kaggle 个人项目标识；新增通配敏感字段过滤与 `notes`/配置字符串正则洗脱（自动替换 Windows 用户名路径、本机盘符绝对路径、Kaggle/HF 个人直链与 AWS SigV4 预签名链接）；
  - 新增 [`audit_profile_privacy()`](core/task_profiles.py) 并在 Tab 5【📤 导出模板】选择“便携分享模板”时自动对落盘 JSON 执行零残留复核与反馈，同步更新单元测试覆盖完整校验。
- **✅ 已在 `v1.10.6` 交付 — 双轨离线缓存 `SEED` 同步修复与云端 HF 429 自动禁 Xet 降级重试**：
  - 修复 [`train_moss.py`](train_moss.py) 与 [`train_local.py`](train_local.py) 生成给 `cache_text.py` 的 `_data.py` 漏写 `SEED = {seed_val}` 导致的非零种子 `train.jsonl` (`mix`) `CacheMiss` 崩溃；
  - 为 [`train_moss.py`](train_moss.py) 拉取 HF 私有数据集与 DiT / Text Encoder / VAE 三大底模接入 `_hf_snapshot_download_with_xet_fallback` 与 `_hf_download_with_xet_fallback`，遇 `429 Too Many Requests` / `CAS Client Error` 自动退避并在独立子进程中强制注入 `HF_HUB_DISABLE_XET=1` 回退标准 HTTPS 恢复下载。
- **✅ 已在 `v1.10.5` 交付 — 本机 HF 禁 Xet 分批 HTTPS 上传、全链路云端可强杀取消与按钮回弹修复**：
  - [`core/kaggle_bridge.py`](core/kaggle_bridge.py) 本机 `upload_dataset_to_hf_repo` 默认注入 `HF_HUB_DISABLE_XET=1`（按 `MOSS_HF_UPLOAD_USE_XET=1` 保留可选回退），并按每批 25 组图文对调用 `CommitOperationAdd` + `create_commit` 分批提交，彻底解决代理/TUN 环境下 `hf_xet` 空挂死锁，同时保持云端 [`train_moss.py`](train_moss.py) 拉取底模的 `HF_XET_HIGH_PERFORMANCE=1` 满速通道；
  - 打通全链路云端操作强杀取消（[`OperationCancelledError`](core/__init__.py) / `cancel_event` / `on_proc` / [`force_kill_process_tree`](core/trainer_runner.py) 6s 超时保护），覆盖 ZIP 打包、外部镜像/HF/R2/Kaggle 上传、内核推送与成品权重拉回（自动清理未完成临时分片并支持界面卡死恢复 [`_recover_stuck_cloud_cancel`](ui/app.py)），同步修复 [`FlatButton`](ui/widgets.py) 禁用/释放后悬停背景不回弹的问题。
- **✅ 已在 `v1.10.4` 交付 — 方案二 `SlideTimestep` 引擎级滑窗时间步补丁与双轨/GUI 完整打通**：
  - 双轨 `apply_compatibility_patches` 新增幂等补丁向底层 `KohakuMossTrainer` 原生注册 `TIMESTEPS["slide"]`（`SlideTimestep`），支持按训练进度连续平滑滑动重心（`--timestep_mu -> --timestep_mu_end`）及可选硬截断移动窗口（`--timestep_slide_window`）；同步更新 Tab 1 高阶动态控件、任务档案、`train_moss.py --dry_config_check` 与 `.ipynb` 模板。
- **✅ 已在 `v1.10.3` 交付 — 云端冷热存储分离防 20GB 爆盘、按需无损断点留存、精准轻量拉回与双轨 EMA 归档修复**：
  - 云端 `train_moss.py` 取消向 `/kaggle/working/runs` 建软链，将大容量优化器断点与 `ema_snapshots/` 留在大容量 `/tmp`（60 GB+）并通过后台轻量线程同步成品至 `/kaggle/working/output/`，超时早停或启用 `--keep_cloud_resume` 时按需保住最新 1 份完整无损断点；双轨统一收紧 `SAVE_MINUTES=0 / KEEP_LAST=2`，云端升级 `HF_XET_HIGH_PERFORMANCE=1`；
  - `core/kaggle_bridge.py` 与 Tab 4 新增 **【🎯 仅最终 ComfyUI 成品 / 📦 全部导出权重 / 🗂️ 完整原始输出】** `--file-pattern` 精准过滤拉回，修复 Power EMA 文件名互相覆盖与 `ema.safetensors` / `optim*` 泄漏进成品目录的问题，双轨同步 ComfyUI 时优选仅拷贝 `-comfy` 家族权重。
- **✅ 已在 `v1.10.2` 交付 — 清除界面与文档多余硬编码版本号、单一版本信源强约束与静态回归守卫**：
  - 清除训练面板高阶折叠按钮 `v1.9` 字样及文档/脚本内多余装饰性版本号，`scripts/install.ps1` 改为动态读取根目录 `VERSION`；在 `tests/test_task_profiles.py` 增设 `test_no_hardcoded_version_labels_in_ui_widgets` 防止 UI 再次出现硬编码版本标签。
- **✅ 已在 `v1.10.1` 交付 — HF Token 标准路径持久化、档案级 Kaggle 项目管理与核心弹窗/`mix` 布尔热修**：
  - 新增 HF Access Token 本机标准路径（`~/.cache/huggingface/token`）安全保存、清除与启动自动读取；Tab 5【🗂️ 任务档案】新增【关联 Kaggle 训练项目页面】面板，自动登记历次批处理/交互式推送网址，支持网页直达、载入云端页、**删除云端+本地**（404 自动提醒清理本地）及**仅删本地记录**；
  - 修复「新建 / 另存任务档案」缺 `sanitize_profile_id` 静默失灵及分段按钮裁切问题，补充全局 Tkinter 回调异常弹窗兜底；修复 `train_moss.py` 与 `train_local.py` 在 `mix` 模板下误用 `json.dumps()` 输出小写 `false` 导致 `cache_text.py` `NameError` 崩溃。
- **✅ 已在 `v1.10.0` 交付 — 跨 PC 零配置落地架构、真·零拷贝模型复用、硬件工具链诊断与 UI 一键检索确认更新**：
  - 拆分 **GUI 解释器** 与 **GPU 训练解释器 (`train_python`)**，启动器校验 `Tkinter` 与进程秒退捕获，彻底解决 ComfyUI `python_embeded` 双击闪退；复用他人整合包严格走隔离层 `runtime/overlay_site` 与 `PYTHONPATH` 实现零污染兼容；纯净新机支持调用 `uv` 自动拉取带 Tk 的 Python 3.12 并匹配 `cu130`/`cu128`（RTX 50 `sm120`）/`cu126`/Intel Arc `xpu`，无独显轻薄本支持纯云端轻量模式；
  - 废除跨盘复制 15~25GB 底模至 `workspace/models/`，直接传入绝对路径实现真·零拷贝；模型检索支持动态枚举 `A~Z` 盘符、解析 ComfyUI `extra_model_paths.yaml`、`HF_HOME` 并排除 `loras/` 防误认；在 Tab 3 提供 **【⬇️ 拉取缺失底模】**（HF/国内镜像 `hf-mirror` 断点续传）、**【🔍 扫描环境】** 与 **【🩺 硬件诊断 (Doctor)】**（集成 `kohakumoss-doctor` 查 MSVC / SDK / `nvcc` 与失败内核缓存清理）；
  - 标题栏新增 **【🔄 检查更新】**（支持 Release Notes 展示、用户确认、SHA-256 验真、热替换与失败回滚）；`KohakuMossTrainer` 更新改用 `git fetch + reset --hard` 并修复新版本 `"torch>=2.13,<2.15"` 正则；同步适配 `train_moss.py`（`--kohakumoss_ref`、`sm60` P100 警示、T4 可选 `tilelang` 与不覆写容器 Torch），并新增 `package_release.ps1` 一键输出纯净便携包 ZIP。
- **✅ 已在 `v1.9.1` 交付 — 全链路参数闭环修复、像素无损最邻近缩放、T-LoRA/子集降权与深度图集体检**：
  - 修复 7 项静默/冲突参数缺陷：`mix` 模式 `tags` 分支锁首触发词且保留下划线、激活 `train.jsonl` `"short"` 短句渲染、`notebooks/kaggle_moss_lora_training.ipynb` 与 `build_cloud_config_payload` 全参数同步、`oft`/`tlora` 与 `DoRA`/`LoRA+`/`ALPHA=0.0` 互斥锁止及断点嗅探对齐、Dual-T4 DDP 开启 `TEACHER="weights"` / 步内预览自动降级 `low / 6144` 防 OOM，以及本地数据预处理补齐 `.bmp` 支持；
  - 新增 `RESAMPLE="nearest"` 最邻近无损缩放（`pixel_style` 自动启用）、画风 presets 默认开启 `EMA="power"`、单流 DiT `LoRA+=4.0` 校准、多子集梯度降权 `loss_weight`、透明图 `--background (white/gray/black)`、`tlora_min_rank`/`tlora_alpha` 控制面板、四维图集体检（N-gram 句首重叠 / 引号外否定词 / MD5 查重 / 损坏 EXIF 捕获），并强化 `pythonw.exe` 无标准流兜底、系统代理探测、HF 留空自动建库与云端上传一键强停。
- **✅ 已在 `v1.9.0` 交付 — 9 套预设校准、EDM2 Power EMA、`train.jsonl + mix`、6G/8G 自动禁预览护盾、Teacher 蒸馏、24G/cuda-ring 与任务档案中心**：
  - 引入 6-Tab **任务档案管理中心 (`core/task_profiles.py` / `ui/tab_profiles.py`)**，支持每 LoRA 独立本地+云端参数归档、脱敏导入导出、Diff 对比与未保存修改拦截；
  - 将预设升级至 **9 套**（新增 `pixel_style`，重构 `lokr_style` 为 `R10000 / Factor=8 / Alpha=1.0 / LR=3e-4(4e-4)`，画风 `mu=-0.45`，细分 `text_drop`）；
  - 全链路打通 **EDM2 Power EMA (`--ema power`)**、**`train.jsonl` + `mix` (`CAPTION_VARIANTS=4`)**、**`24g` 显存档位 (`12288 tok`)**、**`cuda-ring` Text Encoder**、**`oft`/`tlora`/`adamw16`**、**Dual-T4 `DATA_BALANCE=True`**、**`INT8_COMPUTE`/`COMPILE`/`STEP_RELEASE`**、**训练期预览采样（6G/8G 本地自动强置 `SAMPLE_EVERY=0` 防 OOM）** 及 **`TEACHER="weights"`（`<=12G` 禁用 / `16G` 锁 `int8` / `>=24G` `auto`）**，并修复触发词 `startswith` 前缀误判与多子集/嵌套字典清洗缺陷。
- **✅ 已在 `v1.8.5` 交付 — 八大黄金预设源码级重构、防欠拟合步数安全下限与真实 EMA 权重导出闭环**：全面对齐上游 `quality_lokr16.py`、`algo_dora.py` 与 `muon.py`，引入双卡/大 Batch 最低步数下限（`180 / 200 / 240` 步）、自定义 `lora_name`/`trigger_word` 防覆盖保护、真实 EMA 平滑适配器导出钩子及 `OVERLONG="drop_tokens"` 准确语义校准。
- **✅ 已在 `v1.8.0 ~ v1.8.4` 交付 — 四模多源图集直拉引擎、免排队交互式 `--no-run` Notebook 直推、`10054` 断链重试 + `curl` 容灾直推、`QUEUED` 阻塞探针与工作区自愈**：全面打通 5 站临时外链容灾中转、Hugging Face 私有数据集上传与直拉、Cloudflare R2 SigV4 预签名直拉、交互式 Notebook `--no-run`、WinError 10054 重试 + `curl` 回退与 `failureMessage` 透传。
- **✅ 已在 `v1.6.0 ~ v1.7.2` 交付 — Kaggle 无头一键控台、HF 直拉、双卡 T4 目标算力自适应校准与上传加固**：支持 `core/kaggle_bridge.py` + Tab 4 四步控台、30 秒轮询与 Curve 复盘、`--max_run_minutes` 自动存盘守护。
- **后续候选 — 通用 SSH / SFTP 远端 GPU 控制台**：基于 `paramiko` 直连任意 Linux 云卡主机（AutoDL / RunPod / Vast.ai / 腾讯云 HAI），增量传图并实时流式回传 `metrics.jsonl`。

---

## 常见问题与排错指引

- **Windows 报错 `UnicodeDecodeError` 或 Triton 缓存失败**：确保项目根目录、数据集路径与输出路径均不含中文与空格；引擎默认已自动强制绑定 `C:/tmp/moss_pipeline` 作为安全临时与 Triton 缓存根目录。
- **训练初期 Loss 迅速下降但出图几乎看不出 LoRA 效果**：MOSS-Image (5B DiT) 具备极强原生先验，且引擎按显存档位动态 Token Packing（1024 下约 1 图/包，896 下 `16g` 约 2 图/包，768 下约 2~3 图/包）；角色五官等微细特征建议适当提升 `Alpha = Rank`、设 `TIMESTEP_MU = 0.35` 并保证足够优化步数。
- **显存只有 6GB 或 8GB 却加载全精度底模 OOM**：确认 GUI 或 CLI 设为 `--vram_preset 6g`（或 `auto`）、`--base_precision auto` 与 `--text_device cpu`，优先使用 `int8` 量化 DiT 与 `896` 或 `768` 分辨率。
- **手动放置 `KohakuMossTrainer` 无法识别**：请确认源码直接位于根目录 `KohakuMossTrainer/` 下，即 `KohakuMossTrainer/pyproject.toml` 位于第一层，切忌保留 ZIP 解压出来的双层 `KohakuMossTrainer-main/` 套娃目录；点击 GUI 中的【🩹 检查并注入补丁】即可自动完成自愈修复。

---

## 开发与贡献指南

欢迎提交 Issue 与 Pull Request 改进本工程！提交代码或文档前请阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [SECURITY.md](SECURITY.md)，遵守 Conventional Commits、PowerShell 5.1 兼容性与隐私零泄露规范，并通过全部本地语法与启动器编译校验。

---

## 致谢与开源许可证

- **上游核心架构**：
  - [OpenMOSS-Team/MOSS-Image](https://github.com/OpenMOSS-Team/MOSS-Image) — 官方开源 5B Single-Stream DiT 视觉生成大模型与官方 `USERGUIDE.md` 推理基准（Apache-2.0）。
  - [KBlueLeaf/MOSS-Image-heal](https://huggingface.co/KBlueLeaf/MOSS-Image-heal) — 修复版 MOSS-Image 权重，大幅降低深层残差尖峰溢出现象。
  - [KohakuBlueleaf/KohakuMossTrainer](https://github.com/KohakuBlueleaf/KohakuMossTrainer) — 底层高性能训练引擎（遵循 Kohaku License 1.0；本管线通过运行时独立拉取调用，不在本仓库源码中混包分发其源代码）。
- **本项目授权协议**：
  本仓库自研脚本、UI 控制台、启动器及工程文档体系基于 [Apache License 2.0](./LICENSE) 开源发布。
