# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned (Roadmap)
- **远端算力扩展候选 (v1.9.x+)**：
  - **通用 SSH/SFTP 云服务器遥控器**：基于 `paramiko` 直连任意 Linux GPU 实例，支持增量 rsync 传图与实时流式拉取 `metrics.jsonl`；
  - **按量算力平台轻量 API 适配**：预留 AutoDL / RunPod / Vast.ai / 腾讯云 HAI 启停机与费用告警接口。

## [1.10.7] - 2026-12-08

### Security
- **全面加固任务档案便携分享导出（`portable=True`）的个人隐私与本机路径脱敏（[`core/task_profiles.py`](core/task_profiles.py) / [`tests/test_task_profiles.py`](tests/test_task_profiles.py)）**：
  - 将 `hf_dataset_repo`、`hf_dataset_subdir`、`kaggle_dataset_slug`、`kaggle_kernel_slug` 与 `r2_prefix` 补充纳入 [`PORTABLE_STRIP_KEYS`](core/task_profiles.py)，彻底阻断便携分享模板暴露个人 Hugging Face 用户名、私有仓库结构或 Kaggle 项目标识；
  - 新增通配敏感键名识别（`secret`、`password`、`api_key`、`private_key`、`hf_token`、`access_token`、`auth_token`）以及 `_scrub_portable_text()` 文本洗脱，在 `portable=True` 时自动清空 `last_loaded_at` 并把 `notes` 与剩余配置字符串中的 Windows 用户名路径（`C:\Users\...`）、本机盘符路径、Kaggle/HF 个人网址与 `X-Amz-Signature=` 预签名直链替换为占位符。

### Added
- **新增档案隐私残留审计引擎 `audit_profile_privacy()` 与 Tab 5 导出自动自检提示（[`core/task_profiles.py`](core/task_profiles.py) / [`core/__init__.py`](core/__init__.py) / [`ui/app.py`](ui/app.py)）**：
  - 在 [`core/task_profiles.py`](core/task_profiles.py) 导出 `audit_profile_privacy(profile)`，对密钥、个人账号、仓库名、子集 `path`、`kaggle_projects`、本机路径与云端个人网址残留执行全量扫描；
  - Tab 5【📤 导出模板】选择导出便携分享模板后自动回读文件执行零残留审计并弹窗确认结果（含自定义备注复核提示）。

## [1.10.6] - 2026-12-08

### Fixed
- **修复双轨离线文本缓存漏写 `SEED` 导致的非零种子 `CacheMiss` 崩溃（[`train_moss.py`](train_moss.py) / [`train_local.py`](train_local.py) / [`tests/test_presets_and_math.py`](tests/test_presets_and_math.py)）**：
  - 修复云端 [`train_moss.py`](train_moss.py)（`data_cfg_content`）与本地 [`train_local.py`](train_local.py)（`data_cfg_code`）生成给 `scripts/data/cache_text.py` 的 `_data.py` 配置缺少 `SEED = {seed_val}` 的缺陷：当使用 `train.jsonl`（`CAPTION = "mix"` + `CAPTION_VARIANTS = 4`）且 `seed != 0`（如 `seed = 1017`）时，建缓存按默认 `SEED = 0` 计算随机变体而训练阶段按 `SEED = 1017` 校验签名，导致启动训练时直接触发 `CacheMiss`。现已强制将 `SEED = {seed_val}` 同步写入双轨 `_data.py`。
- **修复云端 Hugging Face 拉取底模与数据集遇 `429 Too Many Requests` / Xet CAS 限流崩溃问题（[`train_moss.py`](train_moss.py) / [`tests/test_external_url_flow.py`](tests/test_external_url_flow.py)）**：
  - 为 [`train_moss.py`](train_moss.py) 新增 `_hf_download_with_xet_fallback()` 与 `_hf_snapshot_download_with_xet_fallback()`，覆盖 HF 私有数据集拉取与 DiT / Text Encoder / VAE 三大底模下载：首轮保留默认通道高速拉取，一旦命中 `429`、`too many requests`、`CAS Client Error`、`xet`、`reconstruction` 等异常，自动执行退避重试（`5 * attempt` 秒）并在独立子进程导入 `huggingface_hub` 前锁定 `HF_HUB_DISABLE_XET=1`（同时清除 `HF_XET_HIGH_PERFORMANCE`）走标准 HTTPS 分块下载恢复。

## [1.10.5] - 2026-12-06

### Changed
- **本机 Hugging Face 图集上传默认禁用 Xet 并改用分批 HTTPS 提交（[`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`tests/test_external_url_flow.py`](tests/test_external_url_flow.py)）**：
  - 修复 `upload_dataset_to_hf_repo()` 在本机代理 / TUN 虚拟网卡环境下因强开 `hf_xet` + `HF_XET_HIGH_PERFORMANCE=1` 导致传输死锁（0 字节读写卡死）的问题：本机上传隔离进程与进程内回退路径默认注入 `HF_HUB_DISABLE_XET=1` 并移除 `HF_XET_HIGH_PERFORMANCE`（设置 `MOSS_HF_UPLOAD_USE_XET=1` 可按需恢复）；
  - 隔离上传子进程升级为按每批 25 组图文对（约 50 个文件）调用 `CommitOperationAdd` + `api.create_commit` 增量分批提交并实时输出批次进度，大幅提升大体积图集跨代理上传稳定性；云端 [`train_moss.py`](train_moss.py) 机房直连拉取底模继续保留 `HF_XET_HIGH_PERFORMANCE=1` 满速通道。

### Added
- **全链路云端上传、内核推送与拉回权重可中断强杀支持（[`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`core/__init__.py`](core/__init__.py) / [`ui/app.py`](ui/app.py) / [`ui/tab_cloud.py`](ui/tab_cloud.py) / [`tests/test_external_url_flow.py`](tests/test_external_url_flow.py)）**：
  - 新增并导出 `OperationCancelledError`，在 `_run_curl_upload_with_progress`、`_stream_subprocess`、`_copy_image_txt_pairs`、`_populate_dataset_stage_dir`、`stage_dataset_bundle`、`upload_kaggle_dataset`、`stage_external_dataset_zip`、`upload_external_dataset`、`upload_dataset_to_hf_repo`、`upload_dataset_to_cloudflare_r2`、`_push_kaggle_kernel_via_curl`、`push_kaggle_kernel` 与 `pull_and_extract_kaggle_outputs` 全链路接入 `cancel_event` / `on_proc`；
  - 新增流式子进程心跳提示（每 10s 输出已耗时），`pull_and_extract_kaggle_outputs` 中止时自动跳过后续回退源并清理未完成临时分片；Tab 4 停止按钮升级为【🛑 强制中止当前上传 / 拉回权重 / 云端任务】，UI 侧新增 `_recover_stuck_cloud_cancel` 防止卡死阻塞后续操作。

### Fixed
- **修复进程树强杀超时卡顿与扁平按钮状态回弹问题（[`core/trainer_runner.py`](core/trainer_runner.py) / [`ui/widgets.py`](ui/widgets.py)）**：
  - 为 `force_kill_process_tree()` 的 `taskkill` 调用增加 `timeout=6` 异常兜底，避免个别挂起句柄阻塞 GUI 主线程；
  - 修复 `FlatButton` 在 `state="disabled"` 切换与鼠标释放（`<ButtonRelease-1>`）后悬停高亮色未正确回弹至底色的视觉残留问题。

## [1.10.4] - 2026-12-05

### Added
- **方案二 `SlideTimestep` 引擎级时间步注册补丁与双轨/GUI 完整打通（[`train_local.py`](train_local.py) / [`train_moss.py`](train_moss.py) / [`core/presets.py`](core/presets.py) / [`core/trainer_runner.py`](core/trainer_runner.py) / [`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`ui/tab_train.py`](ui/tab_train.py) / [`ui/app.py`](ui/app.py) / [`notebooks/kaggle_moss_lora_training.ipynb`](notebooks/kaggle_moss_lora_training.ipynb)）**：
  - 双轨兼容补丁新增幂等标记 `MOSS_PIPELINE_PATCH_SLIDE_TIMESTEP`：向底层引擎 `kohakumoss/diffusion/timestep/simple.py` 注入连续逐步滑窗类 `SlideTimestep` 并在 `diffusion/timestep/__init__.py` 原生注册 `"slide"` 进 `TIMESTEPS` 注册表（引擎随更新自动重打，零锁死上游）；
  - `SlideTimestep` 基于当前进度 `step / total_steps` 支持**全区间重心连续漂移**（`mu_start -> mu_end`）及可选**硬截断移动窗口**（`--timestep_slide_window` $> 0$ 时从前期 `[1-w, 1.0]` 线性滑至后期 `[0, w]`，内置 `uniform_mix=0.02` 全局锚点防遗忘）；
  - 双轨 CLI 新增 `--timestep slide`、`--timestep_mu_end` 与 `--timestep_slide_window`；桌面端 Tab 1【高阶参数 -> 时间步采样】新增 `slide` 选项并在选中时动态展开终止 Mu 与滑窗宽度配置行，同步纳入任务档案持久化与云端 Payload / `.ipynb` 导出；新增单元测试覆盖补丁幂等、`SlideTimestep` 数值分布契约及 `--dry_config_check`。

## [1.10.3] - 2026-12-01

### Added
- **云端“按需保留最新 1 份无损续训断点”与按需精准拉回范围选择器（[`train_moss.py`](train_moss.py) / [`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`ui/tab_cloud.py`](ui/tab_cloud.py) / [`ui/app.py`](ui/app.py) / [`core/task_profiles.py`](core/task_profiles.py) / [`scripts/pull_weights.ps1`](scripts/pull_weights.ps1) / [`notebooks/kaggle_moss_lora_training.ipynb`](notebooks/kaggle_moss_lora_training.ipynb)）**：
  - Cloud CLI / Notebook / Tab 4 控台新增 **`--keep_cloud_resume`（完工保留最新 1 份续训断点）**：日常跑完 100% 时仅产出轻量成品，而在触发 `--max_run_minutes` 超时守卫或手动勾选开启时，自动将最新 1 份完整无损断点归档至 `/kaggle/working/resume_latest/`（前置剩余空间安全校验），兼顾跨会话无损 `resume` 与 20 GB 配额安全；
  - 新增 **`pull_scope`（`comfy` / `all_exports` / `full`）** 精准过滤拉回，调用 `kaggle kernels output --page-size 200 --file-pattern` 默认仅下载最终 ComfyUI 成品、`metrics.jsonl`、`training_summary.json` 与预览图，避开数 GB `optim`/`ema`/`ema_snapshots` 无用垃圾（对旧版无顶层输出的任务与不支持 `--file-pattern` 的旧 CLI 自动两级回退兼容）。

### Changed
- **云端冷热存储分离、双轨防冗余存盘与 Hugging Face Xet 高速下载升级（[`train_moss.py`](train_moss.py) / [`train_local.py`](train_local.py)）**：
  - 废除 `/tmp/KohakuMossTrainer/runs -> /kaggle/working/runs` 软链接：训练期含数 GB 优化器状态与无限追加 `ema_snapshots/` 的 `runs/` 全程留在 60 GB+ 的 `/tmp`，每 20 秒后台轻量同步线程仅把最终成品与 `metrics.jsonl` 增量同步至 `/kaggle/working/output/`，彻底根治满秩 `LoKr` + 双尺度 `Power EMA` 在 20 GB 配额盘尾部触发 `[Errno 28] No space left on device`；打包 `{lora_name}_lora_results.zip` 自动跳过重复中间 `checkpoints/` 并增加剩余空间防爆守卫；
  - 将云端与本地双轨生成的训练配置统一收紧为 **`SAVE_MINUTES = 0`** 与 **`KEEP_LAST = 2`**（消除 25 分钟定时存盘与 `SAVE_EVERY` 撞车导致的同一步数重复写盘停顿，并压降 60% 磁盘峰值）；
  - 将 `train_moss.py` 中已废弃的 `HF_HUB_ENABLE_HF_TRANSFER=1` 升级为官方现代 **`HF_XET_HIGH_PERFORMANCE=1`** 并移除 `hf-transfer` 冗余包安装，消除刷屏 `FutureWarning` 并恢复 Xet 满速并发。

### Fixed
- **修复云端/本地 Power EMA 权重互相覆盖、内部状态泄漏与 ComfyUI 同步冗余问题（[`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`train_local.py`](train_local.py) / [`tests/test_external_url_flow.py`](tests/test_external_url_flow.py) / [`tests/test_presets_and_math.py`](tests/test_presets_and_math.py)）**：
  - 修复 `extract_kaggle_outputs_from_dir` 将 `-power0.05-comfy`、`-power0.1-comfy` 与原版 `-comfy` 统一覆写为同名文件及误拷贝 `ema.safetensors` / `optim*` / `ema_snapshots` 的缺陷，完整保留各 EMA 变体（含中间 `checkpoints/` 阶段存档）；
  - 双轨 `copy_to_comfy` 同步至 `ComfyUI/models/loras/` 时，若存在 `-comfy` 权重则自动仅同步 `-comfy` 家族（含 `-power*` / `-ema*`）并跳过重复 `-lycoris` 拷贝；本地 `train_local.py` 阶段存档同步补充保存独立的 `-power*` / `-ema*` 权重。

## [1.10.2] - 2026-12-01

### Changed
- **统一单一版本信源、清除界面与文档多余硬编码版本号（[`ui/tab_train.py`](ui/tab_train.py) / [`ui/app.py`](ui/app.py) / [`scripts/install.ps1`](scripts/install.ps1) / [`README.md`](README.md)）**：
  - 移除训练面板高阶折叠按钮上的 `v1.9` 硬编码字样及注释内多余版本号，GUI 仅在窗口标题栏与更新中心动态展示 `VERSION`；
  - 将 [`scripts/install.ps1`](scripts/install.ps1) 横幅改为动态读取根目录 `VERSION`，同步清理 `README.md` 与 `docs/` 中多余的装饰性旧版本标签。

### Added
- **UI 硬编码版本号静态回归守卫（[`tests/test_task_profiles.py`](tests/test_task_profiles.py)）**：
  - 新增 `test_no_hardcoded_version_labels_in_ui_widgets`，通过 AST 扫描强制禁止在 `ui/*.py` 控件字符串中硬编码 `vX.Y` 版本标签。

## [1.10.1] - 2026-12-01

### Added
- **Hugging Face Token 本机标准路径安全持久化（[`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`ui/tab_cloud.py`](ui/tab_cloud.py) / [`ui/app.py`](ui/app.py)）**：
  - 新增 `get_hf_token_path()`、`read_hf_token()`、`save_hf_token()` 与 `delete_hf_token()`，对齐官方标准路径 `~/.cache/huggingface/token`（支持 `$HF_HOME/token`、`HF_TOKEN_PATH` 与环境变量 `HF_TOKEN` 兼容回退），启动自动回填，依然严格禁止写入 `local_config.json`、`task_profiles/*.json` 或导出包；
  - Tab 4【☁️ 云端遥控】HF Token 输入栏新增 **【💾 保存 Token】**、**【🗑️ 清除】** 与脱敏状态指示条，避免每次重新粘贴或重复创建 Token。
- **任务档案关联 Kaggle 训练项目页面历史管理与双模式删除（[`core/task_profiles.py`](core/task_profiles.py) / [`ui/tab_profiles.py`](ui/tab_profiles.py) / [`ui/app.py`](ui/app.py)）**：
  - 任务档案新增 `kaggle_projects` 历史清单及 `record_profile_kaggle_project()` / `remove_profile_kaggle_project()`，在后台队列与 `--no-run` 免排队交互式 Notebook 推送成功后自动登记 `kernel_id`、完整项目网页 URL、LoRA 名称、推送模式与时间戳（导出便携分享模板 `portable=True` 时自动剥离）；
  - Tab 5【🗂️ 任务档案】新增独立醒目管理卡片与 5 项快捷操作（**🌐 打开项目网页**、**📋 复制网址**、**🔄 载入到云端页**、**💥 删除云端 + 本地**含远端已不存在 `404` 一键清理本地提示、**🧹 仅删本地记录**适配网页端手动删除后回本地清理）。
- **静态符号守卫与生成配置回归测试（[`tests/test_task_profiles.py`](tests/test_task_profiles.py) / [`tests/test_presets_and_math.py`](tests/test_presets_and_math.py)）**：
  - 新增 `ui/` 与 `core/` 全模块 AST 未定义符号扫描测试、`train_moss.py`/`train_local.py` 生成 `.py` 配置布尔字面量可执行测试、以及弹窗三分支创建与 HF Token/Kaggle 项目面板集成测试（总计 47 项自动化测试）。

### Fixed
- **修复「新建 / 另存任务档案」弹窗点【创建档案】无响应及横幅裁切问题（[`ui/app.py`](ui/app.py) / [`ui/widgets.py`](ui/widgets.py)）**：
  - 补全 `ui/app.py` 顶部缺失的 `sanitize_profile_id` 导入，修复默认勾选“对齐 LoRA 名”点击【创建档案】触发 `NameError` 在无控制台下静默失灵的严重缺陷；
  - 全局挂载 `root.report_callback_exception` 异常日记与弹窗兜底，并为新建/编辑/续炼弹窗提交补充 `try/except` 错误反馈；将新建弹窗扩展至 `640x490`（`minsize(620, 460)`）并清理全部过时 `"8 套"` 文案为 `"9 套"`，消除“复制已有档案”分段按钮水平截断。
- **修复 `mix` 模板下文本缓存报 `NameError: name 'false' is not defined` 崩溃（[`train_moss.py`](train_moss.py) / [`train_local.py`](train_local.py)）**：
  - 修复双轨配置生成器向 `configs/user/*_data.py` 写入 `CAPTION`（含 `underscores=False` / `shuffle=True`）、`DATASETS` 与 `SAMPLE_PROMPTS` 时误用 `json.dumps()` 输出 JSON 小写 `false`/`true` 导致的 Python 语法/运行崩溃，统一替换为 `repr()` 与 `pprint.pformat(..., sort_dicts=False)`。

## [1.10.0] - 2026-11-30

### Added
- **跨 PC 零污染运行环境检索、隔离复用与纯净机包内自举（[`core/env_manager.py`](core/env_manager.py) / [`scripts/install.ps1`](scripts/install.ps1) / [`install_windows.bat`](install_windows.bat)）**：
  - 拆分解耦 **GUI 解释器** 与 **GPU 训练解释器 (`train_python`)**；新增 `discover_python_candidates()` 与 `probe_python_runtime()`，动态枚举 `A~Z` 全部盘符与 ComfyUI Portable / 秋叶 ComfyUI-aki / StabilityMatrix / Conda 等环境，校验 64 位、Tkinter、CUDA/XPU 与包完整度；
  - 新增零污染复用层 `runtime/overlay_site` 与 `build_runtime_pythonpath()`，复用他人整合包时绝不修改其宿主 `site-packages`；无系统 Python 的纯净新机自动拉取独立 `uv.exe` 与带完整 Tkinter 的 Python 3.12，按 `nvidia-smi` 自动匹配 `cu130` / `cu128` (RTX 50 `sm120`) / `cu126` 或 Intel Arc `xpu`，无独显轻薄本支持免装 3GB PyTorch 的“纯云端轻量模式”。
- **Hugging Face / 国内镜像断点续传拉取缺失底模与共享库解析（[`core/model_downloader.py`](core/model_downloader.py) / [`ui/tab_models.py`](ui/tab_models.py)）**：
  - 新增 `parse_comfy_extra_model_paths()`（无第三方 YAML 依赖解析 ComfyUI `extra_model_paths.yaml` 共享库）与 `HF_HOME` 扫描；
  - Tab 3 新增 **【⬇️ 拉取缺失底模】** 对话框，支持从 `huggingface.co` 或 `hf-mirror.com` 断点续传（`.part` HTTP `Range`）下载 `MOSS-Image-heal`、Qwen3.5-9B 与 FLUX.2 VAE 到 `./models/` 并自动回填路径。
- **GUI 一键检索更新、用户确认热替换与 `kohakumoss-doctor` 硬件诊断面板（[`core/updater.py`](core/updater.py) / [`ui/app.py`](ui/app.py) / [`ui/tab_models.py`](ui/tab_models.py)）**：
  - 顶部状态栏新增 **【🔄 检查更新】**（支持启动后台非阻塞检索、`ghfast.top` 镜像兜底、版本与变更日志确认弹窗、跳过此版本、忙态保护锁、SHA-256 校验、保护用户配置白名单、外部脚本热替换与失败自动回滚）；
  - Tab 3 新增 **【🩺 硬件诊断 (Doctor)】** 与多卡 `GPU` 选择器，接入上游 `kohakumoss.cli.doctor` 检查 MSVC / Windows SDK / `nvcc` / 算子失败缓存，支持中文/空格路径 Triton/Inductor 缓存重定向与 `CUDA_DEVICE_ORDER=PCI_BUS_ID`。
- **一键输出纯净自包含便携发布包（[`scripts/package_release.ps1`](scripts/package_release.ps1)）**：
  - 自动编译 `MOSS_LoRA_Trainer.exe`，按纯净清单剔除开发机私有文件与大型权重，输出开箱即用 `MOSS_LoRA_Trainer_v1.10.0_Windows.zip` 与双条目 `SHA256SUMS.txt`。

### Changed
- **真·零拷贝跨盘挂载与依赖门槛对齐（[`train_local.py`](train_local.py) / [`requirements-local.txt`](requirements-local.txt)）**：
  - 彻底废除旧版 `workspace/models/` `shutil.copyfile` 跨盘复制 15~25GB 底模逻辑，改为将选中底模绝对路径直传上游 `TRANSFORMER / TEXT_ENCODER / VAE`；
  - [`requirements-local.txt`](requirements-local.txt) 对齐上游 `KohakuMossTrainer/pyproject.toml`（`torch>=2.13,<2.15`、`lycoris-lora>=4.1.3`、`kohakuvault>=1.1`、`diffusers>=0.38`、`transformers>=5.3` 等）。
- **云端容器与 Kaggle 遥控双重对齐（[`train_moss.py`](train_moss.py) / [`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`notebooks/kaggle_moss_lora_training.ipynb`](notebooks/kaggle_moss_lora_training.ipynb)）**：
  - `train_moss.py` 保留容器预装 PyTorch 并按版本门槛补齐训练依赖，新增 `--kohakumoss_ref` 支持锁死稳定 Commit SHA 与浅克隆加速；T4 (`sm75`) 增加可选非阻断 `tilelang` 探测；对 `sm < 70`（如 P100）给出醒目不兼容提示；[`core/kaggle_bridge.py`](core/kaggle_bridge.py) 同步修正 `venv` 下 `find_kaggle_cli()` 寻址，并支持从轻量 GUI/venv 桥接与一键补装 `huggingface_hub`。

### Fixed
- **修复 `python_embeded` 无 Tk 静默闪退、`torch` 补丁正则失效、伪底模误认与引擎更新冲突（[`launcher/MossTrainerLauncher.cs`](launcher/MossTrainerLauncher.cs) / [`scripts/silent_launcher.pyw`](scripts/silent_launcher.pyw) / [`train_local.py`](train_local.py) / [`core/updater.py`](core/updater.py)）**：
  - 启动器强制校验 `_tkinter.pyd`（含 `pyvenv.cfg`）与 1400ms 子进程秒退 stderr 捕获（配合 [`gui_local.py`](gui_local.py) 错误落盘），找不到带 Tk 环境时一键引导包内安装；
  - 修复双轨 `apply_compatibility_patches` 对新版 `"torch>=2.13,<2.15"` 匹配失败问题；`probe_local_models` 排除 `loras/` 等目录防误将 LoRA 认作 5B 底模；修复 `train_local.py` `kogine.exe` 在 `venv`/`overlay_site` 找不到入口的 `WinError 2`；将写死的 Clash 代理 `127.0.0.1:7890` 替换为动态 `detect_system_proxy_url()`；Tab 3 引擎同步改用 `git fetch + reset --hard` 解决补丁脏工作区导致的 `git pull --ff-only` 必败问题，并支持跨机失效 `data_dir` / `output_dir` 自动回退。

## [1.9.1] - 2026-11-29

### Added
- **像素硬边 `RESAMPLE="nearest"` 与透明图填充底色 `BACKGROUND` 控制（[`core/presets.py`](core/presets.py) / [`train_local.py`](train_local.py) / [`train_moss.py`](train_moss.py) / [`ui/tab_train.py`](ui/tab_train.py)）**：
  - 双轨新增 `--resample {lanczos,nearest,bicubic,bilinear,box}` 与 `--background {white,gray,black}`，并在引擎 `apply_compatibility_patches` 幂等注入 `decode.py` 的 `nearest` 路由（自动规避 Pillow `NEAREST` 传入 `reducing_gap` 报错）；`pixel_style` 预设自动启用 `RESAMPLE="nearest"` 根治非整数倍分桶糊边。
- **多子集梯度权重 `loss_weight` 与 T-LoRA 时间步掩码面板（[`ui/tab_dataset.py`](ui/tab_dataset.py) / [`ui/tab_train.py`](ui/tab_train.py) / [`ui/app.py`](ui/app.py) / [`core/task_profiles.py`](core/task_profiles.py)）**：
  - 多子集列表与弹窗新增 `loss_weight`（范围 `[0.05, 5.0]`），自动展开 `DATASETS` 传入底层原生 `loss_weight`，8GB 显卡亦可低成本对对照集降权防撞脸；
  - 选中 `ALGO="tlora"` 时动态展开 `MinRank` / `MaskAlpha` 参数行并明确提示 `-comfy` 静态展开为 `2r` 秩与 `-lycoris` 动态掩码的导出差异。
- **深度图集体检增强与云端上传控台加固（[`train_local.py`](train_local.py) / [`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`ui/tab_cloud.py`](ui/tab_cloud.py) / [`gui_local.py`](gui_local.py)）**：
  - `audit_dataset_directories` 新增引号外否定词扫描（防粉红大象）、句首 8-gram 重叠预警（`>40%`）、真实图片 MD5 内容查重与 PIL 损坏 EXIF 头告警捕获；
  - 新增 `resolve_hf_repo_and_subdir`（HF 仓库框留空时自动反查 Token 用户名新建 `<user>/moss-lora-datasets` 私有库及按 LoRA 名子目录）、`detect_system_proxy_url`、上传流式进度、一键强停按钮 `btn_cloud_stop_upload`，以及 `gui_local.py` `_NullStream` 防 `pythonw.exe` 无窗口标准流崩溃。

### Changed
- **画风预设默认启用 EDM2 `EMA="power"` 与单流 DiT `LoRA+` 校准（[`core/presets.py`](core/presets.py)）**：
  - `style`、`multi_style`、`lokr_style`、`pixel_style`、`muon_style` 默认开启 `EMA="power"`（双尺度平滑不占显存且无短步数惩罚），`character`/`multi_char`/`concept` 预设 `loraplus_ratio` 上调至 `"4.0"`（`antifit_char` 上调至 `"2.0"`），`lokr_style` 补充 `Factor=8 (~140MB)` 与 `Factor=16 (~36MB, quality_lokr16)` 适用规模说明。

### Fixed
- **修复 7 处参数未生效、静默篡改与并发爆显存缺陷（[`train_local.py`](train_local.py) / [`train_moss.py`](train_moss.py) / [`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`core/trainer_runner.py`](core/trainer_runner.py) / [`notebooks/kaggle_moss_lora_training.ipynb`](notebooks/kaggle_moss_lora_training.ipynb) / [`ui/app.py`](ui/app.py)）**：
  - 修复 `mix` 模式下 `tags` 分支未设 `keep_first=1` 与 `underscores=False` 导致触发词下划线被替换为空格、随机乱序及被 dropout 丢弃的缺陷；
  - 修复 `train.jsonl` `"short"` 字段在 `NaturalTemplate` 下未被采样的问题（幂等注入 `p_short=0.35` 钩子并在触发词同步流程补齐 `"short"`），同时在 `nl` 或无 `train.jsonl` 目录下于 GUI 灰显 `p_nl` 与 `Var`；
  - 修复免 API 手动上传 `.ipynb` 模板及 `_build_configured_notebook_json` 缺失 v1.9+ 高阶变量与 CLI 传参，以及 `build_cloud_config_payload` 无条件覆写显式 `vram_preset="24g"`、`base_precision`、`text_device="cuda-ring"` 为 `"auto"` 的问题；
  - 修复 `oft` / `tlora` 与 `DoRA` 未互斥导致的启动崩溃、强制 `oft` 使用官方 `ALPHA=0.0 / ALGO_KWARGS={"constraint": 0.0, "rescaled": False}` 与 `LORAPLUS_RATIO=1.0` 并在界面锁定对应控件，且在 `.safetensors` 头部嗅探补充 `.oft_blocks` 与 `.p_layer.`/`.lambda_layer` 识别；
  - 修复 Kaggle Dual-T4 DDP 开启 `TEACHER="weights"` 或 `SAMPLE_EVERY>0` 时 Student 仍保留 `ckpt-resident` + `MAX_TOKENS=9216` 导致的双 5B OOM，自动降级为 `MEMORY_PROFILE="low"` + `MAX_TOKENS=6144`（Teacher）/`8192`（预览）；
  - 补全本地 `prepare_dataset_structure` 与 `prepare_multi_subset_dataset` 对 `.bmp` 图片后缀的收纳支持。

## [1.9.0] - 2026-11-28

### Added
- **6-Tab 任务档案管理中心（[`core/task_profiles.py`](core/task_profiles.py) / [`ui/tab_profiles.py`](ui/tab_profiles.py) / [`ui/app.py`](ui/app.py) / [`tests/test_task_profiles.py`](tests/test_task_profiles.py)）**：
  - 支持为每个 LoRA 任务保存全量本地 + 云端参数配置档案、置顶/分类/检索、派生 `resume`/`init_from` 续炼档案、跨档案 Diff 差异对比、未保存改动拦截与安全脱敏导入导出。
- **`train.jsonl` + `mix` 多粒度混合标注全链路贯通（[`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`train_local.py`](train_local.py) / [`train_moss.py`](train_moss.py) / [`ui/tab_train.py`](ui/tab_train.py)）**：
  - 本地 `prepare_dataset_structure` / `prepare_multi_subset_dataset`、云端 `_copy_image_txt_pairs` 与图集体检器原生识别并同步 `train.jsonl`（自动纯 ASCII 重映射图片文件名并注入触发词）；
  - 当目录存在 `train.jsonl` 或显式选择 `--caption_template mix` 时，自动生成 `CAPTION = {"template": "mix", "p_nl": 0.75, ...}` 与 `CAPTION_VARIANTS = 4`（混合 `jsonl` 与纯 `folder(recursive=False)` 子集亦无缝兼容）。
- **EDM2 Power EMA 双尺度自适应平滑（[`core/presets.py`](core/presets.py) / [`core/trainer_runner.py`](core/trainer_runner.py) / [`train_local.py`](train_local.py) / [`train_moss.py`](train_moss.py)）**：
  - 新增 `--ema power` 选项，写入 `EMA = {"kind": "power", "sigma_rel": [0.05, 0.10]}`，`recommend_save_every_and_ema()` 完整保留 `"power"` 设置，产物归档器同步捕获并隔离 `-power*` 平滑权重。
- **6G/8G/24G 精准显存分档、`cuda-ring` 与引擎性能旋钮（[`core/config_store.py`](core/config_store.py) / [`train_local.py`](train_local.py) / [`train_moss.py`](train_moss.py) / [`ui/tab_train.py`](ui/tab_train.py)）**：
  - 区分 `<=7GB -> 6g`、`<=10GB -> 8g`、`<=14GB -> 12g`、`<=20GB -> 16g`、`>20GB -> 24g`（新增 `vram_24g.py` + `balanced` + `MAX_TOKENS=12288`），首次未配置 `<=10GB` 本机用户默认使用甜点分辨率 `896`；
  - 新增 `text_device="cuda-ring"`（`{"device": "cuda", "plan": {"memory": "ring"}}`，云端 T4 自动优先使用），并开放 `--int8_compute`、`--compile_mode (off/block)`、`--step_release (none/empty_cache/N)`，以及 Kaggle Dual-T4 DDP 默认开启 `DATA_BALANCE = True`。
- **新算法 `oft` / `tlora` 与新优化器 `adamw16`（[`core/trainer_runner.py`](core/trainer_runner.py) / [`train_local.py`](train_local.py) / [`train_moss.py`](train_moss.py)）**：
  - 全链路支持 `algo in ("lora", "loha", "lokr", "oft", "tlora")` 与 `optimizer in ("adamw", "adamw16", "adamw8bit_kernel", "muon")`，`_resolve_optimizer_memory_profile` 兼容 `balanced` 档案不降级。
- **训练期样图预览与 `TEACHER="weights"` 显存护盾（[`core/config_store.py`](core/config_store.py) / [`train_local.py`](train_local.py) / [`train_moss.py`](train_moss.py) / [`ui/app.py`](ui/app.py)）**：
  - 开放 `--sample_every` / `--sample_prompt`（`STEPS=30, CFG=3.5, SHIFT=5.0, SKIP_LAYERS=(22,)`）并自动归档 `samples/` 预览图；**强制执行 6G/8G 本地显卡自动锁定 `SAMPLE_EVERY=0` 护盾以彻底杜绝采样爆显存 OOM**；
  - 开放 `--teacher_mode weights` + `--distill_weight` 原底模防撞脸蒸馏，强制校验硬件门槛（`<=12GB` 与 `PARALLEL="pipeline"` 自动禁用，`16GB`/T4 自动锁定 `TEACHER_PRECISION="int8"`，`>=24GB` 允许 `"auto"`）。

### Changed
- **9 套黄金超参数预设矩阵社区实践再校准（[`core/presets.py`](core/presets.py) / [`ui/tab_train.py`](ui/tab_train.py)）**：
  - 新增第 9 套预设 **`pixel_style`（🕹️ 像素/硬边）**：`LoKr R10000 / Factor=8 / Full Matrix / Alpha=1.0 / attn-mlp / repeats=8 / epochs=5 / LR=3e-4 (双卡T4 4e-4) / mu=-0.35 / text_drop=0.10`；
  - 重构 **`lokr_style`（💎 LoKr 满秩画风）** 为高秩满秩矩阵（`Rank=10000 / Alpha=1.0 / Factor=8 / Full Matrix / LR=3e-4 / 双卡T4 4e-4 / mu=-0.45`），全面校准画风类预设（`style / multi_style / muon_style` `mu=-0.45`）及精细化 `text_drop`（画风类 `0.10`、单人角色/防过拟合 `0.06`、多人物 `0.05`、概念 `0.08`），9 套预设全部保持默认 `EMA=0.0`。

### Fixed
- **修复触发词前置 `startswith` 误匹配缺陷（[`train_local.py`](train_local.py) / [`train_moss.py`](train_moss.py)）**：引入 `_caption_has_trigger_prefix` 精确词边界正则，防止 `mychar` 误命中 `mychar_alt` 导致漏注入触发词。
- **修复 `TEXT_ENCODER_KWARGS` 清洗正则断裂嵌套字典（[`train_local.py`](train_local.py) / [`train_moss.py`](train_moss.py)）**：将 `\{[^\}]+\}` 改为整行正则 `(?m)^\s*TEXT_ENCODER_KWARGS\s*=.*$`，彻底解决 `cuda-ring` 嵌套 `plan` 字典被截断留残余 `}` 报错的问题，并规范未启用蒸馏时输出 `TEACHER = ""` 与 `DISTILL_WEIGHT = 0.0` 以满足上游 `distill.py` 校验契约。

## [1.8.5] - 2026-11-25

### Changed
- **八大黄金超参数预设矩阵源码级调优升级（[`core/presets.py`](core/presets.py) / [`ui/tab_train.py`](ui/tab_train.py)）**：
  - **`lokr_style`（LoKr 高还原画风）**：对齐上游 `KohakuMossTrainer/configs/moss/quality/quality_lokr16.py` 与 `algo_lokr.py`，由旧版三矩阵低秩压缩（`full_matrix=False, factor=8, lr=1.5e-4, mu=-1.09`）升级为满秩 Kronecker 乘积（`lokr_full_matrix=True, lokr_factor=16`），学习率上调至 `2e-4`（Kaggle 双卡 T4 DDP 派生 `2.5e-4`），时间步重心调整至 `moss (mu=-0.30)` 兼顾宏观色温与锐利笔触/像素硬边；
  - **`antifit_char`（稀缺小图集防过拟合）**：对齐上游 `algo_dora.py`，由高秩配五重阻尼导致的严重欠拟合（`Rank=32/32.0 + LR=6e-5 + TextDrop=0.1 + EMA=0.99`）重构为半秩物理阻尼（`DoRA + Rank=16 / Alpha=8.0`），优化为 `Repeats=8 / Epochs=4`、`LoRA+=1.5`、`LR=8e-5`（双卡 T4 `1e-4`）、`RankDrop=0.05 / ModDrop=0.05` 与 `TextDrop=0.02`；
  - **其余 6 套预设精细校准**：`style` 升级为 `Repeats=4/Epochs=6, mu=-0.85` 补足低噪笔触覆盖；`character` 收敛为 `Rank=24/24.0, Repeats=7/Epochs=4, TextDrop=0.02` 防高秩死记背景；`multi_char` 将 `TextDrop` 压低至 `0.02` 保护多角色独立触发词；`concept` 调整为 `Repeats=6/Epochs=4`；`muon_style` 校准为 `Repeats=4/Epochs=5, WeightDecay=0.02, mu=-0.85` 并在界面明确标注 `>=12GB VRAM / 云端 T4` 硬件门槛；全部 8 套预设默认 `EMA=0.0` 且默认 `trigger_word=""`，彻底移除硬编码的 `"in the style of my_art_style"` 等假触发词污染。
  - **5 站临时外链上传改为单站成功即止（[`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`ui/tab_cloud.py`](ui/tab_cloud.py) / [`ui/app.py`](ui/app.py) / [`tests/test_external_url_flow.py`](tests/test_external_url_flow.py)）**：`upload_zip_to_external_mirrors()` 与 `upload_external_dataset()` 默认 `max_mirrors` 由 `3` 调整为 `1`，按序尝试 5 个免登录候选站并在首站成功后即刻停止，仅在当前站点失败时记录提示并自动顺延下一站；同时保留 `train_moss.py` 对手动 `|` 多镜像的完整兼容。

### Added
- **防欠拟合最低优化步数安全下限（[`core/presets.py`](core/presets.py) / [`core/config_store.py`](core/config_store.py) / [`ui/app.py`](ui/app.py)）**：
  - 新增 `recommend_min_steps()` 与 `compute_exposure_summary()` 步数保底（单图集 `>=180` 步、LoKr `>=200` 步、多子集 `>=240` 步），采用精确向上取整 `math.ceil` 并跳过已禁用子集，防止 10~25 张小图集在 Dual-T4 DDP（`4 图/步`）下跌落至百步以内引发欠拟合，同时同步校准 `_confirm_cloud_batch_sanity()` 防误报过曝；
- **真实 EMA 平滑权重导出闭环（[`train_local.py`](train_local.py) / [`train_moss.py`](train_moss.py)）**：
  - 修复上游 `entry.py` 仅将 `built.trainable` 原始权重导出为 `-comfy/-lycoris.safetensors` 而忽略 `parts.ema` 缓冲区的缺口；在兼容补丁中幂等注入 `MOSS_PIPELINE_PATCH_EMA_EXPORT` 钩子，当手动启用 `--ema > 0` 时零重加载即时导出 `<lora_name>-ema<decay>-comfy.safetensors` 与 `-lycoris.safetensors` 并原样回滚在训张量，同时在 `export_and_sync_weights` 中隔离归档原始权重与 EMA 权重；
- **新增预设、算步与导出单元测试套件（[`tests/test_presets_and_math.py`](tests/test_presets_and_math.py)）**：覆盖 8 套预设本地/双卡校验、云端 `--dry_config_check`、小图集双卡步数保底、自定义 `lora_name`/`trigger_word` 防覆盖、EMA 补丁幂等与满秩 LoKr 文件头嗅探。

### Fixed
- **预设切换保留自定义项目名与触发词（[`ui/app.py`](ui/app.py)）**：`apply_preset()` 补充 `weight_decay` 映射，且仅当 `lora_name` 或 `trigger_word` 仍处于系统默认占位符集合时才替换，彻底解决切换预设时覆盖用户已填好的自定义名称与触发词的问题；
- **满秩 LoKr 架构头嗅探与 `init_from` 可训练权重优先匹配（[`train_local.py`](train_local.py) / [`train_moss.py`](train_moss.py)）**：`inspect_safetensors_adapter()` 支持解析 `ss_network_args` 及全秩 Kronecker 张量形状，`prepare_init_from_checkpoint()` 自动优先匹配同目录 `-trainable.safetensors`，保障满秩 LoKr 二阶段续炼与架构回填准确无误；
- **修正 `OVERLONG="drop_tokens"` 体检与文档口径（[`train_local.py`](train_local.py) / [`train_moss.py`](train_moss.py) / [`notebooks/kaggle_moss_lora_training.ipynb`](notebooks/kaggle_moss_lora_training.ipynb) / `docs/*.md`）**：严格对齐上游 `docs/concepts/data.md`，阐明 `drop_tokens` 会完整保留文本 Token 并随机丢弃超限图像 Patch Token，引导 6G/8G 长文本训练切换 `--resolution 896`。

## [1.8.4] - 2026-11-23

### Fixed & Improved
- **Kaggle 推包 `WinError 10054` 自动退避重试与系统原生 `curl` `SaveKernel` 容灾直推（[`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`tests/test_external_url_flow.py`](tests/test_external_url_flow.py)）**：
  - 针对本地代理环境（`HTTP_PROXY` / 系统代理）下 `kaggle.EXE`（`kagglesdk` 无重试机制）向 `api.kaggle.com` 提交大脚本偶发或连续触发 `ConnectionResetError(10054)` 的问题，`push_kaggle_kernel()` 新增 `max_retries: int = 3` 瞬时断链识别（`_PUSH_TRANSIENT_MARKERS`）与指数退避自动重试；非网络类错误（如 `Notebook not found` / `403` / `409`）则立即返回不浪费重试；
  - 新增内部高可用回退函数 `_push_kaggle_kernel_via_curl()` 与 `_read_raw_kaggle_auth()`：当 CLI 连续 3 次网络断链后自动切换 Windows 原生 `curl.exe` 直连 `https://api.kaggle.com/v1/kernels.KernelsApiService/SaveKernel`，认证凭据严格经由 `stdin` 管道传给 `curl -K -`（严禁出现在命令行参数或日志中），完整对齐脚本/交互式 `.ipynb` 与 `QUICK_SAVE` 参数；
  - 修复 `build_cloud_config_payload()` 中显式传入 `max_run_minutes=0` 被假值回退误覆盖为 `540` 的缺陷（仅 `None` 或空字符串回退 `540`，`0` 准确保持不限时长），并在 `tests/test_external_url_flow.py` 增补 `test_push_kaggle_kernel_retries_and_curl_fallback_on_10054` 覆盖全部重试、curl 回退、密钥隔离与非瞬时失败场景。

## [1.8.3] - 2026-11-23

### Fixed & Improved
- **隔离交互式 Notebook Slug 防止与既有 `script` 内核撞型（[`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`core/__init__.py`](core/__init__.py) / [`ui/app.py`](ui/app.py)）**：
  - 新增并导出 `derive_interactive_kernel_slug()`（自动截断并追加 `-nb` 后缀，长度严控在 50 字符内），免排队交互式推送改用独立 `<slug>-nb` 标识，避免复用已存在的 `kernel_type="script"` 内核导致 Kaggle 拒绝修改类型；
- **拦截 `kaggle kernels push` 退出码为 `0` 的静默失败（[`core/kaggle_bridge.py`](core/kaggle_bridge.py)）**：
  - `push_kaggle_kernel()` 不再仅依赖退出码 `rc == 0` 判断成功，补充检测输出中的 `Kernel push error:`、HTTP `400/401/403/404/409/500`、Traceback 与 `ValueError:`，阻断静默打开错误网页并在成功时优先提取终端返回的真实 `/code/...` 链接拼接 `/edit`；
- **重构交互式 `.ipynb` 四单元可读排版与 `Edit -> Run All` 明确指引（[`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`ui/app.py`](ui/app.py) / [`tests/test_external_url_flow.py`](tests/test_external_url_flow.py)）**：
  - `stage_interactive_notebook_bundle()` 将原本单行 92 KB 红色转义字符串重构为 4 单元纯明文结构：第 0 单元 Markdown 说明强调“`Version 1 of 1 / Runtime: 9s / In [ ]: / 右上角黑色 Edit` 代表 `--no-run` 快速保存已成功而非报错”、第 1 单元通过 `_kg_hide-input` 折叠并使用 Jupyter 原生 `%%writefile /kaggle/working/train_moss.py` 明文魔法命令写出脚本（完全不含 `base64`/`zlib` 编解码，杜绝杀毒软件启发式误报）、第 2 单元简洁打印参数摘要并使用 `subprocess.Popen` 实时流式打印训练日志、第 3 单元保留 `FileLink` 下载出口；同步更新 GUI 弹窗指引与 `test_interactive_notebook_bundle_no_run_and_queue_blocker_hint` 单元测试。

## [1.8.2] - 2026-11-23

### Added & Improved
- **免排队交互式 `--no-run` Notebook 直推（绕过 Kaggle 后台批处理排队池，[`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`core/__init__.py`](core/__init__.py) / [`ui/tab_cloud.py`](ui/tab_cloud.py) / [`ui/app.py`](ui/app.py)）**：
  - 新增并导出 `stage_interactive_notebook_bundle()` 与 `_prepare_kernel_stage_dir()` 共享辅助函数，生成 `kernel_type: "notebook"` 与自包含 `train_moss_interactive.ipynb`（内嵌全量注入后的 `train_moss.py` 与 `FileLink` 下载单元）；
  - `push_kaggle_kernel()` 新增 `no_run: bool = False` 参数，开启后附加 `--no-run` 走 Kaggle Quick-Save 通道并返回 `/edit` 编辑链接，完全绕开经常拥堵或卡死的后台批处理提交队列；
  - 在【☁️ 云端遥控】第 3 步新增 **【⚡ 免排队：推送为交互式 Notebook 并打开网页直接跑 (绕过后台排队)】** 按钮，复用共享上下文准备/图集同步函数 `_prepare_cloud_deploy_request()` 与 `_sync_cloud_dataset_for_deploy()`，推完自动打开浏览器并引导用户清理旧 `Active Events` 后点击 `Run All` 在交互式 GPU 池立即开机。
- **`QUEUED` 阻塞原因自动探针诊断（[`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`core/__init__.py`](core/__init__.py)）**：
  - 新增并导出 `diagnose_kaggle_queue_blockers()`，在 `fetch_kaggle_kernel_status()` 检测到 `QUEUED` 时自动扫描同账号其它运行/排队中的后台任务与占满并发配额的交互式 GPU 草稿本（如 `NO_COMMIT_VER` 空白本），将阻断任务标识直显至界面状态栏；
  - 同步在 `tests/test_external_url_flow.py` 增补 `test_interactive_notebook_bundle_no_run_and_queue_blocker_hint` Mock 单元测试覆盖。

### Fixed
- **图集外链命名残留与重复点击 Slug 碰撞修复（[`ui/app.py`](ui/app.py)）**：
  - `_resolve_kaggle_identity()` 在 `url / r2 / hf` 模式下自动依据当前 `lora_name` 生成 `{lora_name}-data` 作为隐式打包文件名，消除更换 `lora_name` 后外链压缩包仍沿用旧名（如 `moss-data-rani3_direct.zip`）的错位现象；
  - `auto_generate_cloud_slugs()` 检测到当前 `Kernel Slug` 已以 `{lora_name}-train` 开头时自动追加 3 位十六进制后缀生成全新任务 Slug（规避删除残留 `QUEUED` 任务锁槽），并自动调用 `refresh_cloud_sync_summary()`。

## [1.8.1] - 2026-11-23

### Fixed & Changed
- **剔除触发 Kaggle 容器风控的 `x0.at` 外链镜像与透传真实 `failureMessage`（[`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`core/__init__.py`](core/__init__.py) / [`train_moss.py`](train_moss.py) / [`ui/app.py`](ui/app.py) / [`ui/tab_cloud.py`](ui/tab_cloud.py)）**：
  - 移除 `upload_zip_to_external_mirrors()` 中的 `x0.at` 上传节点，外链直拉收敛为 **5 站 Kaggle 安全容灾矩阵**（`temp.sh -> filebin.net -> transfer.whalebone.io -> ul.sto.care (trystocare.com) -> tmpfiles.org`），规避 Kaggle 容器在下载 `x0.at` 后约 10 秒触发后端安全 Watchdog 被强行中止（`Canceled by backend.`）的问题；
  - 新增并导出 `sanitize_external_dataset_url()`，在 GUI 启动读入 `local_config.json`、保存云端参数 `_cloud_opts()` 以及 `build_cloud_config_payload()` 中自动清洗遗留的 `x0.at` 镜像链接；`train_moss.py` 的 `_download_dataset_archive()` 同步拦截并跳过任意 `x0.at` 镜像；
  - 新增 `_extract_kernel_failure_message()` 与版本级状态探针 `_probe_kernel_failure_message()`，在 `fetch_kaggle_kernel_status()` 遇到 `CANCEL` 或 `ERROR` 且无明确说明时自动拉取当前版本号的 `failureMessage`（如 `Canceled by backend.`）并直显于状态栏，明确提示“非本地刷新所致”。

### Added & Improved
- **工作区清理自愈与 `.kaggle-partial` 断流恢复（[`core/config_store.py`](core/config_store.py) / [`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`train_local.py`](train_local.py) / [`train_moss.py`](train_moss.py) / [`ui/app.py`](ui/app.py) / [`ui/monitor_panel.py`](ui/monitor_panel.py) / [`ui/tab_help.py`](ui/tab_help.py)）**：
  - 新增 `cleanup_workspace_staging()` 及 Tab 5【🧹 一键清理临时工作区与空目录】按钮，自动抢救未归档权重、清除过期暂存目录与空输出目录，同时保护 `workspace/models` 硬链接与 `workspace/temp`；
  - 优化云端与本地回传归档：`train_moss.py` 与 `extract_kaggle_outputs_from_dir()` 按步数优先归档最新导出权重及 checkpoints、自动修剪冗余 `optim.pt`，并支持从残余 `.kaggle-partial` 中断中恢复完整 `.zip` 成品；`MonitorPanel.load_history_metrics()` 同步兼容读取云端回传 `metrics.jsonl`，`init_from` 模式支持自动匹配历史成品权重。

## [1.8.0] - 2026-11-23

### Added
- **四模多源云端图集直拉引擎（6 站临时外链容灾 / HF 私有仓库一键上传与直拉 / Cloudflare R2 私有存储 / Kaggle Dataset，[`core/kaggle_bridge.py`](core/kaggle_bridge.py) / [`train_moss.py`](train_moss.py) / [`ui/tab_cloud.py`](ui/tab_cloud.py) / [`ui/app.py`](ui/app.py)）**：
  - **6 站免登录外链自动中转直拉 (`url` 模式)**：新增 `stage_external_dataset_zip()`、`upload_zip_to_external_mirrors()` 与 `upload_external_dataset()`，将单/多子集图集打包为纯 ASCII 短名 `_direct.zip` 并按 `temp.sh -> x0.at -> filebin.net -> transfer.whalebone.io -> ul.sto.care (trystocare.com) -> tmpfiles.org` 优先级选取多达 3 条可用线路生成 `|` 容灾直链；`train_moss.py` 新增 `_download_dataset_archive()`（支持 `temp.sh` POST 穿透、`filebin.net` `verified` Cookie 直拉、`tmpfiles.org` 动态 `/dl/` 提取与 `curl -g` 通用 GET，并前置校验 `zipfile.is_zipfile` 且自动探测单目录 `images/` 与多子集 `subsets_cloud.json`）。
  - **永久私有仓库一 · Hugging Face Private Dataset 一键创建/上传 + 直拉 (`hf` 模式升级)**：新增 `upload_dataset_to_hf_repo()`（缺失本地 `huggingface_hub` 时自动探测桥接 ComfyUI/系统已装环境），Tab 4 新增【开炼前自动将本地图集上传至该 HF 私有仓库】开关，一键调用 `HfApi(private=True, exist_ok=True)` 创建私有仓库并同步图片与 `.txt` / `subsets_cloud.json` 后由 Kaggle 容器直拉训练。
  - **永久私有仓库二 · Cloudflare R2 私有对象存储 (`r2` 模式)**：纯 Python 标准库零依赖实现 AWS Signature Version 4 (`AWS4-HMAC-SHA256`, `region="auto"`, `UNSIGNED-PAYLOAD`) 预签名生成器 `generate_r2_presigned_url()` 与 `upload_dataset_to_cloudflare_r2()`，存储桶保持 100% 私有，上传 ZIP 后自动签发 7 天有效 `GET` 预签名直链注入 Kaggle 执行（支持 `r2_credentials.json` 密钥单独隔离保存）。
  - `stage_kernel_bundle()` 在 `url / hf / r2` 三种云端直拉模式下统一将 `kernel-metadata.json` 中的 `dataset_sources` 置为空列表 `[]`，彻底规避 Kaggle Dataset 创建审核阻塞与误报。
- **自动化测试套件 (`tests/test_external_url_flow.py`)**：新增 8 项 `unittest` 单元测试覆盖单/多子集 ZIP 打包、6 站镜像响应解析、SigV4 预签名与 `--dry_config_check` 签名脱敏、R2/HF 私有上传链路、403 `datasets.get` 预检误报抑制以及本地 HTTP 服务多镜像容灾回退。

### Fixed & Security
- **修复 Kaggle 新建数据集 403 `datasets.get` 误报弹窗**：改进 `_KAGGLE_DATASET_OP_RUNNER` 仅在实际失败时输出捕获的 HTTP 错误并忽略 `KaggleApi.dataset_create_new` 内部捕获的已知 `datasets.get` 403 预检请求，确保创建成功时不再误报失败。
- **密钥与预签名参数脱敏**：R2 Secret Key 单独存至 `~/.kaggle/r2_credentials.json`（`0o600`）且 `.gitignore` 新增 `r2_credentials.json`；`train_moss.py --dry_config_check` 自动对 `dataset_url` 中的 `X-Amz-Signature=...` 执行 `***` 掩码输出；`notebooks/kaggle_moss_lora_training.ipynb` 同步支持 `DATASET_URL` 参数。

## [1.7.2] - 2026-11-23

### Fixed
- **Kaggle 数据集上传防命名非法、标题撞车与虚假报错全面加固 (`core/kaggle_bridge.py`, `core/__init__.py`)**：
  - `_copy_image_txt_pairs()` 自动忽略 `.`/`._` 隐藏文件及 0 字节损坏图片，并将打包入数据集的图集配对文件统一规范重命名为纯 ASCII 安全短名（`sample_0001.jpg` / `sample_0001.txt`），避免超长 Danbooru 原名及括号等特殊字符在 Kaggle 后端解析阶段触发异常。
  - 新增并导出 `build_kaggle_dataset_title()`，将数据集展示 `title` 与标识 `slug` 解耦（去连字符标题化并限制在 6~50 字符），避免同名占用导致无法创建。
  - 修复 `Kaggle CLI 2.2.5` 打印 `Dataset creation error: ...` 却依然退出 `returncode == 0` 以及 `kagglesdk` 吞掉 HTTP 400/4xx 响应正文的问题：新增 `_extract_kaggle_cli_error()`、`_resolve_kaggle_python_exe()` 与内置执行器 `_KAGGLE_DATASET_OP_RUNNER`，通过包装 `KaggleHttpClient._prepare_response` 透传 `[Kaggle API HTTP <code>] <body>` 真实响应并在创建/更新时显式关闭 `convert_to_csv=False`（CLI 回退自动附带 `-t`）；当捕捉到 `The requested title ... already in use` 冲突时自动追加随机 4 位十六进制后缀改写 `dataset-metadata.json` 并重试。
  - 新增 `_cleanup_stale_kaggle_upload_cache()` 在打包上传前清理指向失效临时压缩包的 `.kaggle-uploads/*.json` 残留缓存；`upload_kaggle_dataset()` 新增 `verify_poll_attempts` 执行创建后短轮询校验。

## [1.7.1] - 2026-11-23

### Added
- **目标算力环境解耦与 Kaggle T4 双卡预设智能派生 ([core/config_store.py](core/config_store.py) / [core/presets.py](core/presets.py) / [ui/tab_train.py](ui/tab_train.py) / [ui/tab_cloud.py](ui/tab_cloud.py) / [ui/app.py](ui/app.py))**：
  - 在 Tab 1 预设卡顶部新增 **【目标算力】** 分段切换条（`💻 本机显卡` / `☁️ Kaggle 双卡 T4` / `⚡ Kaggle 单卡 T4`），与 Tab 4 云端算力队列实现双向实时同步，并在云端模式下显示硬件参数自动托管提示条；
  - 新增 `COMPUTE_TARGET_PROFILES`、`resolve_compute_target_budget()` 与 `CLOUD_T4X2_OVERRIDES` / `resolve_preset_for_target()` / `recommend_save_every_and_ema()`：切换至 `☁️ Kaggle 双卡 T4` 时按 `MAX_TOKENS=9216×2卡`（`1024px` 与 `896px` 并发 4 图/步、`768px` 并发 6 图/步）自动核算步数，8 套预设自动将 `GradAcc` 归 1、按 $\sqrt{B}$ 平方根法则温和校准学习率（`1.2e-4 / 1e-4 / 1.8e-4 / 8e-5 / 1.3e-4`），并在总步数较短时自动细化【每 N 步存盘】（`<=120` 步设 `30`、`<=320` 步设 `50`）与短步数 `EMA` 平滑（`<250` 步时 `0.99 -> 0.97`）；
  - **HF / 空目录步数预估**：在公式算力条下方新增紧凑的【预估图数(HF/空目录算步)】输入框，配合云端 HF 直拉精准核算推荐步数。
- **推送前防过曝安全网 (`_confirm_cloud_batch_sanity`) & 算力告警高亮**：
  - 当当前步数明显偏高（`>= max(1.8×推荐步数, 推荐步数+80)`）或双卡总步数偏少（`<120` 步）时，公式算力条自动切为黄色预警提示；
  - 点击一键部署、仅推送内核或导出免 API 手动上传包前往 `Kaggle 双卡 T4 DDP` 时，若检测到高 `GradAcc` 或潜在 1.8 倍以上过曝配置，弹出带明确 `[是/否/取消]` 指引的警告框，支持一键按双卡重算后继续推送或保持原参数强推。

### Changed
- **五位一体版本同步**：更新 [VERSION](VERSION) 至 `1.7.1`、[launcher/MossTrainerLauncher.cs](launcher/MossTrainerLauncher.cs) 至 `1.7.1.0`、[train_local.py](train_local.py)、[train_moss.py](train_moss.py)、[notebooks/kaggle_moss_lora_training.ipynb](notebooks/kaggle_moss_lora_training.ipynb)、[README.md](README.md)、[docs/beginner_guide.md](docs/beginner_guide.md)、[docs/kaggle_deployment_guide.md](docs/kaggle_deployment_guide.md) 与全局技能 `kohaku`，并重编译 `MOSS_LoRA_Trainer.exe` 与 `SHA256SUMS.txt`。

## [1.7.0] - 2026-11-23

### Added
- **云端图集直接从 Hugging Face 拉取 ([train_moss.py](train_moss.py) / [core/kaggle_bridge.py](core/kaggle_bridge.py) / [ui/tab_cloud.py](ui/tab_cloud.py) / [ui/app.py](ui/app.py))**：
  - 在【☁️ 云端遥控】新增 **【训练图集来源】** 分段切换开关：支持 **`📦 本地打包上传到 Kaggle`** 与 **`🤗 云端直拉 Hugging Face 图集`**；
  - `hf` 模式下完全跳过本地图片检验与 Kaggle Dataset 上传，`kernel-metadata.json` 自动置空 `dataset_sources: []`；云端通过 `huggingface_hub.snapshot_download` 拉取目标数据集（支持完整 URL / `owner/repo` 规范化、仓内子目录过滤、`subsets_cloud.json` 自动发现以及可选只读 `HF Token`）。
- **云端实时日志、停机控制与超时自动存盘守护**：
  - **超时自动存盘 (`--max_run_minutes`)**：默认 `540` 分钟（可在 GUI 自由选择 `0 / 180 / 300 / 480 / 540 / 660` 分钟），到达时限前自动写入 `/tmp/.pause_request` 触发底层优雅存盘，赶在 Kaggle 12 小时硬中断前保留最新检查点与 `{lora_name}_lora_results.zip`，`summary_data` 同步记录 `stopped_by_time_guard` 等状态；
  - **实时云端日志与停机管理**：接入 `fetch_kaggle_kernel_logs`（调用 `kaggle kernels logs` 截取尾部日志直显右侧控制台）、**【🛑 停监控 & 去网页点 Stop】**（即时停止 30s 本地轮询并引导至 Kaggle 任务页点 Cancel Run），以及带高危二次确认弹窗的 **【🗑️ 强删云端任务】**（`delete_kaggle_kernel`，调用 `kaggle kernels delete --yes`）。

### Changed & Security
- **零泄密隔离设计**：前端填写的可选只读 `HF Token` 严格仅驻留运行内存，绝不序列化写入 `local_config.json`，免 API 手动导出 `.ipynb` 时亦不嵌入敏感 Token；`train_moss.py --dry_config_check` 会对 `hf_token` 执行 `"***"` 脱敏掩码输出。
- **同步模板、手册与五位一体版本更新**：同步升级 [notebooks/kaggle_moss_lora_training.ipynb](notebooks/kaggle_moss_lora_training.ipynb)、[.env.example](.env.example)、[VERSION](VERSION) (`1.7.0`)、[launcher/MossTrainerLauncher.cs](launcher/MossTrainerLauncher.cs) (`1.7.0.0`)、[core/config_store.py](core/config_store.py)、[train_local.py](train_local.py)、[README.md](README.md)、[docs/beginner_guide.md](docs/beginner_guide.md)、[docs/kaggle_deployment_guide.md](docs/kaggle_deployment_guide.md) 与全局技能 `kohaku`，并重编译 `MOSS_LoRA_Trainer.exe` 与 `SHA256SUMS.txt`。

## [1.6.0] - 2026-11-22

### Added
- **Kaggle 云端 API 零代码一键遥控台 ([core/kaggle_bridge.py](core/kaggle_bridge.py) / [ui/tab_cloud.py](ui/tab_cloud.py) / [ui/app.py](ui/app.py))**：
  - 全新升级 Tab 4【`☁️ 云端遥控`】为“四步零代码云端工作台”：支持导入 `kaggle.json` 或填写 Token 并一键检测连通性、实时显示来自 Tab 1/2 的全部同步超参数与单/多子集状态摘要、选择算力（`Dual-T4 DDP / 单卡 GPU / 兼容队列`）与云端底模分支（`heal / base / sft` + 量化）、自动规范化 6~50 位合规 Kaggle Slug；
  - **一键三连与分步流水线**：支持【🚀 一键全自动：打包上传图集 + 同步参数推送云端开炼】、分步打包上传私有 Dataset（自动处理已存在数据集平滑切至增量更新 `version -r zip`，原生兼容多子集相对清单 `subsets_cloud.json`）、30 秒自动轮询云端状态、以及完工后一键拉回压缩包解压到 `output/<lora_name>/` 并自动同步至 ComfyUI `models/loras/`；
  - **零 API 兜底导出包**：提供【📦 导出免 API 手动上传包】，生成即拖即传的数据集 ZIP、所有 GUI 参数已自动预填完毕的 `.ipynb` 训练本以及中文四步操作指南。
- **云端执行引擎与本地能力全面齐平 ([train_moss.py](train_moss.py) / [notebooks/kaggle_moss_lora_training.ipynb](notebooks/kaggle_moss_lora_training.ipynb))**：
  - 为 `train_moss.py` 新增 `CLOUD_GUI_CONFIG_JSON` 注入锚点、`--config_json` 参数覆盖与 `--dry_config_check` 校验模式（严格遵循 `显式 CLI > --config_json > 嵌入式 GUI 配置 > 环境变量 > 默认值`）；
  - 新增 `/kaggle/input/**/subsets_cloud.json` 自动扫描发现与相对路径解析、云端非阻断图集健康体检日志（`_audit_cloud_dataset_folders`），并将 `metrics.jsonl` 指标流同时归档入 `{lora_name}_lora_results.zip` 与 `/kaggle/working/metrics.jsonl`。
- **右栏监控面板支持直接复盘云端曲线 ([ui/monitor_panel.py](ui/monitor_panel.py))**：
  - 抽取 `MonitorPanel.load_metrics_from_path()`，在拉回云端产物时自动绘制云端训练的 `Loss / EMA` 收敛曲线与 KPI 统计卡片。

### Changed & Security
- **零侵入运行时探测与严格凭据隔离**：`core/kaggle_bridge.py` 自动优先探测系统 PATH / 用户 Python Scripts / `venv` 下的官方 Kaggle CLI 并提供一键用户目录安装，绝不污染本地 ComfyUI Python 环境；Kaggle API Key 仅保存至 `~/.kaggle/kaggle.json`，`local_config.json` 绝不存储敏感密钥；`.gitignore` 新增 `kaggle.json` 与 `.kaggle/` 规则。
- **五位一体发布同步**：更新 [VERSION](VERSION) 至 `1.6.0`、[launcher/MossTrainerLauncher.cs](launcher/MossTrainerLauncher.cs) 至 `1.6.0.0`，同步更新 [README.md](README.md)、[CHANGELOG.md](CHANGELOG.md)、[docs/beginner_guide.md](docs/beginner_guide.md)、[docs/kaggle_deployment_guide.md](docs/kaggle_deployment_guide.md)、[scripts/push_to_kaggle.ps1](scripts/push_to_kaggle.ps1)、[scripts/pull_weights.ps1](scripts/pull_weights.ps1) 与全局技能 `kohaku`，并重编译 `MOSS_LoRA_Trainer.exe` 与 `SHA256SUMS.txt`。

## [1.5.4] - 2026-11-22

### Added & Improved (UI 现代化无闪烁精雕)
- **全面替换传统方框/圆点选框与零点击闪烁重绘 ([ui/widgets.py](ui/widgets.py) / [ui/theme.py](ui/theme.py))**：
  - 实现纯 Tkinter 零焦点边框与无闪烁组件族：`FlatButton`（统一自定义按压与悬停色，彻底消除 Win32 按钮按压泛白闪烁）、`ToggleButton`（胶囊双态开关替代旧版 `tk.Checkbutton`，同时移除 DoRA 未开启时的静态误导性对勾）、`SegmentedSelector`（分段高亮按钮条替代旧版点状 `tk.Radiobutton`）、`HoverTooltip`（暗色悬浮参数中文说明卡）；
  - 通过 Windows DWM API（`DwmSetWindowAttribute`）为主窗口、文本阅读弹窗与子集编辑弹窗启用原生**沉浸式暗色标题栏**，与 Catppuccin Mocha 界面一体融合；
  - 新增当前激活预设按钮高亮（`highlight_active_preset`）、`Ctrl+1~5` 选项卡快捷键、一键 **`📋 预览命令`**（弹窗查看完整可执行 CLI 并支持 **`📋 复制全文`** 至剪贴板）。

### Changed
- **全页面统一接管与五位一体发布同步**：将 Tab 1~5、[MonitorPanel](ui/monitor_panel.py) 与弹窗全部切换至新组件库；更新 [VERSION](VERSION) 至 `1.5.4`、[launcher/MossTrainerLauncher.cs](launcher/MossTrainerLauncher.cs) 至 `1.5.4.0`，同步更新 [CHANGELOG.md](CHANGELOG.md)、[README.md](README.md)、[docs/beginner_guide.md](docs/beginner_guide.md) 与全局技能 `kohaku`，并重编译 `MOSS_LoRA_Trainer.exe` 与 `SHA256SUMS.txt`。

## [1.5.3] - 2026-11-22

### Performance & UX
- **消除桌面启动空白卡顿与白屏闪烁 ([core/config_store.py](core/config_store.py) / [ui/app.py](ui/app.py))**：
  - 将 `probe_gpu_quick()` 优化为**优先通过 `nvidia-smi` 毫秒级探测 GPU 型号、总显存与算力架构**，避免冷启动时在主线程同步 `import torch` 带来的数秒空白等待；
  - 将 `GPU 探测` 与 `本地底模扫描` 全部移至后台异步执行，对已保存且真实存在的 `Transformer / TextEncoder / VAE` 与 ComfyUI 路径启用“零全盘遍历极速复检”，并在 `run_gui()` 中采用 `root.withdraw()` -> 首帧布局完备 -> `root.deiconify()` 消除白屏闪烁。
- **自适应按需显隐滚动条与弹窗图标一致性 ([ui/widgets.py](ui/widgets.py))**：
  - 升级 `ScrollableFrame`，仅当内部卡片高度真实超过可视化区域时动态展示右侧垂直滚动条并绑定滚轮，内容完整一屏可见时自动彻底隐藏滚动条（消除 4 个轻量选项卡的无意义灰色滚动条），同时为文本查看弹窗挂载 `moss_trainer.ico` 图标。

### Fixed & Hardened
- **显存档位 `auto` 与未知环境显存保守兜底**：将 `core/config_store.py` 与 `train_local.py` 中 GPU 识别失败或无效值兜底从误判风险极高的 `16.0 GB (8192 tokens)` 修正为保守的 **`8.0 GB (4352 tokens)`**，并在 Tab 1 算力公式栏显式展示当前生效档位与 `MAX_TOKENS` 预算（如 `auto→8g | MAX_TOKENS=4352`）。
- **离线优先（Offline-First）本机环境、依赖与模型全自检 ([train_local.py](train_local.py) / [scripts/silent_launcher.pyw](scripts/silent_launcher.pyw) / [scripts/detect_env.py](scripts/detect_env.py))**：
  - 新增 `_ensure_local_trainer_deps()`：通过 `importlib.util.find_spec` 与 `importlib.metadata` 预先核验本地 `kohakumoss` 可编辑链接及 5 项运行依赖；全部就绪时**完全跳过每次启动训练的重复 `pip install`**；
  - 升级 `probe_local_models()`：优先快速检索已知 `comfy_models_dir` 与 `./models/`，扩充大小写不敏感与通配文件名匹配（缺失时才触发宽域扫盘）；工作区暂存底模时清理陈旧 `.safetensors` 残余并向 `TEXT_ENCODER_KWARGS` / `IMAGE_ENCODER_KWARGS` 写入选定精确文件路径；执行 `kogine` 子进程时显式注入 `HF_HUB_OFFLINE=1` 与 `TRANSFORMERS_OFFLINE=1`，彻底杜绝误触发云端拉取；
  - 同步升级 `silent_launcher.pyw` 与 `detect_env.py` 加入 `local_config.json` 优先路径及 `_has_torch()` 校验，避免 `launch_ui.vbs` 回退到无 PyTorch 的系统 Python。
- **图集体检低分横屏误报优化**：将 `audit_dataset_directories()` 的低分判定从硬性单边 `<768` 收敛为 **`(w * h) < (768 * 768)` 或 `min(w, h) < 512`**，不再把 `1200x640` 等面积充足的横图误判为低分小图。

### Changed
- **五位一体同步升级**：更新 [VERSION](VERSION) 至 `1.5.3`、[launcher/MossTrainerLauncher.cs](launcher/MossTrainerLauncher.cs) 程序集版本至 `1.5.3.0`，同步更新 [CHANGELOG.md](CHANGELOG.md)、[README.md](README.md) 与全局技能 `kohaku`，重编译 `MOSS_LoRA_Trainer.exe` 与 `SHA256SUMS.txt`。

## [1.5.2] - 2026-11-22

### Fixed
- **紧急修复 v1.5.1 `KohakuMossTrainer` 引擎就绪校验哨兵错判并误清目录的严重缺陷**：
  - 将 [core/config_store.py](core/config_store.py) 与 [ui/app.py](ui/app.py) 中所有引擎校验统一抽取为 `is_trainer_ready(trainer_dir)`（对齐 `v1.5.0` 正确哨兵 `pyproject.toml` + `src/kohakumoss/`），彻底修复 `v1.5.1` 误判 `scripts/train_moss_lora.py` 不存在导致误报引擎缺失的问题；
  - 将 `download_or_clone_trainer()` 全面升级为**无损原子同步架构**：若本地已完整安装，仅支持先确认后 `git pull --ff-only`，拉取失败时绝不删除原目录；全新安装或修复残缺目录时，强制先拉取到临时暂存区（`workspace/_trainer_stage`）并验证通过后再迁移覆盖，同时自动备份并还原 `runs/` 训练断点/日志与 `configs/user/` 自定义配置，并在清理残缺 `.git` 时自动解除 Windows 只读属性保护；
  - 补充 `http://127.0.0.1:7890` 本地代理与 `ghfast.top` 镜像自动回退。

### Changed
- **五位一体热修复同步**：更新 [VERSION](VERSION) 至 `1.5.2`、[launcher/MossTrainerLauncher.cs](launcher/MossTrainerLauncher.cs) 程序集版本至 `1.5.2.0`，同步更新 [CHANGELOG.md](CHANGELOG.md)、[README.md](README.md) 与全局技能 `kohaku`，并重新编译 `MOSS_LoRA_Trainer.exe` 与 `SHA256SUMS.txt`。

## [1.5.1] - 2026-11-22

### Added
- **GUI 多标签页（5-Tab Notebook）清爽工作区重构与模块化解耦（`core/` + `ui/`）**：
  - 将原先单栏长达三千余行的 `gui_local.py` 拆分为清晰的逻辑内核包 [core/](core/__init__.py)（`config_store.py` 路径/GPU/配置持久化与曝光计算、`presets.py` 8 套声明式预设数据、`trainer_runner.py` 参数校验/CLI 构建/优雅暂停/进程树清理/权重抢救）与表现层包 [ui/](ui/__init__.py)（`theme.py`、`widgets.py`、`monitor_panel.py`、`app.py` 及 5 个独立选项卡模块）；
  - 左侧配置区升级为 `ttk.Notebook` 暗色无边框 5 大选项卡：**`🚀 快速训练`**（8 套预设 + 命名状态摘要条 + 核心超参 & 默认折叠的 18 项高阶抽屉 + 一键公式对齐）、**`📂 数据与续炼`**（单目录/多子集配比 Treeview 与一键配平 + 图集体检 + `fresh / resume / init_from` 规格自动对齐）、**`📦 底模与框架`**（ComfyUI/本地三核心底模探测 + `KohakuMossTrainer` 下载同步与补丁修复）、**`☁️ 云端遥控`**（`v1.6.0` 云端遥控架构规划展示及现有 Kaggle Notebook / `kernel-metadata.json` / `.env.example` / 部署指南快捷入口）、**`📖 指南与工具`**（五大离线指南弹窗直读器、本机运行环境一键自检、常用目录直达）；
  - 右侧常驻 [MonitorPanel](ui/monitor_panel.py)（4 枚 KPI 卡片、实时进度条、Loss/EMA 原生画布折线图、终端控制台与启动/暂停存盘/强制终止控制条），在任意选项卡下均可实时监控收敛情况。

### Changed
- **全入口零破坏兼容与主题细节优化**：[gui_local.py](gui_local.py) 保留为轻量兼容入口，无缝对接 `MOSS_LoRA_Trainer.exe`、`launch_ui.vbs`、`launch_ui.bat` 与 `scripts/silent_launcher.pyw`，完整向后兼容既有的 `local_config.json` 与 `train_local.py` 全部 54 个 CLI 参数；切换选项卡时自动清理滚轮监听并刷新滚动区避免漂移。
- **版本与文档同步**：更新 [VERSION](VERSION) 至 `1.5.1`、[launcher/MossTrainerLauncher.cs](launcher/MossTrainerLauncher.cs) 程序集版本至 `1.5.1.0`，同步更新 [README.md](README.md)、[docs/beginner_guide.md](docs/beginner_guide.md) 及全局技能 `kohaku`，重新编译 `MOSS_LoRA_Trainer.exe` 与 `SHA256SUMS.txt`。

## [1.5.0] - 2026-11-22

### Added
- **Phase 1 — 高阶适配器与数据复现旋钮双轨透出（`train_local.py` / `train_moss.py` / `.env.example` / Kaggle Notebook）**：
  - 开放 LoKr 精细结构控制：`--lokr_factor`（`-1 / 4 / 8 / 16`，默认 `8`）、`--lokr_full_matrix`、`--lokr_decompose_both`，并在 GUI 中绑定随 `algo == "lokr"` 自动显隐；
  - 新增 `--train_norms`（`TRAIN_NORMS`，允许协同微调 AdaLN / RMS / LayerNorm 权重）；
  - 新增三层级防过拟合 Dropout（`--input_dropout`、`--rank_dropout`、`--module_dropout` -> `DROPOUT = {...}`），内置与 `adapters/build/config.py` 对齐的 **DoRA 冲突强制守卫**：开启 DoRA 时界面锁定禁用并强制后端将 `input_dropout` 置 `0.0`（保留 `rank_dropout` 与 `module_dropout` 正常生效）；
  - 新增 `--seed`（随机种子复现）、`--save_format`（`both / comfy / hf / lycoris`，自动将 `lycoris` 别名合规映射至上游 `hf` 导出键名）、`--text_drop`（空提示词概率，默认 `0.05`）与 `--flip`（水平镜像增强，默认 `False` 并附非对称服饰与文字严禁提示）。
- **Phase 2 — 多优化器、学习率调度、EMA 与多时间步分布控制**：
  - 新增 `--optimizer {adamw, adamw8bit_kernel, muon}`：针对非 `adamw` 优化器注入 **GPU 优化器安全流式显存档位自动重映射**（`6g/8g -> ckpt-ring2-actoff`、`12g -> ckpt-ring4-actoff`、`16g -> ckpt-ring8-actoff`），严格满足 `optim_state="gpu"` 与 `fused_step=False` 验证门禁；
  - 新增 `--lr_scheduler {cosine, constant}` 与 `--warmup_steps`（`-1` 为自动 5% 裁剪 `[5, 100]`，并对显式数值实施 `< STEPS` 边界保护防止 `schedule_problems` 报错）；
  - 新增 `--weight_decay`、`--wd_rules {moss, none, all}` 与 `--ema`（如 `0.99 ~ 0.995`）；
  - 新增 `--timestep {moss, uniform, logit_normal}`，严格按不同分布生成合规 `TIMESTEP_KWARGS`（训练 `shift` 恒定锁定 `1.0`），GUI 醒目提示 `logit_normal` 与 `moss` 在 `mu` 正负号上的反转差异并在 `uniform` 下禁用 `mu`。
- **训练前【🩺 一键体检图集】与 3 套特色实战预设 (`gui_local.py` / `train_local.py`)**：
  - 在 `train_local.py` 实现纯 Python 零像素解码消耗的 `audit_dataset_directories()` 检查器（支持 PIL 与纯 `struct` PNG/JPEG/WEBP/BMP 头读取兜底），在 GUI 数据集卡片顶部新增 **【🩺 一键体检图集】** 按钮（支持单图集与多子集）：精准检出缺/空 `.txt`、低分辨率 `<768px`、极端长宽比 `>3:1`、按当前 `MAX_TOKENS` + 分辨率预算估算超限的超长 `.txt` 以及疑似 Danbooru 纯逗号标签堆砌并输出诊断报告窗；
  - 超参数卡片采用**默认折叠的【🧪 进阶微调、防过拟合与优化器设置】抽屉**保持主界面简洁；预设栏扩展为两行 8 套，新增 **【💎 LoKr 高还原画风】**、**【🛡️ 小图集防过拟合角色】** 与 **【⚡ Muon 画风加速】**，并统一通过 `_reset_advanced_defaults()` 防预设切换串味。
- **小白傻瓜式使用手册与全文档同步**：
  - 新增完全面向零基础用户的大白话完全指引 [docs/beginner_guide.md](docs/beginner_guide.md)，涵盖 30 秒上手三步走、8 大预设挑选表、全量 v1.4.0 + v1.5.0 界面按钮字典、翻车速查表与 ComfyUI 推理对齐规范；
  - 同步更新 [README.md](README.md)、[docs/parameter_configuration_reference.md](docs/parameter_configuration_reference.md)、[docs/hyperparameter_tuning_guide.md](docs/hyperparameter_tuning_guide.md) 及全局技能 `kohaku`。

### Changed
- **断点与继续训练自动结构对齐增强 (`inspect_safetensors_lora` / `_inspect_safetensors`)**：续炼与 `init_from` 时支持额外探测并自动对齐 `train_norms` 与 LoKr 参数（`factor`、`full_matrix`、`decompose_both`）。
- **单版本信源同步更新**：更新 [VERSION](VERSION) 至 `1.5.0`、[launcher/MossTrainerLauncher.cs](launcher/MossTrainerLauncher.cs) 程序集版本至 `1.5.0.0`，重新编译 `MOSS_LoRA_Trainer.exe` 并更新 `SHA256SUMS.txt`。

## [1.4.0] - 2026-11-20

### Added
- **Kaggle `GPU T4 x2` 双卡自动并行加速管线 (`--gpus` / `--parallel` / `--max_tokens`)**：
  - 在 [train_moss.py](train_moss.py)、[.env.example](.env.example)、[notebooks/kaggle_moss_lora_training.ipynb](notebooks/kaggle_moss_lora_training.ipynb)、[kernel-metadata.json](kernel-metadata.json) 与 [scripts/push_to_kaggle.ps1](scripts/push_to_kaggle.ps1) 中新增多卡控制旋钮（`--gpus {auto,1,2}`、`--parallel {auto,none,ddp,pipeline}`、`--max_tokens` 与 `machine_shape = "NvidiaTeslaT4"`）。
  - 在 Kaggle Linux 双 T4 环境下默认自动启用 `PARALLEL = "ddp"`、`DEVICES = (0, 1)`、`DIST_BACKEND = "auto"`、`DDP_REDUCE_DTYPE = "fp32"`、`DDP_BUCKET_MB = 25`，并配套锁定 **`int8` 底模 + `MEMORY_PROFILE = "ckpt-resident"` + `MAX_TOKENS = 9216`**（消除 CPU-GPU 频繁卸载同时保护 30GB 主机内存，每卡打包 2 × 1024px、双卡全局并发 4 × 1024px / 步，实测稳态达 `30.16 s/step`，较单卡 7 小时方案提速约 2.2 倍）。
  - 同步保留 `--parallel pipeline`（1F1B 跨卡层切分）供需要全精度 FP16 常驻的场景手动切换。

### Changed
- **五位一体同步升级与文档补全**：更新 [VERSION](VERSION) 至 `1.4.0`、[launcher/MossTrainerLauncher.cs](launcher/MossTrainerLauncher.cs) 程序集版本至 `1.4.0.0`，同步更新 [README.md](README.md)、[docs/kaggle_deployment_guide.md](docs/kaggle_deployment_guide.md)、[docs/parameter_configuration_reference.md](docs/parameter_configuration_reference.md) 与 [docs/troubleshooting_matrix.md](docs/troubleshooting_matrix.md)。

### Fixed
- **修复 PyTorch 2.11+ `is_bf16_supported()` 在 T4 (`sm75`) 误报导致训练验证崩溃的缺陷**：由于新版 PyTorch 将软件模拟检测纳入 `torch.cuda.is_bf16_supported()` 返回值，T4 被误判为支持 BF16 并被 `KohakuMossTrainer` 拦截报错 `PRECISION='bf16' on cuda:0 (sm75, no bf16)`；现已于 [train_moss.py](train_moss.py)、[train_local.py](train_local.py) 与 [gui_local.py](gui_local.py) 全面切换为严谨的物理计算能力检查 `sm_major >= 8`（多卡模式下联检全部参与设备），确保 T4 自动锁定原生 `fp16`。
- **修复自然语言触发词重复拼接问题**：将 [train_moss.py](train_moss.py) 注入触发词的前置判断由仅比对句首（`startswith`）升级为全文不区分大小写检索（`trigger_clean.lower() not in caption.lower()`），避免已含 `in the style of <trigger>` 的高质量自然语言标注被二次重复加前缀。

## [1.3.0] - 2026-11-20

### Added
- **5 大双轨核心超参数与量化精度控制 (`train_local.py` / `train_moss.py` / `gui_local.py` / `.env.example` / Kaggle Notebook)**：
  - 新增 **`--grad_acc` / `GRAD_ACC`**（梯度累积步数，默认 `1`），在不改变默认极速画风训练吞吐的前提下，为人物五官与多子集混合训练提供低方差平滑梯度更新。
  - 新增 **`--timestep_mu` / `TIMESTEP_MU`**（显式注入 `TIMESTEP = "moss"` 与 `TIMESTEP_KWARGS = {"mu": ...}`，默认 `-1.09` 保持约 89% 高噪画风笔触覆盖；`0.35` 可增强人物面部服饰细节，`-0.60` / `0.0` 适配多画风与动作概念）。
  - 新增 **`--base_precision` / `BASE_PRECISION`**（`auto / int8 / fp8 / fp8_compute / compute`）：内置 `sm89+`（RTX 40 系 / L4 / A100）算力检查与 `int8_convrot` 底模防误配守卫，启用 `fp8_compute` 时强制注入 `FP8_DGRAD = "16bit"` 避免双份转置副本造成显存零节省。
  - 新增 **`--tune` / `TUNE`**（`off / table`）与 **`--overlong` / `OVERLONG`**（`drop_tokens / drop`）。
- **新增 `896` 黄金甜点分辨率与 GUI 动态步数计算引擎**：本地 GUI、CLI 与云端 Notebook 全线支持 `1024 / 896 / 768 / 512` 四档分辨率（`896` 对应 `56×56 = 3136` 视觉 Token，可在 `8192` Budget 下稳定打包 2 图/步）；GUI 新增 `_estimate_effective_batch()` 与 Mu 感知动态除数，实时估算等效 Batch 并推荐对齐步数。
- **五大实战预设模板全面升级**：保留【🎨 艺术画风】(`GradAcc=1`, `Mu=-1.09`) 极速收敛优势不变；同步为【👤 单人角色】、`【👥 多人物配比】`、`【🎭 多画风配比】`与`【💡 概念/动作】`补全精准配比的 `Alpha`、`DoRA`、`LoRA+`、`TargetPreset`、`GradAcc` 与 `Timestep Mu`。

### Changed
- **修正 `12g` / `16g` 显存档位与文本编码器内存阈值**：将 `12g` 档位校准为 `vram_12g.py` + `MAX_TOKENS = 6144`（约 8.5GB 峰值），`16g` 档位校准为 `vram_16g.py` + `MAX_TOKENS = 8192`（避免 T4/16G OOM 溢出）；本地 `probe_local_models` 在系统内存 ≥22GB 或 GPU ≥15GB 时自动优先选用高精度 `qwen3.5_9b_bf16`。
- **扩宽 Warmup 上限与同步云端续炼元信息解析**：将 `SCHEDULE["warmup"]` 上限由 `30` 步放宽至 `100` 步以适配长步数梯度累积任务；同步升级云端 `train_moss._inspect_safetensors` 解析历史权重的 `algo`、`dora` 与 `preset`。
- **版本与启动器同步**：更新 [VERSION](VERSION) 至 `1.3.0`，同步 [launcher/MossTrainerLauncher.cs](launcher/MossTrainerLauncher.cs) 程序集版本至 `1.3.0.0` 并更新全套技术文档。

### Fixed
- **默认切换 `OVERLONG = "drop_tokens"` 防长文本静默丢图**：修复原默认 `OVERLONG = "drop"` 在窄 `MAX_TOKENS` 档位下将超长高质量自然语言 `.txt` 样本整条丢弃的问题（仅截断超限尾部 Token，完整保留图片样本）；同时修复 `apply_concept_preset()` 未复位多子集开关的 UI 状态残留。

## [1.2.2] - 2026-11-20

### Added
- **单一版本信源 (`VERSION`) 与命令行版本校验**：新增根目录 [VERSION](VERSION)（`1.2.2`），为 [gui_local.py](gui_local.py)、[train_local.py](train_local.py) 与 [train_moss.py](train_moss.py) 统一注入版本号读取、`--version` 参数及启动横幅显示。
- **GitHub 社区标准与开源合规基建**：补齐完整 [Apache License 2.0](LICENSE) 协议、脱敏环境变量模板 [.env.example](.env.example)、贡献指南 [CONTRIBUTING.md](CONTRIBUTING.md)、安全政策 [SECURITY.md](SECURITY.md) 以及 `.github/ISSUE_TEMPLATE/` 与 `.github/PULL_REQUEST_TEMPLATE.md` 标准交互模板。
- **GitHub 主页与 Releases 自动化同步工具**：新增原生 PowerShell 5.1 兼容脚本 [scripts/sync_github_release.ps1](scripts/sync_github_release.ps1)（支持严格 UTF-8 编码同步仓库简介、主页、Topics，并幂等创建/更新 Release 及挂载二进制资产）；升级 [scripts/build_exe.ps1](scripts/build_exe.ps1) 支持版本一致性校验与 `-EmitChecksum` 生成 `SHA256SUMS.txt`。

### Changed
- **工业级重构 [README.md](README.md) 与全量对齐 `docs/*.md` 文档体系**：重写主文档架构、Mermaid 系统流程图、Quickstart 启动入口对照表与目录树（与仓库实际文件 100% 同步）；全面修复 [parameter_configuration_reference.md](docs/parameter_configuration_reference.md)、[local_installation_guide.md](docs/local_installation_guide.md)、[kaggle_deployment_guide.md](docs/kaggle_deployment_guide.md)、[hyperparameter_tuning_guide.md](docs/hyperparameter_tuning_guide.md)、[local_deployment_guide.md](docs/local_deployment_guide.md) 与 [comfyui_inference_guide.md](docs/comfyui_inference_guide.md) 中的过时行号、旧版示例文件名及 `v1.1`/`v1.2` 新特性说明漂移；更新 [install_windows.bat](install_windows.bat)、[scripts/install.ps1](scripts/install.ps1) 与 Notebook 文档指向最新 `.exe` / `.vbs` 无黑框启动入口。
- **遵循 Keep a Changelog 1.1.0 与统一发行体系**：按标准归档历史版本 `v1.1.0`、`v1.2.0`、`v1.2.1` 及本次 `v1.2.2` 的 GitHub Releases 发行页，同步更新 [launcher/MossTrainerLauncher.cs](launcher/MossTrainerLauncher.cs) 程序集版本至 `1.2.2.0` 与 [docs/github_release_workflow_template.yml](docs/github_release_workflow_template.yml) 构建校验步骤。

### Fixed
- **修复 `scripts/run_local.ps1` 自定义分辨率空值崩溃**：修正定制模式下用户按回车采纳默认分辨率时传递未定义 `$customRes` 变量导致 `--resolution` 报错的问题（正确传递 `$defaultResolution`），并对齐展示 `VERSION` 版本号。

### Removed
- **清理孤立死脚本与废弃 IGNORE 规则**：移除已被原生 `.exe` 与 `.vbs` 完全取代的冗余启动器 `scripts/launch_ui.ps1`，并从 [.gitignore](.gitignore) 清理废弃条目 `local_env.bat`、新增 `SHA256SUMS.txt` 忽略规则。

## [1.2.1] - 2026-11-20

### Fixed
- **补齐 `FP16_FIX_KWARGS = {"c": 1 / 16}` 防溢出系数**：修复本地 [train_local.py](train_local.py) 与云端 [train_moss.py](train_moss.py) 在启用 `FP16_FIX="online"`（如 `6g/8g/12g + FP16 + Base/SFT` 组合）时因缺少缩放系数参数触发 `KohakuMossTrainer` `knobs.validate()` 报错的问题。
- **清除 `artist_from_folder` 空标注图目录名污染**：将本地与云端 `DATASETS` 配置中的 `"artist_from_folder"` 统一由 `"name"` 调整为 `None`，避免纯多子集目录下的无标注图片回退触发 `TagTemplate` 时把文件夹名误当画师标签拼接进训练文本。
- **保留 `.txt` 原始 `mtime` 保护增量扫描缓存**：`prepare_dataset_structure` 与 `prepare_multi_subset_dataset` 仅在目标 `.txt` 不存在或内容确实变化时写盘，防止每次重跑无故刷新时间戳导致 `kohakumoss_data` catalog 缓存失效。
- **幂等化 `objective.py` 兼容补丁**：改用正则归一化替换逻辑，彻底消除多次运行引发的 `if isinstance(sub, dict)` 嵌套叠加并自动清理既有冗余。

### Changed
- 同步更新原生启动器程序集版本至 `1.2.1.0`。

## [1.2.0] - 2026-11-20

### Added
- **多子集配比管理器（本地 GUI / CLI & 云端全同步）**：支持通过 `--subsets_json` 或 GUI 表格在单个训练任务中配置多个独立子目录（多人物 / 多画风 / 概念 LoRA），每个子集独立绑定专属触发词与独立 `Repeat` 重复权重，自动生成标准 Kohya `<repeat>_<subset_name>` 目录结构并独立隔离清理孤儿文件；GUI 新增深色 `Treeview` 子集管理表格、添加/编辑弹窗与【⚖️ 一键配平 Repeat】功能（按子集图数反比自动均衡单轮曝光占比），并与公式步数换算实时联动。
- **高阶适配器架构与目标注入层预设**：严格参照 `KohakuMossTrainer` 官方 `algo_*.py` 与 `export-to-comfy.md` 规范，双轨开放 **LoRA / LoHa / LoKr** 算法切换（自动注入对应安全内核参数 `ALGO_KWARGS`）、**DoRA** 权重分解（自动配对 `DORA_DETACH = True` 兼顾稳定性与省显存）、**LoRA+ 学习率倍率**（`LORAPLUS_RATIO`）以及 6 档 Transformer 注入层预设（`attn` / `attn-mlp` / `attn-mlp+modulation` / `attn-mlp+text-refiner` / `full-block` / `all`），显式锁定 `SAVE_FUSED_QKV = False` 保障 ComfyUI 紧凑原生加载。
- **五大实战预设模板与续炼结构自动对齐**：GUI 顶部预设栏扩充为【🎨 艺术画风】、【👤 单人角色】、【👥 多人物配比】、【🎭 多画风配比】与【💡 概念/动作】；增强 `inspect_safetensors_lora`（及云端 `_inspect_safetensors`）自动识别已有权重中的 `LoRA / LoHa / LoKr`、`DoRA` 与 `PRESET` 并在续炼时自动对齐。

## [1.1.0] - 2026-11-20

### Added
- **Windows 原生零黑框 `.exe` 启动器与统一图标**：新增开源可审计的 C# 原生 WinExe 启动器源码 [launcher/MossTrainerLauncher.cs](launcher/MossTrainerLauncher.cs)、1 秒透明本地编译器（[build_exe.bat](build_exe.bat) / [scripts/build_exe.ps1](scripts/build_exe.ps1)）、1024px 超采样专属多分辨率图标（[assets/moss_trainer.ico](assets/moss_trainer.ico)）与任务栏独立 `AppUserModelID` 分组。
- **全链路无黑框静默启动**：新增 [launch_ui.vbs](launch_ui.vbs) 与 [scripts/silent_launcher.pyw](scripts/silent_launcher.pyw)，全链路注入 `CREATE_NO_WINDOW` 彻底消除 CMD/PowerShell 窗口弹出，并在 `pythonw.exe` 运行时安全将子进程解释器映射回 `python.exe` 以保留实时日志管道。
- **宽屏防挤压 UI 与实时 Loss 折线图看板**：重构 [gui_local.py](gui_local.py) 左右分栏布局（双侧 `stretch="always"` + 左侧 `minsize=620` + 按钮优先排布防截断）；右侧新增纯原生 `tk.Canvas` 零依赖实时 Loss / EMA 折线图、4 枚实时 KPI 卡片与纤细进度条，支持 `metrics.jsonl` 增量读取与历史曲线自动载入。
- **全场景续炼与中途随时暂停存盘**：向 `KohakuMossTrainer` 注入 `KOHAKUMOSS_PAUSE_FILE` 即时存盘退出钩子，支持 `--train_mode {fresh,resume,init_from}`、断点步数智能顺延、`safetensors` 头部秒级嗅探自动对齐 Rank/Alpha，以及后台实时权重同步归档。
- **MOSS-Image-SFT 全谱系底模支持与显存档位**：本地与云端双轨全面支持 `Base` / `Heal` / `SFT` 三大变体自动探测与架构感知、自动开启非 Heal 底模 FP16 防溢出守卫、支持 `--vram_preset {auto,6g,8g,12g,16g}` 与 `--resolution {1024,768,512}` 切换。

### Fixed
- **全盘 9 项深度审计修复与 Windows 底层稳定性加固**：修复 Windows 进程树残留（`taskkill /F /T` + `WM_DELETE_WINDOW`）、修复 PowerShell 5.1 语法兼容性、修复空输入框 `TclError` 崩溃、修复 `clam` 主题下拉框对比度异常、修复多目录导出旧步数覆盖最新权重的问题；禁用 VAE `torch.compile` 规避 Triton UTF-8 崩溃，绑定纯 ASCII 路径 `C:/tmp/moss_pipeline` 缓存与 `TUNE="off"`，显式禁用训练期采样防止二次加载 Qwen 导致 OOM。

### Security
- **全面隐私脱敏与宽域自动探测**：全面清除历史硬编码私人路径、私人 Kaggle ID 与测试外链，实现全盘宽域自动探测 ComfyUI 环境与模型库。

## [1.0.0] - 2026-11-18

### Added
- 发布 OpenMOSS MOSS-Image 双轨（本地消费级显卡 + Kaggle 云端免费 T4）自动化 LoRA 训练管线首个正式稳定版。
- 提供 [gui_local.py](gui_local.py) 图形控制台、[train_local.py](train_local.py) 本地执行引擎、[train_moss.py](train_moss.py) 云端执行脚本及开箱即用 Kaggle Notebook 模板。
- 提供完整的中文部署手册、参数速查、超参数调优与排错矩阵文档体系。

[Unreleased]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.10.7...HEAD
[1.10.7]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.10.6...v1.10.7
[1.10.6]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.10.5...v1.10.6
[1.10.5]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.10.4...v1.10.5
[1.10.4]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.10.3...v1.10.4
[1.10.3]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.10.2...v1.10.3
[1.10.2]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.10.1...v1.10.2
[1.10.1]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.10.0...v1.10.1
[1.10.0]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.9.1...v1.10.0
[1.9.1]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.9.0...v1.9.1
[1.9.0]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.8.5...v1.9.0
[1.8.5]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.8.4...v1.8.5
[1.8.4]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.8.3...v1.8.4
[1.8.3]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.8.2...v1.8.3
[1.8.2]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.8.1...v1.8.2
[1.8.1]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.8.0...v1.8.1
[1.8.0]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.7.2...v1.8.0
[1.7.2]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.7.1...v1.7.2
[1.7.1]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.7.0...v1.7.1
[1.7.0]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.5.4...v1.6.0
[1.5.4]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.5.3...v1.5.4
[1.5.3]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.5.2...v1.5.3
[1.5.2]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.5.1...v1.5.2
[1.5.1]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.5.0...v1.5.1
[1.5.0]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.2.2...v1.3.0
[1.2.2]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.2.1...v1.2.2
[1.2.1]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/abysschaos/kaggle-moss-lora-pipeline/releases/tag/v1.0.0
