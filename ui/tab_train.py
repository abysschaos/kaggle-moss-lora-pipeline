"""Tab 1 (🚀 快速训练): zero-flicker presets, toggle pills, hover tooltips, core hyperparameters & drawer."""

import tkinter as tk
from tkinter import ttk

from core.presets import PRESETS
from .theme import PALETTE
from .widgets import FlatButton, HoverTooltip, ScrollableFrame, SegmentedSelector, ToggleButton


def _add_labeled_entry(parent, row: int, col_base: int, label_text: str, var: tk.Variable, pady: int = 3, tip: str = None):
    """在网格中创建统一风格的标签 + 输入框组合，支持可选悬浮提示。"""
    c = PALETTE
    lbl = ttk.Label(parent, text=label_text)
    lbl.grid(row=row, column=col_base, sticky="w", padx=4, pady=pady)
    entry = tk.Entry(
        parent,
        textvariable=var,
        bg=c["input_bg"],
        fg=c["text_main"],
        insertbackground=c["text_main"],
        relief=tk.FLAT,
        font=("Consolas", 9),
        width=18,
    )
    entry.grid(row=row, column=col_base + 1, sticky="ew", padx=(4, 10), pady=pady)
    if tip:
        HoverTooltip(lbl, tip)
        HoverTooltip(entry, tip)
    return entry


def _add_labeled_combo(
    parent,
    row: int,
    col_base: int,
    label_text: str,
    var: tk.Variable,
    values: list,
    state: str = "readonly",
    pady: int = 3,
    tip: str = None,
):
    """在网格中创建统一风格的标签 + 下拉框组合，支持可选悬浮提示。"""
    lbl = ttk.Label(parent, text=label_text)
    lbl.grid(row=row, column=col_base, sticky="w", padx=4, pady=pady)
    cb = ttk.Combobox(parent, textvariable=var, values=values, state=state, width=16)
    cb.grid(row=row, column=col_base + 1, sticky="ew", padx=(4, 10), pady=pady)
    if tip:
        HoverTooltip(lbl, tip)
        HoverTooltip(cb, tip)
    return cb


def build_train_tab(parent, app) -> ScrollableFrame:
    """构建 Tab 1【🚀 快速训练】面板并返回其 ScrollableFrame。"""
    c = PALETTE
    scroll = ScrollableFrame(parent, bg=c["card_bg"])
    scroll.pack(fill=tk.BOTH, expand=True)
    body = scroll.content

    app.preset_buttons = {}
    app._preset_base_styles = {}

    # ==================== 1. 黄金场景模板预设区 ====================
    preset_card = tk.Frame(body, bg=c["bg_dark"], highlightbackground=c["input_bg"], highlightthickness=1, padx=10, pady=8)
    preset_card.pack(fill=tk.X, pady=(0, 8))

    tk.Label(
        preset_card,
        text="💡 一键载入黄金调参场景模板 (9 套预设即点即用 · 悬浮参数名可看中文说明)",
        bg=c["bg_dark"],
        fg=c["accent_blue"],
        font=(c["font_family"], 9, "bold"),
        anchor="w",
    ).pack(fill=tk.X, pady=(0, 6))

    target_row = tk.Frame(preset_card, bg=c["bg_dark"])
    target_row.pack(fill=tk.X, pady=(0, 6))
    lbl_target = tk.Label(
        target_row,
        text="目标算力:",
        bg=c["bg_dark"],
        fg=c["text_main"],
        font=(c["font_family"], 8, "bold"),
        width=9,
        anchor="w",
    )
    lbl_target.pack(side=tk.LEFT)
    seg_target = SegmentedSelector(
        target_row,
        variable=app.var_target_compute,
        options=[
            ("local", "💻 本机显卡", c["accent_blue"]),
            ("kaggle_t4x2", "☁️ Kaggle 双卡 T4", c["accent_green"]),
            ("kaggle_t4x1", "⚡ Kaggle 单卡 T4", c["accent_yellow"]),
        ],
        command=app.on_target_compute_changed,
    )
    seg_target.pack(side=tk.LEFT, fill=tk.X, expand=True)
    target_tip = (
        "切换下方 9 套预设及公式算步的目标硬件环境：\n"
        "• 本机显卡：按本机探测 VRAM 与单卡打包能力核算（6G/8G 默认自动禁预览防爆显存）；\n"
        "• Kaggle 双卡 T4：按 DDP 并发（MAX_TOKENS=9216×2卡, 1024px=4图/步）自动校准 GradAcc/LR/Steps；\n"
        "• Kaggle 单卡 T4：按单卡 16GB（MAX_TOKENS=8192）核算步数。"
    )
    HoverTooltip(lbl_target, target_tip)
    HoverTooltip(seg_target, target_tip)

    row1 = tk.Frame(preset_card, bg=c["bg_dark"])
    row1.pack(fill=tk.X, pady=(0, 4))
    row2 = tk.Frame(preset_card, bg=c["bg_dark"])
    row2.pack(fill=tk.X)

    for preset in PRESETS:
        target_row = row1 if preset["row"] == 1 else row2
        fg_color = c.get(preset["fg_key"], c["text_main"])
        active_bg = c.get(preset["active_bg_key"], c["accent_blue"])
        btn = FlatButton(
            target_row,
            text=preset["label"],
            bg=preset["bg"],
            fg=fg_color,
            hover_bg=c["input_bg"] if preset["bg"] != "#45475a" else "#52556b",
            pressed_bg=active_bg,
            font=(c["font_family"], 8, "bold"),
            pady=4,
            command=lambda pid=preset["id"]: app.apply_preset(pid),
        )
        btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        app.preset_buttons[preset["id"]] = btn
        app._preset_base_styles[preset["id"]] = (preset["bg"], fg_color, active_bg)

    preset_note = tk.Label(
        preset_card,
        text="提示：多子集配比预设会自动开启【多子集配比模式】，请到【📂 数据与续炼】选项卡添加各目录并一键配平 Repeat。",
        bg=c["bg_dark"],
        fg=c["text_sub"],
        font=(c["font_family"], 8),
        anchor="w",
        justify=tk.LEFT,
        wraplength=560,
    )
    preset_note.pack(fill=tk.X, pady=(5, 0))
    scroll.register_wrap_label(preset_note)

    # ==================== 2. 任务命名、触发词与状态摘要卡 ====================
    name_card = tk.Frame(body, bg=c["bg_dark"], highlightbackground=c["input_bg"], highlightthickness=1, padx=10, pady=8)
    name_card.pack(fill=tk.X, pady=(0, 8))

    tk.Label(
        name_card,
        text="🏷️ 任务命名与触发词",
        bg=c["bg_dark"],
        fg=c["accent_blue"],
        font=(c["font_family"], 9, "bold"),
        anchor="w",
    ).pack(fill=tk.X, pady=(0, 4))

    name_grid = tk.Frame(name_card, bg=c["bg_dark"])
    name_grid.pack(fill=tk.X)
    name_grid.columnconfigure(1, weight=1)
    name_grid.columnconfigure(3, weight=1)

    _add_labeled_entry(
        name_grid, 0, 0, "LoRA 权重名称:", app.var_lora_name,
        tip="输出文件及归档文件夹名称（仅限英文/数字/下划线，避免空格与中文）。",
    )
    _add_labeled_entry(
        name_grid, 0, 2, "触发词 (可选注入):", app.var_trigger,
        tip="若 .txt 中未含此词，预处理时自动前置到句首；若已包含则自动跳过防重复。",
    )

    preview_lbl = tk.Label(
        name_card,
        textvariable=app.var_output_preview,
        bg=c["bg_dark"],
        fg=c["accent_green"],
        font=("Consolas", 8),
        anchor="w",
        justify=tk.LEFT,
        wraplength=560,
    )
    preview_lbl.pack(fill=tk.X, pady=(4, 4))
    scroll.register_wrap_label(preview_lbl)

    status_strip = tk.Frame(name_card, bg=c["card_bg"], padx=8, pady=5)
    status_strip.pack(fill=tk.X)

    FlatButton(
        status_strip,
        text="📂 数据/续炼 ↗",
        bg=c["input_bg"],
        fg=c["accent_blue"],
        font=(c["font_family"], 8, "bold"),
        padx=8,
        pady=3,
        command=lambda: app.select_tab(1),
    ).pack(side=tk.RIGHT, padx=(4, 0))

    FlatButton(
        status_strip,
        text="🩺 体检图集",
        bg=c["input_bg"],
        fg=c["accent_peach"],
        font=(c["font_family"], 8, "bold"),
        padx=8,
        pady=3,
        command=app.run_dataset_health_audit,
    ).pack(side=tk.RIGHT)

    quick_stat_lbl = tk.Label(
        status_strip,
        textvariable=app.var_quick_status_summary,
        bg=c["card_bg"],
        fg=c["accent_yellow"],
        font=(c["font_family"], 8),
        anchor="w",
        justify=tk.LEFT,
        wraplength=420,
    )
    quick_stat_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)
    scroll.register_wrap_label(quick_stat_lbl)

    # ==================== 3. 硬件与超参数配置卡 ====================
    hp_card = tk.Frame(body, bg=c["bg_dark"], highlightbackground=c["input_bg"], highlightthickness=1, padx=10, pady=8)
    hp_card.pack(fill=tk.X, pady=(0, 6))

    hp_hdr = tk.Frame(hp_card, bg=c["bg_dark"])
    hp_hdr.pack(fill=tk.X, pady=(0, 6))
    tk.Label(
        hp_hdr,
        text="⚙️ 硬件与核心超参数配置",
        bg=c["bg_dark"],
        fg=c["accent_blue"],
        font=(c["font_family"], 9, "bold"),
    ).pack(side=tk.LEFT)

    btn_align = FlatButton(
        hp_hdr,
        text="📐 一键对齐推荐步数",
        bg="#45475a",
        fg=c["accent_blue"],
        font=(c["font_family"], 8, "bold"),
        padx=8,
        pady=3,
        command=app.align_steps_by_formula,
    )
    btn_align.pack(side=tk.RIGHT, padx=(4, 0))
    HoverTooltip(btn_align, "按【有效总曝光 ÷ 单步等效Batch】一键把 Max Steps 设到公式推荐值。")

    btn_cli = FlatButton(
        hp_hdr,
        text="📋 预览命令",
        bg=c["input_bg"],
        fg=c["accent_green"],
        font=(c["font_family"], 8, "bold"),
        padx=8,
        pady=3,
        command=app.preview_cli_command,
    )
    btn_cli.pack(side=tk.RIGHT)
    HoverTooltip(btn_cli, "查看当前所有界面选项对应的完整 train_local.py CLI 命令行，支持一键复制用于排查或脚本自动化。")

    app.cloud_hw_banner = tk.Label(
        hp_card,
        text="☁️ 云端算力模式：Precision(T4自动FP16)、VRAM、Base Prec 与 TextEnc 将由 Kaggle 自动托管；步数与预设已按云端实际并发吞吐校准。",
        bg=c["card_bg"],
        fg=c["accent_blue"],
        font=(c["font_family"], 8),
        anchor="w",
        justify=tk.LEFT,
        padx=8,
        pady=5,
        wraplength=560,
    )
    scroll.register_wrap_label(app.cloud_hw_banner)

    hp_grid = tk.Frame(hp_card, bg=c["bg_dark"])
    app.hp_grid = hp_grid
    hp_grid.pack(fill=tk.X)
    hp_grid.columnconfigure(1, weight=1)
    hp_grid.columnconfigure(3, weight=1)

    _add_labeled_combo(
        hp_grid, 0, 0, "训练精度 (Precision):", app.var_precision, ["bf16", "fp16"],
        tip="RTX 30/40/50 系强烈推荐 bf16；老卡（如 Turing/T4）后端自动降级 fp16。",
    )
    _add_labeled_combo(
        hp_grid, 0, 2, "底座量化 (Base Prec):", app.var_base_precision,
        ["auto", "int8", "fp8", "fp8_compute", "compute"],
        tip="默认 auto 即可（int8 底模自动防溢出）；全精度底模在 RTX 40+ 可尝试 fp8_compute 提速。",
    )

    cb_vram = _add_labeled_combo(
        hp_grid, 1, 0, "显存档位 (VRAM):", app.var_vram_preset, ["auto", "6g", "8g", "12g", "16g", "24g"],
        tip="默认 auto：<=7G 选 6g，<=10G 选 8g（4352 tok），<=14G 选 12g，<=20G 选 16g，>20G 选 24g（12288 tok）；6g/8g 默认禁预览防 OOM。",
    )
    cb_vram.bind("<<ComboboxSelected>>", lambda _e: (app.on_dynamic_controls_changed(), app.recalculate_math()))
    cb_res = _add_labeled_combo(
        hp_grid, 1, 2, "训练分辨率 (Res):", app.var_resolution, ["512", "768", "896", "1024"],
        tip="8GB 显卡首次默认推荐 896（长文更宽裕）；显存充足可选 1024（MAX_TOKENS=4352 下 1024px 文本上限约 256 tok）。",
    )
    cb_res.bind("<<ComboboxSelected>>", lambda _e: app.recalculate_math())

    _add_labeled_combo(
        hp_grid, 2, 0, "TextEnc 运行设备:", app.var_text_device, ["cpu", "cuda", "cuda-ring", "auto"],
        tip="<=10GB 显卡强烈建议 cpu（auto 下自动降级防 OOM）；12G~16G 可选 cuda-ring（GPU 环形卸载提取）；>=24G 可直选 cuda。",
    )
    _add_labeled_combo(
        hp_grid, 2, 2, "VAE 编码设备:", app.var_vae_device, ["cuda", "cpu"],
        tip="前置潜向量提取阶段，默认 cuda 几秒即完成并释放。",
    )

    cb_algo = _add_labeled_combo(
        hp_grid, 3, 0, "微调算法 (Algo):", app.var_algo, ["lora", "loha", "lokr", "oft", "tlora"],
        tip="通用选 lora；高密度多风格可试 loha；满秩细腻画风/像素推荐 lokr（R10000 F8 Full）；几何保真可选 oft / 奇异值裁剪可选 tlora。",
    )
    cb_algo.bind("<<ComboboxSelected>>", lambda _e: (app.on_dynamic_controls_changed(), app.recalculate_math()))
    _add_labeled_entry(
        hp_grid, 3, 2, "LoRA Rank (维度秩):", app.var_rank,
        tip="单人角色推荐 24（稀缺小图集防过拟合选 16 + Alpha=8.0）；单画风/概念选 32；多人物或多画风混合建议 48。",
    )

    _add_labeled_entry(
        hp_grid, 4, 0, "LoRA Alpha (缩放):", app.var_alpha,
        tip="一般等于 Rank（画风/标准）或 Rank/2（人物小图防死锁降强度）。",
    )
    app.tgl_dora = ToggleButton(
        hp_grid,
        variable=app.var_dora,
        text_on="DoRA 权重分解：已开启",
        text_off="DoRA 权重分解：已关闭",
        on_bg=c["accent_purple"],
        off_fg=c["accent_purple"],
        command=app.on_dynamic_controls_changed,
    )
    app.tgl_dora.grid(row=4, column=2, columnspan=2, sticky="ew", padx=(4, 10), pady=3)
    HoverTooltip(app.tgl_dora, "DoRA (ICML 2024) 拆解方向与幅度提升人物/纹理精度；开启时引擎会强制把 InputDropout 锁为 0.0（OFT/T-LoRA 不支持）。")

    _add_labeled_combo(
        hp_grid, 5, 0, "作用层预设 (Target):", app.var_target_preset,
        ["attn", "attn-mlp", "attn-mlp+modulation", "attn-mlp+text-refiner", "full-block", "all"],
        tip="标准首选 attn-mlp；多画风推荐 +modulation；多人物/概念绑定推荐 +text-refiner。",
    )
    app.cb_loraplus = _add_labeled_combo(
        hp_grid, 5, 2, "LoRA+ 速率倍增:", app.var_loraplus_ratio, ["1.0", "1.5", "2.0", "4.0", "6.0", "8.0"], state="normal",
        tip="B 矩阵相对 A 矩阵学习率倍率（1.0=关闭；3072+ 维单流宽 DiT 人物/概念推荐 4.0~8.0，小图防过拟合 2.0；OFT 自动锁 1.0）。",
    )

    _add_labeled_combo(
        hp_grid, 6, 0, "学习率 (LR):", app.var_lr,
        ["8e-5", "1e-4", "1.2e-4", "1.3e-4", "1.5e-4", "2e-4", "2.5e-4", "3e-4", "4e-4", "6e-5"],
        state="normal",
        tip="人物常用 8e-5（双卡 T4 1e-4）；标准画风/概念 1e-4（双卡 T4 1.2e-4）；满秩 LoKr (Factor=8) 推荐 3e-4（双卡 T4 4e-4）。",
    )
    ent_rep = _add_labeled_entry(
        hp_grid, 6, 2, "每图重复 (Repeats):", app.var_repeats,
        tip="仅用于按公式换算推荐 Max Steps；多子集模式下可在【📂 数据与续炼】单独为每组配比。",
    )
    ent_rep.bind("<KeyRelease>", lambda _e: app.recalculate_math())

    ent_ep = _add_labeled_entry(
        hp_grid, 7, 0, "训练轮数 (Epochs):", app.var_epochs,
        tip="用于计算总曝光次数（实际停止条件以右栏 Max Steps 为准）。",
    )
    ent_ep.bind("<KeyRelease>", lambda _e: app.recalculate_math())
    _add_labeled_entry(
        hp_grid, 7, 2, "总步数 (Max Steps):", app.var_steps,
        tip="优化器真实更新总步数；建议修改图数或 GradAcc 后点击上方【一键对齐推荐步数】。",
    )

    cb_acc = _add_labeled_combo(
        hp_grid, 8, 0, "梯度累积 (GradAcc):", app.var_grad_acc, ["1", "2", "4", "8"], state="normal",
        tip="画风选 1 极速推进；人物五官与多子集混合强烈建议 2（零额外显存占用）。",
    )
    cb_acc.bind("<<ComboboxSelected>>", lambda _e: app.recalculate_math())
    cb_acc.bind("<KeyRelease>", lambda _e: app.recalculate_math())

    app.cb_mu = _add_labeled_combo(
        hp_grid, 8, 2, "时间步重心 (Mu):", app.var_timestep_mu,
        ["-1.09", "-0.85", "-0.60", "-0.45", "-0.35", "-0.30", "0.0", "0.35", "0.50"],
        state="normal",
        tip="官方 moss 模式下：-0.45 标准/LoKr/Muon 画风；-0.35 像素/硬边；0.0 对称概念；0.35~0.50 面部五官与服饰细节（logit_normal 符号相反）。",
    )
    app.cb_mu.bind("<<ComboboxSelected>>", lambda _e: app.recalculate_math())
    app.cb_mu.bind("<KeyRelease>", lambda _e: app.recalculate_math())

    _add_labeled_entry(
        hp_grid, 9, 0, "每 N 步存盘:", app.var_save_every,
        tip="每隔多少步保存一次检查点并自动同步至 output/<LoRA名>/。",
    )
    _add_labeled_combo(
        hp_grid, 9, 2, "导出格式 (Format):", app.var_save_format, ["both", "comfy", "lycoris"],
        tip="推荐 both 同时保存 ComfyUI 原生键名与 LyCORIS/HF 格式。",
    )

    tgl_comfy = ToggleButton(
        hp_grid,
        variable=app.var_copy_comfy,
        text_on="完成后自动同步副本至 ComfyUI/models/loras：已开启",
        text_off="同步导出副本至 ComfyUI/models/loras：关",
        on_bg=c["accent_green"],
        off_fg=c["accent_green"],
    )
    tgl_comfy.grid(row=10, column=0, columnspan=4, sticky="ew", padx=4, pady=(5, 2))
    HoverTooltip(tgl_comfy, "开启后，每当训练存盘新步数权重时后台都会同步拷贝一份 _comfy.safetensors 到你的 ComfyUI/models/loras/ 方便随时试跑。")

    math_lbl = tk.Label(
        hp_card,
        textvariable=app.var_math_info,
        bg=c["card_bg"],
        fg=c["accent_green"],
        font=(c["font_family"], 8),
        anchor="w",
        justify=tk.LEFT,
        padx=8,
        pady=5,
        wraplength=560,
    )
    math_lbl.pack(fill=tk.X, pady=(4, 4))
    scroll.register_wrap_label(math_lbl)
    app.lbl_math_info = math_lbl

    est_row = tk.Frame(hp_card, bg=c["bg_dark"])
    est_row.pack(fill=tk.X, pady=(0, 6))
    lbl_est = tk.Label(
        est_row,
        text="预估图数(HF/空目录算步):",
        bg=c["bg_dark"],
        fg=c["text_sub"],
        font=(c["font_family"], 8),
        anchor="w",
    )
    lbl_est.pack(side=tk.LEFT)
    ent_est = tk.Entry(
        est_row,
        textvariable=app.var_manual_img_count,
        bg=c["input_bg"],
        fg=c["text_main"],
        insertbackground=c["text_main"],
        relief=tk.FLAT,
        font=("Consolas", 8),
        width=6,
    )
    ent_est.pack(side=tk.LEFT, padx=(6, 8))
    ent_est.bind("<KeyRelease>", lambda _e: app.recalculate_math())
    tk.Label(
        est_row,
        text="留空自动统计本地目录",
        bg=c["bg_dark"],
        fg=c["text_sub"],
        font=(c["font_family"], 8),
        anchor="w",
    ).pack(side=tk.LEFT)
    est_tip = "使用【🤗 云端直拉 Hugging Face 图集】且本机未放图时，填入 HF 数据集张数即可精准核算双卡/单卡推荐步数；本地有图时留空自动数图。"
    HoverTooltip(lbl_est, est_tip)
    HoverTooltip(ent_est, est_tip)

    # ==================== 可折叠高阶算法/防过拟合/优化器抽屉 ====================
    app.btn_adv_toggle = FlatButton(
        hp_card,
        text="▸ 展开高阶算法 / 防过拟合 / 引擎调优区 (专业参数)",
        bg=c["input_bg"],
        fg=c["accent_purple"],
        font=(c["font_family"], 8, "bold"),
        anchor="w",
        padx=8,
        pady=6,
        command=app.toggle_advanced_drawer,
    )
    app.btn_adv_toggle.pack(fill=tk.X)

    app.adv_drawer_frame = tk.Frame(hp_card, bg=c["card_bg"], padx=8, pady=8)

    # LoKr 专属参数行 (仅 algo == "lokr" 显示)
    app.lokr_row = tk.Frame(app.adv_drawer_frame, bg=c["card_bg"])
    tk.Label(app.lokr_row, text="LoKr Factor:", bg=c["card_bg"], fg=c["accent_peach"], font=(c["font_family"], 8, "bold")).pack(side=tk.LEFT)
    cb_lf = ttk.Combobox(app.lokr_row, textvariable=app.var_lokr_factor, values=["-1", "4", "8", "16"], width=6)
    cb_lf.pack(side=tk.LEFT, padx=(4, 10))
    HoverTooltip(cb_lf, "Full Matrix 开启下：Factor=8 (~140MB 强力拟合适合>=35张大图) vs Factor=16 (~36MB 对齐上游 quality_lokr16，小图泛化更稳)。")
    ToggleButton(
        app.lokr_row, variable=app.var_lokr_full_matrix,
        text_on="Full Matrix: 开", text_off="Full Matrix: 关",
        on_bg=c["accent_peach"], pady=2, padx=8,
    ).pack(side=tk.LEFT, padx=(0, 8))
    ToggleButton(
        app.lokr_row, variable=app.var_lokr_decompose_both,
        text_on="Decompose Both: 开", text_off="Decompose Both: 关",
        on_bg=c["accent_peach"], pady=2, padx=8,
    ).pack(side=tk.LEFT)

    # T-LoRA 专属时间步掩码行 (仅 algo == "tlora" 显示)
    app.tlora_row = tk.Frame(app.adv_drawer_frame, bg=c["card_bg"])
    tk.Label(app.tlora_row, text="T-LoRA MinRank:", bg=c["card_bg"], fg=c["accent_blue"], font=(c["font_family"], 8, "bold")).pack(side=tk.LEFT)
    cb_tmin = ttk.Combobox(app.tlora_row, textvariable=app.var_tlora_min_rank, values=["1", "2", "4", "8"], width=5)
    cb_tmin.pack(side=tk.LEFT, padx=(3, 8))
    HoverTooltip(cb_tmin, "高噪构图期保底激活的最小秩数（默认 1，仅保留最低 1~4 通道学构图防脸崩）。")
    tk.Label(app.tlora_row, text="MaskAlpha:", bg=c["card_bg"], fg=c["accent_blue"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    cb_talpha = ttk.Combobox(app.tlora_row, textvariable=app.var_tlora_alpha, values=["0.5", "1.0", "1.5", "2.0"], width=5)
    cb_talpha.pack(side=tk.LEFT, padx=(3, 8))
    HoverTooltip(cb_talpha, "时间步秩释放曲线幂指数 alpha（越大代表仅在最末端低噪阶段才放开全秩细节）。")
    tk.Label(
        app.tlora_row,
        text="⚠️ -comfy导出将展开为静态2r秩，动态掩码请用-lycoris",
        bg=c["card_bg"],
        fg=c["accent_yellow"],
        font=(c["font_family"], 8),
    ).pack(side=tk.LEFT)

    # 归一化层微调 & 正则化行 (固定在 drop_row 之前)
    app.reg_row = tk.Frame(app.adv_drawer_frame, bg=c["card_bg"])
    app.reg_row.pack(fill=tk.X, pady=(0, 5))
    tgl_norms = ToggleButton(
        app.reg_row, variable=app.var_train_norms,
        text_on="Train Norms: 开", text_off="Train Norms (归一化): 关",
        on_bg=c["accent_yellow"], off_fg=c["accent_yellow"], pady=2, padx=8,
    )
    tgl_norms.pack(side=tk.LEFT, padx=(0, 10))
    HoverTooltip(tgl_norms, "协同微调 AdaLN/RMS/LayerNorm 缩放权重，适合重度画风色彩迁移；日常单人角色建议保持关闭。")

    tk.Label(app.reg_row, text="RankDrop:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    ttk.Combobox(app.reg_row, textvariable=app.var_rank_dropout, values=["0.0", "0.05", "0.1", "0.2"], width=6).pack(side=tk.LEFT, padx=(3, 10))
    tk.Label(app.reg_row, text="ModDrop:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    ttk.Combobox(app.reg_row, textvariable=app.var_module_dropout, values=["0.0", "0.05", "0.1", "0.2"], width=6).pack(side=tk.LEFT, padx=(3, 0))

    # InputDropout & TextDropout 行
    drop_row = tk.Frame(app.adv_drawer_frame, bg=c["card_bg"])
    drop_row.pack(fill=tk.X, pady=(0, 5))
    tk.Label(drop_row, text="InDrop:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    app.cb_input_dropout = ttk.Combobox(
        drop_row, textvariable=app.var_input_dropout, values=["0.0", "0.05", "0.1", "0.15", "0.2"], width=6
    )
    app.cb_input_dropout.pack(side=tk.LEFT, padx=(3, 6))
    app.lbl_dora_drop_lock = tk.Label(
        drop_row, text="", bg=c["card_bg"], fg=c["accent_yellow"], font=(c["font_family"], 8)
    )
    app.lbl_dora_drop_lock.pack(side=tk.LEFT, padx=(0, 10))
    tk.Label(drop_row, text="TextDrop (无字丢弃):", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    ttk.Combobox(drop_row, textvariable=app.var_text_drop, values=["0.0", "0.02", "0.05", "0.1", "0.15", "0.2"], width=6).pack(side=tk.LEFT, padx=(3, 0))

    # 优化器与学习率调度行 1
    opt_row1 = tk.Frame(app.adv_drawer_frame, bg=c["card_bg"])
    opt_row1.pack(fill=tk.X, pady=(0, 5))
    tk.Label(opt_row1, text="优化器:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    cb_opt = ttk.Combobox(opt_row1, textvariable=app.var_optimizer, values=["adamw", "adamw16", "adamw8bit_kernel", "muon"], state="readonly", width=16)
    cb_opt.pack(side=tk.LEFT, padx=(3, 8))
    HoverTooltip(cb_opt, "adamw 最省显存；adamw16 为纯正交/全精度兼容回退；muon/8bit_kernel 需切至 GPU 流式显存档位。")
    tk.Label(opt_row1, text="LR调度:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    ttk.Combobox(opt_row1, textvariable=app.var_lr_scheduler, values=["cosine", "constant"], state="readonly", width=9).pack(side=tk.LEFT, padx=(3, 8))
    tk.Label(opt_row1, text="Warmup(-1自动):", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    tk.Entry(
        opt_row1, textvariable=app.var_warmup_steps, bg=c["input_bg"], fg=c["text_main"],
        insertbackground=c["text_main"], relief=tk.FLAT, font=("Consolas", 8), width=6,
    ).pack(side=tk.LEFT, padx=(3, 8))
    tk.Label(opt_row1, text="WD:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    tk.Entry(
        opt_row1, textvariable=app.var_weight_decay, bg=c["input_bg"], fg=c["text_main"],
        insertbackground=c["text_main"], relief=tk.FLAT, font=("Consolas", 8), width=6,
    ).pack(side=tk.LEFT, padx=(3, 0))

    # 优化器行 2 (WD规则 / EMA / 时间步模式)
    opt_row2 = tk.Frame(app.adv_drawer_frame, bg=c["card_bg"])
    opt_row2.pack(fill=tk.X, pady=(0, 5))
    tk.Label(opt_row2, text="WD规则:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    ttk.Combobox(opt_row2, textvariable=app.var_wd_rules, values=["moss", "none", "all"], state="readonly", width=7).pack(side=tk.LEFT, padx=(3, 8))
    tk.Label(opt_row2, text="EMA平滑:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    cb_ema = ttk.Combobox(opt_row2, textvariable=app.var_ema, values=["0.0", "0.95", "0.99", "0.995", "power"], width=8)
    cb_ema.pack(side=tk.LEFT, padx=(3, 8))
    HoverTooltip(cb_ema, "推荐 0.0 关闭或选 power (EDM2 双尺度 sigma_rel=[0.05,0.10] 自适应平滑，短/长程皆可)；也支持 0.97~0.995。")
    tk.Label(opt_row2, text="时间步采样:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    cb_ts = ttk.Combobox(opt_row2, textvariable=app.var_timestep, values=["moss", "uniform", "logit_normal", "slide"], state="readonly", width=12)
    cb_ts.pack(side=tk.LEFT, padx=(3, 0))
    cb_ts.bind("<<ComboboxSelected>>", lambda _e: app.on_dynamic_controls_changed())
    HoverTooltip(
        cb_ts,
        "常规锁定 moss；uniform 禁用 Mu；logit_normal 的 Mu 符号与 moss 相反；\n"
        "slide 为连续逐歩滑窗采样（需开右下方滑窗参数，从起始 Mu 随步数滑至终止 Mu）。",
    )

    # 动态滑窗参数行 (仅在 timestep == 'slide' 时展示)
    app.slide_row = tk.Frame(app.adv_drawer_frame, bg=c["bg_dark"], padx=6, pady=4)
    tk.Label(app.slide_row, text="滑窗起止:", bg=c["bg_dark"], fg=c["accent_blue"], font=(c["font_family"], 8, "bold")).pack(side=tk.LEFT, padx=(0, 6))
    tk.Label(app.slide_row, text="终止 Mu (End):", bg=c["bg_dark"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    cb_mu_end = ttk.Combobox(
        app.slide_row,
        textvariable=app.var_timestep_mu_end,
        values=["-0.35", "-0.20", "-0.15", "0.0", "0.20", "0.35", "0.50"],
        width=7,
    )
    cb_mu_end.pack(side=tk.LEFT, padx=(3, 10))
    HoverTooltip(
        cb_mu_end,
        "slide 结束时的终止重心 Mu（与上方‘时间步重心 (Mu)’作为起始 Mu 配对：\n"
        "画风/LoKr 推荐 -0.65 -> -0.20；全阶段精修推荐 -0.85 -> -0.15 或 0.25）。",
    )
    tk.Label(app.slide_row, text="滑窗宽度 (0=全区):", bg=c["bg_dark"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    cb_slide_win = ttk.Combobox(
        app.slide_row,
        textvariable=app.var_timestep_slide_window,
        values=["0.0", "0.75", "0.60", "0.50"],
        width=6,
    )
    cb_slide_win.pack(side=tk.LEFT, padx=(3, 6))
    HoverTooltip(
        cb_slide_win,
        "0.0 = 全区间重心连续漂移 [0.001, 0.999]；\n"
        "0.50~0.75 = 硬截断移动窗口，从前期 [1-w, 1.0] 随步数线性滑至后期 [0, w]（保留 2% 均匀锚点防遗忘）；\n"
        "开启 slide 时建议配 constant 学习率或高尾段调度，避免后期细节区掉速。",
    )

    # 增强与种子行
    aug_row = tk.Frame(app.adv_drawer_frame, bg=c["card_bg"])
    aug_row.pack(fill=tk.X, pady=(0, 5))
    app.aug_row = aug_row
    tgl_flip = ToggleButton(
        aug_row, variable=app.var_flip,
        text_on="随机水平翻转 (Flip): 开", text_off="随机水平翻转 (Flip): 关",
        on_bg=c["accent_peach"], pady=2, padx=8,
    )
    tgl_flip.pack(side=tk.LEFT, padx=(0, 10))
    HoverTooltip(tgl_flip, "人物含不对称服饰、胸章、发饰或画面含文字时严禁开启！")

    tk.Label(aug_row, text="Seed:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    tk.Entry(
        aug_row, textvariable=app.var_seed, bg=c["input_bg"], fg=c["text_main"],
        insertbackground=c["text_main"], relief=tk.FLAT, font=("Consolas", 8), width=7,
    ).pack(side=tk.LEFT, padx=(3, 10))
    tk.Label(aug_row, text="Tune表:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    ttk.Combobox(aug_row, textvariable=app.var_tune, values=["off", "table"], state="readonly", width=7).pack(side=tk.LEFT, padx=(3, 10))
    tk.Label(aug_row, text="缩放:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    app.cb_resample = ttk.Combobox(
        aug_row, textvariable=app.var_resample, values=["lanczos", "nearest", "bicubic", "bilinear", "box"], state="readonly", width=8
    )
    app.cb_resample.pack(side=tk.LEFT, padx=(3, 8))
    HoverTooltip(app.cb_resample, "日常插画/写真选 lanczos；像素画/极锐赛璐璐硬边选 nearest（最邻近无损缩放防糊边，像素预设自动启用）。")
    tk.Label(aug_row, text="底色:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    app.cb_background = ttk.Combobox(
        aug_row, textvariable=app.var_background, values=["white", "gray", "black"], state="readonly", width=6
    )
    app.cb_background.pack(side=tk.LEFT, padx=(3, 0))
    HoverTooltip(app.cb_background, "透明 PNG 抠图合成为 RGB 的底色填充（默认 white；人物抠图立绘建议改 gray 避免死记纯白背景）。")

    # JSONL 多粒度标注 & 引擎加速行
    caption_accel_row = tk.Frame(app.adv_drawer_frame, bg=c["card_bg"])
    caption_accel_row.pack(fill=tk.X, pady=(0, 5))
    tk.Label(caption_accel_row, text="标注流:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    cb_cap = ttk.Combobox(caption_accel_row, textvariable=app.var_caption_template, values=["auto", "nl", "mix"], state="readonly", width=6)
    cb_cap.pack(side=tk.LEFT, padx=(2, 6))
    cb_cap.bind("<<ComboboxSelected>>", lambda _e: app.on_dynamic_controls_changed())
    HoverTooltip(cb_cap, "auto：目录存在 train.jsonl 时自动切入 mix 双路混合模板（含 short 短句 + tags 首触发词锁定），否则使用 nl；设为 nl 时忽略 p_nl 与 Var。")
    tk.Label(caption_accel_row, text="p_nl:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    app.ent_caption_p_nl = tk.Entry(
        caption_accel_row, textvariable=app.var_caption_p_nl, bg=c["input_bg"], fg=c["text_main"],
        insertbackground=c["text_main"], relief=tk.FLAT, font=("Consolas", 8), width=5,
    )
    app.ent_caption_p_nl.pack(side=tk.LEFT, padx=(2, 6))
    tk.Label(caption_accel_row, text="Var:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    app.ent_caption_variants = tk.Entry(
        caption_accel_row, textvariable=app.var_caption_variants, bg=c["input_bg"], fg=c["text_main"],
        insertbackground=c["text_main"], relief=tk.FLAT, font=("Consolas", 8), width=3,
    )
    app.ent_caption_variants.pack(side=tk.LEFT, padx=(2, 8))
    ToggleButton(
        caption_accel_row, variable=app.var_int8_compute,
        text_on="INT8算力: 开", text_off="INT8算力: 关",
        on_bg=c["accent_blue"], pady=2, padx=6,
    ).pack(side=tk.LEFT, padx=(0, 6))
    tk.Label(caption_accel_row, text="Compile:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    ttk.Combobox(caption_accel_row, textvariable=app.var_compile_mode, values=["off", "block"], state="readonly", width=6).pack(side=tk.LEFT, padx=(2, 6))
    tk.Label(caption_accel_row, text="释缓:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    ttk.Combobox(caption_accel_row, textvariable=app.var_step_release, values=["none", "empty_cache", "10"], state="normal", width=10).pack(side=tk.LEFT, padx=(2, 0))

    # 训练中出图预览 (8G/6G 强制禁用) & Teacher 防撞脸蒸馏
    preview_teacher_row = tk.Frame(app.adv_drawer_frame, bg=c["card_bg"])
    preview_teacher_row.pack(fill=tk.X, pady=(0, 4))
    tk.Label(preview_teacher_row, text="每N步预览:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    app.cb_sample_every = ttk.Combobox(
        preview_teacher_row, textvariable=app.var_sample_every, values=["0", "50", "100", "200"], state="normal", width=5
    )
    app.cb_sample_every.pack(side=tk.LEFT, padx=(2, 6))
    HoverTooltip(app.cb_sample_every, "官方参数步内生图对比（steps=30, cfg=3.5, slg=22）；6G/8G 本地显卡强制自动锁定为 0（关闭）防止 OOM。")
    tk.Label(preview_teacher_row, text="Prompt:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    app.ent_sample_prompt = tk.Entry(
        preview_teacher_row, textvariable=app.var_sample_prompt, bg=c["input_bg"], fg=c["text_main"],
        insertbackground=c["text_main"], relief=tk.FLAT, font=("Consolas", 8), width=18,
    )
    app.ent_sample_prompt.pack(side=tk.LEFT, padx=(2, 6))
    app.lbl_preview_guard = tk.Label(
        preview_teacher_row, text="", bg=c["card_bg"], fg=c["accent_yellow"], font=(c["font_family"], 8)
    )
    app.lbl_preview_guard.pack(side=tk.LEFT)

    teacher_row = tk.Frame(app.adv_drawer_frame, bg=c["card_bg"])
    teacher_row.pack(fill=tk.X)
    tk.Label(teacher_row, text="Teacher蒸馏:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    app.cb_teacher_mode = ttk.Combobox(
        teacher_row, textvariable=app.var_teacher_mode, values=["none", "weights"], state="readonly", width=8
    )
    app.cb_teacher_mode.pack(side=tk.LEFT, padx=(2, 6))
    HoverTooltip(app.cb_teacher_mode, "利用原底模约束漂移防止画风污染/全员撞脸；因上游常驻 5B 模型，<=12GB 显存禁用，16GB 自动锁 int8。")
    tk.Label(teacher_row, text="权重:", bg=c["card_bg"], fg=c["text_sub"], font=(c["font_family"], 8)).pack(side=tk.LEFT)
    app.ent_distill_weight = tk.Entry(
        teacher_row, textvariable=app.var_distill_weight, bg=c["input_bg"], fg=c["text_main"],
        insertbackground=c["text_main"], relief=tk.FLAT, font=("Consolas", 8), width=5,
    )
    app.ent_distill_weight.pack(side=tk.LEFT, padx=(2, 8))
    app.lbl_teacher_guard = tk.Label(
        teacher_row, text="", bg=c["card_bg"], fg=c["accent_yellow"], font=(c["font_family"], 8)
    )
    app.lbl_teacher_guard.pack(side=tk.LEFT)

    app.on_dynamic_controls_changed()
    return scroll
