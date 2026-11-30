"""Tab 3 (📦 底模与框架): Base model scan/HF download, cross-PC Python reuse/bootstrap/doctor, and KohakuMossTrainer manager."""

import tkinter as tk
from tkinter import ttk

from core.config_store import open_in_explorer
from .theme import PALETTE
from .widgets import FlatButton, HoverTooltip, ScrollableFrame, create_file_picker_block


def build_models_tab(parent, app) -> ScrollableFrame:
    """构建 Tab 3【📦 底模与框架】面板并返回其 ScrollableFrame。"""
    c = PALETTE
    scroll = ScrollableFrame(parent, bg=c["card_bg"])
    scroll.pack(fill=tk.BOTH, expand=True)
    body = scroll.content

    # ==================== 1. 三核心底模寻址与一键拉取卡 ====================
    model_card = tk.Frame(body, bg=c["bg_dark"], highlightbackground=c["input_bg"], highlightthickness=1, padx=10, pady=8)
    model_card.pack(fill=tk.X, pady=(0, 8))

    mdl_hdr = tk.Frame(model_card, bg=c["bg_dark"])
    mdl_hdr.pack(fill=tk.X, pady=(0, 5))
    tk.Label(
        mdl_hdr,
        text="📦 底层大模型路径 (零拷贝直连 ComfyUI / extra_model_paths / ./models)",
        bg=c["bg_dark"],
        fg=c["accent_blue"],
        font=(c["font_family"], 9, "bold"),
    ).pack(side=tk.LEFT)

    btn_dl_models = FlatButton(
        mdl_hdr,
        text="⬇️ 拉取缺失底模",
        bg=c["input_bg"],
        fg=c["accent_peach"],
        font=(c["font_family"], 8, "bold"),
        padx=8,
        pady=3,
        command=app.open_model_download_dialog,
    )
    btn_dl_models.pack(side=tk.RIGHT, padx=(4, 0))
    HoverTooltip(btn_dl_models, "从 Hugging Face 或国内镜像 hf-mirror.com 断点续传下载缺失的 Transformer / Qwen3.5-9B / FLUX.2 VAE 到 ./models。")

    FlatButton(
        mdl_hdr,
        text="🔍 自动扫描底模",
        bg=c["input_bg"],
        fg=c["accent_green"],
        font=(c["font_family"], 8, "bold"),
        padx=8,
        pady=3,
        command=lambda: app.auto_scan_models(silent=False),
    ).pack(side=tk.RIGHT)

    scan_lbl = tk.Label(
        model_card,
        textvariable=app.var_model_scan_stat,
        bg=c["card_bg"],
        fg=c["accent_green"],
        font=(c["font_family"], 8),
        anchor="w",
        justify=tk.LEFT,
        padx=8,
        pady=5,
        wraplength=560,
    )
    scan_lbl.pack(fill=tk.X, pady=(0, 6))
    scroll.register_wrap_label(scan_lbl)

    model_pick_wrap = tk.Frame(model_card, bg=c["card_bg"], padx=8, pady=6)
    model_pick_wrap.pack(fill=tk.X)

    create_file_picker_block(
        model_pick_wrap,
        "主模型 Transformer (MOSS_image_base_bf16 / int8 / fp8.safetensors):",
        app.var_transformer_path,
        "选择 MOSS-Image Transformer 主模型",
        "models/diffusion_models",
        open_in_explorer,
    )
    create_file_picker_block(
        model_pick_wrap,
        "文本编码器 Text Encoder (Qwen3.5-9B / int8 .safetensors):",
        app.var_text_encoder_path,
        "选择 Qwen3.5 Text Encoder 权重",
        "models/text_encoders",
        open_in_explorer,
    )
    create_file_picker_block(
        model_pick_wrap,
        "变分自编码器 VAE (flux2-vae_small / ae.safetensors):",
        app.var_vae_path,
        "选择 MOSS-Image VAE 权重",
        "models/vae",
        open_in_explorer,
    )

    # ==================== 2. 跨 PC 环境复用、包内自动部署与硬件诊断卡 ====================
    env_card = tk.Frame(body, bg=c["bg_dark"], highlightbackground=c["input_bg"], highlightthickness=1, padx=10, pady=8)
    env_card.pack(fill=tk.X, pady=(0, 8))

    env_hdr = tk.Frame(env_card, bg=c["bg_dark"])
    env_hdr.pack(fill=tk.X, pady=(0, 5))
    tk.Label(
        env_hdr,
        text="🐍 跨机运行环境复用与硬件工具链 (零污染兼容整合包)",
        bg=c["bg_dark"],
        fg=c["accent_blue"],
        font=(c["font_family"], 9, "bold"),
    ).pack(side=tk.LEFT)

    btn_doctor = FlatButton(
        env_hdr,
        text="🩺 硬件诊断 (Doctor)",
        bg=c["input_bg"],
        fg=c["accent_yellow"],
        font=(c["font_family"], 8, "bold"),
        padx=7,
        pady=3,
        command=app.run_hardware_doctor_dialog,
    )
    btn_doctor.pack(side=tk.RIGHT, padx=(4, 0))
    HoverTooltip(btn_doctor, "调用 KohakuMossTrainer 内置 doctor 检查 MSVC C++ 编译工具链、Windows SDK、nvcc 与算子矩阵。")

    btn_boot = FlatButton(
        env_hdr,
        text="⚡ 包内配置/补齐",
        bg=c["input_bg"],
        fg=c["accent_peach"],
        font=(c["font_family"], 8, "bold"),
        padx=7,
        pady=3,
        command=app.run_runtime_bootstrap_dialog,
    )
    btn_boot.pack(side=tk.RIGHT, padx=(4, 0))
    HoverTooltip(btn_boot, "复用已有整合包仅补齐隔离层 overlay_site，或在无环境时自动通过 uv 在包内安装独立 Python 3.12 + 匹配显卡的 PyTorch。")

    btn_scan_env = FlatButton(
        env_hdr,
        text="🔍 扫描环境",
        bg=c["input_bg"],
        fg=c["accent_green"],
        font=(c["font_family"], 8, "bold"),
        padx=7,
        pady=3,
        command=app.open_env_selector_dialog,
    )
    btn_scan_env.pack(side=tk.RIGHT)
    HoverTooltip(btn_scan_env, "全盘探测已有 ComfyUI / 秋叶 / StabilityMatrix / Conda / 系统 Python 并切换训练解释器。")

    env_stat_lbl = tk.Label(
        env_card,
        textvariable=app.var_train_env_stat,
        bg=c["card_bg"],
        fg=c["text_main"],
        font=(c["font_family"], 8),
        anchor="w",
        justify=tk.LEFT,
        padx=8,
        pady=5,
        wraplength=560,
    )
    env_stat_lbl.pack(fill=tk.X, pady=(0, 6))
    scroll.register_wrap_label(env_stat_lbl)

    env_row = tk.Frame(env_card, bg=c["card_bg"], padx=8, pady=6)
    env_row.pack(fill=tk.X)
    env_row.columnconfigure(1, weight=1)

    ttk.Label(env_row, text="训练 Python:").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=2)
    tk.Entry(
        env_row,
        textvariable=app.var_train_python,
        bg=c["input_bg"],
        fg=c["text_main"],
        insertbackground=c["text_main"],
        relief=tk.FLAT,
        font=("Consolas", 8),
    ).grid(row=0, column=1, sticky="ew", padx=(0, 10), pady=2)

    ttk.Label(env_row, text="训练显卡:").grid(row=0, column=2, sticky="w", padx=(0, 6), pady=2)
    app.cb_gpu_device = ttk.Combobox(
        env_row,
        textvariable=app.var_gpu_device,
        values=["auto"],
        state="readonly",
        width=22,
    )
    app.cb_gpu_device.grid(row=0, column=3, sticky="e", pady=2)
    HoverTooltip(app.cb_gpu_device, "多显卡机器可指定物理 GPU 索引（自动配合 CUDA_DEVICE_ORDER=PCI_BUS_ID），避免亮机卡与算力卡序错位。")

    # ==================== 3. KohakuMossTrainer 引擎管理卡 ====================
    trainer_card = tk.Frame(body, bg=c["bg_dark"], highlightbackground=c["input_bg"], highlightthickness=1, padx=10, pady=8)
    trainer_card.pack(fill=tk.X, pady=(0, 6))

    trn_hdr = tk.Frame(trainer_card, bg=c["bg_dark"])
    trn_hdr.pack(fill=tk.X, pady=(0, 6))
    tk.Label(
        trn_hdr,
        text="🧩 底层训练核心引擎 (KohakuMossTrainer)",
        bg=c["bg_dark"],
        fg=c["accent_blue"],
        font=(c["font_family"], 9, "bold"),
    ).pack(side=tk.LEFT)

    for text, fg, cmd in (
        ("🌐 GitHub", c["text_sub"], app.open_trainer_github),
        ("📂 目录", c["accent_green"], app.open_trainer_folder),
        ("🔧 补丁修复", c["accent_yellow"], app.patch_trainer_manually),
    ):
        FlatButton(
            trn_hdr,
            text=text,
            bg=c["input_bg"],
            fg=fg,
            font=(c["font_family"], 8),
            padx=7,
            pady=3,
            command=cmd,
        ).pack(side=tk.RIGHT, padx=(4, 0))

    trn_body = tk.Frame(trainer_card, bg=c["card_bg"], padx=8, pady=6)
    trn_body.pack(fill=tk.X)

    FlatButton(
        trn_body,
        text="⬇️ 一键安装 / 同步引擎",
        bg=c["accent_blue"],
        fg="#11111b",
        font=(c["font_family"], 8, "bold"),
        padx=10,
        pady=5,
        command=app.download_or_clone_trainer,
    ).pack(side=tk.RIGHT, padx=(8, 0))

    trn_stat_lbl = tk.Label(
        trn_body,
        textvariable=app.var_trainer_status,
        bg=c["card_bg"],
        fg=c["accent_green"],
        font=(c["font_family"], 8),
        anchor="w",
        justify=tk.LEFT,
        wraplength=400,
    )
    trn_stat_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)
    scroll.register_wrap_label(trn_stat_lbl)

    return scroll
