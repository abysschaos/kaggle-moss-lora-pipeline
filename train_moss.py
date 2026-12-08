import os
import sys
import re
import glob
import shutil
import zipfile
import subprocess
import time
import json
import pprint
import argparse
import threading
from pathlib import Path

SCRIPT_START_MONOTONIC = time.monotonic()


def _load_app_version() -> str:
    """读取项目根目录 VERSION 单一版本信源，缺失时安全回退默认版本号。"""
    ver_file = Path(__file__).resolve().parent / "VERSION"
    try:
        ver = ver_file.read_text(encoding="utf-8").strip()
        if ver:
            return ver
    except Exception:
        pass
    return "1.10.7"


def _normalize_hf_dataset_repo(raw: str) -> str:
    """将完整 Hugging Face 数据集链接或含后缀字符串规范化为 owner/repo 标识。"""
    text = (raw or "").strip()
    if not text:
        return ""
    text = re.sub(r"^https?://huggingface\.co/datasets/", "", text, flags=re.IGNORECASE).strip("/")
    for sep in ("/tree/", "/blob/", "/resolve/"):
        if sep in text:
            text = text.split(sep, 1)[0]
    parts = [p for p in text.split("/") if p]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    return text


def _run_curl_download(curl_args: list, dest_zip: str) -> None:
    """运行 curl 下载外链文件；对不支持 --retry-all-errors 的旧版 curl 自动降级重试。"""
    if os.path.exists(dest_zip):
        try:
            os.remove(dest_zip)
        except OSError:
            pass
    base_cmd = ["curl", "-g", "-sSL", "--connect-timeout", "20", "--max-time", "600", "--retry", "3", "--retry-delay", "2"]
    res = subprocess.run([*base_cmd, "--retry-all-errors", *curl_args, "-o", dest_zip], capture_output=True, text=True)
    if res.returncode == 2:
        res = subprocess.run([*base_cmd, *curl_args, "-o", dest_zip], capture_output=True, text=True)
    if res.returncode != 0 and res.stderr:
        print(f" [External URL] curl stderr ({res.returncode}): {res.stderr.strip()[:200]}", flush=True)


def _download_dataset_archive(raw_url_spec: str, dest_zip: str) -> str:
    """
    下载外链数据集 ZIP 归档；支持以 '|' 分隔的多镜像容灾，并自动适配 temp.sh / filebin.net / tmpfiles.org 与通用直链。
    返回实际下载成功的镜像 URL；全部失败时抛出 RuntimeError。
    """
    raw_candidates = [u.strip() for u in str(raw_url_spec or "").split("|") if u.strip()]
    if not raw_candidates:
        raise ValueError("Empty --dataset_url specification.")

    candidates = [u for u in raw_candidates if not re.match(r"^https?://(?:www\.)?x0\.at(?:/|$)", u, re.IGNORECASE)]
    if len(candidates) < len(raw_candidates):
        print("Warning: Skipping x0.at mirror(s) to prevent Kaggle container backend cancellation.", flush=True)
    if not candidates:
        raise RuntimeError(
            "All external dataset URLs point to x0.at, which triggers Kaggle container cancellation. "
            "Please re-upload via safe mirrors, HF, or R2."
        )

    Path(dest_zip).parent.mkdir(parents=True, exist_ok=True)
    errors = []

    for idx, url in enumerate(candidates, start=1):
        print(f"\n>>> Fetching dataset archive from external URL [{idx}/{len(candidates)}]: {url} ...", flush=True)
        low = url.lower()
        attempts = []
        if "temp.sh/" in low:
            attempts = [
                ("temp.sh POST", ["-X", "POST", url]),
                ("temp.sh GET", [url]),
            ]
        elif "filebin.net/" in low:
            attempts = [("filebin cookie GET", ["-b", "verified=2024-05-24", url])]
        elif "tmpfiles.org/" in low:
            dl_url = url
            if "/dl/" not in low:
                page_res = subprocess.run(
                    ["curl", "-sSL", "--connect-timeout", "20", "--max-time", "60", "--retry", "3", url],
                    capture_output=True,
                    text=True,
                    errors="ignore",
                )
                m = re.search(r'href=["\'](https?://tmpfiles\.org/dl/[^"\']+)["\']', page_res.stdout or "", re.IGNORECASE)
                if m:
                    dl_url = m.group(1)
                else:
                    dl_url = re.sub(r"(https?://tmpfiles\.org)/", r"\1/dl/", url, count=1, flags=re.IGNORECASE)
            attempts = [("tmpfiles GET", [dl_url])]
        else:
            attempts = [("direct GET", [url])]

        for mode_label, c_args in attempts:
            try:
                _run_curl_download(c_args, dest_zip)
                if os.path.exists(dest_zip) and os.path.getsize(dest_zip) > 256 and zipfile.is_zipfile(dest_zip):
                    mb = os.path.getsize(dest_zip) / (1024**2)
                    print(f"Downloaded valid ZIP archive via {mode_label}: {dest_zip} ({mb:.2f} MB)", flush=True)
                    return url
                size_b = os.path.getsize(dest_zip) if os.path.exists(dest_zip) else 0
                head_preview = ""
                if os.path.exists(dest_zip):
                    with open(dest_zip, "rb") as hf:
                        head_preview = repr(hf.read(120))
                errors.append(f"{url} ({mode_label}): invalid ZIP (size={size_b}, head={head_preview})")
            except Exception as exc:
                errors.append(f"{url} ({mode_label}): {exc}")

        if os.path.exists(dest_zip):
            try:
                os.remove(dest_zip)
            except OSError:
                pass
        print(f"Warning: mirror {url} did not return a valid ZIP archive, trying next fallback if any...", flush=True)

    raise RuntimeError("All external dataset URL mirrors failed:\n - " + "\n - ".join(errors))


def _start_max_runtime_guard(max_minutes: int, pause_file_path: str, start_monotonic: float):
    """当 max_minutes > 0 时启动后台计时器，超时后写入暂停文件触发优雅存盘打包退出。"""
    stop_evt = threading.Event()
    state = {"triggered": False}
    if int(max_minutes) <= 0:
        return stop_evt, state

    deadline = float(start_monotonic) + max(1, int(max_minutes)) * 60.0

    def _watcher():
        while not stop_evt.wait(15.0):
            if time.monotonic() >= deadline:
                state["triggered"] = True
                try:
                    Path(pause_file_path).parent.mkdir(parents=True, exist_ok=True)
                    Path(pause_file_path).write_text("max_run_minutes_guard\n", encoding="utf-8")
                    print(
                        f"\n[Auto-Save Guard] Reached max_run_minutes={max_minutes}m limit! "
                        f"Triggered {pause_file_path} to save latest checkpoint and archive before Kaggle timeout...",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"\n[Auto-Save Guard] Failed to write pause signal: {exc}", flush=True)
                return

    threading.Thread(target=_watcher, daemon=True).start()
    return stop_evt, state


def _env_bool(*keys: str, default: bool = False) -> bool:
    for k in keys:
        if k in os.environ and os.environ[k].strip():
            return os.environ[k].strip().lower() in ("1", "true", "yes", "on")
    return default


APP_VERSION = _load_app_version()

# 本地桌面端通过 Kaggle API 推送云端作业时注入的超参数 JSON（独立运行保持 None 不影响兼容）
CLOUD_GUI_CONFIG_JSON = None

# 0. 解析命令行与环境变量超参数 (全面对齐本地引擎，支持显存档位、分辨率、精度与 Base/Heal/SFT 变体)
parser = argparse.ArgumentParser(description="OpenMOSS MOSS-Image Cloud LoRA Training Engine (Kaggle / Colab)")
parser.add_argument("--version", action="version", version=f"%(prog)s {APP_VERSION}")
parser.add_argument("--lora_name", "--run_name", type=str, default=os.environ.get("LORA_NAME", "my_lora"), dest="lora_name",
                    help="Name of the trained LoRA (default: my_lora)")
parser.add_argument("--trigger_word", type=str, default=os.environ.get("TRIGGER_WORD", ""),
                    help="Custom trigger word to prepend to captions (default: none)")
parser.add_argument("--repeats", type=int, default=int(os.environ.get("REPEATS", "10")),
                    help="Folder repeats per image (default: 10)")
parser.add_argument("--epochs", type=int, default=int(os.environ.get("EPOCHS", "6")),
                    help="Training epochs (default: 6)")
parser.add_argument("--steps", type=int, default=int(os.environ.get("STEPS", "600")),
                    help="Total optimizer training steps (default: 600)")
parser.add_argument("--rank", type=int, default=int(os.environ.get("RANK", "32")),
                    help="LoRA Rank / Dim (default: 32)")
parser.add_argument("--alpha", type=float, default=float(os.environ.get("ALPHA", "32.0")),
                    help="LoRA Alpha scaling factor (default: 32.0)")
parser.add_argument("--algo", type=str, default=os.environ.get("ALGO", "lora"),
                    choices=["lora", "loha", "lokr", "oft", "tlora"],
                    help="Adapter algorithm: lora (default), loha, lokr, oft, or tlora")
parser.add_argument("--lokr_factor", type=int, default=int(os.environ.get("LOKR_FACTOR", "8")),
                    help="LoKr Kronecker factor (-1=auto, 4=high capacity, 8=default, 16=ultra-compact)")
parser.add_argument("--lokr_full_matrix", action="store_true",
                    default=_env_bool("LOKR_FULL_MATRIX"),
                    help="LoKr: use full second matrix factor")
parser.add_argument("--lokr_decompose_both", action="store_true",
                    default=_env_bool("LOKR_DECOMPOSE_BOTH"),
                    help="LoKr: decompose both Kronecker matrices when dimensions permit")
parser.add_argument("--train_norms", action="store_true",
                    default=_env_bool("TRAIN_NORMS"),
                    help="Also train AdaLN/RMS/LayerNorm scale weights alongside adapters")
parser.add_argument("--input_dropout", type=float, default=float(os.environ.get("INPUT_DROPOUT", "0.0")),
                    help="Adapter input dropout in [0.0, 1.0) (forced to 0.0 when --dora is enabled)")
parser.add_argument("--rank_dropout", type=float, default=float(os.environ.get("RANK_DROPOUT", "0.0")),
                    help="Adapter rank dropout in [0.0, 1.0) to prevent overfitting")
parser.add_argument("--module_dropout", type=float, default=float(os.environ.get("MODULE_DROPOUT", "0.0")),
                    help="Whole-module stochastic drop probability in [0.0, 1.0)")
parser.add_argument("--dora", action="store_true",
                    default=_env_bool("USE_DORA", "DORA"),
                    help="Enable DoRA (Weight-Decomposed Low-Rank Adaptation)")
parser.add_argument("--target_preset", type=str, default=os.environ.get("TARGET_PRESET", "attn-mlp"),
                    choices=["attn", "attn-mlp", "attn-mlp+modulation", "attn-mlp+text-refiner", "full-block", "all"],
                    help="Target transformer layers preset (default: attn-mlp)")
parser.add_argument("--loraplus_ratio", type=float, default=float(os.environ.get("LORAPLUS_RATIO", "1.0")),
                    help="LoRA+ up-projection learning rate ratio (1.0=off, 2.0~4.0 recommended for multi-concept)")
parser.add_argument("--subsets_json", type=str, default=os.environ.get("SUBSETS_JSON", ""),
                    help="Optional JSON file path or JSON array string for multi-subset training")
parser.add_argument("--lr", type=str, default=os.environ.get("LR", "1e-4"),
                    help="Learning rate (default: 1e-4)")
parser.add_argument("--optimizer", type=str, default=os.environ.get("OPTIMIZER", "adamw"),
                    choices=["adamw", "adamw16", "adamw8bit_kernel", "muon"],
                    help="Optimizer: adamw (default), adamw16, adamw8bit_kernel, or muon")
parser.add_argument("--lr_scheduler", type=str, default=os.environ.get("LR_SCHEDULER", "cosine"),
                    choices=["cosine", "constant"],
                    help="LR scheduler mode (default: cosine)")
parser.add_argument("--warmup_steps", type=int, default=int(os.environ.get("WARMUP_STEPS", "-1")),
                    help="LR warmup steps (-1=auto 5%% clamped to [5, 100]; >=0 explicit)")
parser.add_argument("--weight_decay", type=float, default=float(os.environ.get("WEIGHT_DECAY", "0.01")),
                    help="Decoupled weight decay coefficient (default: 0.01)")
parser.add_argument("--wd_rules", type=str, default=os.environ.get("WD_RULES", "moss"),
                    choices=["moss", "none", "all"],
                    help="Weight decay parameter selection rule (default: moss)")
parser.add_argument("--ema", type=str, default=os.environ.get("EMA", "0.0"),
                    help="EMA decay rate ('0.0'=off, '0.99'/'0.995', or 'power' for EDM2 Power EMA)")
parser.add_argument("--grad_acc", type=int, default=int(os.environ.get("GRAD_ACC", "1")),
                    help="Gradient accumulation steps (default: 1; 2~4 stabilizes complex outfits on <=12GB)")
parser.add_argument("--timestep", type=str, default=os.environ.get("TIMESTEP", "moss"),
                    choices=["moss", "uniform", "logit_normal", "slide"],
                    help="Timestep distribution: moss, uniform, logit_normal, or slide")
parser.add_argument("--timestep_mu", type=float, default=float(os.environ.get("TIMESTEP_MU", "-1.09")),
                    help="Mean mu (or start mu for slide) for timestep sampling")
parser.add_argument("--timestep_mu_end", type=float, default=float(os.environ.get("TIMESTEP_MU_END", "-0.15")),
                    help="Ending mu when --timestep slide is active (default: -0.15)")
parser.add_argument("--timestep_slide_window", type=float, default=float(os.environ.get("TIMESTEP_SLIDE_WINDOW", "0.0")),
                    help="Optional sliding window width in [0.0, 0.95] for --timestep slide (0.0=full range drift)")
parser.add_argument("--text_drop", type=float, default=float(os.environ.get("TEXT_DROP", "0.05")),
                    help="Empty-prompt unconditional dropout probability (default: 0.05)")
parser.add_argument("--flip", action="store_true",
                    default=_env_bool("FLIP"),
                    help="Enable random horizontal flip augmentation (caution on asymmetric outfits/text)")
parser.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "0")),
                    help="Random seed for reproducibility (default: 0)")
parser.add_argument("--save_format", type=str, default=os.environ.get("SAVE_FORMAT", "both"),
                    choices=["both", "comfy", "hf", "lycoris"],
                    help="Export adapter format: both, comfy, or hf/lycoris")
parser.add_argument("--base_precision", type=str, default=os.environ.get("BASE_PRECISION", "auto"),
                    choices=["auto", "int8", "fp8", "fp8_compute", "compute"],
                    help="Frozen backbone storage/compute precision: auto, int8, fp8, fp8_compute, compute")
parser.add_argument("--tune", type=str, default=os.environ.get("TUNE", "off"),
                    choices=["off", "table"],
                    help="Triton kernel autotuner mode: off (default) or table")
parser.add_argument("--overlong", type=str, default=os.environ.get("OVERLONG", "drop_tokens"),
                    choices=["drop_tokens", "drop"],
                    help="Overlong handling when image+text > MAX_TOKENS (default: drop_tokens keeps all text tokens and drops excess image patches)")
parser.add_argument("--vram_preset", type=str, default=os.environ.get("VRAM_PRESET", "auto"),
                    choices=["auto", "6g", "8g", "12g", "16g", "24g"],
                    help="VRAM optimization preset: auto, 6g, 8g, 12g, 16g, 24g (default: auto)")
parser.add_argument("--resolution", type=int, default=int(os.environ.get("RESOLUTION", "1024")),
                    help="Target training image resolution area, e.g. 1024, 896, 768, 512 (default: 1024)")
parser.add_argument("--variant", type=str, default=os.environ.get("MODEL_VARIANT", os.environ.get("VARIANT", "heal")),
                    choices=["heal", "base", "sft"],
                    help="Backbone model variant: heal (MOSS-Image-heal), base (MOSS-Image-Base), sft (MOSS-Image-SFT)")
parser.add_argument("--base_quant", type=str, default=os.environ.get("BASE_QUANT", "auto"),
                    choices=["auto", "int8", "full"],
                    help="Backbone weight quantization: auto (int8 for 6g/8g, full for 12g/16g), int8, full")
parser.add_argument("--precision", type=str, default=os.environ.get("PRECISION", "auto"),
                    choices=["auto", "fp16", "bf16"],
                    help="Compute precision: auto (bf16 if GPU supports, else fp16), fp16, bf16")
parser.add_argument("--text_device", type=str, default=os.environ.get("TEXT_DEVICE", "auto"),
                    choices=["auto", "cuda", "cuda-ring", "cpu"],
                    help="Device for offline text embedding extraction: auto, cuda, cuda-ring, cpu")
parser.add_argument("--vae_device", type=str, default=os.environ.get("VAE_DEVICE", "cuda"),
                    choices=["cuda", "cpu"],
                    help="Device for offline VAE latents extraction (default: cuda)")
parser.add_argument("--caption_template", type=str, default=os.environ.get("CAPTION_TEMPLATE", "auto"),
                    choices=["auto", "nl", "mix"],
                    help="Caption template: auto (mix if train.jsonl exists else nl), nl, or mix")
parser.add_argument("--caption_p_nl", type=float, default=float(os.environ.get("CAPTION_P_NL", "0.75")),
                    help="Natural language ratio in mix caption template (default: 0.75)")
parser.add_argument("--caption_variants", type=int, default=int(os.environ.get("CAPTION_VARIANTS", "4")),
                    help="Caption variants cached per image in mix workflow (default: 4)")
parser.add_argument("--int8_compute", action="store_true",
                    default=_env_bool("INT8_COMPUTE"),
                    help="Enable INT8 compute kernel on Turing+ GPUs when using INT8 backbone")
parser.add_argument("--compile_mode", type=str, default=os.environ.get("COMPILE_MODE", "off"),
                    choices=["off", "block"],
                    help="Torch compile mode: off (default) or block")
parser.add_argument("--step_release", type=str, default=os.environ.get("STEP_RELEASE", "none"),
                    help="CUDA cache release cadence: none, empty_cache, or positive step interval")
parser.add_argument("--sample_every", type=int, default=int(os.environ.get("SAMPLE_EVERY", "0")),
                    help="Generate training-time preview samples every N steps (0=off; auto-disabled on 6g/8g VRAM)")
parser.add_argument("--sample_prompt", type=str, default=os.environ.get("SAMPLE_PROMPT", ""),
                    help="Custom preview prompt used when --sample_every > 0")
parser.add_argument("--teacher_mode", type=str, default=os.environ.get("TEACHER_MODE", "none"),
                    choices=["none", "weights"],
                    help="Teacher anti-concept-drift distillation mode: none or weights (>=16GB VRAM)")
parser.add_argument("--distill_weight", type=float, default=float(os.environ.get("DISTILL_WEIGHT", "0.05")),
                    help="Weight factor for teacher distillation loss (default: 0.05)")
parser.add_argument("--resample", type=str, default=os.environ.get("RESAMPLE", "lanczos"),
                    choices=["lanczos", "nearest", "bicubic", "bilinear", "box"],
                    help="Image resize interpolation filter (use 'nearest' for pixel art / hard-edge datasets)")
parser.add_argument("--background", type=str, default=os.environ.get("BACKGROUND", "white"),
                    choices=["white", "gray", "black"],
                    help="Alpha-channel background fill color for transparent PNGs (default: white)")
parser.add_argument("--tlora_min_rank", type=int, default=int(os.environ.get("TLORA_MIN_RANK", "1")),
                    help="T-LoRA minimum active rank kept at highest noise timesteps (default: 1)")
parser.add_argument("--tlora_alpha", type=float, default=float(os.environ.get("TLORA_ALPHA", "1.0")),
                    help="T-LoRA timestep rank mask curve exponent alpha (default: 1.0)")
parser.add_argument("--gpus", type=str, default=os.environ.get("GPUS", "auto"),
                    choices=["auto", "1", "2"],
                    help="Active GPU count: auto (2 on Linux with >=2 GPUs), 1, or 2 (default: auto)")
parser.add_argument("--parallel", type=str, default=os.environ.get("PARALLEL_MODE", "auto"),
                    choices=["auto", "none", "ddp", "pipeline"],
                    help="Multi-GPU parallelism mode on Linux: auto (DDP when 2 GPUs), none, ddp, pipeline")
parser.add_argument("--max_tokens", type=int, default=int(os.environ.get("MAX_TOKENS", "0")),
                    help="Override MAX_TOKENS per GPU pack (0 = auto; Dual-T4 DDP uses 9216 for 2x1024px packing)")
parser.add_argument("--train_mode", type=str, default=os.environ.get("TRAIN_MODE", "fresh"),
                    choices=["fresh", "resume", "init_from"],
                    help="Training mode: 'fresh' (from scratch), 'resume' (continue from checkpoint), 'init_from' (continue training from an existing .safetensors LoRA)")
parser.add_argument("--resume_from", type=str, default=os.environ.get("RESUME_FROM", "latest"),
                    help="Checkpoint directory path to resume from, or 'latest'")
parser.add_argument("--init_from", type=str, default=os.environ.get("INIT_FROM", ""),
                    help="Path to an existing .safetensors LoRA file or checkpoint dir to continue training from")
parser.add_argument("--save_every", type=int, default=int(os.environ.get("SAVE_EVERY", "100")),
                    help="Save intermediate checkpoint every N steps (default: 100)")
parser.add_argument("--dataset_dir", type=str, default=os.environ.get("DATASET_DIR", ""),
                    help="Path to training dataset folder or archive")
parser.add_argument("--dataset_url", type=str, default=os.environ.get("DATASET_URL", ""),
                    help="Optional direct download URL for a dataset .zip archive if not mounted under /kaggle/input")
parser.add_argument("--hf_dataset_repo", type=str, default=os.environ.get("HF_DATASET_REPO", ""),
                    help="Optional Hugging Face Dataset repo ID (owner/repo) or URL for zero-upload cloud pull")
parser.add_argument("--hf_dataset_subdir", type=str, default=os.environ.get("HF_DATASET_SUBDIR", ""),
                    help="Optional subfolder path inside the Hugging Face Dataset repo")
parser.add_argument("--hf_dataset_revision", type=str, default=os.environ.get("HF_DATASET_REVISION", "main"),
                    help="Branch, tag, or commit revision for --hf_dataset_repo (default: main)")
parser.add_argument("--hf_token", type=str, default="",
                    help="Optional Hugging Face access token (prefer HF_TOKEN env or Kaggle Secrets)")
parser.add_argument("--max_run_minutes", type=int, default=int(os.environ.get("MAX_RUN_MINUTES", "540")),
                    help="Graceful auto-save & exit time limit in minutes before Kaggle 12h timeout (0=disable, default: 540)")
parser.add_argument("--keep_cloud_resume", action="store_true",
                    default=_env_bool("KEEP_CLOUD_RESUME"),
                    help="Preserve single latest full lossless resume checkpoint under /kaggle/working/resume_latest even after 100% completion (auto-enabled when stopped by --max_run_minutes)")
parser.add_argument("--kohakumoss_ref", type=str, default=os.environ.get("KOHAKUMOSS_REF", "main"),
                    help="Git branch/tag/commit SHA to clone for KohakuMossTrainer (default: main)")
parser.add_argument("--config_json", type=str, default=os.environ.get("CLOUD_CONFIG_JSON", ""),
                    help="Optional JSON file path or JSON object string of GUI hyperparameter overrides")
parser.add_argument("--dry_config_check", action="store_true", default=False,
                    help="Parse injected GUI/CLI config and print resolved JSON without running CUDA probes")


def _parse_json_config_source(raw_source) -> dict:
    """从 JSON 字符串、字典或 JSON 文件路径加载参数字典，无效时返回空字典。"""
    if raw_source is None:
        return {}
    if isinstance(raw_source, dict):
        return raw_source
    text = str(raw_source).strip()
    if not text:
        return {}
    if os.path.isfile(text):
        text = Path(text).read_text(encoding="utf-8")
    loaded = json.loads(text)
    if not isinstance(loaded, dict):
        raise ValueError("Cloud config JSON payload must be a JSON object.")
    return loaded


def _coerce_action_value(action, raw_val):
    """按 argparse action 定义安全转换 JSON 注入值类型，自动校验 choices 约束。"""
    if raw_val is None:
        return None, False
    if isinstance(action.default, bool) or isinstance(action, argparse._StoreTrueAction):
        if isinstance(raw_val, bool):
            val = raw_val
        elif isinstance(raw_val, (int, float)):
            val = bool(raw_val)
        else:
            val = str(raw_val).strip().lower() in ("1", "true", "yes", "on")
        return val, True
    try:
        val = action.type(raw_val) if action.type else raw_val
    except Exception:
        return None, False
    if action.choices and val not in action.choices:
        return None, False
    return val, True


def _apply_cloud_config_overrides(arg_parser: argparse.ArgumentParser) -> argparse.Namespace:
    """按 显式CLI > --config_json > 内嵌 CLOUD_GUI_CONFIG_JSON > 环境变量 合并生成运行参数。"""
    pre_args, _ = arg_parser.parse_known_args()
    merged_overrides = {}
    if CLOUD_GUI_CONFIG_JSON:
        merged_overrides.update(_parse_json_config_source(CLOUD_GUI_CONFIG_JSON))
    if getattr(pre_args, "config_json", ""):
        merged_overrides.update(_parse_json_config_source(pre_args.config_json))

    if merged_overrides:
        coerced_defaults = {}
        for act in arg_parser._actions:
            if not act.dest or act.dest in ("help", "version", "dry_config_check", "config_json"):
                continue
            if act.dest in merged_overrides:
                converted, ok = _coerce_action_value(act, merged_overrides[act.dest])
                if ok:
                    coerced_defaults[act.dest] = converted
        if coerced_defaults:
            arg_parser.set_defaults(**coerced_defaults)

    resolved, _ = arg_parser.parse_known_args()
    if getattr(resolved, "hf_dataset_repo", ""):
        resolved.hf_dataset_repo = _normalize_hf_dataset_repo(resolved.hf_dataset_repo)
    return resolved


args = _apply_cloud_config_overrides(parser)
if args.algo in ("oft", "tlora") and args.dora:
    args.dora = False
if args.dry_config_check:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    safe_dump = dict(vars(args))
    if safe_dump.get("hf_token"):
        safe_dump["hf_token"] = "***"
    if safe_dump.get("dataset_url"):
        safe_dump["dataset_url"] = re.sub(
            r"(X-Amz-Signature=)[^&|\s]+",
            r"\1***",
            str(safe_dump["dataset_url"]),
            flags=re.IGNORECASE,
        )
    print(json.dumps(safe_dump, indent=2, ensure_ascii=False))
    sys.exit(0)

print("=" * 75)
print(f">>> OpenMOSS MOSS-Image Cloud LoRA Training Engine v{APP_VERSION} <<<")
print(f">>> Target LoRA: '{args.lora_name}' | Trigger Word: '{args.trigger_word if args.trigger_word else '(None)'}' <<<")
print(f">>> Hyperparameters: Repeats={args.repeats}, Epochs={args.epochs}, Steps={args.steps} <<<")
print(f">>> Architecture: Algo={args.algo.upper()}, DoRA={'ON' if args.dora else 'OFF'}, TrainNorms={'ON' if args.train_norms else 'OFF'}, Preset={args.target_preset}, LoRA+={args.loraplus_ratio} <<<")
print(f">>> Dimensions & Optim: Rank={args.rank}, Alpha={args.alpha}, LR={args.lr}, Opt={args.optimizer.upper()} ({args.lr_scheduler}), GradAcc={max(1, int(args.grad_acc))} <<<")
print(f">>> Dynamics & Augment: Timestep={args.timestep}(mu={args.timestep_mu}), TextDrop={args.text_drop}, Flip={bool(args.flip)}, Seed={args.seed}, EMA={args.ema}, SaveFmt={args.save_format} <<<")
print(f">>> Cloud Options: Variant={args.variant}, VRAM={args.vram_preset}, Res={args.resolution}, Quant={args.base_quant}, Prec={args.precision}, GPUs={args.gpus}, Parallel={args.parallel} <<<")
print("=" * 75)

# 1. 验证 GPU 与宿主机 PyTorch / TorchVision 原生驱动
vram_gb = 16.0
sm_major, sm_minor = 0, 0
bf16_supported = False
gpu_count = 1
active_gpus = 1
effective_parallel = "none"
try:
    import torch
    import torchvision
    print(f"Python Executable: {sys.executable}")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"TorchVision Version: {torchvision.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        gpu_count = max(1, int(torch.cuda.device_count()))
        for gi in range(gpu_count):
            g_name = torch.cuda.get_device_name(gi)
            g_props = torch.cuda.get_device_properties(gi)
            print(f"GPU[{gi}]: {g_name} (sm{int(g_props.major)}{int(g_props.minor)}, {g_props.total_memory / (1024**3):.2f} GB)")
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        sm_major, sm_minor = int(props.major), int(props.minor)
        bf16_supported = (sm_major >= 8)
        print(f"Primary GPU: {gpu_name} (sm{sm_major}{sm_minor}) | Native BF16 Supported (sm>=80): {bf16_supported}")
        if (sm_major * 10 + sm_minor) < 70:
            print(
                f" [ARCHITECTURE WARNING] Detected {gpu_name} (sm{sm_major}{sm_minor} < sm70 Pascal/older)! "
                "Modern PyTorch CUDA 12.8+ wheels and KohakuMossTrainer kernels drop sm60 (P100) support. "
                "Switch Kaggle Accelerator to 'GPU T4 x2' (or T4 x1, sm75) if kernel execution fails."
            )
        if args.gpus == "auto":
            active_gpus = 2 if (sys.platform.startswith("linux") and gpu_count >= 2) else 1
        else:
            active_gpus = max(1, min(int(args.gpus), gpu_count))
        if active_gpus >= 2 and sys.platform.startswith("linux"):
            if args.parallel in ("auto", "ddp"):
                effective_parallel = "ddp"
            elif args.parallel == "pipeline":
                effective_parallel = "pipeline"
            else:
                effective_parallel = "none"
                active_gpus = 1
        else:
            effective_parallel = "none"
            active_gpus = 1
        # KohakuMossTrainer 强制要求全部参与训练的 GPU 原生具备 sm >= 80 (Ampere+) 才允许 BF16
        bf16_supported = all(int(torch.cuda.get_device_properties(i).major) >= 8 for i in range(active_gpus))
        print(f" [Multi-GPU] Detected={gpu_count} GPU(s) | Active={active_gpus} | Parallel={effective_parallel.upper()} | Cluster Native BF16={bf16_supported}")
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]], device="cuda")
        scores = torch.tensor([0.9], device="cuda")
        _ = torchvision.ops.nms(boxes, scores, 0.5)
        print("TorchVision C++ NMS operator check: PASSED!")
    else:
        print("CRITICAL: CUDA is not available. Exiting...")
        sys.exit(1)
except Exception as e:
    print("Error probing GPU / PyTorch / TorchVision:", e)
    sys.exit(1)

# 1.5 动态解析显存档位、计算精度、量化格式与文本提取设备
selected_preset = args.vram_preset.lower()
if selected_preset == "auto":
    if vram_gb <= 7.0:
        effective_preset = "6g"
    elif vram_gb <= 10.0:
        effective_preset = "8g"
    elif vram_gb <= 14.0:
        effective_preset = "12g"
    elif vram_gb <= 20.0:
        effective_preset = "16g"
    else:
        effective_preset = "24g"
    vram_note = f"(Auto-detected {vram_gb:.1f} GB VRAM -> selected '{effective_preset}')"
else:
    effective_preset = selected_preset
    vram_note = f"(Manually specified: '{effective_preset}')"

if effective_preset == "6g":
    recipe_import = 'use_config("../moss/_base/base_lora.py")\nuse_config("../moss/vram/vram_6g.py")'
    max_tokens_val = 4352
    base_profile_name = "ckpt-ring2-actoff-optcpu-gradoff"
    print(f" [VRAM Preset] Applied 6G Profile (extreme ~4.4GB VRAM): {vram_note}")
elif effective_preset == "8g":
    recipe_import = 'use_config("../moss/_base/base_lora.py")\nuse_config("../moss/vram/vram_8g.py")'
    max_tokens_val = 4352
    base_profile_name = "minimal"
    print(f" [VRAM Preset] Applied 8G Profile (~5.5GB VRAM): {vram_note}")
elif effective_preset == "12g":
    recipe_import = 'use_config("../moss/_base/base_lora.py")\nuse_config("../moss/vram/vram_12g.py")'
    max_tokens_val = 6144
    base_profile_name = "ckpt-ring4-actoff-optstream-gradoff"
    print(f" [VRAM Preset] Applied 12G Profile (~8.5GB VRAM, MAX_TOKENS=6144): {vram_note}")
elif effective_preset == "16g":
    recipe_import = 'use_config("../moss/_base/base_lora.py")\nuse_config("../moss/vram/vram_16g.py")'
    max_tokens_val = 8192
    base_profile_name = "low"
    print(f" [VRAM Preset] Applied 16G Profile (MAX_TOKENS=8192, MEMORY_PROFILE=low): {vram_note}")
else:
    recipe_import = 'use_config("../moss/_base/base_lora.py")\nuse_config("../moss/vram/vram_24g.py")'
    max_tokens_val = 12288
    base_profile_name = "balanced"
    print(f" [VRAM Preset] Applied 24G Profile (MAX_TOKENS=12288, MEMORY_PROFILE=balanced): {vram_note}")

if args.precision == "auto":
    effective_precision = "bf16" if bf16_supported else "fp16"
    prec_note = f"(Auto-detected BF16={bf16_supported} -> '{effective_precision}')"
else:
    effective_precision = args.precision.lower()
    if effective_precision == "bf16" and not bf16_supported:
        print(" [Warning] Requested BF16 on a GPU without native BF16 support (e.g. T4/P100). Falling back to FP16.")
        effective_precision = "fp16"
    prec_note = f"(User specified -> '{effective_precision}')"
print(f" [Precision] Compute Precision: {effective_precision.upper()} {prec_note}")

if args.base_quant == "auto":
    use_int8_backbone = (effective_preset in ("6g", "8g")) or (effective_parallel == "ddp")
else:
    use_int8_backbone = (args.base_quant == "int8")

def _resolve_ddp_16g_profile(teacher_mode: str, sample_every: int) -> tuple:
    """在 Dual-T4 16GB DDP 模式下协调 Teacher 蒸馏与步内预览，防止与 Student ckpt-resident 双重驻留导致 OOM。"""
    t_mode = str(teacher_mode or "none").strip().lower()
    s_every = max(0, int(sample_every or 0))
    if t_mode == "weights":
        return "low", 6144, (
            " [Dual-GPU DDP + Teacher Guard] 2x T4 16GB with TEACHER='weights' downgraded Student profile "
            "to MEMORY_PROFILE='low', MAX_TOKENS=6144 to prevent OOM."
        )
    if s_every > 0:
        return "low", 8192, (
            " [Dual-GPU DDP + Preview Guard] 2x T4 16GB with SAMPLE_EVERY>0 downgraded Student profile "
            "to MEMORY_PROFILE='low', MAX_TOKENS=8192."
        )
    return "ckpt-resident", 9216, (
        " [Dual-GPU DDP] 2x T4 16GB: Enabled int8 backbone resident mode "
        "(MEMORY_PROFILE='ckpt-resident', MAX_TOKENS=9216 -> 2x 1024px/GPU = 4 imgs/step)."
    )


parallel_cfg_str = ""
if effective_parallel == "ddp":
    if effective_preset == "16g" and use_int8_backbone:
        base_profile_name, max_tokens_val, _ddp_msg = _resolve_ddp_16g_profile(
            getattr(args, "teacher_mode", "none"),
            getattr(args, "sample_every", 0),
        )
        print(_ddp_msg)
    parallel_cfg_str = (
        'PARALLEL = "ddp"\n'
        'DEVICES = (0, 1)\n'
        'DIST_BACKEND = "auto"\n'
        'DDP_REDUCE_DTYPE = "fp32"\n'
        'DDP_BUCKET_MB = 25\n'
        'DATA_BALANCE = True'
    )
elif effective_parallel == "pipeline":
    use_int8_backbone = False
    args.base_precision = "compute"
    base_profile_name = "ckpt-resident"
    recipe_import += '\nuse_config("../moss/parallel/parallel_pipeline.py")'
    parallel_cfg_str = 'DEVICES = (0, 1)'
    print(" [Dual-GPU Pipeline] Enabled 1F1B stage split across GPU(0, 1) with full-precision resident weights.")

if args.optimizer != "adamw" and base_profile_name not in ("ckpt-resident", "balanced"):
    _opt_remap = {
        "6g": "ckpt-ring2-actoff",
        "8g": "ckpt-ring2-actoff",
        "12g": "ckpt-ring4-actoff",
        "16g": "ckpt-ring8-actoff",
        "24g": "balanced",
    }
    resolved_profile_name = _opt_remap.get(effective_preset, "ckpt-ring4-actoff")
    print(f" [Optimizer Guard] OPTIMIZER='{args.optimizer}' requires optim_state='gpu' & fused_step=False; remapped MEMORY_PROFILE '{base_profile_name}' -> '{resolved_profile_name}'.")
else:
    resolved_profile_name = base_profile_name
memory_profile_str = f'MEMORY_PROFILE = "{resolved_profile_name}"'

if int(args.max_tokens) > 0:
    max_tokens_val = int(args.max_tokens)
    print(f" [Token Packing Override] MAX_TOKENS={max_tokens_val}")

if args.text_device == "auto":
    if vram_gb <= 10.0 or effective_preset in ("6g", "8g"):
        effective_text_device = "cpu"
    elif vram_gb <= 20.0:
        effective_text_device = "cuda-ring"
    else:
        effective_text_device = "cuda"
else:
    effective_text_device = args.text_device.lower()
    if (vram_gb < 10.0 or effective_preset in ("6g", "8g")) and effective_text_device in ("cuda", "cuda-ring"):
        print(f" [TE Guard] Low VRAM ({effective_preset}) forces text_device '{effective_text_device}' -> 'cpu'.")
        effective_text_device = "cpu"
print(f" [Devices] Text Encoder: {effective_text_device.upper()} | VAE: {args.vae_device.upper()}")
print(f" [Resolution] Target Area: {args.resolution}x{args.resolution} ({args.resolution * args.resolution} px) | MAX_TOKENS={max_tokens_val}")

# 2. 鉴权与环境变量设置
HF_TOKEN = os.environ.get("HF_TOKEN", "")
if not HF_TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        pass
if not HF_TOKEN and getattr(args, "hf_token", "") and str(args.hf_token).strip():
    HF_TOKEN = str(args.hf_token).strip()
if not HF_TOKEN:
    HF_TOKEN = None  # 允许匿名访问公开模型与数据集，或通过 Secret/环境变量注入自定义 Token
if HF_TOKEN:
    os.environ["HF_TOKEN"] = str(HF_TOKEN)
    os.environ["HUGGING_FACE_HUB_TOKEN"] = str(HF_TOKEN)
os.environ["HF_HOME"] = "/tmp/huggingface"
os.environ["TORCH_EXTENSIONS_DIR"] = "/tmp/torch_extensions"
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"

os.makedirs("/tmp/huggingface", exist_ok=True)
os.makedirs("/tmp/models/diffusion_models", exist_ok=True)
os.makedirs("/tmp/models/text_encoders", exist_ok=True)
os.makedirs("/tmp/models/vae", exist_ok=True)

# 前置安装外围高速传输与训练工具（启用 hf_xet 高速并发下载通道）
print("\n>>> Installing auxiliary utilities (huggingface_hub, safetensors, bitsandbytes)...")
subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "huggingface_hub", "safetensors", "bitsandbytes", "ftfy"
], check=True)

workspace_data_root = "/tmp/workspace_dataset"
os.makedirs(workspace_data_root, exist_ok=True)
valid_img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
trigger_clean = args.trigger_word.strip() if args.trigger_word else ""
cloud_subsets_summary = []
staged_audit_dirs = []


def _probe_image_dims(img_path: str):
    """轻量读取图片尺寸（优先 PIL，失败时优雅返回 None 不中断云端流程）。"""
    try:
        from PIL import Image

        with Image.open(img_path) as im:
            return im.size
    except Exception:
        return None


def _audit_cloud_dataset_folders(folder_paths: list, max_tokens: int, resolution: int) -> dict:
    """对齐本地版 v1.5.3 规则的云端训练前非阻断图集健康体检。"""
    target_area = max(256, int(resolution)) * max(256, int(resolution))
    est_img_tokens = max(1, target_area // 256)
    avail_txt_tokens = max(32, int(max_tokens) - est_img_tokens)

    stats = {
        "total_images": 0,
        "missing_or_empty_txt": 0,
        "low_res": 0,
        "extreme_aspect": 0,
        "overlong_txt": 0,
        "suspected_tag_soup": 0,
    }
    for folder in folder_paths:
        if not folder or not os.path.isdir(folder):
            continue
        jsonl_caps = {}
        jsonl_p = os.path.join(folder, "train.jsonl")
        if os.path.isfile(jsonl_p):
            with open(jsonl_p, "r", encoding="utf-8", errors="ignore") as jf:
                for raw_l in jf:
                    l_str = raw_l.strip()
                    if not l_str:
                        continue
                    try:
                        rec = json.loads(l_str)
                    except Exception:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    fn = ""
                    for ik in ("image", "file", "path", "file_name"):
                        if rec.get(ik):
                            fn = os.path.basename(str(rec[ik]).replace("\\", "/"))
                            break
                    cap_txt = str(rec.get("caption") or rec.get("caption_nl") or rec.get("text") or "").strip()
                    if fn and cap_txt:
                        jsonl_caps.setdefault(fn, []).append(cap_txt)
        for fname in sorted(os.listdir(folder)):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in valid_img_exts:
                continue
            stats["total_images"] += 1
            img_p = os.path.join(folder, fname)
            dims = _probe_image_dims(img_p)
            if dims and dims[0] > 0 and dims[1] > 0:
                w, h = dims
                if min(w, h) < 512 or (w * h) < (768 * 768):
                    stats["low_res"] += 1
                if max(w / h, h / w) > 3.0:
                    stats["extreme_aspect"] += 1

            txt_p = os.path.join(folder, os.path.splitext(fname)[0] + ".txt")
            cap = ""
            if os.path.isfile(txt_p):
                with open(txt_p, "r", encoding="utf-8", errors="ignore") as tf:
                    cap = tf.read().strip()
            if not cap and fname in jsonl_caps:
                cap = max(jsonl_caps[fname], key=len)
            if not cap:
                stats["missing_or_empty_txt"] += 1
                continue
            est_txt = int(len(cap) / 3.5) + 12
            if est_txt > avail_txt_tokens:
                stats["overlong_txt"] += 1
            if cap.count(",") >= 8 and cap.count(".") == 0:
                parts = [p.strip() for p in cap.split(",") if p.strip()]
                avg_w = (sum(len(p.split()) for p in parts) / len(parts)) if parts else 0.0
                if avg_w <= 3.8:
                    stats["suspected_tag_soup"] += 1

    print(
        f" [Cloud Dataset Audit] Imgs={stats['total_images']} | Missing/EmptyTxt={stats['missing_or_empty_txt']} | "
        f"LowRes(<768^2 or <512px)={stats['low_res']} | Aspect(>3:1)={stats['extreme_aspect']} | "
        f"OverlongTxt={stats['overlong_txt']} | TagSoup={stats['suspected_tag_soup']}"
    )
    return stats


# 3. 智能发现与准备数据集 (支持 Hugging Face 云端直拉、多子集配比、/kaggle/input/ 挂载与 ZIP 解压)
dataset_source_desc = "kaggle_input"
if args.dataset_url and args.dataset_url.strip():
    dataset_source_desc = f"url:{args.dataset_url.strip()[:120]}"

hf_repo_arg = _normalize_hf_dataset_repo(getattr(args, "hf_dataset_repo", ""))
if hf_repo_arg:
    from huggingface_hub import snapshot_download

    hf_subdir_arg = str(getattr(args, "hf_dataset_subdir", "") or "").strip().strip("/")
    hf_rev_arg = str(getattr(args, "hf_dataset_revision", "") or "").strip() or "main"
    hf_dl_dir = "/tmp/hf_dataset"
    shutil.rmtree(hf_dl_dir, ignore_errors=True)
    os.makedirs(hf_dl_dir, exist_ok=True)
    print(f"\n>>> Pulling dataset directly from Hugging Face Hub: {hf_repo_arg} (rev={hf_rev_arg}, subdir='{hf_subdir_arg or '/'}')...")
    dl_kwargs = {
        "repo_id": hf_repo_arg,
        "repo_type": "dataset",
        "revision": hf_rev_arg,
        "local_dir": hf_dl_dir,
        "max_workers": 8,
    }
    if HF_TOKEN:
        dl_kwargs["token"] = HF_TOKEN
    if hf_subdir_arg:
        dl_kwargs["allow_patterns"] = [f"{hf_subdir_arg}/**"]
    def _hf_snapshot_download_with_xet_fallback(kwargs: dict, max_retries: int = 4) -> str:
        import json as _json
        import time as _time

        use_no_xet = False
        last_err = None
        for attempt in range(1, max_retries + 1):
            try:
                if not use_no_xet and attempt == 1:
                    return snapshot_download(**kwargs)

                fallback_env = os.environ.copy()
                fallback_env["HF_HUB_DISABLE_XET"] = "1"
                fallback_env.pop("HF_XET_HIGH_PERFORMANCE", None)
                sub_kwargs = dict(kwargs)
                tok = sub_kwargs.pop("token", None)
                if tok:
                    fallback_env["HF_TOKEN"] = str(tok)
                    fallback_env["HUGGING_FACE_HUB_TOKEN"] = str(tok)

                py_code = (
                    "import json, os, sys\n"
                    "os.environ['HF_HUB_DISABLE_XET'] = '1'\n"
                    "os.environ.pop('HF_XET_HIGH_PERFORMANCE', None)\n"
                    "from huggingface_hub import snapshot_download\n"
                    "kw = json.loads(sys.argv[1])\n"
                    "tok = os.environ.get('HF_TOKEN') or None\n"
                    "if tok:\n"
                    "    kw['token'] = tok\n"
                    "p = snapshot_download(**kw)\n"
                    "print('DOWNLOADED_PATH=' + str(p), flush=True)\n"
                )
                res = subprocess.run(
                    [sys.executable, "-c", py_code, _json.dumps(sub_kwargs)],
                    env=fallback_env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                if res.returncode == 0:
                    for line in reversed((res.stdout or "").splitlines()):
                        if line.startswith("DOWNLOADED_PATH="):
                            return line.split("=", 1)[1].strip()
                    return str(kwargs.get("local_dir") or "")
                err_tail = (res.stderr or res.stdout or "").strip().splitlines()[-12:]
                raise RuntimeError("\n".join(err_tail) or f"Subprocess exited with code {res.returncode}")
            except Exception as exc:
                last_err = exc
                err_msg = str(exc).lower()
                is_xet_or_429 = any(
                    k in err_msg
                    for k in ("429", "too many requests", "cas client error", "xet", "reconstruction")
                )
                if is_xet_or_429 or attempt >= 1:
                    use_no_xet = True
                if attempt >= max_retries:
                    break
                wait_s = 5 * attempt
                print(
                    f" [HF Dataset Warning] Attempt {attempt}/{max_retries} failed "
                    f"({type(exc).__name__}); retrying in {wait_s}s via HF_HUB_DISABLE_XET=1...",
                    flush=True,
                )
                _time.sleep(wait_s)
        raise last_err

    _hf_snapshot_download_with_xet_fallback(dl_kwargs)

    hf_root = os.path.join(hf_dl_dir, hf_subdir_arg) if (hf_subdir_arg and os.path.isdir(os.path.join(hf_dl_dir, hf_subdir_arg))) else hf_dl_dir
    dataset_source_desc = f"hf:{hf_repo_arg}" + (f"/{hf_subdir_arg}" if hf_subdir_arg else "")

    if not (args.subsets_json and args.subsets_json.strip()):
        hf_manifests = sorted(
            glob.glob(os.path.join(hf_root, "**", "subsets_cloud.json"), recursive=True),
            key=lambda p: (p.count(os.sep), len(p)),
        )
        if hf_manifests:
            args.subsets_json = hf_manifests[0]
            print(f"Auto-detected HF multi-subset manifest: {args.subsets_json}")

    if not (args.subsets_json and args.subsets_json.strip()) and not (args.dataset_dir and args.dataset_dir.strip()):
        hf_candidates = []
        for root_p, _dirs, files in os.walk(hf_root):
            imgs = [f for f in files if os.path.splitext(f)[1].lower() in valid_img_exts]
            if imgs:
                hf_candidates.append((root_p, len(imgs)))
        if hf_candidates:
            hf_candidates.sort(key=lambda x: x[1], reverse=True)
            args.dataset_dir = hf_candidates[0][0]
            print(f"Auto-selected HF dataset folder ({hf_candidates[0][1]} images): {args.dataset_dir}")

url_arg = str(getattr(args, "dataset_url", "") or "").strip()
if not hf_repo_arg and url_arg:
    ext_zip = "/tmp/external_dataset.zip"
    used_url = _download_dataset_archive(url_arg, ext_zip)
    url_dl_dir = "/tmp/url_dataset"
    shutil.rmtree(url_dl_dir, ignore_errors=True)
    os.makedirs(url_dl_dir, exist_ok=True)
    print(f"Unpacking external dataset archive -> {url_dl_dir}...")
    with zipfile.ZipFile(ext_zip, "r") as zf:
        zf.extractall(url_dl_dir)
    try:
        os.remove(ext_zip)
    except OSError:
        pass
    dataset_source_desc = f"url:{used_url[:120]}"

    if not (args.subsets_json and args.subsets_json.strip()):
        url_manifests = sorted(
            glob.glob(os.path.join(url_dl_dir, "**", "subsets_cloud.json"), recursive=True),
            key=lambda p: (p.count(os.sep), len(p)),
        )
        if url_manifests:
            args.subsets_json = url_manifests[0]
            print(f"Auto-detected external multi-subset manifest: {args.subsets_json}")

    if not (args.subsets_json and args.subsets_json.strip()) and not (args.dataset_dir and args.dataset_dir.strip()):
        url_candidates = []
        for root_p, _dirs, files in os.walk(url_dl_dir):
            imgs = [f for f in files if os.path.splitext(f)[1].lower() in valid_img_exts]
            if imgs:
                url_candidates.append((root_p, len(imgs)))
        if url_candidates:
            url_candidates.sort(key=lambda x: x[1], reverse=True)
            args.dataset_dir = url_candidates[0][0]
            print(f"Auto-selected external dataset folder ({url_candidates[0][1]} images): {args.dataset_dir}")

subsets_base_dir = None
if not (args.subsets_json and args.subsets_json.strip()) and os.path.exists("/kaggle/input"):
    found_manifests = sorted(
        glob.glob("/kaggle/input/**/subsets_cloud.json", recursive=True),
        key=lambda p: (p.count(os.sep), len(p)),
    )
    if found_manifests:
        args.subsets_json = found_manifests[0]
        print(f"Auto-detected Kaggle multi-subset manifest: {args.subsets_json}")

parsed_cloud_subsets = []
if args.subsets_json and args.subsets_json.strip():
    raw_sub = args.subsets_json.strip()
    if os.path.isfile(raw_sub):
        subsets_base_dir = os.path.dirname(os.path.abspath(raw_sub))
        parsed_cloud_subsets = json.loads(Path(raw_sub).read_text(encoding="utf-8"))
    else:
        parsed_cloud_subsets = json.loads(raw_sub)

def _cloud_has_trigger_prefix(caption: str, trigger: str) -> bool:
    t = str(trigger or "").strip()
    if not t:
        return True
    c = str(caption or "").strip()
    if not c:
        return False
    return bool(re.match(rf"^{re.escape(t)}(?:[\s,.;:!?]|$)", c, flags=re.IGNORECASE))


def _cloud_inject_trigger_text(text: str, trigger: str) -> str:
    t = str(trigger or "").strip()
    c = str(text or "").strip()
    if not t:
        return c
    if _cloud_has_trigger_prefix(c, t):
        return c
    return f"{t}, {c}" if c else t


def _cloud_sync_jsonl(src_jsonl: str, dst_jsonl: str, valid_img_names: set, trigger: str) -> int:
    if not src_jsonl or not os.path.isfile(src_jsonl):
        return 0
    lines_out = []
    with open(src_jsonl, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue
            img_key = None
            for k in ("image", "file", "path", "file_name"):
                if k in rec and str(rec[k] or "").strip():
                    img_key = k
                    break
            if not img_key:
                continue
            img_name = os.path.basename(str(rec[img_key]).replace("\\", "/"))
            if img_name not in valid_img_names:
                continue
            rec[img_key] = img_name
            if trigger:
                for cap_k in ("caption", "caption_nl", "text", "short"):
                    if cap_k in rec and isinstance(rec[cap_k], str) and rec[cap_k].strip():
                        rec[cap_k] = _cloud_inject_trigger_text(rec[cap_k], trigger)
                if "tags" in rec:
                    if isinstance(rec["tags"], list):
                        cleaned_tags = [str(x).strip() for x in rec["tags"] if str(x).strip()]
                        if not cleaned_tags or cleaned_tags[0].lower() != trigger.lower():
                            rec["tags"] = [trigger, *cleaned_tags]
                    elif isinstance(rec["tags"], str):
                        rec["tags"] = _cloud_inject_trigger_text(rec["tags"], trigger)
            lines_out.append(json.dumps(rec, ensure_ascii=False))
    if lines_out:
        with open(dst_jsonl, "w", encoding="utf-8") as out_f:
            out_f.write("\n".join(lines_out) + "\n")
    return len(lines_out)


if parsed_cloud_subsets:
    print(f"\n>>> Preparing Multi-Subset Kohya dataset ({len(parsed_cloud_subsets)} subsets) in /tmp/workspace_dataset...")
    active_folders = set()
    total_exp = 0
    for idx, item in enumerate(parsed_cloud_subsets, start=1):
        if not isinstance(item, dict) or item.get("enabled", True) is False:
            continue
        s_dir = str(item.get("path", "")).strip()
        if s_dir and not os.path.isdir(s_dir) and subsets_base_dir:
            rel_cand = os.path.normpath(os.path.join(subsets_base_dir, s_dir))
            if os.path.isdir(rel_cand):
                s_dir = rel_cand
        if not s_dir or not os.path.isdir(s_dir):
            raise FileNotFoundError(f"Cloud subset #{idx} directory not found: {s_dir}")
        s_rep = max(1, int(item.get("repeats", 1)))
        try:
            s_lw = round(max(0.05, min(5.0, float(item.get("loss_weight", 1.0) or 1.0))), 3)
        except Exception:
            s_lw = 1.0
        s_name_raw = str(item.get("name") or os.path.basename(s_dir.rstrip("/\\")))
        s_name = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", s_name_raw).strip("_") or f"subset_{idx}"
        folder_name = f"{s_rep}_{s_name}"
        dup_n = 2
        while folder_name in active_folders:
            folder_name = f"{s_rep}_{s_name}_{dup_n}"
            dup_n += 1
        active_folders.add(folder_name)
        dst_sub = os.path.join(workspace_data_root, folder_name)
        os.makedirs(dst_sub, exist_ok=True)
        staged_audit_dirs.append(dst_sub)
        s_trig = str(item.get("trigger", "") or "").strip()

        src_imgs = [f for f in os.listdir(s_dir) if os.path.splitext(f)[1].lower() in valid_img_exts]
        if not src_imgs:
            raise RuntimeError(f"No images found in cloud subset '{s_name}' ({s_dir})")
        for f in src_imgs:
            shutil.copy2(os.path.join(s_dir, f), os.path.join(dst_sub, f))
            base_name = os.path.splitext(f)[0]
            src_txt = os.path.join(s_dir, base_name + ".txt")
            cap = ""
            if os.path.exists(src_txt):
                with open(src_txt, "r", encoding="utf-8", errors="ignore") as tf:
                    cap = tf.read().strip()
            if s_trig:
                cap = _cloud_inject_trigger_text(cap, s_trig)
            with open(os.path.join(dst_sub, base_name + ".txt"), "w", encoding="utf-8") as tf:
                tf.write(cap)
        _cloud_sync_jsonl(os.path.join(s_dir, "train.jsonl"), os.path.join(dst_sub, "train.jsonl"), set(src_imgs), s_trig)
        exp = len(src_imgs) * s_rep
        total_exp += exp
        cloud_subsets_summary.append({
            "name": s_name_raw, "folder": folder_name, "images": len(src_imgs),
            "repeats": s_rep, "loss_weight": s_lw, "epoch_exposures": exp, "trigger": s_trig or "(None)"
        })

    for sub_name in os.listdir(workspace_data_root):
        sub_path = os.path.join(workspace_data_root, sub_name)
        if os.path.isdir(sub_path) and sub_name != "cache" and sub_name not in active_folders:
            shutil.rmtree(sub_path, ignore_errors=True)
    for s in cloud_subsets_summary:
        pct = (s["epoch_exposures"] / total_exp * 100.0) if total_exp > 0 else 0.0
        s["share_percent"] = round(pct, 1)
        print(f" - [{s['folder']}] {s['images']} imgs x {s['repeats']} repeats = {s['epoch_exposures']} exp/epoch ({pct:.1f}%) | Trigger: {s['trigger']}")
else:
    target_data_dir = os.path.join(workspace_data_root, f"{args.repeats}_{args.lora_name}")
    os.makedirs(target_data_dir, exist_ok=True)
    print("\n>>> Preparing Kohya structured dataset in /tmp/workspace_dataset...")
    source_dir = None
    if args.dataset_dir and os.path.exists(args.dataset_dir):
        print(f"Using explicitly specified dataset path: {args.dataset_dir}")
        source_dir = args.dataset_dir
    elif os.path.exists("/kaggle/input"):
        candidate_dirs = []
        for root, dirs, files in os.walk("/kaggle/input"):
            imgs = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp'))]
            if imgs:
                candidate_dirs.append((root, len(imgs)))
        if candidate_dirs:
            candidate_dirs.sort(key=lambda x: x[1], reverse=True)
            source_dir = candidate_dirs[0][0]
            print(f"Auto-detected Kaggle mounted dataset directory ({candidate_dirs[0][1]} images): {source_dir}")

    # 清理 workspace_data_root 下的历史陈旧数据集子目录，防止多任务残留污染
    for sub_name in os.listdir(workspace_data_root):
        sub_path = os.path.join(workspace_data_root, sub_name)
        if os.path.isdir(sub_path) and sub_name != "cache" and sub_name != os.path.basename(target_data_dir):
            shutil.rmtree(sub_path, ignore_errors=True)
            print(f" [Cleanup] Removed obsolete dataset folder: {sub_name}")

    if source_dir and os.path.isdir(source_dir):
        print(f"Ingesting training data from {source_dir} -> {target_data_dir}...")
        src_imgs = [f for f in os.listdir(source_dir) if os.path.splitext(f)[1].lower() in valid_img_exts]
        valid_img_names = set(src_imgs)
        valid_txt_names = {os.path.splitext(f)[0] + ".txt" for f in src_imgs}
        src_jsonl_p = os.path.join(source_dir, "train.jsonl")
        keep_extra = {"train.jsonl"} if os.path.isfile(src_jsonl_p) else set()

        orphan_purged = 0
        for existing in os.listdir(target_data_dir):
            existing_path = os.path.join(target_data_dir, existing)
            if os.path.isfile(existing_path) and existing not in valid_img_names and existing not in valid_txt_names and existing not in keep_extra:
                try:
                    os.remove(existing_path)
                    orphan_purged += 1
                except Exception:
                    pass
        if orphan_purged > 0:
            cache_dir = os.path.join(workspace_data_root, "cache")
            if os.path.exists(cache_dir):
                shutil.rmtree(cache_dir, ignore_errors=True)
            print(f" [Cleanup] Purged {orphan_purged} orphan files and reset stale cache.")

        for f in src_imgs:
            src_img = os.path.join(source_dir, f)
            dest_img = os.path.join(target_data_dir, f)
            shutil.copy2(src_img, dest_img)

            base_name = os.path.splitext(f)[0]
            src_txt = os.path.join(source_dir, base_name + ".txt")
            dest_txt = os.path.join(target_data_dir, base_name + ".txt")
            caption = ""
            if os.path.exists(src_txt):
                with open(src_txt, "r", encoding="utf-8", errors="ignore") as tf:
                    caption = tf.read().strip()

            if trigger_clean:
                caption = _cloud_inject_trigger_text(caption, trigger_clean)

            with open(dest_txt, "w", encoding="utf-8") as tf:
                tf.write(caption)
        _cloud_sync_jsonl(src_jsonl_p, os.path.join(target_data_dir, "train.jsonl"), valid_img_names, trigger_clean)
    else:
        local_zip = "/tmp/dataset.zip"
        chosen_zip = None
        found_zips = glob.glob("/kaggle/**/dataset.zip", recursive=True) + glob.glob("**/dataset.zip", recursive=True)
        if found_zips and os.path.getsize(found_zips[0]) > 1024:
            chosen_zip = found_zips[0]
            print(f"Found local dataset archive candidate: {chosen_zip}")
        elif args.dataset_url:
            _download_dataset_archive(args.dataset_url.strip(), local_zip)
            chosen_zip = local_zip

        if not chosen_zip or not os.path.exists(chosen_zip):
            raise RuntimeError(
                "No dataset found! Please mount your Kaggle Private Dataset under /kaggle/input/, "
                "pass --dataset_dir <path>, or pass --dataset_url <zip_url>."
            )

        print(f"Unpacking {chosen_zip} -> {target_data_dir}...")
        with zipfile.ZipFile(chosen_zip, 'r') as zf:
            zf.extractall(target_data_dir)
        if trigger_clean:
            for txt_f in glob.glob(os.path.join(target_data_dir, "*.txt")):
                with open(txt_f, "r", encoding="utf-8", errors="ignore") as tf:
                    cap = tf.read().strip()
                if trigger_clean:
                    new_cap = _cloud_inject_trigger_text(cap, trigger_clean)
                    if new_cap != cap:
                        with open(txt_f, "w", encoding="utf-8") as tf:
                            tf.write(new_cap)
            zip_jsonl = os.path.join(target_data_dir, "train.jsonl")
            if os.path.isfile(zip_jsonl):
                zip_imgs = {f for f in os.listdir(target_data_dir) if os.path.splitext(f)[1].lower() in valid_img_exts}
                _cloud_sync_jsonl(zip_jsonl, zip_jsonl, zip_imgs, trigger_clean)

    staged_audit_dirs.append(target_data_dir)
    img_count = len([f for f in os.listdir(target_data_dir) if os.path.splitext(f)[1].lower() in valid_img_exts])
    txt_count = len([f for f in os.listdir(target_data_dir) if f.lower().endswith(".txt")])
    jsonl_p_chk = os.path.join(target_data_dir, "train.jsonl")
    jsonl_count = len([l for l in Path(jsonl_p_chk).read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]) if os.path.isfile(jsonl_p_chk) else 0
    print(f"Dataset verified: {img_count} images, {txt_count} txt captions, {jsonl_count} jsonl rows in {target_data_dir}.")
    if img_count < 1 or (txt_count < 1 and jsonl_count < 1):
        raise RuntimeError(f"Dataset verification failed: Expected at least 1 image and caption, found {img_count} images, {txt_count} txt files.")

cloud_audit_summary = _audit_cloud_dataset_folders(staged_audit_dirs, max_tokens_val, args.resolution)

# 4. 克隆并安装 KohakuMossTrainer（支持指定稳定分支/Commit SHA + 浅克隆加速冷启动）
print("\n>>> Setting up KohakuMossTrainer framework...")
trainer_dir = "/tmp/KohakuMossTrainer"
km_ref = str(getattr(args, "kohakumoss_ref", "main") or "main").strip() or "main"
if not os.path.exists(trainer_dir):
    if km_ref == "main":
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/KohakuBlueleaf/KohakuMossTrainer.git", trainer_dir], check=True)
    else:
        subprocess.run(["git", "clone", "https://github.com/KohakuBlueleaf/KohakuMossTrainer.git", trainer_dir], check=True)
        subprocess.run(["git", "-C", trainer_dir, "checkout", km_ref], check=True)

pyproject_path = os.path.join(trainer_dir, "pyproject.toml")
if os.path.exists(pyproject_path):
    with open(pyproject_path, "r", encoding="utf-8") as f:
        pyproject_content = f.read()
    patched_content = re.sub(r'\"torch[^\"a-zA-Z]*[^\"]*\"', '\"torch>=2.0\"', pyproject_content)
    if patched_content == pyproject_content:
        patched_content = re.sub(r'\"torch[<>!=~][^\"]*\"', '\"torch>=2.0\"', pyproject_content)
    with open(pyproject_path, "w", encoding="utf-8") as f:
        f.write(patched_content)
    print("Patched KohakuMossTrainer pyproject.toml: PyTorch constraint relaxed.")

# 注入 PyTorch 2.11 / torch.accelerator.empty_host_cache 全局兼容性 Hook
import site
for sp in site.getsitepackages():
    sc_file = os.path.join(sp, "sitecustomize.py")
    try:
        with open(sc_file, "a", encoding="utf-8") as sc:
            sc.write("\nimport torch\n")
            sc.write("if hasattr(torch, 'accelerator'):\n")
            sc.write("    if not hasattr(torch.accelerator, 'empty_host_cache'):\n")
            sc.write("        torch.accelerator.empty_host_cache = getattr(torch.accelerator, 'empty_cache', getattr(torch.cuda, 'empty_cache', lambda: None))\n")
        print(f"Injected sitecustomize hook at: {sc_file}")
    except Exception as e:
        print(f"Note: Could not inject sitecustomize at {sc_file}: {e}")

# 源码级遍历修补 KohakuMossTrainer 中的 empty_host_cache 硬编码调用
patched_files_count = 0
for root, _, files in os.walk(trainer_dir):
    for f in files:
        if f.endswith(".py"):
            fpath = os.path.join(root, f)
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as fp:
                    code = fp.read()
                if "empty_host_cache" in code:
                    patched_code = re.sub(
                        r'torch\.accelerator\.empty_host_cache\(\)',
                        "getattr(torch.accelerator, 'empty_host_cache', getattr(getattr(torch, 'accelerator', None), 'empty_cache', getattr(torch.cuda, 'empty_cache', lambda: None)))()",
                        code
                    )
                    with open(fpath, "w", encoding="utf-8") as fp:
                        fp.write(patched_code)
                    print(f"Patched compatibility in source: {fpath}")
                    patched_files_count += 1
            except Exception as patch_err:
                print(f"Error patching {fpath}: {patch_err}")
print(f"KohakuMossTrainer source patches applied to {patched_files_count} files.")

obj_check_file = os.path.join(trainer_dir, "src", "kohakumoss", "training", "checks", "objective.py")
if os.path.exists(obj_check_file):
    try:
        with open(obj_check_file, "r", encoding="utf-8") as f:
            obj_content = f.read()
        patched_obj = re.sub(
            r'raw_end = sub\.get\("end", -1\)(?:\s+if isinstance\(sub, dict\) else -1)*',
            'raw_end = sub.get("end", -1) if isinstance(sub, dict) else -1',
            obj_content,
        )
        patched_obj = re.sub(
            r'warmup = sub\.get\("warmup", 0\)(?:\s+if isinstance\(sub, dict\) else 0)*',
            'warmup = sub.get("warmup", 0) if isinstance(sub, dict) else 0',
            patched_obj,
        )
        if patched_obj != obj_content:
            with open(obj_check_file, "w", encoding="utf-8") as f:
                f.write(patched_obj)
        print("Patched objective.py for schedule_problems defensive check.")
    except Exception as obj_err:
        print("Note: Could not patch objective.py:", obj_err)

native_driver_file = os.path.join(trainer_dir, "src", "kohakumoss", "training", "drivers", "native.py")
if os.path.exists(native_driver_file):
    try:
        with open(native_driver_file, "r", encoding="utf-8") as f:
            nd_content = f.read()
        if "KOHAKUMOSS_PAUSE_FILE" not in nd_content:
            target_line = "finish_step(state, group, bundle, ema, self.runner, out)"
            pause_hook = (
                "finish_step(state, group, bundle, ema, self.runner, out)\n"
                "            import os as _os\n"
                "            _pfile = _os.environ.get('KOHAKUMOSS_PAUSE_FILE', '')\n"
                "            if _pfile and _os.path.exists(_pfile):\n"
                "                try:\n"
                "                    _os.remove(_pfile)\n"
                "                except Exception:\n"
                "                    pass\n"
                "                print(f'\\n[Pause & Save] Detected pause request at step {state.step}! Saving checkpoint and exporting current weights...', flush=True)\n"
                "                self.checkpoints.save(state.step, self.parts(state))\n"
                "                break"
            )
            if target_line in nd_content:
                with open(native_driver_file, "w", encoding="utf-8") as f:
                    f.write(nd_content.replace(target_line, pause_hook, 1))
                print("Injected graceful Pause & Save hook into drivers/native.py.")
    except Exception as nd_err:
        print("Note: Could not patch native.py:", nd_err)

entry_py_file = os.path.join(trainer_dir, "src", "kohakumoss", "training", "entry.py")
if os.path.exists(entry_py_file):
    try:
        with open(entry_py_file, "r", encoding="utf-8") as f:
            en_content = f.read()
        if "MOSS_PIPELINE_PATCH_EMA_EXPORT" not in en_content:
            target_export_block = (
                '            try:\n'
                '                for path in export(k, built, root, meta):\n'
                '                    log.info(f"exported {path}")\n'
                '            except OSError as err:\n'
                '                log.error(f"export of step {step} into {root} failed: {err}")'
            )
            ema_export_block = (
                '            try:\n'
                '                for path in export(k, built, root, meta):\n'
                '                    log.info(f"exported {path}")\n'
                '                # [MOSS_PIPELINE_PATCH_EMA_EXPORT]\n'
                '                _ema_obj = getattr(parts, "ema", None)\n'
                '                _ema_tags = tuple(getattr(_ema_obj, "tags", ()) or ())\n'
                '                if _ema_tags and k.get("ALGO") != "full":\n'
                '                    from kohakumoss.training.exports import write_exports as _write_exports\n'
                '                    _named_p = list(built.trainable.named_trainable())\n'
                '                    for _etag in _ema_tags:\n'
                '                        _avg = _ema_obj.averaged(_etag)\n'
                '                        if _avg and len(_avg) == len(_named_p) and all(_n in _avg for _n, _ in _named_p):\n'
                '                            with torch.no_grad():\n'
                '                                _bak = [_p.detach().clone() for _, _p in _named_p]\n'
                '                                try:\n'
                '                                    for _n, _p in _named_p:\n'
                '                                        _p.copy_(_avg[_n].to(device=_p.device, dtype=_p.dtype))\n'
                '                                    _efiles = export_files(k, fused_qkv(k))\n'
                '                                    _emeta = {**meta, "kohakumoss_ema": str(_etag)}\n'
                '                                    for _epath in _write_exports(_efiles, built.trainable, built.backbone, root, f"{run_name(k)}-{_etag}", _emeta):\n'
                '                                        log.info(f"exported EMA ({_etag}) {_epath}")\n'
                '                                finally:\n'
                '                                    for (_, _p), _orig in zip(_named_p, _bak):\n'
                '                                        _p.copy_(_orig)\n'
                '            except OSError as err:\n'
                '                log.error(f"export of step {step} into {root} failed: {err}")'
            )
            if target_export_block in en_content:
                patched_en = en_content.replace(target_export_block, ema_export_block, 1)
                compile(patched_en, entry_py_file, "exec")
                with open(entry_py_file, "w", encoding="utf-8") as f:
                    f.write(patched_en)
                print("Injected real EMA adapter export hook into training/entry.py.")
    except Exception as en_err:
        print("Note: Could not patch entry.py for EMA export:", en_err)

decode_py_file = os.path.join(trainer_dir, "src", "kohakumoss_data", "loader", "decode.py")
if os.path.exists(decode_py_file):
    try:
        with open(decode_py_file, "r", encoding="utf-8") as f:
            dec_content = f.read()
        if "MOSS_PIPELINE_PATCH_NEAREST_RESAMPLE" not in dec_content:
            target_map = '    "box": Image.Resampling.BOX,\n}'
            repl_map = (
                '    "box": Image.Resampling.BOX,\n'
                '    "nearest": Image.Resampling.NEAREST,\n'
                '}  # [MOSS_PIPELINE_PATCH_NEAREST_RESAMPLE]'
            )
            target_resize = "img = img.resize((tw, th), self.resample, reducing_gap=3.0)"
            repl_resize = (
                "img = img.resize((tw, th), self.resample, "
                "**({} if self.resample == Image.Resampling.NEAREST else {\"reducing_gap\": 3.0}))"
            )
            if target_map in dec_content and target_resize in dec_content:
                dec_patched = dec_content.replace(target_map, repl_map, 1).replace(target_resize, repl_resize, 1)
                compile(dec_patched, decode_py_file, "exec")
                with open(decode_py_file, "w", encoding="utf-8") as f:
                    f.write(dec_patched)
                print("Injected nearest-neighbor RESAMPLE support into loader/decode.py.")
    except Exception as dec_err:
        print("Note: Could not patch decode.py for nearest resample:", dec_err)

tpl_py_file = os.path.join(trainer_dir, "src", "kohakumoss_data", "caption", "template.py")
if os.path.exists(tpl_py_file):
    try:
        with open(tpl_py_file, "r", encoding="utf-8") as f:
            tpl_content = f.read()
        if "MOSS_PIPELINE_PATCH_JSONL_SHORT_NL" not in tpl_content:
            target_nl = (
                '    def __init__(self, keep: tuple[str, ...] = (), fallback: dict | None = None):\n'
                '        self.keep = tuple(keep)\n'
                '        self.fallback = build(fallback or {"template": "tags"}, CAPTIONS, "template")\n\n'
                '    def render(self, row: CatalogRow, rng: np.random.Generator) -> str:\n'
                '        if not row.caption_nl:\n'
                '            return self.fallback.render(row, rng)\n'
                '        head = _keep_values(row, self.keep)\n'
                '        lead = (", ".join(head) + ". ") if head else ""\n'
                '        return lead + row.caption_nl'
            )
            repl_nl = (
                '    def __init__(self, keep: tuple[str, ...] = (), fallback: dict | None = None, p_short: float = 0.0):\n'
                '        # [MOSS_PIPELINE_PATCH_JSONL_SHORT_NL]\n'
                '        self.keep = tuple(keep)\n'
                '        self.fallback = build(fallback or {"template": "tags"}, CAPTIONS, "template")\n'
                '        self.p_short = max(0.0, min(1.0, float(p_short)))\n\n'
                '    def render(self, row: CatalogRow, rng: np.random.Generator) -> str:\n'
                '        if not row.caption_nl:\n'
                '            return self.fallback.render(row, rng)\n'
                '        text = row.caption_nl\n'
                '        if self.p_short > 0.0 and isinstance(getattr(row, "json", None), dict):\n'
                '            short_val = str(row.json.get("short") or "").strip()\n'
                '            if short_val and short_val != text and rng.random() < self.p_short:\n'
                '                text = short_val\n'
                '        head = _keep_values(row, self.keep)\n'
                '        lead = (", ".join(head) + ". ") if head else ""\n'
                '        return lead + text'
            )
            if target_nl in tpl_content:
                tpl_patched = tpl_content.replace(target_nl, repl_nl, 1)
                compile(tpl_patched, tpl_py_file, "exec")
                with open(tpl_py_file, "w", encoding="utf-8") as f:
                    f.write(tpl_patched)
                print("Injected JSONL 'short' sampling support into caption/template.py.")
    except Exception as tpl_err:
        print("Note: Could not patch template.py for JSONL short:", tpl_err)

# 注入 SlideTimestep（连续逐歩滑窗 / 截断滑窗时间步采样，注册至 TIMESTEPS）
ts_simple_file = os.path.join(trainer_dir, "src", "kohakumoss", "diffusion", "timestep", "simple.py")
if os.path.exists(ts_simple_file):
    try:
        with open(ts_simple_file, "r", encoding="utf-8") as f:
            s_content = f.read()
        if "MOSS_PIPELINE_PATCH_SLIDE_TIMESTEP" not in s_content:
            slide_cls_code = (
                '\n\nclass SlideTimestep:\n'
                '    """[MOSS_PIPELINE_PATCH_SLIDE_TIMESTEP] Continuous per-step sliding timestep sampler (MOSS sigma = 1 - sigmoid(mu(t) + s * Z))."""\n\n'
                '    def __init__(\n'
                '        self,\n'
                '        mu_start: float = -0.85,\n'
                '        mu_end: float = -0.15,\n'
                '        s: float = 0.95,\n'
                '        shift: float = 1.0,\n'
                '        total_steps: int = 1000,\n'
                '        low_start: float = 0.001,\n'
                '        high_start: float = 0.999,\n'
                '        low_end: float = 0.001,\n'
                '        high_end: float = 0.999,\n'
                '        uniform_mix: float = 0.02,\n'
                '    ):\n'
                '        self.mu_start = float(mu_start)\n'
                '        self.mu_end = float(mu_end)\n'
                '        self.s = max(1e-4, float(s))\n'
                '        self.shift = bind_shift(float(shift))\n'
                '        self.total_steps = max(1, int(total_steps))\n'
                '        self.low_start = max(1e-4, min(0.999, float(low_start)))\n'
                '        self.high_start = max(self.low_start + 1e-4, min(1.0, float(high_start)))\n'
                '        self.low_end = max(1e-4, min(0.999, float(low_end)))\n'
                '        self.high_end = max(self.low_end + 1e-4, min(1.0, float(high_end)))\n'
                '        self.uniform_mix = max(0.0, min(1.0, float(uniform_mix)))\n\n'
                '    def sample(self, batch: int, generator: torch.Generator, step: int) -> Tensor:\n'
                '        progress = max(0.0, min(1.0, float(step) / float(self.total_steps)))\n'
                '        mu_cur = self.mu_start + (self.mu_end - self.mu_start) * progress\n'
                '        lo_cur = self.low_start + (self.low_end - self.low_start) * progress\n'
                '        hi_cur = self.high_start + (self.high_end - self.high_start) * progress\n'
                '        if hi_cur <= lo_cur + 1e-4:\n'
                '            hi_cur = min(1.0, lo_cur + 1e-4)\n'
                '        z = torch.randn(batch, generator=generator)\n'
                '        raw_sigma = 1.0 - torch.sigmoid(mu_cur + self.s * z)\n'
                '        sigma = lo_cur + (hi_cur - lo_cur) * raw_sigma\n'
                '        if self.uniform_mix > 0.0:\n'
                '            mix_mask = torch.rand(batch, generator=generator) < self.uniform_mix\n'
                '            if mix_mask.any():\n'
                '                u_sigma = 0.001 + 0.998 * torch.rand(batch, generator=generator)\n'
                '                sigma = torch.where(mix_mask, u_sigma, sigma)\n'
                '        return self.shift(sigma.clamp(0.001, 0.999))\n'
            )
            s_patched = s_content.rstrip() + slide_cls_code
            compile(s_patched, ts_simple_file, "exec")
            with open(ts_simple_file, "w", encoding="utf-8") as f:
                f.write(s_patched)
            print("Injected SlideTimestep implementation into diffusion/timestep/simple.py.")
    except Exception as ts_err:
        print("Note: Could not patch diffusion/timestep/simple.py:", ts_err)

ts_init_file = os.path.join(trainer_dir, "src", "kohakumoss", "diffusion", "timestep", "__init__.py")
if os.path.exists(ts_init_file):
    try:
        with open(ts_init_file, "r", encoding="utf-8") as f:
            ti_content = f.read()
        if "MOSS_PIPELINE_PATCH_SLIDE_TIMESTEP" not in ti_content:
            ti_patched = ti_content.replace(
                "from kohakumoss.diffusion.timestep.simple import LogitNormalTimestep, UniformTimestep",
                "from kohakumoss.diffusion.timestep.simple import LogitNormalTimestep, SlideTimestep, UniformTimestep",
                1,
            )
            ti_patched = ti_patched.replace(
                'TIMESTEPS.add("logit_normal", LogitNormalTimestep)',
                'TIMESTEPS.add("logit_normal", LogitNormalTimestep)\nTIMESTEPS.add("slide", SlideTimestep)  # [MOSS_PIPELINE_PATCH_SLIDE_TIMESTEP]',
                1,
            )
            ti_patched = ti_patched.replace(
                '"MossTimestep",',
                '"MossTimestep",\n    "SlideTimestep",',
                1,
            )
            if "MOSS_PIPELINE_PATCH_SLIDE_TIMESTEP" in ti_patched:
                compile(ti_patched, ts_init_file, "exec")
                with open(ts_init_file, "w", encoding="utf-8") as f:
                    f.write(ti_patched)
                print("Registered 'slide' sampler in diffusion/timestep/__init__.py.")
    except Exception as tsi_err:
        print("Note: Could not patch diffusion/timestep/__init__.py:", tsi_err)

os.chdir(trainer_dir)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps", "-e", "."], check=True)
# 保留容器预装 torch/CUDA 栈不被覆盖，同时补齐并校准满足最低版本门槛的核心训练依赖
subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "--upgrade", "--upgrade-strategy", "only-if-needed",
    "kohaku-engine", "kohakuvault>=1.1", "lycoris-lora>=4.1.3", "anyschedule", "packaging",
], check=True)
if (sm_major * 10 + sm_minor) in (70, 75):
    try:
        import importlib.util as _iu
        if _iu.find_spec("tilelang") is None:
            print(" [T4/Volta Kernel] Attempting optional non-blocking tilelang installation for sm70/sm75 acceleration...")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tilelang>=0.1.15"], check=False)
    except Exception:
        pass

# 6. 全链路核心 AI 库预检断言
print("\n>>> Running pre-flight import checks for core AI libraries...")
import diffusers
import transformers
import peft
import accelerate
print(f" - diffusers: {diffusers.__version__}")
print(f" - transformers: {transformers.__version__}")
print(f" - peft: {peft.__version__}")
print(f" - accelerate: {accelerate.__version__}")
print("Pre-flight import checks: ALL PASSED!")

# 7. 根据所选变体与量化规格下载对应底模 (支持 MOSS-Image-heal / Base / SFT)
from huggingface_hub import hf_hub_download

selected_variant = args.variant.lower()
if selected_variant == "heal":
    arch_variant = "base"
    repo_id = "KBlueLeaf/MOSS-Image-heal"
    if use_int8_backbone:
        hf_filename = "comfyui/moss_image_heal_int8_convrot.safetensors"
    elif effective_precision == "bf16":
        hf_filename = "comfyui/moss_image_heal_bf16.safetensors"
    else:
        hf_filename = "comfyui/moss_image_heal_fp16.safetensors"
    fp16_fix_val = "none"
elif selected_variant == "base":
    arch_variant = "base"
    repo_id = "Comfy-Org/MOSS-Image"
    if use_int8_backbone:
        hf_filename = "diffusion_models/moss_image_base_int8_convrot.safetensors"
    else:
        hf_filename = "diffusion_models/moss_image_base_bf16.safetensors"
    fp16_fix_val = "online" if effective_precision == "fp16" else "none"
else:  # sft
    arch_variant = "sft"
    repo_id = "Comfy-Org/MOSS-Image"
    if use_int8_backbone:
        hf_filename = "diffusion_models/moss_image_sft_int8_convrot.safetensors"
    else:
        hf_filename = "diffusion_models/moss_image_sft_bf16.safetensors"
    fp16_fix_val = "online" if effective_precision == "fp16" else "none"

def _resolve_base_precision_cfg(req_base_prec: str, is_int8_file: bool, sm_major: int, sm_minor: int) -> tuple:
    req = (req_base_prec or "auto").lower()
    sm_ok_fp8 = (sm_major > 8) or (sm_major == 8 and sm_minor >= 9)
    if is_int8_file:
        if req in ("fp8", "fp8_compute"):
            print(f" [Base Precision Guard] Pre-quantized int8_convrot backbone cannot run as '{req}'. Falling back to 'int8'.")
            return "int8", 'BASE_PRECISION = "int8"'
        if req == "compute":
            return "compute", 'BASE_PRECISION = "compute"'
        return "int8", 'BASE_PRECISION = "int8"'
    if req == "int8":
        return "int8", 'BASE_PRECISION = "int8"'
    if req == "fp8":
        if sm_ok_fp8:
            return "fp8", 'BASE_PRECISION = "fp8"'
        print(f" [Base Precision Guard] GPU sm{sm_major}{sm_minor} < sm89 -> falling back to 'int8'.")
        return "int8", 'BASE_PRECISION = "int8"'
    if req == "fp8_compute":
        if sm_ok_fp8:
            return "fp8_compute", 'BASE_PRECISION = "fp8_compute"\nFP8_DGRAD = "16bit"'
        print(f" [Base Precision Guard] GPU sm{sm_major}{sm_minor} < sm89 -> falling back to 'int8'.")
        return "int8", 'BASE_PRECISION = "int8"'
    if req == "compute":
        return "compute", 'BASE_PRECISION = "compute"'
    return "auto", ""


transformer_filename = os.path.basename(hf_filename)
is_int8_transformer = "int8" in transformer_filename.lower()
effective_base_prec, base_prec_str = _resolve_base_precision_cfg(
    args.base_precision, is_int8_transformer, sm_major, sm_minor
)
print(f" [Base Precision] Effective Backbone Mode: {effective_base_prec}")

def _hf_download_with_xet_fallback(
    repo_id: str,
    filename: str,
    local_dir: str,
    token: str = None,
    max_retries: int = 4,
) -> str:
    """下载 HF 底模权重：优先高速 Xet，遇到 429/CAS/Xet 异常自动回退独立子进程禁用 Xet 重试。"""
    import time as _time

    use_no_xet = False
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            if not use_no_xet and attempt == 1:
                return hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    local_dir=local_dir,
                    token=token,
                )

            fallback_env = os.environ.copy()
            fallback_env["HF_HUB_DISABLE_XET"] = "1"
            fallback_env.pop("HF_XET_HIGH_PERFORMANCE", None)
            if token:
                fallback_env["HF_TOKEN"] = str(token)
                fallback_env["HUGGING_FACE_HUB_TOKEN"] = str(token)

            py_code = (
                "import os, sys\n"
                "os.environ['HF_HUB_DISABLE_XET'] = '1'\n"
                "os.environ.pop('HF_XET_HIGH_PERFORMANCE', None)\n"
                "from huggingface_hub import hf_hub_download\n"
                "tok = os.environ.get('HF_TOKEN') or None\n"
                "p = hf_hub_download(repo_id=sys.argv[1], filename=sys.argv[2], local_dir=sys.argv[3], token=tok)\n"
                "print('DOWNLOADED_PATH=' + str(p), flush=True)\n"
            )
            res = subprocess.run(
                [sys.executable, "-c", py_code, repo_id, filename, local_dir],
                env=fallback_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if res.returncode == 0:
                for line in reversed((res.stdout or "").splitlines()):
                    if line.startswith("DOWNLOADED_PATH="):
                        return line.split("=", 1)[1].strip()
                candidate = os.path.join(local_dir, filename)
                if os.path.exists(candidate):
                    return candidate
                raise RuntimeError("HF fallback download exited 0 but output path was missing.")
            err_tail = (res.stderr or res.stdout or "").strip().splitlines()[-12:]
            raise RuntimeError("\n".join(err_tail) or f"Subprocess exited with code {res.returncode}")
        except Exception as exc:
            last_err = exc
            err_msg = str(exc).lower()
            is_xet_or_429 = any(
                k in err_msg
                for k in ("429", "too many requests", "cas client error", "xet", "reconstruction")
            )
            if is_xet_or_429 or attempt >= 1:
                use_no_xet = True
            if attempt >= max_retries:
                break
            wait_s = 5 * attempt
            mode_tag = "HF_HUB_DISABLE_XET=1 (standard HTTPS)" if use_no_xet else "default"
            print(
                f" [HF Download Warning] Attempt {attempt}/{max_retries} failed for {filename} "
                f"({type(exc).__name__}); retrying in {wait_s}s via {mode_tag}...",
                flush=True,
            )
            _time.sleep(wait_s)
    raise last_err


print(f"\n>>> Downloading Model Weights to /tmp/models (Variant: {selected_variant.upper()} -> Arch: {arch_variant.upper()})...")
print(f"1/3 Downloading DiT Transformer ({repo_id} :: {hf_filename})...")
downloaded_dit = _hf_download_with_xet_fallback(
    repo_id=repo_id,
    filename=hf_filename,
    local_dir="/tmp/models",
    token=HF_TOKEN,
)
dit_final = os.path.join("/tmp/models/diffusion_models", transformer_filename)
if os.path.exists(downloaded_dit) and os.path.abspath(downloaded_dit) != os.path.abspath(dit_final):
    if not os.path.exists(dit_final):
        shutil.move(downloaded_dit, dit_final)
        print(f"Moved DiT backbone to: {dit_final}")

print("2/3 Downloading Text Encoder (qwen3.5_9b_int8_convrot.safetensors, ~9.7GB)...")
_hf_download_with_xet_fallback(
    repo_id="Comfy-Org/MOSS-Image",
    filename="text_encoders/qwen3.5_9b_int8_convrot.safetensors",
    local_dir="/tmp/models",
    token=HF_TOKEN,
)

print("3/3 Downloading VAE (flux2-vae_small.safetensors, ~168MB)...")
_hf_download_with_xet_fallback(
    repo_id="Comfy-Org/MOSS-Image",
    filename="vae/flux2-vae_small.safetensors",
    local_dir="/tmp/models",
    token=HF_TOKEN,
)
print("All model weights successfully downloaded to /tmp/models!")

# 7.8 冷热存储分离：大容量 checkpoints/ema_snapshots 全程落盘 /tmp (~60GB+)，轻量成品同步至 /kaggle/working/output (20GB限额)
runs_root = os.path.join(trainer_dir, "runs")
working_output_root = "/kaggle/working/output"
working_resume_root = "/kaggle/working/resume_latest"
if os.path.islink(runs_root):
    os.unlink(runs_root)
os.makedirs(runs_root, exist_ok=True)
os.makedirs(working_output_root, exist_ok=True)
print(
    f"Hot/Cold storage active: checkpoints & ema_snapshots -> {runs_root} (/tmp), "
    f"lightweight exports -> {working_output_root} (/kaggle/working)"
)


def _inspect_safetensors(sf_path: str) -> dict:
    info = {
        "rank": None,
        "alpha": None,
        "step": None,
        "algo": "lora",
        "dora": False,
        "preset": None,
        "train_norms": None,
        "lokr_factor": None,
        "lokr_full_matrix": None,
        "lokr_decompose_both": None,
    }
    try:
        import struct
        with open(sf_path, "rb") as f:
            h_size = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(h_size).decode("utf-8"))
        meta = hdr.get("__metadata__", {}) or {}
        tensor_keys = [k for k in hdr.keys() if k != "__metadata__"]

        if "ss_network_dim" in meta:
            try:
                info["rank"] = int(float(meta["ss_network_dim"]))
            except Exception:
                pass
        if "ss_network_alpha" in meta:
            try:
                info["alpha"] = float(meta["ss_network_alpha"])
            except Exception:
                pass
        if "kohakumoss_step" in meta:
            try:
                info["step"] = int(meta["kohakumoss_step"])
            except Exception:
                pass
        if "kohakumoss_algo" in meta and str(meta["kohakumoss_algo"]).strip():
            info["algo"] = str(meta["kohakumoss_algo"]).strip().lower()
        if "kohakumoss_spec" in meta:
            try:
                spec = json.loads(meta["kohakumoss_spec"])
                if info["rank"] is None and "dim" in spec:
                    info["rank"] = int(spec["dim"])
                if info["alpha"] is None and "alpha" in spec:
                    info["alpha"] = float(spec["alpha"])
                if spec.get("algo"):
                    info["algo"] = str(spec["algo"]).lower()
                if "dora" in spec:
                    info["dora"] = bool(spec["dora"])
                if "train_norms" in spec:
                    info["train_norms"] = bool(spec["train_norms"])
                if spec.get("preset") and isinstance(spec["preset"], str):
                    info["preset"] = spec["preset"]
                akw = spec.get("algo_kwargs")
                if isinstance(akw, dict):
                    if "factor" in akw:
                        info["lokr_factor"] = int(akw["factor"])
                    if "full_matrix" in akw:
                        info["lokr_full_matrix"] = bool(akw["full_matrix"])
                    if "decompose_both" in akw:
                        info["lokr_decompose_both"] = bool(akw["decompose_both"])
            except Exception:
                pass
        if "ss_network_args" in meta:
            try:
                net_args = json.loads(meta["ss_network_args"])
                if isinstance(net_args, dict):
                    if net_args.get("algo") and info["algo"] == "lora":
                        info["algo"] = str(net_args["algo"]).lower()
                    if info["lokr_factor"] is None and "factor" in net_args:
                        info["lokr_factor"] = int(net_args["factor"])
                    if info["lokr_full_matrix"] is None and "full_matrix" in net_args:
                        info["lokr_full_matrix"] = bool(net_args["full_matrix"])
                    if info["lokr_decompose_both"] is None and "decompose_both" in net_args:
                        info["lokr_decompose_both"] = bool(net_args["decompose_both"])
                    if "weight_decompose" in net_args:
                        info["dora"] = bool(net_args["weight_decompose"])
            except Exception:
                pass

        if any(k.endswith(".dora_scale") for k in tensor_keys):
            info["dora"] = True
        if info["algo"] == "lora":
            if any(".hada_w1_" in k for k in tensor_keys):
                info["algo"] = "loha"
            elif any(".lokr_w" in k for k in tensor_keys):
                info["algo"] = "lokr"
            elif any(".oft_blocks" in k for k in tensor_keys):
                info["algo"] = "oft"
            elif any(".p_layer." in k or ".q_layer." in k or k.endswith(".lambda_layer") for k in tensor_keys):
                info["algo"] = "tlora"

        if info["algo"] == "lokr":
            if info["lokr_full_matrix"] is None:
                if any(k.endswith(".lokr_w2") for k in tensor_keys) and not any(k.endswith(".lokr_w2_b") for k in tensor_keys):
                    info["lokr_full_matrix"] = True
            if info["lokr_factor"] is None:
                for k in tensor_keys:
                    if k.endswith(".lokr_w1"):
                        w1_shp = hdr[k].get("shape", [])
                        if len(w1_shp) >= 2:
                            info["lokr_factor"] = int(max(w1_shp[0], w1_shp[1]))
                            break

        if info["rank"] is None:
            for k in tensor_keys:
                if k.endswith(".lora_down.weight") or k.endswith(".hada_w1_b") or k.endswith(".lokr_w2_b") or k.endswith(".p_layer.weight"):
                    shp = hdr[k].get("shape", [])
                    if len(shp) >= 2:
                        info["rank"] = int(shp[0])
                        break
                elif k.endswith(".lambda_layer"):
                    shp = hdr[k].get("shape", [])
                    if shp:
                        info["rank"] = int(shp[-1])
                        break
                elif k.endswith(".oft_blocks"):
                    shp = hdr[k].get("shape", [])
                    if shp:
                        info["rank"] = int(shp[0])
                        break
        if info["alpha"] is None and info["algo"] == "oft":
            info["alpha"] = 0.0
        elif info["alpha"] is None and info["rank"] is not None:
            info["alpha"] = float(info["rank"])
    except Exception:
        pass
    return info


def _align_args_from_spec(l_info: dict, mode_tag: str):
    if l_info.get("rank") and l_info["rank"] != args.rank:
        print(f" [{mode_tag} Auto-Align] Aligned Rank {args.rank} -> {l_info['rank']}")
        args.rank = l_info["rank"]
        if l_info.get("alpha"):
            args.alpha = l_info["alpha"]
    if l_info.get("algo") and l_info["algo"] in ("lora", "loha", "lokr", "oft", "tlora") and l_info["algo"] != args.algo:
        print(f" [{mode_tag} Auto-Align] Aligned Algo {args.algo} -> {l_info['algo']}")
        args.algo = l_info["algo"]
    if bool(l_info.get("dora", False)) != bool(args.dora):
        print(f" [{mode_tag} Auto-Align] Aligned DoRA {args.dora} -> {bool(l_info.get('dora', False))}")
        args.dora = bool(l_info.get("dora", False))
    if l_info.get("preset") and l_info["preset"] != args.target_preset:
        print(f" [{mode_tag} Auto-Align] Aligned Target Preset {args.target_preset} -> {l_info['preset']}")
        args.target_preset = l_info["preset"]
    if l_info.get("train_norms") is not None and bool(l_info["train_norms"]) != bool(args.train_norms):
        print(f" [{mode_tag} Auto-Align] Aligned Train Norms {args.train_norms} -> {bool(l_info['train_norms'])}")
        args.train_norms = bool(l_info["train_norms"])
    if args.algo == "lokr":
        if l_info.get("lokr_factor") is not None and int(l_info["lokr_factor"]) != int(args.lokr_factor):
            print(f" [{mode_tag} Auto-Align] Aligned LoKr Factor {args.lokr_factor} -> {int(l_info['lokr_factor'])}")
            args.lokr_factor = int(l_info["lokr_factor"])
        if l_info.get("lokr_full_matrix") is not None:
            args.lokr_full_matrix = bool(l_info["lokr_full_matrix"])
        if l_info.get("lokr_decompose_both") is not None:
            args.lokr_decompose_both = bool(l_info["lokr_decompose_both"])


# 7.9 解析训练模式 (fresh / resume / init_from)
train_mode = args.train_mode.lower()
resume_cfg_str = ""
init_from_cfg_str = ""
effective_steps = args.steps
resumed_step = 0

if train_mode == "resume":
    ckpt_candidates = []
    search_roots = []
    if args.resume_from and args.resume_from.lower() not in ("auto", "latest") and os.path.exists(args.resume_from):
        search_roots.append(args.resume_from)
    for cand_root in (
        os.path.join(working_resume_root, args.lora_name),
        working_resume_root,
        os.path.join("/kaggle/working/runs", "moss", args.lora_name, "checkpoints"),
        os.path.join(runs_root, "moss", args.lora_name, "checkpoints"),
    ):
        if os.path.exists(cand_root):
            search_roots.append(cand_root)
    if os.path.exists("/kaggle/input"):
        for r, d, files in os.walk("/kaggle/input"):
            if "state.json" in files and "trainable.safetensors" in files:
                search_roots.append(r)

    for sr in search_roots:
        if os.path.isfile(os.path.join(sr, "state.json")) and os.path.isfile(os.path.join(sr, "trainable.safetensors")):
            try:
                st = json.loads(Path(os.path.join(sr, "state.json")).read_text(encoding="utf-8"))
                ckpt_candidates.append((int(st.get("step", 0)), sr))
            except Exception:
                ckpt_candidates.append((0, sr))
        elif os.path.isdir(sr):
            for sub in glob.glob(os.path.join(sr, "step_*")):
                if os.path.isfile(os.path.join(sub, "state.json")) and os.path.isfile(os.path.join(sub, "trainable.safetensors")):
                    try:
                        st = json.loads(Path(os.path.join(sub, "state.json")).read_text(encoding="utf-8"))
                        ckpt_candidates.append((int(st.get("step", 0)), sub))
                    except Exception:
                        ckpt_candidates.append((0, sub))

    if ckpt_candidates:
        ckpt_candidates.sort(key=lambda x: x[0])
        resumed_step, chosen_ckpt = ckpt_candidates[-1]
        l_info = _inspect_safetensors(os.path.join(chosen_ckpt, "trainable.safetensors"))
        _align_args_from_spec(l_info, "Resume")
        resume_cfg_str = f'RESUME = "{Path(chosen_ckpt).as_posix()}"'
        if args.steps <= resumed_step:
            effective_steps = resumed_step + args.steps
            print(f" [Resume Auto-Extend] Checkpoint at step {resumed_step} (>= {args.steps}). Extended target STEPS = {effective_steps}!")
        else:
            print(f" [Resume] Resuming from {chosen_ckpt} (step {resumed_step} -> {effective_steps})")
    else:
        print(" [Resume Fallback] No checkpoint dir found. Falling back to INIT_FROM mode...")
        train_mode = "init_from"

if train_mode == "init_from":
    chosen_sf = None
    if args.init_from and os.path.exists(args.init_from):
        if os.path.isfile(args.init_from):
            chosen_sf = args.init_from
        elif os.path.isdir(args.init_from):
            sfs = glob.glob(os.path.join(args.init_from, "*.safetensors"))
            if sfs:
                chosen_sf = sorted(sfs, key=os.path.getmtime, reverse=True)[0]
    if not chosen_sf:
        # 自动从 /kaggle/working/output 或 /kaggle/input 搜索已训练好的 LoRA .safetensors（优先 -trainable）
        cand_sfs = glob.glob(f"/kaggle/working/output/{args.lora_name}/*.safetensors") + \
                   glob.glob("/kaggle/input/**/*.safetensors", recursive=True)
        cand_sfs = [
            f for f in cand_sfs
            if "moss_image" not in os.path.basename(f).lower()
            and "qwen" not in os.path.basename(f).lower()
            and "flux2" not in os.path.basename(f).lower()
        ]
        if cand_sfs:
            cand_sfs.sort(
                key=lambda f: (
                    1 if os.path.basename(f).lower().endswith("-trainable.safetensors") or os.path.basename(f).lower() == "trainable.safetensors" else 0,
                    os.path.getmtime(f),
                ),
                reverse=True,
            )
            chosen_sf = cand_sfs[0]

    if not chosen_sf:
        raise FileNotFoundError("No existing .safetensors LoRA found for --train_mode=init_from!")

    stage_init_dir = f"/tmp/init_from_stage/{args.lora_name}"
    os.makedirs(stage_init_dir, exist_ok=True)
    shutil.copy2(chosen_sf, os.path.join(stage_init_dir, "trainable.safetensors"))
    l_info = _inspect_safetensors(chosen_sf)
    _align_args_from_spec(l_info, "Init-From")
    init_from_cfg_str = f'INIT_FROM = "{stage_init_dir}"'
    print(f" [Init-From] Continuing training from existing LoRA: {chosen_sf} (Rank={args.rank}, Alpha={args.alpha}, Steps={effective_steps})")

# 8. 生成标准训练与数据配置 (与本地引擎完全对齐，注入分辨率、显存档位、架构变体、续炼与防 OOM 守卫)
user_cfg_dir = os.path.join(trainer_dir, "configs", "user")
os.makedirs(user_cfg_dir, exist_ok=True)

text_drop_val = max(0.0, min(1.0, float(args.text_drop)))
flip_val = bool(args.flip)
seed_val = int(args.seed)

cloud_dataset_entries = []
cloud_has_jsonl = False
if cloud_subsets_summary:
    any_cloud_jsonl = any(os.path.isfile(os.path.join(workspace_data_root, sub_rec["folder"], "train.jsonl")) for sub_rec in cloud_subsets_summary)
    any_cloud_custom_lw = any(abs(float(sub_rec.get("loss_weight", 1.0)) - 1.0) > 1e-6 for sub_rec in cloud_subsets_summary)
    if any_cloud_jsonl:
        cloud_has_jsonl = True
    if any_cloud_jsonl or any_cloud_custom_lw:
        for sub_rec in cloud_subsets_summary:
            sub_dir_p = os.path.join(workspace_data_root, sub_rec["folder"])
            sub_jsonl = os.path.join(sub_dir_p, "train.jsonl")
            sub_weight = max(1, int(sub_rec.get("repeats", 1)))
            sub_lw = round(max(0.05, min(5.0, float(sub_rec.get("loss_weight", 1.0)))), 3)
            if os.path.isfile(sub_jsonl):
                c_ent = {
                    "source": "jsonl",
                    "path": sub_jsonl,
                    "weight": sub_weight,
                }
            else:
                c_ent = {
                    "source": "folder",
                    "path": sub_dir_p,
                    "weight": sub_weight,
                    "recursive": False,
                    "txt_as": "nl",
                }
            if abs(sub_lw - 1.0) > 1e-6:
                c_ent["loss_weight"] = sub_lw
            cloud_dataset_entries.append(c_ent)
    else:
        cloud_dataset_entries.append({
            "source": "kohya",
            "path": workspace_data_root,
            "repeat_prefix": "first",
            "artist_from_folder": None,
            "txt_as": "nl",
        })
else:
    single_sub_dir = os.path.join(workspace_data_root, f"{args.repeats}_{args.lora_name}")
    single_jsonl = os.path.join(single_sub_dir, "train.jsonl")
    if os.path.isfile(single_jsonl):
        cloud_has_jsonl = True
        cloud_dataset_entries.append({
            "source": "jsonl",
            "path": single_jsonl,
            "weight": max(1, int(args.repeats)),
        })
    else:
        cloud_dataset_entries.append({
            "source": "kohya",
            "path": workspace_data_root,
            "repeat_prefix": "first",
            "artist_from_folder": None,
            "txt_as": "nl",
        })

has_trigger_head = bool(trigger_clean) or any(
    bool(str(sr.get("trigger", "") or "").strip()) and sr.get("trigger") != "(None)"
    for sr in (cloud_subsets_summary or [])
)
_cloud_tpl_p = os.path.join(trainer_dir, "src", "kohakumoss_data", "caption", "template.py")
_cloud_supports_p_short = os.path.isfile(_cloud_tpl_p) and ("p_short" in Path(_cloud_tpl_p).read_text(encoding="utf-8", errors="ignore"))

req_cap_tpl = str(getattr(args, "caption_template", "auto") or "auto").strip().lower()
if req_cap_tpl == "mix" or (req_cap_tpl == "auto" and cloud_has_jsonl):
    effective_caption_tpl = "mix"
    p_nl_val = max(0.0, min(1.0, float(getattr(args, "caption_p_nl", 0.75))))
    cap_variants_val = max(1, int(getattr(args, "caption_variants", 4)))
    nl_tpl_dict = {"template": "nl", "p_short": 0.35} if (_cloud_supports_p_short and cap_variants_val >= 2) else {"template": "nl"}
    tags_tpl_dict = {
        "template": "tags",
        "keep_first": 1 if has_trigger_head else 0,
        "underscores": False,
        "shuffle": True,
        "tag_dropout": 0.1,
    }
    caption_cfg_str = (
        "CAPTION = {\n"
        '    "template": "mix",\n'
        f'    "p_nl": {p_nl_val},\n'
        f'    "nl": {repr(nl_tpl_dict)},\n'
        f'    "tags": {repr(tags_tpl_dict)},\n'
        "}"
    )
else:
    effective_caption_tpl = "nl"
    p_nl_val = 1.0
    cap_variants_val = 1
    caption_cfg_str = 'CAPTION = {\n    "template": "nl",\n}'

resample_val = str(getattr(args, "resample", "lanczos") or "lanczos").strip().lower()
if resample_val == "nearest":
    _cloud_dec_p = os.path.join(trainer_dir, "src", "kohakumoss_data", "loader", "decode.py")
    if not (os.path.isfile(_cloud_dec_p) and '"nearest"' in Path(_cloud_dec_p).read_text(encoding="utf-8", errors="ignore")):
        print(" [Resample Guard] decode.py missing 'nearest' patch; falling back RESAMPLE -> 'box'.")
        resample_val = "box"

background_val = str(getattr(args, "background", "white") or "white").strip().lower()
if background_val not in ("white", "gray", "black"):
    background_val = "white"

if effective_text_device == "cuda-ring":
    te_kwargs_str = 'TEXT_ENCODER_KWARGS = {"path": WEIGHTS, "device": "cuda", "plan": {"memory": "ring"}}'
else:
    te_kwargs_str = f'TEXT_ENCODER_KWARGS = {{"path": WEIGHTS, "device": "{effective_text_device}"}}'

datasets_repr = pprint.pformat(cloud_dataset_entries, indent=4, width=120, sort_dicts=False)
data_cfg_content = f"""
data_root = "/tmp/workspace_dataset"
WEIGHTS = "/tmp/models"

DATASETS = {datasets_repr}
RESOLUTION_MODE = "resize"
RESAMPLE = "{resample_val}"
BACKGROUND = "{background_val}"
TARGET_AREA = {args.resolution} * {args.resolution}
UPSCALE = "never"
ASPECT_RANGE = (0.33, 3.0)
BATCHING = "tokens"
MAX_TOKENS = {max_tokens_val}
OVERLONG = "{args.overlong}"
{caption_cfg_str}
CAPTION_VARIANTS = {cap_variants_val}
SEED = {seed_val}
TEXT_DROP = {text_drop_val}
LATENT_CACHE = "offline"
TEXT_CACHE = "offline"
FLIP = {flip_val}
{te_kwargs_str}
IMAGE_ENCODER_KWARGS = {{"path": WEIGHTS, "device": "{args.vae_device}"}}
VAE_ENCODE = {{"compile": "off"}}
"""

raw_warmup = min(100, max(5, int(effective_steps * 0.05))) if (args.warmup_steps < 0 and effective_steps > 10) else max(0, int(args.warmup_steps))
if args.warmup_steps < 0 and effective_steps <= 10:
    raw_warmup = 0
warmup_steps = max(0, min(raw_warmup, max(0, int(effective_steps) - 1)))
sched_mode = args.lr_scheduler.lower() if args.lr_scheduler.lower() in ("cosine", "constant") else "cosine"
if sched_mode == "constant":
    schedule_cfg_str = f'SCHEDULE = {{\n    "mode": "constant",\n    "warmup": {warmup_steps},\n    "end": -1,\n}}'
else:
    schedule_cfg_str = f'SCHEDULE = {{\n    "mode": "cosine",\n    "warmup": {warmup_steps},\n    "end": -1,\n    "min_value": 0.1,\n}}'

grad_acc_val = max(1, int(args.grad_acc))
timestep_mu_val = float(args.timestep_mu)
timestep_mu_end_val = float(getattr(args, "timestep_mu_end", -0.15))
timestep_slide_win_val = max(0.0, float(getattr(args, "timestep_slide_window", 0.0)))
timestep_mode = args.timestep.lower()
if timestep_mode == "uniform":
    timestep_kwargs_str = 'TIMESTEP_KWARGS = {"shift": 1.0}'
elif timestep_mode == "logit_normal":
    timestep_kwargs_str = f'TIMESTEP_KWARGS = {{\n    "mu": {timestep_mu_val},\n    "s": 1.0,\n    "shift": 1.0,\n}}'
elif timestep_mode == "slide":
    if timestep_slide_win_val > 0.0:
        w = max(0.15, min(0.95, timestep_slide_win_val))
        lo_s, hi_s = max(0.001, round(1.0 - w, 4)), 0.999
        lo_e, hi_e = 0.001, min(0.999, round(w, 4))
    else:
        lo_s, hi_s, lo_e, hi_e = 0.001, 0.999, 0.001, 0.999
    timestep_kwargs_str = (
        "TIMESTEP_KWARGS = {\n"
        f'    "mu_start": {timestep_mu_val},\n'
        f'    "mu_end": {timestep_mu_end_val},\n'
        '    "s": 0.95,\n'
        '    "shift": 1.0,\n'
        f'    "total_steps": {max(1, int(effective_steps))},\n'
        f'    "low_start": {lo_s},\n'
        f'    "high_start": {hi_s},\n'
        f'    "low_end": {lo_e},\n'
        f'    "high_end": {hi_e},\n'
        '    "uniform_mix": 0.02,\n'
        "}"
    )
else:
    timestep_mode = "moss"
    timestep_kwargs_str = f'TIMESTEP_KWARGS = {{\n    "mu": {timestep_mu_val},\n    "s": 0.95,\n    "shift": 1.0,\n    "cutoff": 0.95,\n    "uniform_mix": 0.01,\n}}'

save_every_val = max(0, int(args.save_every))
resolved_save_format = "hf" if args.save_format.lower() == "lycoris" else args.save_format.lower()
weight_decay_val = max(0.0, float(args.weight_decay))
ema_raw_str = str(args.ema).strip().lower()
if ema_raw_str == "power":
    ema_cfg_line = 'EMA = {"kind": "power", "sigma_rel": [0.05, 0.10]}'
    ema_val = "power"
else:
    ema_float = max(0.0, min(0.99999, float(ema_raw_str or "0.0")))
    ema_cfg_line = f"EMA = {ema_float}"
    ema_val = ema_float

raw_sample_every = max(0, int(getattr(args, "sample_every", 0) or 0))
if effective_preset in ("6g", "8g") and raw_sample_every > 0:
    print(f" [Preview Guard] VRAM preset '{effective_preset}' (<=10GB) disables training-time sampling automatically (SAMPLE_EVERY: {raw_sample_every} -> 0).")
    effective_sample_every = 0
else:
    effective_sample_every = raw_sample_every

if effective_sample_every > 0:
    resolved_sample_prompt = str(getattr(args, "sample_prompt", "") or "").strip()
    if not resolved_sample_prompt:
        trig_part = f"{args.trigger_word}, " if args.trigger_word else ""
        resolved_sample_prompt = f"A high quality digital artwork of {trig_part}1girl, solo, expressive lighting, detailed background"
    sample_block_str = (
        f"SAMPLE_EVERY = {effective_sample_every}\n"
        f"SAMPLE_PROMPTS = {repr([resolved_sample_prompt])}\n"
        'SAMPLE_NEGATIVE = ""\n'
        "SAMPLE_STEPS = 30\n"
        "SAMPLE_CFG = 3.5\n"
        "SAMPLE_SHIFT = 5.0\n"
        "SAMPLE_SKIP_LAYERS = (22,)\n"
        f"SAMPLE_SIZE = ({args.resolution}, {args.resolution})\n"
        "SAMPLE_SEEDS = (42,)"
    )
else:
    sample_block_str = "SAMPLE_EVERY = 0"

req_teacher = str(getattr(args, "teacher_mode", "none") or "none").strip().lower()
distill_w_val = max(0.0, float(getattr(args, "distill_weight", 0.05) or 0.05))
if req_teacher == "weights":
    if effective_parallel == "pipeline":
        print(" [Teacher Guard] PARALLEL='pipeline' is incompatible with TEACHER distill; forcing TEACHER=''.")
        effective_teacher_mode = "none"
        effective_teacher_prec = "none"
        teacher_block_str = 'TEACHER = ""\nDISTILL_WEIGHT = 0.0'
    elif effective_preset in ("6g", "8g", "12g"):
        print(f" [Teacher Guard] VRAM preset '{effective_preset}' (<=12GB) cannot host resident 5B teacher; forcing TEACHER=''.")
        effective_teacher_mode = "none"
        effective_teacher_prec = "none"
        teacher_block_str = 'TEACHER = ""\nDISTILL_WEIGHT = 0.0'
    else:
        effective_teacher_mode = "weights"
        effective_teacher_prec = "int8" if effective_preset == "16g" else "auto"
        print(f" [Teacher Distill] Enabled TEACHER='weights' (DISTILL_WEIGHT={distill_w_val}, TEACHER_PRECISION='{effective_teacher_prec}')")
        teacher_block_str = (
            'TEACHER = "weights"\n'
            f"DISTILL_WEIGHT = {distill_w_val}\n"
            f'TEACHER_PRECISION = "{effective_teacher_prec}"'
        )
else:
    effective_teacher_mode = "none"
    effective_teacher_prec = "none"
    teacher_block_str = 'TEACHER = ""\nDISTILL_WEIGHT = 0.0'

int8_compute_val = bool(getattr(args, "int8_compute", False))
compile_val = str(getattr(args, "compile_mode", "off") or "off").strip().lower()
if compile_val not in ("off", "block"):
    compile_val = "off"
raw_step_rel = str(getattr(args, "step_release", "none") or "none").strip().lower()
if raw_step_rel in ("none", "empty_cache"):
    step_rel_cfg_val = f'"{raw_step_rel}"'
    step_rel_val = raw_step_rel
else:
    try:
        step_rel_n = max(1, int(float(raw_step_rel)))
        step_rel_cfg_val = str(step_rel_n)
        step_rel_val = str(step_rel_n)
    except Exception:
        step_rel_cfg_val = '"none"'
        step_rel_val = "none"

in_drop = max(0.0, min(0.99, float(args.input_dropout)))
rank_drop = max(0.0, min(0.99, float(args.rank_dropout)))
mod_drop = max(0.0, min(0.99, float(args.module_dropout)))
if args.algo in ("oft", "tlora") and args.dora:
    print(f" [Adapter Guard] ALGO='{args.algo}' does not support DoRA; forcing DORA=False.")
    args.dora = False
if args.dora and in_drop > 0.0:
    print(f" [DoRA Guard] DoRA disables input dropout; forcing input_dropout {in_drop} -> 0.0.")
    in_drop = 0.0

fp16_fix_kwargs_str = 'FP16_FIX_KWARGS = {"c": 1 / 16}' if fp16_fix_val == "online" else "FP16_FIX_KWARGS = {}"

lokr_factor_val = int(args.lokr_factor)
effective_alpha = args.alpha
loraplus_val = max(1.0, float(args.loraplus_ratio))
if args.algo == "loha":
    algo_kwargs_str = 'ALGO_KWARGS = {"use_tucker": False, "use_scalar": False, "rank_dropout_scale": False}'
elif args.algo == "lokr":
    algo_kwargs_str = (
        f'ALGO_KWARGS = {{"factor": {lokr_factor_val}, "decompose_both": {bool(args.lokr_decompose_both)}, '
        f'"full_matrix": {bool(args.lokr_full_matrix)}, "use_tucker": False, "rank_dropout_scale": False}}'
    )
elif args.algo == "oft":
    algo_kwargs_str = 'ALGO_KWARGS = {"constraint": 0.0, "rescaled": False}'
    effective_alpha = 0.0
    loraplus_val = 1.0
elif args.algo == "tlora":
    _tl_min = max(1, min(int(args.rank), int(getattr(args, "tlora_min_rank", 1) or 1)))
    _tl_alpha = max(0.1, float(getattr(args, "tlora_alpha", 1.0) or 1.0))
    algo_kwargs_str = f'ALGO_KWARGS = {{"mask_min_rank": {_tl_min}, "mask_alpha": {_tl_alpha}}}'
else:
    algo_kwargs_str = "ALGO_KWARGS = {}"
dora_detach_val = True if args.dora else False

train_cfg_content = f"""
from kohakuengine import use_config

{recipe_import}
use_config("{args.lora_name}_data.py")

VARIANT = "{arch_variant}"
RUN_NAME = "{args.lora_name}"
SEED = {seed_val}
TRANSFORMER = "{transformer_filename}"
{parallel_cfg_str}
{base_prec_str}
{memory_profile_str}
{resume_cfg_str}
{init_from_cfg_str}
{sample_block_str}
VALIDATE_EVERY = 0
INT8_COMPUTE = {int8_compute_val}
COMPILE = "{compile_val}"
STEP_RELEASE = {step_rel_cfg_val}
{teacher_block_str}
TUNE = "{args.tune}"
FP16_FIX = "{fp16_fix_val}"
{fp16_fix_kwargs_str}
PRECISION = "{effective_precision}"
ALGO = "{args.algo}"
{algo_kwargs_str}
DORA = {bool(args.dora)}
DORA_DETACH = {dora_detach_val}
TRAIN_NORMS = {bool(args.train_norms)}
DROPOUT = {{"input": {in_drop}, "rank": {rank_drop}, "module": {mod_drop}}}
PRESET = "{args.target_preset}"
LORAPLUS_RATIO = {loraplus_val}
DIM = {args.rank}
ALPHA = {effective_alpha}
STEPS = {effective_steps}
GRAD_ACC = {grad_acc_val}
OPTIMIZER = "{args.optimizer}"
LR = {args.lr}
WEIGHT_DECAY = {weight_decay_val}
WD_RULES = "{args.wd_rules}"
{ema_cfg_line}
TIMESTEP = "{timestep_mode}"
{timestep_kwargs_str}
SAVE_EVERY = {save_every_val}
SAVE_MINUTES = 0
KEEP_LAST = 2
SAVE_FORMAT = "{resolved_save_format}"
SAVE_FUSED_QKV = False
{schedule_cfg_str}
"""

data_cfg_file = os.path.join(user_cfg_dir, f"{args.lora_name}_data.py")
train_cfg_file = os.path.join(user_cfg_dir, f"{args.lora_name}.py")

with open(data_cfg_file, "w", encoding="utf-8") as f:
    f.write(data_cfg_content.strip())

with open(train_cfg_file, "w", encoding="utf-8") as f:
    f.write(train_cfg_content.strip())
print(f"Configuration written: {train_cfg_file}")

# 9. 执行前置离线双特征提取 (双离线缓存)
print(f"\n>>> Step 1/2: Caching offline Text Embeddings for '{args.lora_name}' (Device: {effective_text_device.upper()})...")
subprocess.run([
    "kogine", "run", "scripts/data/cache_text.py",
    "--config", f"configs/user/{args.lora_name}_data.py"
], check=True)

print(f"\n>>> Step 2/2: Caching offline Image Latents for '{args.lora_name}' (Device: {args.vae_device.upper()}, Res: {args.resolution}x{args.resolution})...")
subprocess.run([
    "kogine", "run", "scripts/data/cache_latents.py",
    "--config", f"configs/user/{args.lora_name}_data.py"
], check=True)

# 9.5 物理级清洗临时离线编码器旋钮
print(f"\n>>> Sanitizing {args.lora_name}_data.py on disk for moss.py strict knob validation...")
with open(data_cfg_file, "r", encoding="utf-8") as f:
    raw_cfg = f.read()

sanitized_cfg = re.sub(r'(?m)^\s*TEXT_ENCODER_KWARGS\s*=.*$', '', raw_cfg)
sanitized_cfg = re.sub(r'(?m)^\s*IMAGE_ENCODER_KWARGS\s*=.*$', '', sanitized_cfg)

with open(data_cfg_file, "w", encoding="utf-8") as f:
    f.write(sanitized_cfg.strip() + "\n")
print("Sanitization complete! Knobs TEXT_ENCODER_KWARGS and IMAGE_ENCODER_KWARGS physically removed.")

# 10. 启动核心 LoRA 深度训练（内置超时自动存盘守护 + 轻量级异步成品同步）
output_lora_dir = os.path.join(working_output_root, args.lora_name)
os.makedirs(output_lora_dir, exist_ok=True)


def _extract_ckpt_step(step_dir: str) -> int:
    st_file = os.path.join(step_dir, "state.json")
    if os.path.isfile(st_file):
        try:
            st_obj = json.loads(Path(st_file).read_text(encoding="utf-8"))
            if "step" in st_obj:
                return int(st_obj["step"])
        except Exception:
            pass
    m_st = re.search(r"step_(\d+)", os.path.basename(step_dir))
    return int(m_st.group(1)) if m_st else 0


def _resolve_run_lora_dir() -> str:
    cand = os.path.join(runs_root, "moss", args.lora_name)
    if os.path.isdir(cand):
        return cand
    alt_dirs = [
        p for p in glob.glob(f"{trainer_dir}/**/runs/moss/{args.lora_name}", recursive=True)
        if os.path.isdir(p)
    ]
    return alt_dirs[0] if alt_dirs else cand


def _format_step_adapter_name(src_filename: str, lora_name: str, step_num: int):
    low_n = str(src_filename or "").lower()
    if not low_n.endswith(".safetensors"):
        return None
    if low_n in ("trainable.safetensors", "ema.safetensors") or low_n.startswith("optim") or low_n.startswith("rng_"):
        return None
    m_ema = re.search(r"-(?:power|ema)[^/\\]*\.safetensors$", low_n)
    if m_ema:
        orig_suffix = src_filename[m_ema.start():]
        return f"{lora_name}_step{step_num:06d}{orig_suffix}"
    if "-comfy" in low_n or low_n.endswith("_comfy.safetensors"):
        return f"{lora_name}_step{step_num:06d}-comfy.safetensors"
    if "-lycoris" in low_n or low_n.endswith("_lycoris.safetensors"):
        return f"{lora_name}_step{step_num:06d}-lycoris.safetensors"
    return None


def _copy_if_updated(src: str, dst: str) -> bool:
    if not src or not os.path.isfile(src):
        return False
    try:
        src_st = os.stat(src)
        if src_st.st_size <= 0:
            return False
        if os.path.isfile(dst):
            dst_st = os.stat(dst)
            if dst_st.st_size == src_st.st_size and abs(dst_st.st_mtime - src_st.st_mtime) < 0.5:
                return False
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        return True
    except OSError:
        return False


def _working_free_bytes() -> int:
    try:
        return int(shutil.disk_usage("/kaggle/working").free)
    except Exception:
        return 10 * (1024 ** 3)


def _sync_cloud_lightweight_outputs(
    run_lora_dir: str,
    out_lora_dir: str,
    lora_name: str,
    include_step_checkpoints: bool = False,
    quiet: bool = True,
) -> tuple:
    """只将轻量成品推理权重（-comfy/-lycoris/-power/-ema）、trainable、samples 与 metrics.jsonl 同步到 /kaggle/working/output。"""
    if not run_lora_dir or not os.path.isdir(run_lora_dir):
        return 0, 0
    os.makedirs(out_lora_dir, exist_ok=True)
    ckpt_archive_dir = os.path.join(out_lora_dir, "checkpoints")
    run_ckpts_root = os.path.join(run_lora_dir, "checkpoints")

    step_records = []
    if os.path.isdir(run_ckpts_root):
        for step_dir in sorted(glob.glob(os.path.join(run_ckpts_root, "step_*"))):
            if not os.path.isdir(step_dir) or step_dir.endswith(".partial"):
                continue
            try:
                s_num = _extract_ckpt_step(step_dir)
                exp_dir = os.path.join(step_dir, "export")
                comfy_f, lyco_f, ema_exports = None, None, []
                if os.path.isdir(exp_dir):
                    for sf in sorted(glob.glob(os.path.join(exp_dir, "*.safetensors"))):
                        if not os.path.isfile(sf) or os.path.getsize(sf) <= 0:
                            continue
                        low_n = os.path.basename(sf).lower()
                        if "-ema" in low_n or "-power" in low_n:
                            ema_exports.append(sf)
                        elif "-comfy" in low_n or low_n.endswith("_comfy.safetensors"):
                            comfy_f = sf
                        elif "-lycoris" in low_n or low_n.endswith("_lycoris.safetensors"):
                            lyco_f = sf
                train_f = os.path.join(step_dir, "trainable.safetensors")
                train_f = train_f if (os.path.isfile(train_f) and os.path.getsize(train_f) > 0) else None
                ref_f = comfy_f or lyco_f or (ema_exports[0] if ema_exports else None) or train_f
                if ref_f and os.path.isfile(ref_f):
                    step_records.append((s_num, os.path.getmtime(ref_f), comfy_f, lyco_f, train_f, ema_exports))
                    if include_step_checkpoints and _working_free_bytes() > 3 * (1024 ** 3):
                        for step_src in [x for x in (comfy_f, lyco_f, *ema_exports) if x]:
                            arc_name = _format_step_adapter_name(os.path.basename(step_src), lora_name, s_num)
                            if arc_name and _working_free_bytes() > 2 * (1024 ** 3):
                                _copy_if_updated(step_src, os.path.join(ckpt_archive_dir, arc_name))
            except OSError:
                continue

    final_exp_dir = os.path.join(run_lora_dir, "export")
    if os.path.isdir(final_exp_dir):
        f_comfy, f_lyco, f_ema_exports, f_step = None, None, [], 0
        for sf in sorted(glob.glob(os.path.join(final_exp_dir, "*.safetensors"))):
            try:
                if not os.path.isfile(sf) or os.path.getsize(sf) <= 0:
                    continue
                info = _inspect_safetensors(sf)
                if info.get("step"):
                    f_step = max(f_step, int(info["step"]))
                low_n = os.path.basename(sf).lower()
                if "-ema" in low_n or "-power" in low_n:
                    f_ema_exports.append(sf)
                elif "-comfy" in low_n or low_n.endswith("_comfy.safetensors"):
                    f_comfy = sf
                elif "-lycoris" in low_n or low_n.endswith("_lycoris.safetensors"):
                    f_lyco = sf
            except OSError:
                continue
        ref_top = f_comfy or f_lyco or (f_ema_exports[0] if f_ema_exports else None)
        if ref_top and os.path.isfile(ref_top):
            step_records.append((f_step, os.path.getmtime(ref_top), f_comfy, f_lyco, None, f_ema_exports))

    step_records.sort(key=lambda x: (x[0], x[1]))
    actual_step = int(step_records[-1][0]) if step_records else 0

    best_targets = {
        f"{lora_name}-comfy.safetensors": None,
        f"{lora_name}-lycoris.safetensors": None,
        f"{lora_name}-trainable.safetensors": None,
    }
    latest_ema_adapters = []
    for _sn, _mt, cf, lf, tf, ema_exps in step_records:
        if cf:
            best_targets[f"{lora_name}-comfy.safetensors"] = cf
        if lf:
            best_targets[f"{lora_name}-lycoris.safetensors"] = lf
        if tf:
            best_targets[f"{lora_name}-trainable.safetensors"] = tf
        if ema_exps:
            latest_ema_adapters = list(ema_exps)
    for ema_sf in latest_ema_adapters:
        best_targets[os.path.basename(ema_sf)] = ema_sf

    synced_count = 0
    for dest_name, src_sf in best_targets.items():
        if src_sf and os.path.isfile(src_sf):
            dest = os.path.join(out_lora_dir, dest_name)
            changed = _copy_if_updated(src_sf, dest)
            if changed and not quiet:
                print(f" - Archiving {src_sf} -> {dest}")
            if os.path.isfile(dest):
                synced_count += 1

    samples_src_dir = os.path.join(run_lora_dir, "samples")
    if os.path.isdir(samples_src_dir):
        for root_s, _, files_s in os.walk(samples_src_dir):
            for fn_s in files_s:
                if os.path.splitext(fn_s)[1].lower() in (".png", ".jpg", ".jpeg", ".webp"):
                    src_sp = os.path.join(root_s, fn_s)
                    rel_sp = os.path.relpath(src_sp, samples_src_dir)
                    _copy_if_updated(src_sp, os.path.join(out_lora_dir, "samples", rel_sp))

    preferred_metrics = os.path.join(run_lora_dir, "metrics.jsonl")
    if os.path.isfile(preferred_metrics):
        _copy_if_updated(preferred_metrics, os.path.join(out_lora_dir, "metrics.jsonl"))
        _copy_if_updated(preferred_metrics, "/kaggle/working/metrics.jsonl")

    return synced_count, actual_step


pause_signal_file = "/tmp/.pause_request"
if os.path.exists(pause_signal_file):
    try:
        os.remove(pause_signal_file)
    except Exception:
        pass
os.environ["KOHAKUMOSS_PAUSE_FILE"] = pause_signal_file

max_run_min = max(0, int(getattr(args, "max_run_minutes", 540)))
guard_stop, guard_state = _start_max_runtime_guard(max_run_min, pause_signal_file, SCRIPT_START_MONOTONIC)
if max_run_min > 0:
    print(f" [Auto-Save Guard] Enabled runtime budget guard: {max_run_min} minutes (auto-save & archive before Kaggle 12h limit).")

sync_stop_evt = threading.Event()


def _cloud_lightweight_sync_worker():
    while not sync_stop_evt.wait(20.0):
        try:
            _sync_cloud_lightweight_outputs(
                _resolve_run_lora_dir(),
                output_lora_dir,
                args.lora_name,
                include_step_checkpoints=False,
                quiet=True,
            )
        except Exception:
            pass


threading.Thread(target=_cloud_lightweight_sync_worker, daemon=True).start()

print(f"\n>>> Starting {effective_steps}-step Deep LoRA Training Loop: '{args.lora_name}' (Mode={train_mode.upper()}, Variant={selected_variant.upper()}, VRAM={effective_preset}, Res={args.resolution})...")
start_time = time.time()
train_cmd = [
    "kogine", "run", "scripts/train/moss.py",
    "--config", f"configs/user/{args.lora_name}.py"
]
print("Executing command:", " ".join(train_cmd))
try:
    subprocess.run(train_cmd, check=True)
finally:
    guard_stop.set()
    sync_stop_evt.set()
elapsed = time.time() - start_time
guard_note = " [Stopped gracefully by Auto-Save Guard]" if guard_state.get("triggered") else ""
print(f" [OK] Core training completed in {elapsed / 60:.2f} minutes ({elapsed / max(1, effective_steps - resumed_step):.2f} s/step){guard_note}!")

# 11. 归档轻量成品权重并按需保留最新无损续训断点（严防 20GB /kaggle/working 爆盘）
print("\n>>> Locating and packaging lightweight .safetensors exports...")
run_lora_dir = _resolve_run_lora_dir()
run_ckpts_root = os.path.join(run_lora_dir, "checkpoints")
final_exp_dir = os.path.join(run_lora_dir, "export")

copied_weights, actual_final_step = _sync_cloud_lightweight_outputs(
    run_lora_dir,
    output_lora_dir,
    args.lora_name,
    include_step_checkpoints=True,
    quiet=False,
)

if copied_weights == 0:
    fallback_sfs = glob.glob(f"{runs_root}/moss/{args.lora_name}/**/*.safetensors", recursive=True) + \
                   glob.glob("/kaggle/working/runs/**/*.safetensors", recursive=True)
    fallback_sfs = [
        f for f in set(fallback_sfs)
        if "/tmp/models" not in f
        and "ema_snapshots" not in f.replace("\\", "/").lower()
        and os.path.isfile(f)
        and os.path.getsize(f) > 0
        and not os.path.basename(f).lower().startswith("optim")
        and os.path.basename(f).lower() != "ema.safetensors"
        and "moss_image" not in os.path.basename(f).lower()
        and "qwen" not in os.path.basename(f).lower()
        and "flux2" not in os.path.basename(f).lower()
    ]
    fallback_sfs.sort(key=lambda x: os.path.getmtime(x))
    for sf in fallback_sfs:
        fname = os.path.basename(sf)
        sf_lower = fname.lower()
        if "-power" in sf_lower or "-ema" in sf_lower:
            dest_name = fname
        elif "-comfy" in sf_lower or sf_lower.endswith("_comfy.safetensors"):
            dest_name = f"{args.lora_name}-comfy.safetensors"
        elif "-lycoris" in sf_lower or sf_lower.endswith("_lycoris.safetensors"):
            dest_name = f"{args.lora_name}-lycoris.safetensors"
        elif sf_lower == "trainable.safetensors":
            dest_name = f"{args.lora_name}-trainable.safetensors"
        else:
            continue
        dest = os.path.join(output_lora_dir, dest_name)
        print(f" - Archiving (fallback) {sf} -> {dest}")
        shutil.copy2(sf, dest)

metrics_out_path = os.path.join(output_lora_dir, "metrics.jsonl")
if not os.path.isfile(metrics_out_path):
    metrics_candidates = sorted(glob.glob(f"{runs_root}/**/metrics.jsonl", recursive=True))
    if metrics_candidates:
        _copy_if_updated(metrics_candidates[0], metrics_out_path)
        _copy_if_updated(metrics_candidates[0], "/kaggle/working/metrics.jsonl")
if os.path.isfile(metrics_out_path):
    print(f" - Archiving metrics trace -> {metrics_out_path} & /kaggle/working/metrics.jsonl")

stopped_early = bool(guard_state.get("triggered", False)) or (actual_final_step > 0 and actual_final_step < effective_steps)
should_preserve_resume = bool(getattr(args, "keep_cloud_resume", False)) or stopped_early
resume_preserved = False

if should_preserve_resume and os.path.isdir(run_ckpts_root):
    ckpt_dirs = sorted(
        [
            d for d in glob.glob(os.path.join(run_ckpts_root, "step_*"))
            if os.path.isdir(d) and not d.endswith(".partial") and os.path.isfile(os.path.join(d, "state.json"))
        ],
        key=lambda d: (_extract_ckpt_step(d), os.path.getmtime(d)),
    )
    if ckpt_dirs:
        latest_ckpt = ckpt_dirs[-1]
        ckpt_bytes = 0
        for r_c, dirs_c, files_c in os.walk(latest_ckpt):
            if os.path.basename(r_c) == "export":
                dirs_c[:] = []
                continue
            for fn_c in files_c:
                fp_c = os.path.join(r_c, fn_c)
                if os.path.isfile(fp_c):
                    ckpt_bytes += os.path.getsize(fp_c)
        free_b = _working_free_bytes()
        if free_b > ckpt_bytes + 2 * (1024 ** 3):
            dst_resume_step = os.path.join(working_resume_root, args.lora_name, os.path.basename(latest_ckpt))
            if os.path.isdir(dst_resume_step):
                shutil.rmtree(dst_resume_step, ignore_errors=True)
            os.makedirs(os.path.dirname(dst_resume_step), exist_ok=True)
            shutil.copytree(latest_ckpt, dst_resume_step, ignore=shutil.ignore_patterns("export"))
            resume_preserved = True
            reason_tag = "auto-save guard / early stop" if stopped_early else "--keep_cloud_resume"
            print(
                f" [Resume Preserved] Saved latest lossless checkpoint ({ckpt_bytes / (1024**2):.1f} MB) -> "
                f"{dst_resume_step} (trigger: {reason_tag})"
            )
        else:
            print(
                f" [Resume Skip] Not enough free space in /kaggle/working ({free_b / (1024**3):.2f} GiB free vs "
                f"{ckpt_bytes / (1024**3):.2f} GiB ckpt + 2 GiB buffer); skipped resume_latest copy to protect outputs."
            )

summary_data = {
    "lora_name": args.lora_name,
    "pipeline_version": APP_VERSION,
    "train_mode": train_mode,
    "trigger_word": args.trigger_word if args.trigger_word else "(None)",
    "steps": effective_steps,
    "actual_final_step": actual_final_step,
    "resumed_from_step": resumed_step,
    "keep_cloud_resume": bool(getattr(args, "keep_cloud_resume", False)),
    "resume_preserved": resume_preserved,
    "repeats": args.repeats,
    "epochs": args.epochs,
    "rank": args.rank,
    "alpha": effective_alpha,
    "algo": args.algo,
    "lokr_factor": lokr_factor_val,
    "lokr_full_matrix": bool(args.lokr_full_matrix),
    "lokr_decompose_both": bool(args.lokr_decompose_both),
    "train_norms": bool(args.train_norms),
    "dropout": {"input": in_drop, "rank": rank_drop, "module": mod_drop},
    "dora": bool(args.dora),
    "dora_detach": dora_detach_val,
    "target_preset": args.target_preset,
    "loraplus_ratio": loraplus_val,
    "dataset_mode": "multi_subset" if cloud_subsets_summary else "single",
    "dataset_source": dataset_source_desc,
    "dataset_audit": cloud_audit_summary,
    "subsets": cloud_subsets_summary,
    "max_run_minutes": max_run_min,
    "stopped_by_time_guard": bool(guard_state.get("triggered", False)),
    "optimizer": args.optimizer,
    "learning_rate": args.lr,
    "lr_scheduler": sched_mode,
    "warmup_steps": warmup_steps,
    "weight_decay": weight_decay_val,
    "wd_rules": args.wd_rules,
    "ema": ema_val,
    "model_variant": selected_variant,
    "arch_variant": arch_variant,
    "backbone_file": transformer_filename,
    "base_quant": "int8" if is_int8_transformer else "full",
    "vram_preset": effective_preset,
    "memory_profile": resolved_profile_name,
    "resolution": args.resolution,
    "resample": resample_val,
    "background": background_val,
    "tlora_min_rank": max(1, int(getattr(args, "tlora_min_rank", 1) or 1)),
    "tlora_alpha": float(getattr(args, "tlora_alpha", 1.0) or 1.0),
    "precision": effective_precision,
    "base_precision": effective_base_prec,
    "grad_acc": grad_acc_val,
    "timestep": timestep_mode,
    "timestep_mu": timestep_mu_val,
    "timestep_mu_end": timestep_mu_end_val,
    "timestep_slide_window": timestep_slide_win_val,
    "text_drop": text_drop_val,
    "flip": flip_val,
    "seed": seed_val,
    "save_format": resolved_save_format,
    "tune": args.tune,
    "overlong": args.overlong,
    "active_gpus": active_gpus,
    "parallel": effective_parallel,
    "max_tokens": max_tokens_val,
    "fp16_fix": fp16_fix_val,
    "text_device": effective_text_device,
    "vae_device": args.vae_device,
    "caption_template": effective_caption_tpl,
    "caption_p_nl": p_nl_val,
    "caption_variants": cap_variants_val,
    "int8_compute": int8_compute_val,
    "compile_mode": compile_val,
    "step_release": step_rel_val,
    "sample_every": effective_sample_every,
    "teacher_mode": effective_teacher_mode,
    "teacher_precision": effective_teacher_prec,
    "distill_weight": distill_w_val,
    "training_date": time.strftime("%Y-%m-%d %H:%M:%S")
}
summary_file = os.path.join(output_lora_dir, "training_summary.json")
with open(summary_file, "w", encoding="utf-8") as sf:
    json.dump(summary_data, sf, indent=2, ensure_ascii=False)

# 构建去重轻量化结果 ZIP（仅收纳顶层成品权重、training_summary.json、metrics.jsonl 与 samples/，绝不重复塞入 checkpoints/）
archive_zip = f"/kaggle/working/{args.lora_name}_lora_results.zip"
zip_entries = []
for fn_top in sorted(os.listdir(output_lora_dir)):
    fp_top = os.path.join(output_lora_dir, fn_top)
    if os.path.isfile(fp_top):
        zip_entries.append((fp_top, fn_top))
samples_out_dir = os.path.join(output_lora_dir, "samples")
if os.path.isdir(samples_out_dir):
    for r_s, _, f_s in os.walk(samples_out_dir):
        for fn_s in sorted(f_s):
            fp_s = os.path.join(r_s, fn_s)
            if os.path.isfile(fp_s):
                zip_entries.append((fp_s, os.path.relpath(fp_s, output_lora_dir).replace("\\", "/")))

est_zip_bytes = sum(os.path.getsize(fp) for fp, _ in zip_entries)
free_working_bytes = _working_free_bytes()
if zip_entries and free_working_bytes > est_zip_bytes + 2 * (1024 ** 3):
    with zipfile.ZipFile(archive_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src_f, arc_n in zip_entries:
            zf.write(src_f, arc_n)
    print(f"\nFinal archive created: {archive_zip} (Size: {os.path.getsize(archive_zip) / (1024**2):.2f} MB)")
elif zip_entries:
    print(
        f"\n[Archive Guard] Low free space in /kaggle/working ({free_working_bytes / (1024**3):.2f} GiB free); "
        f"skipped duplicate {os.path.basename(archive_zip)} (flat weights remain ready in {output_lora_dir})."
    )

# 兼容清理历史遗留的 /kaggle/working/runs 冗余大状态目录
legacy_working_runs = "/kaggle/working/runs"
if os.path.isdir(legacy_working_runs) and not os.path.islink(legacy_working_runs):
    for heavy_root in glob.glob(os.path.join(legacy_working_runs, "moss", "*", "checkpoints")):
        ckpt_dirs = sorted(
            [d for d in glob.glob(os.path.join(heavy_root, "step_*")) if os.path.isdir(d)],
            key=lambda d: (_extract_ckpt_step(d), os.path.getmtime(d)),
        )
        for old_dir in ckpt_dirs:
            shutil.rmtree(old_dir, ignore_errors=True)
    for extra_heavy in glob.glob(os.path.join(legacy_working_runs, "moss", "*", "ema_snapshots")):
        shutil.rmtree(extra_heavy, ignore_errors=True)
    for extra_exp in glob.glob(os.path.join(legacy_working_runs, "moss", "*", "export")):
        shutil.rmtree(extra_exp, ignore_errors=True)
print("=" * 75)
print(f">>> MOSS-Image Deep LoRA Training '{args.lora_name}' Finished Successfully! <<<")
print("=" * 75)
