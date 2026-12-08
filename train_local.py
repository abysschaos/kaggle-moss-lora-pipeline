import os
import sys
import re
import glob
import importlib.metadata
import importlib.util
import json
import pprint
import shutil
import argparse
import subprocess
import time
from pathlib import Path

# Windows 下彻底禁止内部子进程 (pip/git/kogine) 闪烁弹出 CMD 黑框
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# 确保当前 Python 解释器配套的 Scripts 目录进入系统 PATH，保障 kogine、accelerate 等 CLI 工具顺利执行
py_scripts_dir = Path(sys.executable).parent / "Scripts"
if py_scripts_dir.exists():
    os.environ["PATH"] = str(py_scripts_dir) + os.pathsep + os.environ.get("PATH", "")

# 防御 Windows 中文用户名路径导致 Triton / TorchInductor 发生 UnicodeDecodeError 崩溃
# 优先使用纯 ASCII 根路径（如 C:/tmp/moss_pipeline），彻底阻绝 Triton C++ getenv utf-8 致命解析异常
root_c = Path("C:/tmp/moss_pipeline")
try:
    root_c.mkdir(parents=True, exist_ok=True)
    safe_temp_dir = root_c
except Exception:
    safe_temp_dir = (Path(__file__).resolve().parent / "workspace" / "temp").resolve()
    safe_temp_dir.mkdir(parents=True, exist_ok=True)

for sub_name in ["triton", "dump", "override", "inductor"]:
    (safe_temp_dir / sub_name).mkdir(parents=True, exist_ok=True)

safe_temp_posix = safe_temp_dir.as_posix()
os.environ["TEMP"] = safe_temp_posix
os.environ["TMP"] = safe_temp_posix
os.environ["TRITON_CACHE_DIR"] = f"{safe_temp_posix}/triton"
os.environ["TRITON_DUMP_DIR"] = f"{safe_temp_posix}/dump"
os.environ["TRITON_OVERRIDE_DIR"] = f"{safe_temp_posix}/override"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{safe_temp_posix}/inductor"

def _load_app_version() -> str:
    """读取项目根目录 VERSION 单一版本信源，缺失时安全回退默认版本号。"""
    ver_file = Path(__file__).resolve().parent / "VERSION"
    try:
        ver = ver_file.read_text(encoding="utf-8").strip()
        if ver:
            return ver
    except Exception:
        pass
    return "1.10.6"


APP_VERSION = _load_app_version()


def print_banner(msg: str):
    width = 78
    print("=" * width)
    print(f">>> {msg}")
    print("=" * width)

def sanitize_path(p: str) -> str:
    """标准化路径为 POSIX 正斜杠格式，防止在生成的 Python 配置文件中发生反斜杠转义错误。"""
    return Path(p).resolve().as_posix()

def find_broad_comfy_paths():
    """全自动宽域智能检索本地 ComfyUI 模型库与 Python 解释器路径（覆盖全盘符、extra_model_paths.yaml 与主流整合包）。"""
    found_models = []
    found_pythons = []
    try:
        from core.env_manager import discover_ai_model_roots, discover_python_candidates

        found_models = discover_ai_model_roots("", include_drive_scan=True)
        py_cands = discover_python_candidates("", "", include_drive_scan=True)
        found_pythons = [Path(c["path"]) for c in py_cands if c.get("path")]
        if found_models or found_pythons:
            return found_models, found_pythons
    except Exception:
        pass

    # 回退保底逻辑（严格基于脚本所在目录而非当前工作目录）
    project_root = Path(__file__).resolve().parent
    candidates = []
    for env_key in ["COMFYUI_PATH", "COMFY_PATH", "COMFYUI_MODELS", "KOHAKUMOSS_WEIGHTS"]:
        val = os.environ.get(env_key)
        if val and os.path.exists(val):
            p = Path(val)
            if p.is_dir() and p not in candidates:
                candidates.append(p)
    for parent in [project_root, project_root.parent, project_root.parent.parent]:
        try:
            for p in parent.glob("*[Cc]omfy*"):
                if p.is_dir() and p not in candidates:
                    candidates.append(p)
        except Exception:
            pass
    for base in candidates:
        for m_pat in ["models", "ComfyUI/models", "*/ComfyUI/models"]:
            for m in base.glob(m_pat):
                if m.is_dir() and m not in found_models:
                    found_models.append(m)
        for py_pat in ["python/python.exe", "python_embeded/python.exe", "python_embedded/python.exe", "venv/Scripts/python.exe", "*/python/python.exe", "*/python_embeded/python.exe"]:
            for py in base.glob(py_pat):
                if py.is_file() and py not in found_pythons:
                    found_pythons.append(py)
    return found_models, found_pythons

def _get_host_ram_gb() -> float:
    """探测主机物理内存容量 (GB)，用于智能决定 CPU 离线文本特征提取是否优先选用 BF16 权重。"""
    try:
        import ctypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = _MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            return mem.ullTotalPhys / (1024 ** 3)
    except Exception:
        pass
    return 16.0


def _resolve_base_precision_cfg(req_base_prec: str, is_int8_file: bool, sm_major: int, sm_minor: int) -> tuple:
    """校验并生成 BASE_PRECISION 与配套 FP8_DGRAD 配置字符串。"""
    req = (req_base_prec or "auto").lower()
    sm_ok_fp8 = (sm_major > 8) or (sm_major == 8 and sm_minor >= 9)
    if is_int8_file:
        if req in ("fp8", "fp8_compute"):
            print(
                f" [Base Precision Guard] Pre-quantized int8_convrot backbone cannot run as '{req}'. "
                "Automatically falling back to 'int8'."
            )
            return "int8", 'BASE_PRECISION = "int8"'
        if req == "compute":
            return "compute", 'BASE_PRECISION = "compute"'
        return "int8", 'BASE_PRECISION = "int8"'

    # 16-bit (bf16 / fp16) 底模分支
    if req == "int8":
        return "int8", 'BASE_PRECISION = "int8"'
    if req == "fp8":
        if sm_ok_fp8:
            return "fp8", 'BASE_PRECISION = "fp8"'
        print(
            f" [Base Precision Guard] GPU compute capability sm{sm_major}{sm_minor} < sm89 (Ada/Blackwell). "
            "FP8 requires RTX 40/50 series -> falling back to 'int8'."
        )
        return "int8", 'BASE_PRECISION = "int8"'
    if req == "fp8_compute":
        if sm_ok_fp8:
            return "fp8_compute", 'BASE_PRECISION = "fp8_compute"\nFP8_DGRAD = "16bit"'
        print(
            f" [Base Precision Guard] GPU compute capability sm{sm_major}{sm_minor} < sm89 (Ada/Blackwell). "
            "fp8_compute requires RTX 40/50 series -> falling back to 'int8'."
        )
        return "int8", 'BASE_PRECISION = "int8"'
    if req == "compute":
        return "compute", 'BASE_PRECISION = "compute"'
    return "auto", ""


def _match_ranked_safetensors(files: list, rules: list):
    """按优先级规则列表（精确通配或关键词组合）在已扫描模型列表中大小写不敏感匹配最优文件。"""
    import fnmatch

    lowered = [(p, p.name.lower()) for p in files]
    for pattern in rules:
        pat_l = pattern.lower()
        for path_obj, fname in lowered:
            if fnmatch.fnmatch(fname, pat_l):
                return path_obj
    return None


def _is_excluded_model_path(sf_path: Path, root_dir: Path) -> bool:
    """排除 loras/controlnet/embeddings 等非底座目录，防止 LoRA 文件被误识别为 5B 底模。"""
    excluded = {"loras", "lora", "lycoris", "embeddings", "embedding", "controlnet", "hypernetworks", "upscale_models", "esrgan", "ipadapter"}
    try:
        rel_parts = [part.lower() for part in sf_path.relative_to(root_dir).parts[:-1]]
        return any(part in excluded for part in rel_parts)
    except Exception:
        return any(part.lower() in excluded for part in sf_path.parts[:-1])


def probe_local_models(
    comfy_models_dir: str = None,
    prefer_bf16_te: bool = False,
    enforce_min_size: bool = False,
) -> dict:
    """
    智能检索本地已有的 MOSS-Image 底模、文本编码器与 VAE（优先指定目录、extra_model_paths.yaml 与 ./models，
    缺失时宽域扫盘；主动过滤 loras/controlnet 目录，支持可选体积阈值防误匹配）。
    """
    found = {
        "transformer": None,
        "text_encoder": None,
        "vae": None,
        "base_weights_dir": None,
    }

    heal_candidates = [
        "moss_image_heal_int8_convrot.safetensors",
        "moss_image_base_int8_convrot.safetensors",
        "moss_image_sft_int8_convrot.safetensors",
        "*moss*image*heal*int8*.safetensors",
        "*moss*image*base*int8*.safetensors",
        "*moss*image*sft*int8*.safetensors",
        "*moss*image*fp8*.safetensors",
        "moss_image_heal_bf16.safetensors",
        "moss_image_heal_fp16.safetensors",
        "moss_image_base_bf16.safetensors",
        "moss_image_sft_bf16.safetensors",
        "*moss*image*heal*.safetensors",
        "*moss*image*base*.safetensors",
        "*moss*image*sft*.safetensors",
        "moss_image*.safetensors",
    ]
    if prefer_bf16_te:
        text_candidates = [
            "qwen3.5_9b_bf16.safetensors",
            "qwen3.5_9b.safetensors",
            "qwen3.5_9b_int8_convrot.safetensors",
            "*qwen*3.5*9b*bf16*.safetensors",
            "*qwen*3.5*9b*int8*.safetensors",
            "*qwen*3.5*9b*w4a8*.safetensors",
            "*qwen*3.5*9b*.safetensors",
        ]
    else:
        text_candidates = [
            "qwen3.5_9b_int8_convrot.safetensors",
            "qwen3.5_9b_bf16.safetensors",
            "qwen3.5_9b.safetensors",
            "*qwen*3.5*9b*int8*.safetensors",
            "*qwen*3.5*9b*bf16*.safetensors",
            "*qwen*3.5*9b*w4a8*.safetensors",
            "*qwen*3.5*9b*.safetensors",
        ]
    vae_candidates = [
        "flux2-vae_small.safetensors",
        "flux2-vae.safetensors",
        "*flux2*vae*small*.safetensors",
        "*flux2*vae*.safetensors",
        "*moss*vae*.safetensors",
        "ae.safetensors",
    ]

    min_bytes = {
        "transformer": 1_500_000_000 if enforce_min_size else 0,
        "text_encoder": 1_500_000_000 if enforce_min_size else 0,
        "vae": 50_000_000 if enforce_min_size else 0,
    }

    def _filter_by_size(files: list, threshold: int) -> list:
        if threshold <= 0:
            return files
        kept = []
        for f in files:
            try:
                if f.stat().st_size >= threshold:
                    kept.append(f)
            except OSError:
                pass
        return kept

    def _scan_root_dirs(dirs_to_scan: list):
        for sdir in dirs_to_scan:
            if not sdir.exists():
                continue
            try:
                raw_sf = sorted(sdir.rglob("*.safetensors"))
            except Exception:
                raw_sf = []
            all_sf = [p for p in raw_sf if not _is_excluded_model_path(p, sdir)]
            if not all_sf:
                continue
            if not found["transformer"]:
                found["transformer"] = _match_ranked_safetensors(_filter_by_size(all_sf, min_bytes["transformer"]), heal_candidates)
            if not found["text_encoder"]:
                found["text_encoder"] = _match_ranked_safetensors(_filter_by_size(all_sf, min_bytes["text_encoder"]), text_candidates)
            if not found["vae"]:
                # ae.safetensors 仅匹配 vae 目录下的文件或显式带 flux2/moss 名称的文件
                vae_pool = [
                    p for p in _filter_by_size(all_sf, min_bytes["vae"])
                    if p.name.lower() != "ae.safetensors" or "vae" in str(p.parent).lower()
                ]
                found["vae"] = _match_ranked_safetensors(vae_pool, vae_candidates)
            if found["transformer"] and found["text_encoder"] and found["vae"]:
                return True
        return False

    project_root = Path(__file__).resolve().parent
    primary_dirs = []
    if comfy_models_dir and os.path.exists(comfy_models_dir):
        cm_path = Path(comfy_models_dir).resolve()
        primary_dirs.append(cm_path)
        try:
            from core.env_manager import parse_comfy_extra_model_paths

            for yroot in (cm_path, cm_path.parent, cm_path / "ComfyUI"):
                for extra_d in parse_comfy_extra_model_paths(yroot):
                    if extra_d not in primary_dirs:
                        primary_dirs.append(extra_d)
        except Exception:
            pass
    local_models = (project_root / "models").resolve()
    if local_models.exists() and local_models not in primary_dirs:
        primary_dirs.append(local_models)

    if _scan_root_dirs(primary_dirs):
        return found

    broad_models, _ = find_broad_comfy_paths()
    extra_dirs = [bm.resolve() for bm in broad_models if bm.resolve() not in primary_dirs]
    _scan_root_dirs(extra_dirs)
    return found

def apply_compatibility_patches(trainer_dir: Path):
    """为本地环境注入全套自愈补丁，解决 PyTorch 2.11 加速器接口缺失与调度器防御断言。"""
    print_banner("Applying Environment and Compatibility Patches")
    
    # 1. 放宽 pyproject.toml 中的 torch 版本限制（兼容 torch<... 与 torch>=2.13,<2.15）
    pyproject_path = trainer_dir / "pyproject.toml"
    if pyproject_path.exists():
        content = pyproject_path.read_text(encoding="utf-8")
        patched = re.sub(r'\"torch[^\"a-zA-Z]*[^\"]*\"', '\"torch>=2.0\"', content)
        if patched == content:
            patched = re.sub(r'\"torch[<>!=~][^\"]*\"', '\"torch>=2.0\"', content)
        pyproject_path.write_text(patched, encoding="utf-8")
        print(" [OK] Relaxed pyproject.toml torch version constraint.")

    # 2. 遍历源码替换 empty_host_cache 调用
    patched_count = 0
    for py_file in trainer_dir.rglob("*.py"):
        try:
            code = py_file.read_text(encoding="utf-8", errors="ignore")
            if "empty_host_cache" in code:
                patched_code = re.sub(
                    r'torch\.accelerator\.empty_host_cache\(\)',
                    "getattr(torch.accelerator, 'empty_host_cache', getattr(getattr(torch, 'accelerator', None), 'empty_cache', getattr(torch.cuda, 'empty_cache', lambda: None)))()",
                    code
                )
                py_file.write_text(patched_code, encoding="utf-8")
                patched_count += 1
        except Exception as e:
            print(f" Warning patching {py_file}: {e}")
    print(f" [OK] Patched empty_host_cache calls across {patched_count} source files.")

    # 3. 幂等修补 objective.py 调度器字典防护（防止重复运行产生冗余嵌套）
    obj_check_file = trainer_dir / "src" / "kohakumoss" / "training" / "checks" / "objective.py"
    if obj_check_file.exists():
        try:
            content = obj_check_file.read_text(encoding="utf-8")
            patched = re.sub(
                r'raw_end = sub\.get\("end", -1\)(?:\s+if isinstance\(sub, dict\) else -1)*',
                'raw_end = sub.get("end", -1) if isinstance(sub, dict) else -1',
                content,
            )
            patched = re.sub(
                r'warmup = sub\.get\("warmup", 0\)(?:\s+if isinstance\(sub, dict\) else 0)*',
                'warmup = sub.get("warmup", 0) if isinstance(sub, dict) else 0',
                patched,
            )
            if patched != content:
                obj_check_file.write_text(patched, encoding="utf-8")
            print(" [OK] Patched objective.py for schedule defensive checks.")
        except Exception as e:
            print(f" Warning patching objective.py: {e}")

    # 4. 为 native.py 注入【随时保存当前进度并优雅暂停】钩子 (KOHAKUMOSS_PAUSE_FILE)
    native_driver_file = trainer_dir / "src" / "kohakumoss" / "training" / "drivers" / "native.py"
    if native_driver_file.exists():
        try:
            content = native_driver_file.read_text(encoding="utf-8")
            if "KOHAKUMOSS_PAUSE_FILE" not in content:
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
                    "                print(f'\\n[Pause & Save] Detected user pause request at step {state.step}! Saving checkpoint and exporting current weights...', flush=True)\n"
                    "                self.checkpoints.save(state.step, self.parts(state))\n"
                    "                break"
                )
                if target_line in content:
                    patched = content.replace(target_line, pause_hook, 1)
                    native_driver_file.write_text(patched, encoding="utf-8")
                    print(" [OK] Injected graceful Pause & Save hook into drivers/native.py.")
        except Exception as e:
            print(f" Warning patching native.py: {e}")

    # 5. 为 entry.py 注入 EMA 真实平滑权重导出钩子（上游默认仅导出 raw trainable，开启 EMA>0 时同步产出 -ema*-comfy/-lycoris）
    entry_file = trainer_dir / "src" / "kohakumoss" / "training" / "entry.py"
    if entry_file.exists():
        try:
            content = entry_file.read_text(encoding="utf-8")
            if "MOSS_PIPELINE_PATCH_EMA_EXPORT" not in content:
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
                if target_export_block in content:
                    patched_entry = content.replace(target_export_block, ema_export_block, 1)
                    compile(patched_entry, str(entry_file), "exec")
                    entry_file.write_text(patched_entry, encoding="utf-8")
                    print(" [OK] Injected real EMA adapter export hook into training/entry.py.")
        except Exception as e:
            print(f" Warning patching entry.py for EMA export: {e}")

    # 6. 为 loader/decode.py 注入 nearest 最邻近插值支持（像素/硬边 LoRA 防糊边且避开 reducing_gap 参数报错）
    decode_file = trainer_dir / "src" / "kohakumoss_data" / "loader" / "decode.py"
    if decode_file.exists():
        try:
            d_content = decode_file.read_text(encoding="utf-8")
            if "MOSS_PIPELINE_PATCH_NEAREST_RESAMPLE" not in d_content:
                d_new = d_content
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
                if target_map in d_new and target_resize in d_new:
                    d_new = d_new.replace(target_map, repl_map, 1).replace(target_resize, repl_resize, 1)
                    compile(d_new, str(decode_file), "exec")
                    decode_file.write_text(d_new, encoding="utf-8")
                    print(" [OK] Injected nearest-neighbor RESAMPLE support into loader/decode.py.")
        except Exception as e:
            print(f" Warning patching decode.py for nearest resample: {e}")

    # 7. 为 caption/template.py 注入 NaturalTemplate.p_short 支持，激活 train.jsonl 中 "short" 短句字段
    tpl_file = trainer_dir / "src" / "kohakumoss_data" / "caption" / "template.py"
    if tpl_file.exists():
        try:
            t_content = tpl_file.read_text(encoding="utf-8")
            if "MOSS_PIPELINE_PATCH_JSONL_SHORT_NL" not in t_content:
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
                if target_nl in t_content:
                    t_new = t_content.replace(target_nl, repl_nl, 1)
                    compile(t_new, str(tpl_file), "exec")
                    tpl_file.write_text(t_new, encoding="utf-8")
                    print(" [OK] Injected JSONL 'short' sampling support into caption/template.py.")
        except Exception as e:
            print(f" Warning patching template.py for JSONL short: {e}")

    # 8. 为 diffusion/timestep 注入 SlideTimestep（连续逐歩滑窗 / 截断滑窗时间步采样，100% 原生注册生效）
    ts_simple_file = trainer_dir / "src" / "kohakumoss" / "diffusion" / "timestep" / "simple.py"
    if ts_simple_file.exists():
        try:
            s_content = ts_simple_file.read_text(encoding="utf-8")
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
                s_new = s_content.rstrip() + slide_cls_code
                compile(s_new, str(ts_simple_file), "exec")
                ts_simple_file.write_text(s_new, encoding="utf-8")
                print(" [OK] Injected SlideTimestep implementation into diffusion/timestep/simple.py.")
        except Exception as e:
            print(f" Warning patching diffusion/timestep/simple.py: {e}")

    ts_init_file = trainer_dir / "src" / "kohakumoss" / "diffusion" / "timestep" / "__init__.py"
    if ts_init_file.exists():
        try:
            ti_content = ts_init_file.read_text(encoding="utf-8")
            if "MOSS_PIPELINE_PATCH_SLIDE_TIMESTEP" not in ti_content:
                ti_new = ti_content.replace(
                    "from kohakumoss.diffusion.timestep.simple import LogitNormalTimestep, UniformTimestep",
                    "from kohakumoss.diffusion.timestep.simple import LogitNormalTimestep, SlideTimestep, UniformTimestep",
                    1,
                )
                ti_new = ti_new.replace(
                    'TIMESTEPS.add("logit_normal", LogitNormalTimestep)',
                    'TIMESTEPS.add("logit_normal", LogitNormalTimestep)\nTIMESTEPS.add("slide", SlideTimestep)  # [MOSS_PIPELINE_PATCH_SLIDE_TIMESTEP]',
                    1,
                )
                ti_new = ti_new.replace(
                    '"MossTimestep",',
                    '"MossTimestep",\n    "SlideTimestep",',
                    1,
                )
                if "MOSS_PIPELINE_PATCH_SLIDE_TIMESTEP" in ti_new:
                    compile(ti_new, str(ts_init_file), "exec")
                    ts_init_file.write_text(ti_new, encoding="utf-8")
                    print(" [OK] Registered 'slide' sampler in diffusion/timestep/__init__.py.")
        except Exception as e:
            print(f" Warning patching diffusion/timestep/__init__.py: {e}")


def inspect_safetensors_lora(sf_path: Path) -> dict:
    """秒级解析 .safetensors 文件头，提取 Rank(Dim)、Alpha、算法、LoKr 因子、Norms、DoRA、步数与键数量（零显存占用）。"""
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
        "keys_count": 0,
        "path": str(sf_path),
    }
    try:
        import struct
        with open(sf_path, "rb") as f:
            header_size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_size).decode("utf-8"))
        meta = header.get("__metadata__", {}) or {}
        tensor_keys = [k for k in header.keys() if k != "__metadata__"]
        info["keys_count"] = len(tensor_keys)

        # 1. 从 metadata 读取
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

        # 2. 从张量命名与形状兜底推断算法、DoRA、LoKr 满秩/因子与真实 Rank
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
                        w1_shape = header[k].get("shape", [])
                        if len(w1_shape) >= 2:
                            info["lokr_factor"] = int(max(w1_shape[0], w1_shape[1]))
                            break

        if info["rank"] is None:
            for k in tensor_keys:
                if k.endswith(".lora_down.weight") or k.endswith(".hada_w1_b") or k.endswith(".lokr_w2_b") or k.endswith(".p_layer.weight"):
                    shape = header[k].get("shape", [])
                    if len(shape) >= 2:
                        info["rank"] = int(shape[0])
                        break
                elif k.endswith(".lambda_layer"):
                    shape = header[k].get("shape", [])
                    if shape:
                        info["rank"] = int(shape[-1])
                        break
                elif k.endswith(".oft_blocks"):
                    shape = header[k].get("shape", [])
                    if shape:
                        info["rank"] = int(shape[0])
                        break
            if info["rank"] is None and info["algo"] == "lokr" and any(k.endswith(".lokr_w2") for k in tensor_keys):
                info["lokr_full_matrix"] = True
                info["rank"] = 32
                info["alpha"] = 1.0
                for k in tensor_keys:
                    if k.endswith(".lokr_w1"):
                        w1_shape = header[k].get("shape", [])
                        if len(w1_shape) >= 2:
                            info["lokr_factor"] = int(max(w1_shape[0], w1_shape[1]))
                            break
        if info["alpha"] is None and info["algo"] == "oft":
            info["alpha"] = 0.0
        elif info["alpha"] is None and info["rank"] is not None:
            info["alpha"] = float(info["rank"])
    except Exception as e:
        print(f" Warning inspecting safetensors {sf_path}: {e}")
    return info


def list_lora_checkpoints(trainer_dir: Path, lora_name: str, custom_dir: str = "") -> list:
    """
    检索指定 LoRA 的所有完整断点目录 (同时具备 state.json 与 trainable.safetensors)。
    返回按步数升序排列的 [(step_num, ckpt_path), ...] 列表。
    """
    candidates = []
    search_roots = []
    if custom_dir and os.path.exists(custom_dir):
        cpath = Path(custom_dir).resolve()
        if (cpath / "state.json").exists() and (cpath / "trainable.safetensors").exists():
            try:
                st = json.loads((cpath / "state.json").read_text(encoding="utf-8"))
                return [(int(st.get("step", 0)), cpath)]
            except Exception:
                return [(0, cpath)]
        search_roots.append(cpath)

    default_ckpt_root = trainer_dir / "runs" / "moss" / lora_name / "checkpoints"
    if default_ckpt_root.exists() and default_ckpt_root not in search_roots:
        search_roots.append(default_ckpt_root)

    cloud_ckpt_root = trainer_dir.parent / "workspace" / "kaggle_outputs" / lora_name / "runs" / "moss" / lora_name / "checkpoints"
    if cloud_ckpt_root.exists() and cloud_ckpt_root.resolve() not in [r.resolve() for r in search_roots]:
        search_roots.append(cloud_ckpt_root)

    for root in search_roots:
        for p in root.glob("step_*"):
            if p.is_dir() and (p / "state.json").exists() and (p / "trainable.safetensors").exists():
                try:
                    st = json.loads((p / "state.json").read_text(encoding="utf-8"))
                    step_val = int(st.get("step", 0))
                except Exception:
                    m = re.search(r"step_(\d+)", p.name)
                    step_val = int(m.group(1)) if m else 0
                candidates.append((step_val, p))

    candidates.sort(key=lambda x: x[0])
    return candidates


def prepare_init_from_checkpoint(source_path_str: str, workspace_dir: Path, lora_name: str, base_output_dir: Path, trainer_dir: Path) -> tuple:
    """
    将已训练结束的 LoRA (.safetensors 单文件或目录) 包装为 KohakuMossTrainer INIT_FROM 所需的目录结构。
    返回 (staged_init_dir, lora_info_dict)。
    """
    chosen_sf = None
    if source_path_str and os.path.exists(source_path_str):
        sp = Path(source_path_str).resolve()
        if sp.is_file() and sp.suffix.lower() == ".safetensors":
            # 若用户手动点选了同目录下的 -comfy/-lycoris 导出件，优先自动切换到旁边的原生 -trainable.safetensors 以严格匹配 INIT_FROM 键名
            chosen_sf = sp
            low_sp = sp.name.lower()
            for suf in ("-comfy.safetensors", "-lycoris.safetensors"):
                if low_sp.endswith(suf):
                    sib = sp.with_name(sp.name[: -len(suf)] + "-trainable.safetensors")
                    if sib.is_file() and sib.stat().st_size > 0:
                        chosen_sf = sib
                    break
        elif sp.is_dir():
            if (sp / "trainable.safetensors").exists():
                chosen_sf = sp / "trainable.safetensors"
            else:
                sfs = sorted(
                    sp.glob("*.safetensors"),
                    key=lambda x: (1 if x.name.lower().endswith("-trainable.safetensors") else 0, x.stat().st_mtime),
                    reverse=True,
                )
                if sfs:
                    chosen_sf = sfs[0]
    else:
        # 自动从 output/<lora_name> 或 runs/moss/<lora_name> 检索已训好的最新权重（优先 trainable 状态文件）
        auto_candidates = []
        out_folder = base_output_dir / lora_name
        if out_folder.exists():
            auto_candidates.extend(out_folder.glob("*.safetensors"))
        run_folder = trainer_dir / "runs" / "moss" / lora_name
        if run_folder.exists():
            auto_candidates.extend(run_folder.rglob("*.safetensors"))
        auto_candidates = [
            f for f in auto_candidates
            if "moss_image" not in f.name.lower() and "qwen" not in f.name.lower() and "flux2" not in f.name.lower()
        ]
        if auto_candidates:
            auto_candidates.sort(
                key=lambda x: (
                    2 if x.name.lower() == "trainable.safetensors" or x.name.lower().endswith("-trainable.safetensors") else 0,
                    x.stat().st_mtime,
                ),
                reverse=True,
            )
            chosen_sf = auto_candidates[0]

    if not chosen_sf or not chosen_sf.exists():
        raise FileNotFoundError(
            f"未找到可用于继续训练 (init_from) 的已有 LoRA 权重文件！请确认路径或先选择一个已训练的 .safetensors 文件。"
        )

    init_root = workspace_dir / "init_from_stage"
    if init_root.is_dir():
        for old_sub in list(init_root.iterdir()):
            if old_sub.is_dir() and old_sub.name != lora_name:
                shutil.rmtree(old_sub, ignore_errors=True)
    stage_dir = init_root / lora_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    target_trainable = stage_dir / "trainable.safetensors"
    if target_trainable.exists():
        target_trainable.unlink()
    shutil.copy2(str(chosen_sf), str(target_trainable))

    info = inspect_safetensors_lora(chosen_sf)
    info["source_file"] = str(chosen_sf)
    return stage_dir, info


def export_and_sync_weights(
    trainer_dir: Path,
    lora_name: str,
    lora_dedicated_folder: Path,
    comfy_models_dir: str = None,
    copy_to_comfy: bool = False,
    quiet: bool = False
) -> tuple:
    """
    智能扫描当前 LoRA 运行目录下的所有阶段性与最终权重：
    1. 将每个阶段 checkpoint (step_XXXXXXXX) 导出的权重归档至 output/<lora_name>/checkpoints/ 下留存；
    2. 严格按步数与修改时间顺序，将最新一步的权重同步至 output/<lora_name>/<lora_name>-comfy.safetensors；
    3. 若勾选了同步至 ComfyUI，实时更新 ComfyUI models/loras/<lora_name>/。
    返回 (exported_main_files, latest_step_num)。
    """
    run_dir = trainer_dir / "runs" / "moss" / lora_name
    if not run_dir.exists():
        return [], 0

    lora_dedicated_folder.mkdir(parents=True, exist_ok=True)
    ckpt_archive_dir = lora_dedicated_folder / "checkpoints"

    # 1. 收集所有阶段性 checkpoints 并按步数排序
    step_records = []  # (step_num, mtime, comfy_file, lycoris_file, trainable_file)
    ckpts_root = run_dir / "checkpoints"
    if ckpts_root.exists():
        for step_dir in ckpts_root.glob("step_*"):
            if not step_dir.is_dir() or step_dir.name.endswith(".partial"):
                continue
            step_num = 0
            st_file = step_dir / "state.json"
            if st_file.exists():
                try:
                    step_num = int(json.loads(st_file.read_text(encoding="utf-8")).get("step", 0))
                except Exception:
                    pass
            if step_num == 0:
                m = re.search(r"step_(\d+)", step_dir.name)
                step_num = int(m.group(1)) if m else 0

            exp_dir = step_dir / "export"
            comfy_f = None
            lyco_f = None
            ema_exports = []
            if exp_dir.exists():
                for sf in sorted(exp_dir.glob("*.safetensors")):
                    sf_low = sf.name.lower()
                    if "-ema" in sf_low or "-power" in sf_low:
                        ema_exports.append(sf)
                    elif "-comfy" in sf_low or sf.stem.endswith("_comfy"):
                        comfy_f = sf
                    elif "-lycoris" in sf_low or sf.stem.endswith("_lycoris"):
                        lyco_f = sf
            train_f = step_dir / "trainable.safetensors"
            if not train_f.exists():
                train_f = None

            if comfy_f or lyco_f or train_f or ema_exports:
                ref_f = comfy_f or lyco_f or (ema_exports[0] if ema_exports else train_f)
                step_records.append((step_num, ref_f.stat().st_mtime, comfy_f, lyco_f, train_f, ema_exports))

                # 同步阶段性权重到 output/<lora_name>/checkpoints/（含独立的 Power EMA 变体）
                ckpt_archive_dir.mkdir(parents=True, exist_ok=True)
                if comfy_f:
                    step_dst = ckpt_archive_dir / f"{lora_name}_step{step_num:06d}-comfy.safetensors"
                    if not step_dst.exists() or comfy_f.stat().st_mtime > step_dst.stat().st_mtime + 1:
                        shutil.copy2(str(comfy_f), str(step_dst))
                if lyco_f:
                    step_dst_ly = ckpt_archive_dir / f"{lora_name}_step{step_num:06d}-lycoris.safetensors"
                    if not step_dst_ly.exists() or lyco_f.stat().st_mtime > step_dst_ly.stat().st_mtime + 1:
                        shutil.copy2(str(lyco_f), str(step_dst_ly))
                for ema_sf in ema_exports:
                    m_ema = re.search(r"-(?:power|ema)[^/\\]*\.safetensors$", ema_sf.name.lower())
                    if m_ema:
                        ema_arc_name = f"{lora_name}_step{step_num:06d}{ema_sf.name[m_ema.start():]}"
                    else:
                        ema_arc_name = f"{lora_name}_step{step_num:06d}-{ema_sf.name}"
                    step_dst_ema = ckpt_archive_dir / ema_arc_name
                    if not step_dst_ema.exists() or ema_sf.stat().st_mtime > step_dst_ema.stat().st_mtime + 1:
                        shutil.copy2(str(ema_sf), str(step_dst_ema))

    # 2. 检查顶层最终 export/ 目录
    final_exp_dir = run_dir / "export"
    if final_exp_dir.exists():
        comfy_f = None
        lyco_f = None
        ema_exports = []
        step_num = 0
        for sf in sorted(final_exp_dir.glob("*.safetensors")):
            info = inspect_safetensors_lora(sf)
            if info.get("step"):
                step_num = max(step_num, int(info["step"]))
            sf_low = sf.name.lower()
            if "-ema" in sf_low or "-power" in sf_low:
                ema_exports.append(sf)
            elif "-comfy" in sf_low or sf.stem.endswith("_comfy"):
                comfy_f = sf
            elif "-lycoris" in sf_low or sf.stem.endswith("_lycoris"):
                lyco_f = sf
        if comfy_f or lyco_f or ema_exports:
            ref_f = comfy_f or lyco_f or ema_exports[0]
            step_records.append((step_num, ref_f.stat().st_mtime, comfy_f, lyco_f, None, ema_exports))

    if not step_records:
        return [], 0

    # 按 (step_num, mtime) 升序排列，取最后一个即为最新最完整的版本
    step_records.sort(key=lambda x: (x[0], x[1]))
    latest_step, _, latest_comfy, latest_lyco, latest_trainable, latest_ema_exports = step_records[-1]

    # 如果顶层 export 没有 trainable_f，从最后一个含 trainable 的记录中取
    if latest_trainable is None:
        for rec in reversed(step_records):
            if rec[4] is not None:
                latest_trainable = rec[4]
                break

    exported_files = []
    copy_pairs = [
        (latest_comfy, f"{lora_name}-comfy.safetensors"),
        (latest_lyco, f"{lora_name}-lycoris.safetensors"),
        (latest_trainable, f"{lora_name}-trainable.safetensors"),
    ]
    for ema_sf in (latest_ema_exports or []):
        copy_pairs.append((ema_sf, ema_sf.name))

    for src_f, suffix in copy_pairs:
        if src_f and src_f.exists():
            dst = lora_dedicated_folder / suffix
            if not dst.exists() or src_f.stat().st_mtime > dst.stat().st_mtime + 0.5 or src_f.stat().st_size != dst.stat().st_size:
                shutil.copy2(str(src_f), str(dst))
                if not quiet:
                    print(f" [Exported Step {latest_step}] {src_f.name} -> {dst}")
            exported_files.append(dst)

    if copy_to_comfy and comfy_models_dir and os.path.exists(comfy_models_dir):
        comfy_base = Path(comfy_models_dir)
        comfy_loras_dir = (comfy_base / "models" / "loras") if (comfy_base / "models").is_dir() else (comfy_base / "loras")
        if comfy_loras_dir.parent.is_dir():
            comfy_loras_dir.mkdir(parents=True, exist_ok=True)
            target_comfy_sub = comfy_loras_dir / lora_name
            target_comfy_sub.mkdir(parents=True, exist_ok=True)
            has_comfy_variant = any(
                (not ef.name.lower().endswith("-trainable.safetensors"))
                and ("-comfy" in ef.name.lower() or "_comfy" in ef.name.lower())
                for ef in exported_files
            )
            for ef in exported_files:
                low_ef = ef.name.lower()
                if low_ef.endswith("-trainable.safetensors") or low_ef == "ema.safetensors":
                    continue
                if has_comfy_variant and not ("-comfy" in low_ef or "_comfy" in low_ef):
                    continue
                target_comfy_dst = target_comfy_sub / ef.name
                if not target_comfy_dst.exists() or ef.stat().st_mtime > target_comfy_dst.stat().st_mtime + 0.5:
                    shutil.copy2(str(ef), str(target_comfy_dst))
                    if not quiet:
                        print(f" [ComfyUI Synced] {ef.name} -> {target_comfy_dst}")

    run_metrics = run_dir / "metrics.jsonl"
    if run_metrics.is_file() and run_metrics.stat().st_size > 0:
        dst_metrics = lora_dedicated_folder / "metrics.jsonl"
        if not dst_metrics.exists() or run_metrics.stat().st_mtime > dst_metrics.stat().st_mtime + 0.5 or run_metrics.stat().st_size != dst_metrics.stat().st_size:
            shutil.copy2(str(run_metrics), str(dst_metrics))

    samples_src = run_dir / "samples"
    if samples_src.is_dir():
        sample_imgs = [
            f for f in samples_src.rglob("*")
            if f.is_file() and f.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        ]
        if sample_imgs:
            samples_dst = lora_dedicated_folder / "samples"
            for sp in sample_imgs:
                rel_sp = sp.relative_to(samples_src)
                dst_sp = samples_dst / rel_sp
                dst_sp.parent.mkdir(parents=True, exist_ok=True)
                if not dst_sp.exists() or sp.stat().st_mtime > dst_sp.stat().st_mtime + 0.5 or sp.stat().st_size != dst_sp.stat().st_size:
                    shutil.copy2(str(sp), str(dst_sp))

    return exported_files, latest_step


def _caption_has_trigger_prefix(caption: str, trigger: str) -> bool:
    """精确校验触发词边界，避免 'mychar' 误命中 'mychar_alt' 而漏注入。"""
    t = str(trigger or "").strip()
    if not t:
        return True
    c = str(caption or "").strip()
    if not c:
        return False
    return bool(re.match(rf"^{re.escape(t)}(?:[\s,.;:!?]|$)", c, flags=re.IGNORECASE))


def _inject_trigger_text(text: str, trigger: str) -> str:
    t = str(trigger or "").strip()
    c = str(text or "").strip()
    if not t:
        return c
    if _caption_has_trigger_prefix(c, t):
        return c
    return f"{t}, {c}" if c else t


def _sync_jsonl_with_trigger(src_jsonl: Path, dst_jsonl: Path, valid_img_names: set, trigger: str) -> int:
    """同步 train.jsonl 至工作区子目录并按触发词边界规则前置注入，返回有效记录数。"""
    if not src_jsonl.is_file():
        if dst_jsonl.is_file():
            try:
                dst_jsonl.unlink()
            except OSError:
                pass
        return 0
    lines_out = []
    for raw_line in src_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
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
        img_name = Path(str(rec[img_key]).replace("\\", "/")).name
        if img_name not in valid_img_names:
            continue
        rec[img_key] = img_name
        if trigger:
            for cap_k in ("caption", "caption_nl", "text", "short"):
                if cap_k in rec and isinstance(rec[cap_k], str) and rec[cap_k].strip():
                    rec[cap_k] = _inject_trigger_text(rec[cap_k], trigger)
            if "tags" in rec:
                if isinstance(rec["tags"], list):
                    cleaned_tags = [str(x).strip() for x in rec["tags"] if str(x).strip()]
                    if not cleaned_tags or cleaned_tags[0].lower() != trigger.lower():
                        rec["tags"] = [trigger, *cleaned_tags]
                elif isinstance(rec["tags"], str):
                    rec["tags"] = _inject_trigger_text(rec["tags"], trigger)
        lines_out.append(json.dumps(rec, ensure_ascii=False))
    if not lines_out:
        if dst_jsonl.is_file():
            try:
                dst_jsonl.unlink()
            except OSError:
                pass
        return 0
    new_text = "\n".join(lines_out) + "\n"
    if not dst_jsonl.exists() or dst_jsonl.read_text(encoding="utf-8", errors="ignore") != new_text:
        dst_jsonl.write_text(new_text, encoding="utf-8")
    return len(lines_out)

def prepare_dataset_structure(source_data_dir: Path, workspace_data_dir: Path, repeats: int, lora_name: str, trigger_word: str = "") -> Path:
    """
    将散装图集自动标准化为 Kohya 规范的 <repeats>_<name> 结构。
    支持自定义触发词自动注入：若提供了 trigger_word 且原标注首部未包含，则自动前置注入。
    严格执行孤儿文件清理与缓存一致性维护，确保工作区图集与源目录 1:1 严格对齐。
    """
    target_folder = workspace_data_dir / f"{repeats}_{lora_name}"
    target_folder.mkdir(parents=True, exist_ok=True)
    
    img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    raw_images = [f for f in source_data_dir.iterdir() if f.suffix.lower() in img_exts]
    
    print(f"Source Dataset: Found {len(raw_images)} images in {source_data_dir}")
    if len(raw_images) == 0:
        raise ValueError(f"No image files found in {source_data_dir}")

    # 构建当前有效图片与标注文件名称集合
    valid_img_names = {img.name for img in raw_images}
    valid_txt_names = {f"{img.stem}.txt" for img in raw_images}
    src_jsonl = source_data_dir / "train.jsonl"
    keep_extra_names = {"train.jsonl"} if src_jsonl.is_file() else set()

    # 1. 扫描并彻底清理 target_folder 内历史遗留的孤儿文件（旧图与旧标注）
    orphan_purged = 0
    for existing_file in list(target_folder.iterdir()):
        if existing_file.is_file():
            if existing_file.name not in valid_img_names and existing_file.name not in valid_txt_names and existing_file.name not in keep_extra_names:
                try:
                    existing_file.unlink()
                    orphan_purged += 1
                except Exception as e:
                    print(f" Warning deleting orphan file {existing_file.name}: {e}")

    # 2. 清理 workspace_data_dir 下其他非当前 target_folder 的陈旧数据集目录
    for sub_dir in list(workspace_data_dir.iterdir()):
        if sub_dir.is_dir() and sub_dir.name != "cache" and sub_dir.name != target_folder.name:
            try:
                shutil.rmtree(str(sub_dir))
                print(f" [Cleanup] Removed obsolete dataset directory from previous runs: {sub_dir.name}")
                orphan_purged += 1
            except Exception as e:
                print(f" Warning cleaning obsolete dir {sub_dir.name}: {e}")

    # 3. 若检测到旧数据残留被清理，同步重置 cache 目录以防脏缓存污染
    if orphan_purged > 0:
        cache_dir = workspace_data_dir / "cache"
        if cache_dir.exists():
            try:
                shutil.rmtree(str(cache_dir))
            except Exception as e:
                print(f" Warning resetting dataset cache: {e}")
        print(f" [Cleanup] Purged {orphan_purged} orphan files from previous runs to align 1:1 with active dataset")

    trigger_clean = trigger_word.strip() if trigger_word else ""
    if trigger_clean:
        print(f" [Trigger Injection] Active Trigger Word: '{trigger_clean}' (will be prepended to captions)")

    linked_count = 0
    replaced_imgs = 0
    for img in raw_images:
        dest_img = target_folder / img.name
        dest_txt = target_folder / f"{img.stem}.txt"
        src_txt = source_data_dir / f"{img.stem}.txt"

        # 4. 复制或硬链接图像文件（同时检测同名替换的新图片，避免旧图残留）
        need_update_img = not dest_img.exists()
        if not need_update_img:
            try:
                src_st = img.stat()
                dst_st = dest_img.stat()
                if src_st.st_size != dst_st.st_size or src_st.st_mtime > dst_st.st_mtime + 1.0:
                    need_update_img = True
                    dest_img.unlink()
                    replaced_imgs += 1
            except Exception:
                pass
        if need_update_img:
            try:
                os.link(str(img), str(dest_img))
            except Exception:
                shutil.copy2(str(img), str(dest_img))

        # 5. 处理自然语言标注文本与触发词自动注入
        caption_content = ""
        if src_txt.exists():
            caption_content = src_txt.read_text(encoding="utf-8", errors="ignore").strip()

        if trigger_clean:
            caption_content = _inject_trigger_text(caption_content, trigger_clean)

        if not dest_txt.exists() or dest_txt.read_text(encoding="utf-8", errors="ignore") != caption_content:
            dest_txt.write_text(caption_content, encoding="utf-8")
        linked_count += 1

    jsonl_rows = _sync_jsonl_with_trigger(src_jsonl, target_folder / "train.jsonl", valid_img_names, trigger_clean)
    jsonl_note = f" + {jsonl_rows} train.jsonl rows" if jsonl_rows else ""
    print(f" [OK] Structured dataset directory ready: {target_folder} ({linked_count} image-text pairs{jsonl_note})")
    return workspace_data_dir


def sanitize_subset_folder_name(raw_name: str, fallback_idx: int) -> str:
    """将子集名清洗为安全的文件系统目录名（保留字母/数字/下划线/短横线，避免特殊字符触发路径异常）。"""
    cleaned = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", (raw_name or "").strip()).strip("_")
    return cleaned if cleaned else f"subset_{fallback_idx}"


def load_subsets_spec(subsets_arg: str) -> list:
    """解析 --subsets_json 参数（支持 JSON 文件路径或直接内联 JSON 字符串）。"""
    if not subsets_arg or not subsets_arg.strip():
        return []
    raw = subsets_arg.strip()
    if os.path.isfile(raw):
        data = json.loads(Path(raw).read_text(encoding="utf-8"))
    else:
        data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("--subsets_json must resolve to a JSON array of subset objects.")
    return data


def prepare_multi_subset_dataset(subsets: list, workspace_data_dir: Path) -> tuple:
    """
    多子集配比数据集构建器（适用于多人物、多画风、多概念 LoRA）：
    1. 为每个启用的子集创建独立的 Kohya 规范目录 <repeats>_<subset_name>；
    2. 每个子集独立同步图片并前置注入专属触发词，互不污染；
    3. 严格清理陈旧目录与孤儿文件，必要时重置缓存，并打印多子集曝光配比总表。
    返回 (workspace_data_dir, subset_summaries_list)。
    """
    workspace_data_dir.mkdir(parents=True, exist_ok=True)
    img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    active_specs = []
    used_folder_names = set()
    for idx, item in enumerate(subsets, start=1):
        if not isinstance(item, dict):
            continue
        if item.get("enabled", True) is False:
            continue
        src_str = str(item.get("path", "")).strip()
        if not src_str or not os.path.isdir(src_str):
            raise FileNotFoundError(f"Subset #{idx} directory not found: {src_str}")
        rep = max(1, int(item.get("repeats", 1)))
        try:
            loss_w = round(max(0.05, min(5.0, float(item.get("loss_weight", 1.0) or 1.0))), 3)
        except Exception:
            loss_w = 1.0
        base_name = sanitize_subset_folder_name(item.get("name") or Path(src_str).name, idx)
        folder_name = f"{rep}_{base_name}"
        suffix_n = 2
        while folder_name.lower() in used_folder_names:
            folder_name = f"{rep}_{base_name}_{suffix_n}"
            suffix_n += 1
        used_folder_names.add(folder_name.lower())
        active_specs.append({
            "name": item.get("name") or Path(src_str).name,
            "folder_name": folder_name,
            "source_dir": Path(src_str).resolve(),
            "repeats": rep,
            "loss_weight": loss_w,
            "trigger": str(item.get("trigger", "") or "").strip(),
        })

    if not active_specs:
        raise ValueError("Multi-subset mode enabled, but no valid active subsets were provided!")

    active_folder_names = {s["folder_name"] for s in active_specs}
    orphan_purged = 0

    # 1. 清理不属于当前活跃子集的旧目录
    for sub_dir in list(workspace_data_dir.iterdir()):
        if sub_dir.is_dir() and sub_dir.name != "cache" and sub_dir.name not in active_folder_names:
            try:
                shutil.rmtree(str(sub_dir))
                print(f" [Cleanup] Removed obsolete subset directory: {sub_dir.name}")
                orphan_purged += 1
            except Exception as e:
                print(f" Warning cleaning obsolete subset dir {sub_dir.name}: {e}")

    subset_summaries = []
    total_epoch_exposures = 0

    for spec in active_specs:
        target_folder = workspace_data_dir / spec["folder_name"]
        target_folder.mkdir(parents=True, exist_ok=True)
        src_dir = spec["source_dir"]
        raw_images = [f for f in src_dir.iterdir() if f.is_file() and f.suffix.lower() in img_exts]
        if not raw_images:
            raise ValueError(f"No image files found in subset '{spec['name']}' ({src_dir})")

        valid_img_names = {img.name for img in raw_images}
        valid_txt_names = {f"{img.stem}.txt" for img in raw_images}
        src_jsonl = src_dir / "train.jsonl"
        keep_extra_names = {"train.jsonl"} if src_jsonl.is_file() else set()

        # 清理当前子集目录孤儿文件
        for existing_file in list(target_folder.iterdir()):
            if existing_file.is_file() and existing_file.name not in valid_img_names and existing_file.name not in valid_txt_names and existing_file.name not in keep_extra_names:
                try:
                    existing_file.unlink()
                    orphan_purged += 1
                except Exception:
                    pass

        trigger_clean = spec["trigger"]
        for img in raw_images:
            dest_img = target_folder / img.name
            dest_txt = target_folder / f"{img.stem}.txt"
            src_txt = src_dir / f"{img.stem}.txt"

            need_update_img = not dest_img.exists()
            if not need_update_img:
                try:
                    src_st = img.stat()
                    dst_st = dest_img.stat()
                    if src_st.st_size != dst_st.st_size or src_st.st_mtime > dst_st.st_mtime + 1.0:
                        need_update_img = True
                        dest_img.unlink()
                except Exception:
                    pass
            if need_update_img:
                try:
                    os.link(str(img), str(dest_img))
                except Exception:
                    shutil.copy2(str(img), str(dest_img))

            caption_content = ""
            if src_txt.exists():
                caption_content = src_txt.read_text(encoding="utf-8", errors="ignore").strip()
            if trigger_clean:
                caption_content = _inject_trigger_text(caption_content, trigger_clean)
            if not dest_txt.exists() or dest_txt.read_text(encoding="utf-8", errors="ignore") != caption_content:
                dest_txt.write_text(caption_content, encoding="utf-8")

        jsonl_rows = _sync_jsonl_with_trigger(src_jsonl, target_folder / "train.jsonl", valid_img_names, trigger_clean)
        epoch_exp = len(raw_images) * spec["repeats"]
        total_epoch_exposures += epoch_exp
        subset_summaries.append({
            "name": spec["name"],
            "folder": spec["folder_name"],
            "source_dir": str(src_dir),
            "images": len(raw_images),
            "repeats": spec["repeats"],
            "loss_weight": spec["loss_weight"],
            "epoch_exposures": epoch_exp,
            "trigger": trigger_clean if trigger_clean else "(None)",
            "jsonl_rows": jsonl_rows,
        })

    if orphan_purged > 0:
        cache_dir = workspace_data_dir / "cache"
        if cache_dir.exists():
            try:
                shutil.rmtree(str(cache_dir))
            except Exception:
                pass
        print(f" [Cleanup] Purged {orphan_purged} stale entries and reset dataset cache for consistency.")

    print(f" [Multi-Subset Summary] Active Subsets: {len(subset_summaries)} | Total Exposures/Epoch: {total_epoch_exposures}")
    for s in subset_summaries:
        pct = (s["epoch_exposures"] / total_epoch_exposures * 100.0) if total_epoch_exposures > 0 else 0.0
        s["share_percent"] = round(pct, 1)
        print(
            f"   - [{s['folder']}] {s['images']} imgs x {s['repeats']} repeats = {s['epoch_exposures']} exp/epoch "
            f"({pct:.1f}%) | Trigger: {s['trigger']}"
        )

    return workspace_data_dir, subset_summaries


def _read_image_size(img_path: Path, exif_issues: list = None):
    """读取图片原始像素宽高 (width, height)，并在可选列表中捕获损坏 EXIF 头告警。"""
    import warnings
    try:
        from PIL import Image
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with Image.open(img_path) as im:
                w, h = int(im.width), int(im.height)
                try:
                    _ = im.getexif()
                except Exception as ex:
                    if exif_issues is not None:
                        exif_issues.append(f"{img_path.name} (EXIF解析异常: {ex})")
            if exif_issues is not None:
                for warn_rec in caught:
                    msg_txt = str(warn_rec.message)
                    if "exif" in msg_txt.lower() or "tiff" in msg_txt.lower():
                        exif_issues.append(f"{img_path.name} ({msg_txt.strip()})")
                        break
            return w, h
    except Exception:
        pass

    import struct
    try:
        with open(img_path, "rb") as f:
            head = f.read(32)
            if len(head) < 10:
                return None
            # PNG
            if head[:8] == b"\x89PNG\r\n\x1a\n" and len(head) >= 24:
                w, h = struct.unpack(">II", head[16:24])
                return int(w), int(h)
            # BMP
            if head[:2] == b"BM" and len(head) >= 26:
                w, h = struct.unpack("<ii", head[18:26])
                return int(w), abs(int(h))
            # WEBP
            if head[:4] == b"RIFF" and head[8:12] == b"WEBP" and len(head) >= 30:
                chunk = head[12:16]
                if chunk == b"VP8X":
                    w = 1 + int.from_bytes(head[24:27], "little")
                    h = 1 + int.from_bytes(head[27:30], "little")
                    return w, h
                if chunk == b"VP8 " and len(head) >= 30:
                    w, h = struct.unpack("<HH", head[26:30])
                    return w & 0x3FFF, h & 0x3FFF
                if chunk == b"VP8L" and len(head) >= 25:
                    b0, b1, b2, b3 = head[21:25]
                    w = 1 + (((b1 & 0x3F) << 8) | b0)
                    h = 1 + (((b3 & 0xF) << 10) | (b2 << 2) | ((b1 & 0xC0) >> 6))
                    return w, h
            # JPEG SOF parser
            if head[:2] == b"\xff\xd8":
                f.seek(2)
                while True:
                    byte = f.read(1)
                    if not byte:
                        break
                    if byte != b"\xff":
                        continue
                    marker = f.read(1)
                    while marker == b"\xff":
                        marker = f.read(1)
                    if not marker:
                        break
                    code = marker[0]
                    if code in (0xD8, 0xD9, 0x01) or (0xD0 <= code <= 0xD7):
                        continue
                    seg_len_bytes = f.read(2)
                    if len(seg_len_bytes) < 2:
                        break
                    seg_len = struct.unpack(">H", seg_len_bytes)[0]
                    if code in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                        sof = f.read(5)
                        if len(sof) == 5:
                            h, w = struct.unpack(">HH", sof[1:5])
                            return int(w), int(h)
                        break
                    f.seek(max(0, seg_len - 2), os.SEEK_CUR)
    except Exception:
        return None
    return None


def _is_suspected_tag_soup(caption_text: str) -> bool:
    """启发式检测 .txt 文本是否疑似未经改写的 Danbooru 纯逗号标签堆砌。"""
    text = (caption_text or "").strip()
    if not text:
        return False
    comma_count = text.count(",")
    if comma_count < 8:
        return False
    lower_padded = f" {text.lower()} "
    nl_connectors = (" a ", " an ", " the ", " is ", " are ", " was ", " with ", " wearing ", " in ", " on ", " standing ", " sitting ")
    connector_hits = sum(1 for kw in nl_connectors if kw in lower_padded)
    period_count = text.count(".")
    parts = [p.strip() for p in text.split(",") if p.strip()]
    avg_words = (sum(len(p.split()) for p in parts) / len(parts)) if parts else 0.0
    if avg_words <= 3.8 and period_count == 0 and connector_hits <= 1:
        return True
    if comma_count >= 14 and period_count <= 1 and avg_words <= 4.2 and connector_hits <= 2:
        return True
    return False


def audit_dataset_directories(targets: list, max_tokens: int = 4352, resolution: int = 1024) -> dict:
    """
    训练前本地图集体检器（支持单图集与多子集）：
    检查缺/空 .txt 标注、低于 768px 面积的低分辨率图、超出 ASPECT_RANGE=(0.33, 3.0) 的极端长宽比图、
    按当前 MAX_TOKENS/分辨率预算估算在 OVERLONG='drop_tokens' 下会挤占并随机丢弃图像 Patch Token 的超长 .txt，
    以及疑似纯 Danbooru 逗号堆砌标注。
    """
    import hashlib
    from collections import Counter

    img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    target_area = max(256, int(resolution)) * max(256, int(resolution))
    est_image_tokens = max(1, target_area // 256)
    avail_text_tokens = max(32, int(max_tokens) - est_image_tokens)

    total_images = 0
    total_captions = 0
    missing_dirs = []
    missing_txt = []
    low_res = []
    extreme_aspect = []
    overlong_txt = []
    suspected_tags = []
    negation_captions = []
    high_ngram_overlap = []
    duplicate_images = []
    corrupt_exif = []
    seen_hashes = {}
    subdir_summaries = []

    for entry in (targets or []):
        if not isinstance(entry, dict) or entry.get("enabled", True) is False:
            continue
        sub_name = str(entry.get("name") or "dataset")
        sub_path_str = str(entry.get("path") or "").strip()
        sub_trigger = str(entry.get("trigger") or "").strip()
        sub_dir = Path(sub_path_str)
        if not sub_path_str or not sub_dir.is_dir():
            missing_dirs.append(f"[{sub_name}] 目录不存在: {sub_path_str}")
            continue

        imgs = sorted(f for f in sub_dir.iterdir() if f.is_file() and f.suffix.lower() in img_exts)
        jsonl_caps = {}
        jsonl_p = sub_dir / "train.jsonl"
        if jsonl_p.is_file():
            for raw_l in jsonl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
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
                        fn = Path(str(rec[ik]).replace("\\", "/")).name
                        break
                cap_txt = str(rec.get("caption") or rec.get("caption_nl") or rec.get("text") or "").strip()
                if fn and cap_txt:
                    jsonl_caps.setdefault(fn, []).append(cap_txt)
        sub_txt_ok = 0
        sub_prefix_ngrams = []
        for img_p in imgs:
            total_images += 1
            rel_label = f"[{sub_name}] {img_p.name}"
            try:
                f_size = img_p.stat().st_size
                if f_size > 256:
                    img_hash = hashlib.md5(img_p.read_bytes()).hexdigest()
                    if img_hash in seen_hashes:
                        duplicate_images.append(f"{rel_label} (与 {seen_hashes[img_hash]} 内容完全重复)")
                    else:
                        seen_hashes[img_hash] = rel_label
            except OSError:
                pass
            local_exif = []
            size = _read_image_size(img_p, exif_issues=local_exif)
            for ex_msg in local_exif:
                corrupt_exif.append(f"[{sub_name}] {ex_msg}")
            if size is not None:
                w, h = size
                if w > 0 and h > 0:
                    # 仅对总像素面积低于 768^2 或单边过窄 (<512px) 报警，避免把 1200x640 等横图误判为低分小图
                    if min(w, h) < 512 or (w * h) < (768 * 768):
                        low_res.append(f"{rel_label} ({w}x{h})")
                    aspect = max(w / h, h / w)
                    if aspect > 3.0:
                        extreme_aspect.append(f"{rel_label} ({w}x{h}, 比例 {aspect:.2f}:1)")

            txt_p = img_p.with_suffix(".txt")
            raw_caption = txt_p.read_text(encoding="utf-8", errors="ignore").strip() if txt_p.is_file() else ""
            if not raw_caption and img_p.name in jsonl_caps:
                raw_caption = max(jsonl_caps[img_p.name], key=len)
            if not raw_caption:
                missing_txt.append(f"{rel_label} (缺少有效 .txt / train.jsonl 标注)")
                continue

            total_captions += 1
            sub_txt_ok += 1
            effective_caption = raw_caption
            if sub_trigger and sub_trigger.lower() not in raw_caption.lower():
                effective_caption = f"{sub_trigger}, {raw_caption}"

            est_txt_tokens = int(len(effective_caption) / 3.5) + 12
            if est_txt_tokens > avail_text_tokens:
                overlong_txt.append(
                    f"{rel_label} (估算文本 ~{est_txt_tokens} tok + 图像 ~{est_image_tokens} tok > {max_tokens})"
                )

            if _is_suspected_tag_soup(raw_caption):
                suspected_tags.append(f"{rel_label} (逗号 {raw_caption.count(',')} 个，疑似标签堆砌)")

            # 肯定式防粉红大象检测（剔除双引号内真实画面台词，避免误报）
            unquoted_cap = re.sub(r'"[^"]*"|“[^”]*”', " ", raw_caption)
            neg_match = re.search(r"\b(no|without|not|never|lack of|free from|absent)\b", unquoted_cap, re.IGNORECASE)
            if neg_match:
                negation_captions.append(f"{rel_label} (含否定词 '{neg_match.group(1)}'，易触发粉红大象效应)")

            # 统计剥离触发词后的句首 8-gram，捕捉 AI 批量打标残留的固定句首死壳
            stripped_cap = raw_caption
            if sub_trigger and stripped_cap.lower().startswith(sub_trigger.lower()):
                stripped_cap = re.sub(rf"^{re.escape(sub_trigger)}[\s,;.:-]*", "", stripped_cap, flags=re.IGNORECASE)
            words = re.findall(r"[A-Za-z0-9'-]+", stripped_cap.lower())
            if len(words) >= 8:
                sub_prefix_ngrams.append(" ".join(words[:8]))

        if len(sub_prefix_ngrams) >= 6:
            top_ng, top_cnt = Counter(sub_prefix_ngrams).most_common(1)[0]
            ratio = top_cnt / len(sub_prefix_ngrams)
            if top_cnt >= 4 and ratio > 0.40:
                high_ngram_overlap.append(
                    f"[{sub_name}] 高频同质句首 '{top_ng}...' 占比 {ratio:.0%} ({top_cnt}/{len(sub_prefix_ngrams)})"
                )

        subdir_summaries.append({
            "name": sub_name,
            "path": str(sub_dir),
            "images": len(imgs),
            "captions": sub_txt_ok,
        })

    issue_count = (
        len(missing_dirs) + len(missing_txt) + len(low_res) + len(extreme_aspect)
        + len(overlong_txt) + len(suspected_tags) + len(negation_captions)
        + len(high_ngram_overlap) + len(duplicate_images) + len(corrupt_exif)
    )
    if missing_dirs or total_images == 0:
        level = "error"
    elif issue_count > 0:
        level = "warn"
    else:
        level = "ok"

    lines = [
        f"========== 📊 图集预检体检报告 (分辨率 {resolution}px | Token预算 {max_tokens}) ==========",
        f"• 已扫描子集/目录: {len(subdir_summaries)} 个 | 有效图片: {total_images} 张 | 有效非空标注: {total_captions} 份",
        f"• 预估视觉占用: ~{est_image_tokens} tokens/图 | 当前单图文本可用上限: ~{avail_text_tokens} tokens (~{int(max(0, avail_text_tokens - 12) * 3.5)} 英文字符)",
        "",
    ]
    if missing_dirs:
        lines.append(f"❌ [1. 无效目录 ({len(missing_dirs)})] 以下目录不存在：")
        lines.extend(f"   - {x}" for x in missing_dirs[:15])
        lines.append("   💡 修复建议：请重新浏览选择正确的图片文件夹路径。\n")
    if total_images == 0:
        lines.append("❌ 未发现任何支持格式 (.jpg/.jpeg/.png/.webp/.bmp) 的图片文件！\n")

    def _append_section(title: str, items: list, advice: str):
        if items:
            lines.append(f"⚠️ {title} ({len(items)} 项)：")
            for x in items[:15]:
                lines.append(f"   - {x}")
            if len(items) > 15:
                lines.append(f"   ... 另有 {len(items) - 15} 项未展开")
            lines.append(f"   💡 一句话建议：{advice}\n")
        else:
            lines.append(f"✅ {title}: 全部通过 (0 项异常)")

    _append_section(
        "缺失或空白 .txt 标注",
        missing_txt,
        "用自然语言补齐对应 .txt 描述；若空白过多且未设触发词，模型容易把无关背景死记进权重。"
    )
    _append_section(
        "低分辨率小图 (面积<768² 或 短边<512px)",
        low_res,
        "因引擎锁定 UPSCALE='never'，过小或过窄图片无法放大到 1024px，建议超分放大或剔除严重模糊底图。"
    )
    _append_section(
        "极端长宽比图 (>3:1)",
        extreme_aspect,
        "超出引擎 ASPECT_RANGE=(0.33, 3.0) 的长图或超宽图会被过滤或裁边，建议先手动裁剪。"
    )
    _append_section(
        f"疑似超长文本 (超出 MAX_TOKENS={max_tokens}，在 drop_tokens 下将随机丢弃部分图像 Patch)",
        overlong_txt,
        "精简冗余描述，或将【训练分辨率】切到 896 / 提升显存档位至 12g/16g 以同时保留完整文本与全部图像 Patch。"
    )
    _append_section(
        "疑似纯逗号标签堆砌 (Danbooru Tag Soup)",
        suspected_tags,
        "MOSS-Image 使用 Qwen3.5-9B 语义编码器，建议改用完整流畅的英文自然语言句子以防特征绑定混乱。"
    )
    _append_section(
        "疑似否定式描述 / 粉红大象风险 (Affirmative-Only Audit)",
        negation_captions,
        "引号外避免使用 no/without/not/free from 等否定词汇，请改为纯肯定式客观视觉白描。"
    )
    _append_section(
        "高频同质句首死壳预警 (N-Gram Opening Overlap > 40%)",
        high_ngram_overlap,
        "多张标注句首高度雷同，极易触发 Qwen3.5 因果衰减偏科或画风模板化，请打散首句主体/媒介起手式。"
    )
    _append_section(
        "内容完全重复的冗余底图 (Duplicate MD5)",
        duplicate_images,
        "删除完全重复的图片以防隐式翻倍过拟合。"
    )
    _append_section(
        "损坏 EXIF 元数据警告 (Corrupt EXIF Header)",
        corrupt_exif,
        "用图像批处理工具清洗残损 EXIF 头再重存，防止预处理阶段报错或告警刷屏。"
    )

    if level == "ok":
        lines.append("\n🎉 恭喜！图集全部体检项目均健康通过，可直接启动训练。")

    return {
        "level": level,
        "total_images": total_images,
        "total_captions": total_captions,
        "subdirs": subdir_summaries,
        "missing_dirs": missing_dirs,
        "missing_txt": missing_txt,
        "low_res": low_res,
        "extreme_aspect": extreme_aspect,
        "overlong_txt": overlong_txt,
        "suspected_tags": suspected_tags,
        "negation_captions": negation_captions,
        "high_ngram_overlap": high_ngram_overlap,
        "duplicate_images": duplicate_images,
        "corrupt_exif": corrupt_exif,
        "report_text": "\n".join(lines),
    }


def _resolve_optimizer_memory_profile(effective_preset: str, optimizer: str, base_profile: str) -> tuple:
    """
    校验并映射非 AdamW 优化器的显存档位：
    KohakuMossTrainer 要求 optimizer != 'adamw' 时 optim_state 必须为 'gpu'，且 muon 需 fused_step=False。
    带 -gradoff / minimal / low 的档位均使用 host/stream 或 fused_step，因此自动切换到纯净 ring+actoff 档位。
    """
    opt = (optimizer or "adamw").lower()
    if opt == "adamw" or base_profile in ("ckpt-resident", "balanced"):
        return base_profile, None

    remap_table = {
        "6g": "ckpt-ring2-actoff",
        "8g": "ckpt-ring2-actoff",
        "12g": "ckpt-ring4-actoff",
        "16g": "ckpt-ring8-actoff",
        "24g": "balanced",
    }
    mapped = remap_table.get(effective_preset, "ckpt-ring4-actoff")
    notice = (
        f" [Optimizer Guard] OPTIMIZER='{opt}' requires optim_state='gpu' & fused_step=False; "
        f"auto-remapped MEMORY_PROFILE '{base_profile}' -> '{mapped}'."
    )
    return mapped, notice


def _resolve_save_format(save_fmt: str) -> str:
    """将用户友好的 'lycoris' 别名映射为 KohakuMossTrainer 规范值 'hf'。"""
    fmt = (save_fmt or "both").strip().lower()
    if fmt == "lycoris":
        return "hf"
    if fmt in ("both", "comfy", "hf", "none"):
        return fmt
    return "both"


def _build_timestep_cfg(
    mode: str,
    mu: float,
    mu_end: float = -0.15,
    slide_window: float = 0.0,
    total_steps: int = 1000,
) -> tuple:
    """生成合规的 TIMESTEP 与 TIMESTEP_KWARGS（训练期 shift 始终锁定 1.0）。"""
    m = (mode or "moss").strip().lower()
    mu_val = float(mu)
    if m == "uniform":
        return m, 'TIMESTEP_KWARGS = {"shift": 1.0}'
    if m == "logit_normal":
        return m, f'TIMESTEP_KWARGS = {{\n    "mu": {mu_val},\n    "s": 1.0,\n    "shift": 1.0,\n}}'
    if m == "slide":
        mu_e = float(mu_end)
        win = max(0.0, float(slide_window))
        t_steps = max(1, int(total_steps))
        if win > 0.0:
            w = max(0.15, min(0.95, win))
            lo_s, hi_s = max(0.001, round(1.0 - w, 4)), 0.999
            lo_e, hi_e = 0.001, min(0.999, round(w, 4))
        else:
            lo_s, hi_s, lo_e, hi_e = 0.001, 0.999, 0.001, 0.999
        return "slide", (
            "TIMESTEP_KWARGS = {\n"
            f'    "mu_start": {mu_val},\n'
            f'    "mu_end": {mu_e},\n'
            '    "s": 0.95,\n'
            '    "shift": 1.0,\n'
            f'    "total_steps": {t_steps},\n'
            f'    "low_start": {lo_s},\n'
            f'    "high_start": {hi_s},\n'
            f'    "low_end": {lo_e},\n'
            f'    "high_end": {hi_e},\n'
            '    "uniform_mix": 0.02,\n'
            "}"
        )
    return "moss", (
        "TIMESTEP_KWARGS = {\n"
        f'    "mu": {mu_val},\n'
        '    "s": 0.95,\n'
        '    "shift": 1.0,\n'
        '    "cutoff": 0.95,\n'
        '    "uniform_mix": 0.01,\n'
        "}"
    )


def _build_schedule_cfg(mode: str, warmup_arg: int, effective_steps: int) -> tuple:
    """生成带防越界保护的 AnySchedule SCHEDULE 配置字典字符串。"""
    m = (mode or "cosine").strip().lower()
    if m not in ("cosine", "constant"):
        m = "cosine"
    if int(warmup_arg) < 0:
        raw_warmup = min(100, max(5, int(effective_steps * 0.05))) if effective_steps > 10 else 0
    else:
        raw_warmup = max(0, int(warmup_arg))
    warmup_val = max(0, min(raw_warmup, max(0, int(effective_steps) - 1)))
    if m == "constant":
        cfg_str = (
            "SCHEDULE = {\n"
            '    "mode": "constant",\n'
            f'    "warmup": {warmup_val},\n'
            '    "end": -1,\n'
            "}"
        )
    else:
        cfg_str = (
            "SCHEDULE = {\n"
            '    "mode": "cosine",\n'
            f'    "warmup": {warmup_val},\n'
            '    "end": -1,\n'
            '    "min_value": 0.1,\n'
            "}"
        )
    return warmup_val, cfg_str


def _apply_checkpoint_spec_alignment(args, l_info: dict, mode_tag: str):
    """续炼 / init_from 启动前从 safetensors 元信息自动对齐 Rank/Alpha/Algo/DoRA/LoKr/Norms。"""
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
        if l_info.get("lokr_full_matrix") is not None and bool(l_info["lokr_full_matrix"]) != bool(args.lokr_full_matrix):
            print(f" [{mode_tag} Auto-Align] Aligned LoKr Full Matrix {args.lokr_full_matrix} -> {bool(l_info['lokr_full_matrix'])}")
            args.lokr_full_matrix = bool(l_info["lokr_full_matrix"])
        if l_info.get("lokr_decompose_both") is not None and bool(l_info["lokr_decompose_both"]) != bool(args.lokr_decompose_both):
            print(f" [{mode_tag} Auto-Align] Aligned LoKr Decompose Both {args.lokr_decompose_both} -> {bool(l_info['lokr_decompose_both'])}")
            args.lokr_decompose_both = bool(l_info["lokr_decompose_both"])

def _ensure_local_trainer_deps(trainer_dir: Path, project_root: Path = None) -> bool:
    """
    非侵入式核验 kohakumoss（支持 PYTHONPATH 直接加载 trainer_dir/src）与核心运行时依赖。
    复用他人整合包时仅往项目隔离目录 runtime/overlay_site 补齐缺失依赖，绝不修改宿主 site-packages。
    """
    proj = project_root or Path(__file__).resolve().parent
    src_path = str((trainer_dir / "src").resolve())
    overlay_dir = proj / "runtime" / "overlay_site"
    for p_entry in (str(overlay_dir.resolve()), src_path):
        if os.path.isdir(p_entry) and p_entry not in sys.path:
            sys.path.insert(0, p_entry)

    required_pkgs = (
        ("kohaku-engine", "kohaku-engine"),
        ("kohakuvault", "kohakuvault>=1.1"),
        ("lycoris-lora", "lycoris-lora>=4.1.3"),
        ("anyschedule", "anyschedule"),
        ("safetensors", "safetensors"),
    )
    trainer_ok = False
    try:
        spec = importlib.util.find_spec("kohakumoss")
        if spec and spec.origin:
            origin_resolved = str(Path(spec.origin).resolve()).lower()
            trainer_resolved = str(trainer_dir.resolve()).lower()
            trainer_ok = origin_resolved.startswith(trainer_resolved)
    except Exception:
        trainer_ok = False

    missing_specs = []
    for pkg_name, pkg_spec in required_pkgs:
        try:
            importlib.metadata.distribution(pkg_name)
        except Exception:
            missing_specs.append(pkg_spec)

    if trainer_ok and not missing_specs:
        print(" [Local Check] kohakumoss (non-invasive src/overlay) & runtime dependencies ready -> skipping pip install.")
        return True

    if missing_specs:
        overlay_dir.mkdir(parents=True, exist_ok=True)
        print(f" [Local Overlay] Installing missing trainer deps into isolated {overlay_dir}: {', '.join(missing_specs)}")
        subprocess.run([
            sys.executable, "-m", "pip", "install", "-q", "--target", str(overlay_dir), *missing_specs
        ], creationflags=_NO_WINDOW, check=True)
        for dup in ("torch", "torchvision", "torchaudio"):
            dup_p = overlay_dir / dup
            if dup_p.exists():
                shutil.rmtree(dup_p, ignore_errors=True)

    return False


def main():
    parser = argparse.ArgumentParser(description="OpenMOSS MOSS-Image Local Training Engine for Windows Consumer GPUs")
    parser.add_argument("--version", action="version", version=f"%(prog)s {APP_VERSION}")
    parser.add_argument("--data_dir", type=str, default="./dataset",
                        help="Path to folder containing source images and .txt captions")
    parser.add_argument("--subsets_json", type=str, default="",
                        help="Optional JSON file path or JSON array string for multi-subset training (multi-character / multi-style / concept balancing)")
    parser.add_argument("--comfy_models_dir", type=str, default=None,
                        help="Path to ComfyUI models directory containing diffusion_models, text_encoders, and vae")
    parser.add_argument("--transformer_path", type=str, default="",
                        help="Explicit path to MOSS-Image DiT transformer weights (.safetensors)")
    parser.add_argument("--text_encoder_path", type=str, default="",
                        help="Explicit path to Qwen3.5-9B text encoder weights (.safetensors)")
    parser.add_argument("--vae_path", type=str, default="",
                        help="Explicit path to FLUX.2 VAE weights (.safetensors)")
    parser.add_argument("--output_dir", type=str, default="./output",
                        help="Root directory to save final LoRA folders and checkpoints")
    parser.add_argument("--lora_name", "--run_name", type=str, default="my_lora", dest="lora_name",
                        help="Custom LoRA name and dedicated output folder name (e.g. makima_v1)")
    parser.add_argument("--trigger_word", type=str, default="",
                        help="Custom trigger word/phrase to prepend to captions (e.g. makima_char)")
    parser.add_argument("--copy_to_comfy_loras", action="store_true",
                        help="Automatically copy trained .safetensors to ComfyUI models/loras folder upon completion")
    parser.add_argument("--repeats", type=int, default=10,
                        help="Kohya folder repeats per image (default: 10)")
    parser.add_argument("--epochs", type=int, default=6,
                        help="Training epochs (total iterations = num_images * repeats * epochs)")
    parser.add_argument("--steps", type=int, default=600,
                        help="Total optimizer training steps (default: 600)")
    parser.add_argument("--rank", type=int, default=32,
                        help="LoRA Rank / Dim (default: 32)")
    parser.add_argument("--alpha", type=float, default=32.0,
                        help="LoRA Alpha (default: 32.0 for full strength 1.0)")
    parser.add_argument("--algo", type=str, default="lora", choices=["lora", "loha", "lokr", "oft", "tlora"],
                        help="Adapter algorithm: lora (default), loha, lokr, oft, or tlora")
    parser.add_argument("--lokr_factor", type=int, default=8,
                        help="LoKr Kronecker factor (-1=auto, 4=high capacity, 8=default, 16=ultra-compact)")
    parser.add_argument("--lokr_full_matrix", action="store_true",
                        help="LoKr: use full second matrix factor (increases capacity & file size)")
    parser.add_argument("--lokr_decompose_both", action="store_true",
                        help="LoKr: decompose both Kronecker matrices when dimensions permit")
    parser.add_argument("--train_norms", action="store_true",
                        help="Also train AdaLN/RMS/LayerNorm scale weights alongside adapters")
    parser.add_argument("--input_dropout", type=float, default=0.0,
                        help="Adapter input dropout in [0.0, 1.0) (automatically forced to 0.0 when --dora is enabled)")
    parser.add_argument("--rank_dropout", type=float, default=0.0,
                        help="Adapter rank dropout in [0.0, 1.0) to prevent overfitting on small datasets")
    parser.add_argument("--module_dropout", type=float, default=0.0,
                        help="Whole-module stochastic drop probability in [0.0, 1.0)")
    parser.add_argument("--dora", action="store_true",
                        help="Enable DoRA (Weight-Decomposed Low-Rank Adaptation, ICML 2024) for improved detail and style fidelity")
    parser.add_argument("--target_preset", type=str, default="attn-mlp",
                        choices=["attn", "attn-mlp", "attn-mlp+modulation", "attn-mlp+text-refiner", "full-block", "all"],
                        help="Target transformer layers preset for adapter injection (default: attn-mlp)")
    parser.add_argument("--loraplus_ratio", type=float, default=1.0,
                        help="LoRA+ learning rate multiplier for up-projection weights (1.0=off, recommended 2.0~4.0 for faster multi-concept convergence)")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate (default: 1e-4)")
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "adamw16", "adamw8bit_kernel", "muon"],
                        help="Optimizer: adamw (default), adamw16, adamw8bit_kernel, or muon (non-adamw auto-remaps MEMORY_PROFILE to GPU optim_state)")
    parser.add_argument("--lr_scheduler", type=str, default="cosine", choices=["cosine", "constant"],
                        help="Learning rate scheduler mode (default: cosine)")
    parser.add_argument("--warmup_steps", type=int, default=-1,
                        help="LR warmup steps (-1=auto 5%% clamped to [5, 100]; >=0 explicit, clamped < steps)")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Decoupled weight decay coefficient (default: 0.01)")
    parser.add_argument("--wd_rules", type=str, default="moss", choices=["moss", "none", "all"],
                        help="Weight decay parameter selection rule (default: moss)")
    parser.add_argument("--ema", type=str, default="0.0",
                        help="EMA decay rate ('0.0'=off, '0.99'/'0.995', or 'power' for EDM2 Power EMA)")
    parser.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp16"],
                        help="Training precision (bf16 recommended for RTX 40/30 series)")
    parser.add_argument("--base_precision", type=str, default="auto",
                        choices=["auto", "int8", "fp8", "fp8_compute", "compute"],
                        help="Frozen backbone storage/compute precision (auto, int8, fp8, fp8_compute, compute)")
    parser.add_argument("--grad_acc", type=int, default=1,
                        help="Gradient accumulation steps (1=fast default; 2~4 stabilizes complex character details on 8GB)")
    parser.add_argument("--timestep", type=str, default="moss", choices=["moss", "uniform", "logit_normal", "slide"],
                        help="Timestep distribution: moss (1-sigmoid; higher mu=low-noise detail), uniform, logit_normal (negative mu=low-noise detail), or slide (continuous sliding curriculum)")
    parser.add_argument("--timestep_mu", type=float, default=-1.09,
                        help="Mean mu (or start mu for slide) for timestep sampling (moss: -1.09 style / 0.35 char; logit_normal has opposite sign)")
    parser.add_argument("--timestep_mu_end", type=float, default=-0.15,
                        help="Ending mu when --timestep slide is active (default: -0.15)")
    parser.add_argument("--timestep_slide_window", type=float, default=0.0,
                        help="Optional sliding window width in [0.0, 0.95] for --timestep slide (0.0=full range drift, 0.5~0.75=sliding bounds)")
    parser.add_argument("--text_drop", type=float, default=0.05,
                        help="Empty-prompt unconditional dropout probability (default: 0.05)")
    parser.add_argument("--flip", action="store_true",
                        help="Enable random horizontal flip augmentation (CAUTION: avoid on asymmetric outfits or text)")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed for reproducibility (default: 0)")
    parser.add_argument("--save_format", type=str, default="both", choices=["both", "comfy", "hf", "lycoris"],
                        help="Export adapter format: both (ComfyUI + LyCORIS), comfy, or hf/lycoris")
    parser.add_argument("--tune", type=str, default="off", choices=["off", "table"],
                        help="Triton/kernel autotuner mode: off (fast start) or table (benchmark & cache best kernels)")
    parser.add_argument("--overlong", type=str, default="drop_tokens", choices=["drop_tokens", "drop"],
                        help="Strategy when image+text tokens exceed MAX_TOKENS (default: drop_tokens keeps full caption and drops excess image patches; use --resolution 896 on 6g/8g for long captions)")
    parser.add_argument("--vram_preset", type=str, default="auto", choices=["auto", "6g", "8g", "12g", "16g", "24g"],
                        help="VRAM optimization preset (auto, 6g, 8g, 12g, 16g, 24g)")
    parser.add_argument("--resolution", type=int, default=1024,
                        help="Target image resolution area for training (e.g. 1024, 896, 768, 512)")
    parser.add_argument("--variant", type=str, default="auto", choices=["auto", "base", "sft"],
                        help="Model architecture variant ('auto', 'base', 'sft'). Auto-detected from weights filename by default.")
    parser.add_argument("--train_mode", type=str, default="fresh", choices=["fresh", "resume", "init_from"],
                        help="Training mode: 'fresh' (from scratch), 'resume' (continue from checkpoint), 'init_from' (continue training from an existing .safetensors LoRA)")
    parser.add_argument("--resume_from", type=str, default="latest",
                        help="Checkpoint directory path to resume from, or 'latest' (used when --train_mode=resume)")
    parser.add_argument("--init_from", type=str, default="",
                        help="Path to an existing .safetensors LoRA file or folder to continue training from (used when --train_mode=init_from)")
    parser.add_argument("--save_every", type=int, default=100,
                        help="Save an intermediate checkpoint every N steps (default: 100)")
    parser.add_argument("--text_device", type=str, default="cpu", choices=["cpu", "cuda", "cuda-ring", "auto"],
                        help="Device for offline text encoder embedding extraction: cpu, cuda, cuda-ring (streaming GPU), or auto")
    parser.add_argument("--vae_device", type=str, default="cuda", choices=["cpu", "cuda"],
                        help="Device for offline VAE latents extraction (default: cuda)")
    parser.add_argument("--caption_template", type=str, default="auto", choices=["auto", "nl", "mix"],
                        help="Caption template: auto (use mix when train.jsonl exists else nl), nl, or mix")
    parser.add_argument("--caption_p_nl", type=float, default=0.75,
                        help="Natural language ratio in mix caption template (default: 0.75)")
    parser.add_argument("--caption_variants", type=int, default=4,
                        help="Caption variants cached per image in mix/dropout workflows (default: 4)")
    parser.add_argument("--int8_compute", action="store_true",
                        help="Enable INT8 compute kernel on Turing+ GPUs when using INT8 backbone")
    parser.add_argument("--compile_mode", type=str, default="off", choices=["off", "block"],
                        help="Torch compile mode: off (default) or block (recommended >=16GB)")
    parser.add_argument("--step_release", type=str, default="none",
                        help="CUDA cache release cadence: none (default), empty_cache, or integer step interval (e.g. 10)")
    parser.add_argument("--sample_every", type=int, default=0,
                        help="Generate training-time preview samples every N steps (0=off; auto-disabled on 6g/8g VRAM)")
    parser.add_argument("--sample_prompt", type=str, default="",
                        help="Custom preview prompt used when --sample_every > 0")
    parser.add_argument("--teacher_mode", type=str, default="none", choices=["none", "weights"],
                        help="Teacher anti-concept-drift distillation mode: none (default) or weights (>=16GB VRAM)")
    parser.add_argument("--distill_weight", type=float, default=0.05,
                        help="Weight factor for teacher distillation loss (default: 0.05)")
    parser.add_argument("--resample", type=str, default="lanczos",
                        choices=["lanczos", "nearest", "bicubic", "bilinear", "box"],
                        help="Image resize interpolation filter (use 'nearest' for pixel art / hard-edge datasets)")
    parser.add_argument("--background", type=str, default="white",
                        choices=["white", "gray", "black"],
                        help="Alpha-channel background fill color for transparent PNGs (default: white; gray avoids white background lock-in)")
    parser.add_argument("--tlora_min_rank", type=int, default=1,
                        help="T-LoRA minimum active rank kept at highest noise timesteps (default: 1)")
    parser.add_argument("--tlora_alpha", type=float, default=1.0,
                        help="T-LoRA timestep rank mask curve exponent alpha (default: 1.0)")
    parser.add_argument("--gpu_device", type=str, default="auto",
                        help="Target GPU device index (e.g. '0', '1', or 'auto')")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    workspace_dir = project_root / "workspace"
    workspace_dir.mkdir(parents=True, exist_ok=True)
    try:
        from core.env_manager import get_safe_ascii_cache_env

        for _ek, _ev in get_safe_ascii_cache_env(project_root, getattr(args, "gpu_device", "auto")).items():
            os.environ[_ek] = _ev
    except Exception:
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    
    # 计算以用户自定义 LoRA 名称命名的专属产出文件夹（延后至实际产出权重或摘要时创建，避免早退留空目录）
    base_output_dir = Path(args.output_dir).resolve()
    lora_dedicated_folder = base_output_dir / args.lora_name

    print_banner(f"OpenMOSS MOSS-Image Local LoRA Training Pipeline v{APP_VERSION}: {args.lora_name}")
    print(f"Target LoRA Name & Subfolder: {args.lora_name}")
    print(f"Custom Trigger Word:          {args.trigger_word if args.trigger_word else '(None, using original captions)'}")
    print(f"Dedicated Output Directory:   {lora_dedicated_folder}")
    print(f"OS: Windows | Target Precision: {args.precision.upper()} | Text Device: {args.text_device.upper()}")
    print(f"Adapter Architecture: Algo={args.algo.upper()}, DoRA={'ON' if args.dora else 'OFF'}, TrainNorms={'ON' if args.train_norms else 'OFF'}, Preset={args.target_preset}")
    print(f"Hyperparameters: Steps={args.steps}, GradAcc={max(1, int(args.grad_acc))}, Dim={args.rank}, Alpha={args.alpha}, LR={args.lr}, Opt={args.optimizer.upper()} ({args.lr_scheduler})")
    print(f"Dynamics & Augment: Timestep={args.timestep}(mu={args.timestep_mu}), TextDrop={args.text_drop}, Flip={bool(args.flip)}, Seed={args.seed}, EMA={args.ema}, SaveFmt={args.save_format}")
    print(f"Precision & Tokens: BasePrec={args.base_precision}, Tune={args.tune}, Overlong={args.overlong}")

    # 1. 硬件与 PyTorch 环境预检
    total_vram = 8.0
    sm_major, sm_minor = 0, 0
    total_ram_gb = _get_host_ram_gb()
    try:
        import torch
        import torchvision
        is_xpu = False
        print(f"PyTorch Version: {torch.__version__} | CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            total_vram = props.total_memory / (1024**3)
            sm_major, sm_minor = int(props.major), int(props.minor)
            sm_num = sm_major * 10 + sm_minor
            bf16_ok = (sm_major >= 8)
            print(f"GPU: {gpu_name} (sm{sm_major}{sm_minor}) | VRAM: {total_vram:.2f} GB | Host RAM: {total_ram_gb:.1f} GB | Native BF16 (sm>=80): {bf16_ok}")
            if sm_num < 70:
                print(f"ERROR: GPU architecture sm{sm_num} ({gpu_name}) < sm70 (Volta/Turing). KohakuMossTrainer requires >= sm70 or Intel Arc XPU. Consider using Kaggle Cloud tab instead.")
                sys.exit(1)
            if args.precision == "bf16" and not bf16_ok:
                print(">>> NOTICE: Current GPU does not support native BF16 (e.g. Turing/Pascal). Falling back to FP16 automatically!")
                args.precision = "fp16"
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            is_xpu = True
            gpu_name = torch.xpu.get_device_name(0)
            props = torch.xpu.get_device_properties(0)
            total_vram = props.total_memory / (1024**3)
            sm_major, sm_minor = 8, 0
            print(f"GPU (Intel Arc XPU): {gpu_name} | VRAM: {total_vram:.2f} GB | Host RAM: {total_ram_gb:.1f} GB | Enforcing BF16")
            if args.precision == "fp16":
                print(">>> NOTICE: Intel Arc XPU drifts under FP16 kahan writeback; switching compute precision to BF16 automatically!")
                args.precision = "bf16"
        else:
            print("ERROR: Neither CUDA nor Intel XPU device detected! Use Kaggle Cloud tab on CPU-only PCs.")
            sys.exit(1)

        if args.text_device == "auto":
            if total_vram <= 10.0:
                args.text_device = "cpu"
            elif total_vram <= 20.0:
                args.text_device = "cuda-ring" if not is_xpu else "cpu"
            else:
                args.text_device = "cuda" if not is_xpu else "cpu"
        if total_vram < 10.0 and args.text_device in ("cuda", "cuda-ring"):
            print(f">>> NOTICE: GPU VRAM is under 10GB. Switching text_device ({args.text_device}) to CPU to prevent OOM!")
            args.text_device = "cpu"
    except Exception as e:
        print(f"Error checking PyTorch/CUDA environment: {e}")
        sys.exit(1)

    prefer_bf16_te = (args.text_device == "cpu" and total_ram_gb >= 22.0) or (total_vram >= 15.0)
    if prefer_bf16_te:
        print(f" [TE Selection] Host RAM={total_ram_gb:.1f} GB / VRAM={total_vram:.1f} GB -> preferring BF16 Qwen3.5-9B if present.")

    # 2. 定位或自选模型权重 (支持用户点选单文件与自动探测混合模式)
    print_banner("Locating Base Models and Weights")
    weights_info = {"transformer": None, "text_encoder": None, "vae": None}
    auto_detected = None

    # (1) DiT Transformer 判定
    if args.transformer_path and os.path.exists(args.transformer_path):
        weights_info["transformer"] = Path(args.transformer_path).resolve()
        print(f" [User Specified] Transformer:  {weights_info['transformer']}")
    else:
        auto_detected = probe_local_models(args.comfy_models_dir, prefer_bf16_te=prefer_bf16_te)
        weights_info["transformer"] = auto_detected["transformer"]
        print(f" [Auto Probed]    Transformer:  {weights_info['transformer']}")

    # (2) Text Encoder 判定
    if args.text_encoder_path and os.path.exists(args.text_encoder_path):
        weights_info["text_encoder"] = Path(args.text_encoder_path).resolve()
        print(f" [User Specified] Text Encoder: {weights_info['text_encoder']}")
    else:
        if not auto_detected:
            auto_detected = probe_local_models(args.comfy_models_dir, prefer_bf16_te=prefer_bf16_te)
        weights_info["text_encoder"] = auto_detected["text_encoder"]
        print(f" [Auto Probed]    Text Encoder: {weights_info['text_encoder']}")

    # (3) VAE 判定
    if args.vae_path and os.path.exists(args.vae_path):
        weights_info["vae"] = Path(args.vae_path).resolve()
        print(f" [User Specified] VAE:          {weights_info['vae']}")
    else:
        if not auto_detected:
            auto_detected = probe_local_models(args.comfy_models_dir, prefer_bf16_te=prefer_bf16_te)
        weights_info["vae"] = auto_detected["vae"]
        print(f" [Auto Probed]    VAE:          {weights_info['vae']}")

    if not weights_info["transformer"] or not weights_info["text_encoder"] or not weights_info["vae"]:
        raise FileNotFoundError(
            "Missing core weights! Ensure MOSS-Image DiT, Qwen3.5-9B, and FLUX.2 VAE exist or specify their paths explicitly."
        )

    # 直接以标准绝对路径直连三个核心模型文件（KohakuMossTrainer layout.py 原生支持绝对路径，彻底免除跨盘拷贝 15~25GB）
    target_transformer = Path(weights_info["transformer"]).resolve()
    target_text = Path(weights_info["text_encoder"]).resolve()
    target_vae = Path(weights_info["vae"]).resolve()
    if target_transformer.parent.name.lower() in ("diffusion_models", "unet"):
        weights_root_ref = target_transformer.parent.parent
    else:
        weights_root_ref = target_transformer.parent
    print(f" [Zero-Copy Mount] Using existing model paths directly without copying across drives.")

    # 3. 准备 Kohya 结构化数据集并注入自定义触发词（支持单图集与多子集独立配比）
    workspace_data_root = workspace_dir / "dataset"
    multi_subset_summaries = []
    parsed_subsets = load_subsets_spec(args.subsets_json) if args.subsets_json else []
    if parsed_subsets:
        print_banner(f"Preparing Multi-Subset Dataset ({len(parsed_subsets)} configured subsets)")
        _, multi_subset_summaries = prepare_multi_subset_dataset(parsed_subsets, workspace_data_root)
    else:
        print_banner("Preparing Dataset Structure with Custom Trigger Word")
        src_data_path = Path(args.data_dir).resolve()
        prepare_dataset_structure(src_data_path, workspace_data_root, args.repeats, args.lora_name, args.trigger_word)

    # 4. 检查并准备 KohakuMossTrainer 训练器（先本地校验，缺失时再安全拉取）
    trainer_dir = project_root / "KohakuMossTrainer"
    trainer_ready = (trainer_dir / "pyproject.toml").is_file() and (trainer_dir / "src" / "kohakumoss").is_dir()
    if not trainer_ready:
        print_banner("Cloning KohakuMossTrainer Framework")
        stage_trn = workspace_dir / "_trainer_clone_stage"
        shutil.rmtree(stage_trn, ignore_errors=True)
        cloned = False
        sys_proxy = ""
        try:
            from core.kaggle_bridge import detect_system_proxy_url

            sys_proxy = detect_system_proxy_url()
        except Exception:
            sys_proxy = ""
        clone_cmds = [
            ["git", "clone", "--depth", "1", "https://github.com/KohakuBlueleaf/KohakuMossTrainer.git", str(stage_trn)],
        ]
        if sys_proxy:
            clone_cmds.insert(0, [
                "git", "-c", f"http.proxy={sys_proxy}", "-c", f"https.proxy={sys_proxy}",
                "clone", "--depth", "1", "https://github.com/KohakuBlueleaf/KohakuMossTrainer.git", str(stage_trn),
            ])
        clone_cmds.append(["git", "clone", "--depth", "1", "https://ghfast.top/https://github.com/KohakuBlueleaf/KohakuMossTrainer.git", str(stage_trn)])
        for clone_cmd in clone_cmds:
            shutil.rmtree(stage_trn, ignore_errors=True)
            res = subprocess.run(clone_cmd, creationflags=_NO_WINDOW)
            if res.returncode == 0 and (stage_trn / "pyproject.toml").is_file() and (stage_trn / "src" / "kohakumoss").is_dir():
                cloned = True
                break
        if not cloned:
            raise RuntimeError("Failed to clone KohakuMossTrainer from GitHub or mirror.")
        shutil.rmtree(trainer_dir, ignore_errors=True)
        shutil.move(str(stage_trn), str(trainer_dir))

    apply_compatibility_patches(trainer_dir)
    _ensure_local_trainer_deps(trainer_dir, project_root)

    # 5. 生成本地训练与离线缓存专属配置文件 (名称与 lora_name 强对齐)
    print_banner(f"Generating Local Configurations for '{args.lora_name}'")
    user_cfg_dir = trainer_dir / "configs" / "user"
    user_cfg_dir.mkdir(parents=True, exist_ok=True)

    sanitized_data_root = sanitize_path(workspace_data_root)
    sanitized_weights_dir = sanitize_path(weights_root_ref)
    transformer_filename = target_transformer.name
    transformer_abs_path = sanitize_path(target_transformer)
    text_encoder_abs_path = sanitize_path(target_text)
    vae_abs_path = sanitize_path(target_vae)

    # 动态检测当前硬件 VRAM，精准匹配显存优化层（兜底保守按 8.0 GB）
    vram_gb = 8.0
    try:
        import torch
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    except Exception:
        pass

    is_int8_transformer = "int8" in transformer_filename.lower()
    
    # 确定目标显存优化档位 (VRAM Preset)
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
        auto_note = f"(Auto-detected {vram_gb:.1f} GB VRAM -> selected '{effective_preset}')"
    else:
        effective_preset = selected_preset
        auto_note = f"(Manually specified: '{effective_preset}')"

    if total_ram_gb <= 16.5 and effective_preset in ("6g", "8g", "12g"):
        print(
            f" [Host RAM Warning] System RAM={total_ram_gb:.1f} GB with CPU/host offloading ({effective_preset}). "
            "Close heavy background apps or ensure Windows pagefile is enabled to prevent out-of-memory errors."
        )

    if effective_preset == "6g":
        # 针对 6G 消费级显卡，应用官方极限 4.4G 压制配方：两层流式环形缓冲 + 激活与梯度全面卸载 + CPU 优化器
        recipe_import = 'use_config("../moss/_base/base_lora.py")\nuse_config("../moss/vram/vram_6g.py")'
        max_tokens_val = 4352
        base_profile_name = "ckpt-ring2-actoff-optcpu-gradoff"
        print(f" [VRAM Preset] Applied 6G Profile (extreme ~4.4GB VRAM): {auto_note}")
    elif effective_preset == "8g":
        # 针对 8G 显卡标准配置，minimal profile (两层流式环形缓冲 + 激活梯度卸载 + host AdamW)
        recipe_import = 'use_config("../moss/_base/base_lora.py")\nuse_config("../moss/vram/vram_8g.py")'
        max_tokens_val = 4352
        base_profile_name = "minimal"
        print(f" [VRAM Preset] Applied 8G Profile (~5.5GB VRAM): {auto_note}")
    elif effective_preset == "12g":
        # 针对 12G 显卡进阶配置，严格对齐上游 vram_12g.py（保留 gradoff 防 OOM）
        recipe_import = 'use_config("../moss/_base/base_lora.py")\nuse_config("../moss/vram/vram_12g.py")'
        max_tokens_val = 6144
        base_profile_name = "ckpt-ring4-actoff-optstream-gradoff"
        print(f" [VRAM Preset] Applied 12G Profile (~8.5GB VRAM, MAX_TOKENS=6144): {auto_note}")
    elif effective_preset == "16g":
        # 针对 16G 显卡标准高吞吐配置，对齐上游 vram_16g.py
        recipe_import = 'use_config("../moss/_base/base_lora.py")\nuse_config("../moss/vram/vram_16g.py")'
        max_tokens_val = 8192
        base_profile_name = "low"
        print(f" [VRAM Preset] Applied 16G Profile (MAX_TOKENS=8192, MEMORY_PROFILE=low): {auto_note}")
    else:
        # 针对 >=24G 高显存显卡（如 RTX 3090 / 4090 / 5090），对齐上游 vram_24g.py
        recipe_import = 'use_config("../moss/_base/base_lora.py")\nuse_config("../moss/vram/vram_24g.py")'
        max_tokens_val = 12288
        base_profile_name = "balanced"
        print(f" [VRAM Preset] Applied 24G Profile (MAX_TOKENS=12288, MEMORY_PROFILE=balanced): {auto_note}")

    resolved_profile_name, opt_profile_notice = _resolve_optimizer_memory_profile(
        effective_preset, args.optimizer, base_profile_name
    )
    if opt_profile_notice:
        print(opt_profile_notice)
    memory_profile_str = f'MEMORY_PROFILE = "{resolved_profile_name}"'

    print(f" [Resolution] Target Area: {args.resolution}x{args.resolution} ({args.resolution * args.resolution} px)")

    # 确定模型架构变体 (Base 还是 SFT)
    if args.variant.lower() == "auto":
        is_sft_model = "sft" in transformer_filename.lower()
        model_variant = "sft" if is_sft_model else "base"
        variant_note = f"(Auto-detected from backbone: '{transformer_filename}')"
    else:
        model_variant = args.variant.lower()
        variant_note = "(Manually specified)"
    print(f" [Model Variant] Architecture: {model_variant.upper()} {variant_note}")

    effective_base_prec, base_prec_str = _resolve_base_precision_cfg(
        args.base_precision, is_int8_transformer, sm_major, sm_minor
    )
    print(f" [Base Precision] Effective Backbone Mode: {effective_base_prec}")

    # 5.5 处理训练模式: 全新训练 (fresh) / 断点续炼 (resume) / 基于已有 LoRA 继续训练 (init_from)
    train_mode = args.train_mode.lower()
    resume_cfg_str = ""
    init_from_cfg_str = ""
    effective_steps = args.steps
    resumed_step = 0
    resume_source_info = "(Fresh training from step 0)"

    run_ckpts_dir = trainer_dir / "runs" / "moss" / args.lora_name / "checkpoints"

    if train_mode == "resume":
        custom_resume = args.resume_from if (args.resume_from and args.resume_from.lower() not in ("auto", "latest")) else ""
        ckpts = list_lora_checkpoints(trainer_dir, args.lora_name, custom_resume)
        if ckpts:
            resumed_step, latest_ckpt_dir = ckpts[-1]
            # 自动探测断点中的真实 Rank、Alpha 与适配器架构，防止恢复时结构/维度冲突
            t_sf = latest_ckpt_dir / "trainable.safetensors"
            if t_sf.exists():
                l_info = inspect_safetensors_lora(t_sf)
                _apply_checkpoint_spec_alignment(args, l_info, "Resume")
            resume_cfg_str = f'RESUME = "{sanitize_path(latest_ckpt_dir)}"'
            if args.steps <= resumed_step:
                effective_steps = resumed_step + args.steps
                print(
                    f" [Resume Auto-Extend] Checkpoint '{latest_ckpt_dir.name}' is already at step {resumed_step} (>= input steps {args.steps}). "
                    f"Treating {args.steps} as additional steps -> new target total STEPS = {effective_steps}!"
                )
            else:
                effective_steps = args.steps
                print(f" [Resume] Resuming from '{latest_ckpt_dir.name}' (step {resumed_step}) -> target step {effective_steps} (remaining: {effective_steps - resumed_step} steps).")
            resume_source_info = f"Resumed from {latest_ckpt_dir.name} (step {resumed_step} -> {effective_steps})"
        else:
            print(f" [Resume Fallback] No checkpoint directory found for '{args.lora_name}'. Checking for exported .safetensors to continue via INIT_FROM...")
            train_mode = "init_from"

    if train_mode == "init_from":
        # 清理或归档同名 run 下的旧 step_* 目录，确保 INIT_FROM 作为全新周期 (step 0 -> steps) 运行而不误触旧进度
        if run_ckpts_dir.exists():
            backup_root = trainer_dir / "runs" / "moss" / args.lora_name / f"checkpoints_bak_{int(time.time())}"
            try:
                shutil.move(str(run_ckpts_dir), str(backup_root))
                print(f" [Init-From] Archived previous checkpoint states to: {backup_root.name}")
            except Exception:
                pass
        staged_init_dir, l_info = prepare_init_from_checkpoint(
            args.init_from, workspace_dir, args.lora_name, base_output_dir, trainer_dir
        )
        _apply_checkpoint_spec_alignment(args, l_info, "Init-From")
        init_from_cfg_str = f'INIT_FROM = "{sanitize_path(staged_init_dir)}"'
        resume_source_info = f"Continued training (INIT_FROM) based on '{Path(l_info['source_file']).name}' (Rank={args.rank}, Alpha={args.alpha})"
        print(f" [Init-From] Loaded base LoRA weights from: {l_info['source_file']} (training {effective_steps} new steps)")

    elif train_mode == "fresh":
        # 全新训练：若同名 run_ckpts_dir 下有历史高步数断点，将其移入备份目录，防止新训练 latest() 指针混淆
        if run_ckpts_dir.exists() and any(run_ckpts_dir.glob("step_*")):
            backup_root = trainer_dir / "runs" / "moss" / args.lora_name / f"checkpoints_bak_{int(time.time())}"
            try:
                shutil.move(str(run_ckpts_dir), str(backup_root))
                print(f" [Fresh Start] Backed up previous run checkpoints to: {backup_root.name}")
            except Exception:
                pass

    text_drop_val = max(0.0, min(1.0, float(args.text_drop)))
    flip_val = bool(args.flip)
    seed_val = int(args.seed)

    dataset_entries = []
    has_any_jsonl = False
    if multi_subset_summaries:
        any_sub_jsonl = any((workspace_data_root / sub_rec["folder"] / "train.jsonl").is_file() for sub_rec in multi_subset_summaries)
        any_custom_lw = any(abs(float(sub_rec.get("loss_weight", 1.0)) - 1.0) > 1e-6 for sub_rec in multi_subset_summaries)
        if any_sub_jsonl:
            has_any_jsonl = True
        if any_sub_jsonl or any_custom_lw:
            for sub_rec in multi_subset_summaries:
                sub_dir_p = workspace_data_root / sub_rec["folder"]
                sub_jsonl = sub_dir_p / "train.jsonl"
                sub_weight = max(1, int(sub_rec.get("repeats", 1)))
                sub_lw = round(max(0.05, min(5.0, float(sub_rec.get("loss_weight", 1.0)))), 3)
                if sub_jsonl.is_file():
                    ent = {
                        "source": "jsonl",
                        "path": sanitize_path(sub_jsonl),
                        "weight": sub_weight,
                    }
                else:
                    ent = {
                        "source": "folder",
                        "path": sanitize_path(sub_dir_p),
                        "weight": sub_weight,
                        "recursive": False,
                        "txt_as": "nl",
                    }
                if abs(sub_lw - 1.0) > 1e-6:
                    ent["loss_weight"] = sub_lw
                dataset_entries.append(ent)
        else:
            dataset_entries.append({
                "source": "kohya",
                "path": sanitized_data_root,
                "repeat_prefix": "first",
                "artist_from_folder": None,
                "txt_as": "nl",
            })
    else:
        single_sub_dir = workspace_data_root / f"{args.repeats}_{args.lora_name}"
        single_jsonl = single_sub_dir / "train.jsonl"
        if single_jsonl.is_file():
            has_any_jsonl = True
            dataset_entries.append({
                "source": "jsonl",
                "path": sanitize_path(single_jsonl),
                "weight": max(1, int(args.repeats)),
            })
        else:
            dataset_entries.append({
                "source": "kohya",
                "path": sanitized_data_root,
                "repeat_prefix": "first",
                "artist_from_folder": None,
                "txt_as": "nl",
            })

    has_trigger_head = bool((args.trigger_word or "").strip()) or any(
        bool(str(sr.get("trigger", "") or "").strip()) and sr.get("trigger") != "(None)"
        for sr in (multi_subset_summaries or [])
    )
    _tpl_p = trainer_dir / "src" / "kohakumoss_data" / "caption" / "template.py"
    _supports_p_short = _tpl_p.is_file() and ("p_short" in _tpl_p.read_text(encoding="utf-8", errors="ignore"))

    req_cap_tpl = str(getattr(args, "caption_template", "auto") or "auto").strip().lower()
    if req_cap_tpl == "mix" or (req_cap_tpl == "auto" and has_any_jsonl):
        effective_caption_tpl = "mix"
        p_nl_val = max(0.0, min(1.0, float(getattr(args, "caption_p_nl", 0.75))))
        cap_variants_val = max(1, int(getattr(args, "caption_variants", 4)))
        nl_tpl_dict = {"template": "nl", "p_short": 0.35} if (_supports_p_short and cap_variants_val >= 2) else {"template": "nl"}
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
        _dec_p = trainer_dir / "src" / "kohakumoss_data" / "loader" / "decode.py"
        if not (_dec_p.is_file() and '"nearest"' in _dec_p.read_text(encoding="utf-8", errors="ignore")):
            print(" [Resample Guard] decode.py missing 'nearest' patch; falling back RESAMPLE -> 'box'.")
            resample_val = "box"

    background_val = str(getattr(args, "background", "white") or "white").strip().lower()
    if background_val not in ("white", "gray", "black"):
        background_val = "white"

    if str(args.text_device).strip().lower() == "cuda-ring":
        te_kwargs_str = f'TEXT_ENCODER_KWARGS = {{"path": "{sanitize_path(target_text)}", "device": "cuda", "plan": {{"memory": "ring"}}}}'
    else:
        te_kwargs_str = f'TEXT_ENCODER_KWARGS = {{"path": "{sanitize_path(target_text)}", "device": "{args.text_device}"}}'

    datasets_repr = pprint.pformat(dataset_entries, indent=4, width=120, sort_dicts=False)
    data_cfg_code = f"""
data_root = "{sanitized_data_root}"
WEIGHTS = "{sanitized_weights_dir}"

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
IMAGE_ENCODER_KWARGS = {{"path": "{sanitize_path(target_vae)}", "device": "{args.vae_device}"}}
VAE_ENCODE = {{"compile": "off"}}
"""

    warmup_steps, schedule_cfg_str = _build_schedule_cfg(args.lr_scheduler, args.warmup_steps, effective_steps)
    grad_acc_val = max(1, int(args.grad_acc))
    timestep_mu_val = float(args.timestep_mu)
    timestep_mu_end_val = float(getattr(args, "timestep_mu_end", -0.15))
    timestep_slide_win_val = max(0.0, float(getattr(args, "timestep_slide_window", 0.0)))
    timestep_mode, timestep_kwargs_str = _build_timestep_cfg(
        args.timestep,
        timestep_mu_val,
        mu_end=timestep_mu_end_val,
        slide_window=timestep_slide_win_val,
        total_steps=effective_steps,
    )
    save_every_val = max(0, int(args.save_every))
    resolved_save_format = _resolve_save_format(args.save_format)
    weight_decay_val = max(0.0, float(args.weight_decay))
    ema_raw_str = str(args.ema).strip().lower()
    if ema_raw_str == "power":
        ema_cfg_line = 'EMA = {"kind": "power", "sigma_rel": [0.05, 0.10]}'
        ema_val = "power"
    else:
        ema_float = max(0.0, min(0.99999, float(ema_raw_str or "0.0")))
        ema_cfg_line = f"EMA = {ema_float}"
        ema_val = ema_float

    # 训练中预览与 6G/8G 低显存强制保护（<=10GB / 6g / 8g 严格自动关闭 SAMPLE_EVERY=0 防推理 OOM）
    raw_sample_every = max(0, int(getattr(args, "sample_every", 0) or 0))
    if effective_preset in ("6g", "8g") and raw_sample_every > 0:
        print(f" [Preview Guard] VRAM preset '{effective_preset}' (<=10GB) disables training-time sampling automatically (SAMPLE_EVERY: {raw_sample_every} -> 0) to prevent OOM.")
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

    # Teacher 蒸馏显存门槛门禁：<=12G 常驻 5B Teacher 必爆显存，16G 锁 int8，>=24G auto
    req_teacher = str(getattr(args, "teacher_mode", "none") or "none").strip().lower()
    distill_w_val = max(0.0, float(getattr(args, "distill_weight", 0.05) or 0.05))
    if req_teacher == "weights":
        if effective_preset in ("6g", "8g", "12g"):
            print(f" [Teacher Guard] VRAM preset '{effective_preset}' (<=12GB) cannot host resident 5B teacher; forcing TEACHER='' to prevent OOM.")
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
        print(f" [DoRA Guard] DoRA disables input dropout; forcing input_dropout {in_drop} -> 0.0 (rank/module dropout stay active).")
        in_drop = 0.0

    is_healed_backbone = "heal" in transformer_filename.lower()
    fp16_fix_val = "online" if (args.precision == "fp16" and not is_healed_backbone) else "none"
    if fp16_fix_val == "online":
        print(f" [FP16 Guard] Non-heal backbone '{transformer_filename}' under FP16 detected -> enabled FP16_FIX='online' to prevent overflow!")
    fp16_fix_kwargs_str = 'FP16_FIX_KWARGS = {"c": 1 / 16}' if fp16_fix_val == "online" else "FP16_FIX_KWARGS = {}"

    effective_comfy_models = args.comfy_models_dir
    if not effective_comfy_models:
        broad_m, _ = find_broad_comfy_paths()
        if broad_m:
            effective_comfy_models = str(broad_m[0])

    # 按 KohakuMossTrainer 官方 algo_*.py 配方注入各算法防坑参数，确保 LyCORIS 融合内核与 ComfyUI 导出零冲突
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

    train_cfg_code = f"""
from kohakuengine import use_config

{recipe_import}
use_config("{args.lora_name}_local_data.py")

VARIANT = "{model_variant}"
RUN_NAME = "{args.lora_name}"
SEED = {seed_val}
TRANSFORMER = "{transformer_abs_path}"
TEXT_ENCODER = "{text_encoder_abs_path}"
VAE = "{vae_abs_path}"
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
PRECISION = "{args.precision}"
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

    data_cfg_file = user_cfg_dir / f"{args.lora_name}_local_data.py"
    train_cfg_file = user_cfg_dir / f"{args.lora_name}_local.py"

    data_cfg_file.write_text(data_cfg_code.strip(), encoding="utf-8")
    train_cfg_file.write_text(train_cfg_code.strip(), encoding="utf-8")
    print(f" [OK] Generated Data Config:  {data_cfg_file}")
    print(f" [OK] Generated Train Config: {train_cfg_file}")

    # 兼容定位 kogine 入口（venv/Scripts、portable/Scripts、overlay_site 模块直调均不触发 WinError 2）
    def _build_kogine_cmd(*k_args: str) -> list:
        py_p = Path(sys.executable)
        for cand in (
            py_p.parent / "kogine.exe",
            py_p.parent / "Scripts" / "kogine.exe",
            project_root / "runtime" / "overlay_site" / "bin" / "kogine.exe",
        ):
            if cand.is_file():
                return [str(cand), *k_args]
        which_k = shutil.which("kogine")
        if which_k and Path(which_k).is_file():
            return [which_k, *k_args]
        shim = (
            "import importlib.metadata as m, sys; "
            "eps = [e for e in m.entry_points(group='console_scripts') if e.name == 'kogine']; "
            "fn = eps[0].load() if eps else __import__('kohakuengine.cli', fromlist=['main']).main; "
            "sys.argv = ['kogine', *sys.argv[1:]]; "
            "sys.exit(fn())"
        )
        return [sys.executable, "-c", shim, *k_args]

    sub_env = os.environ.copy()
    sub_env.setdefault("HF_HUB_OFFLINE", "1")
    sub_env.setdefault("TRANSFORMERS_OFFLINE", "1")
    try:
        from core.env_manager import build_runtime_pythonpath

        sub_env["PYTHONPATH"] = build_runtime_pythonpath(trainer_dir, project_root, sub_env.get("PYTHONPATH", ""))
    except Exception:
        sub_env["PYTHONPATH"] = os.pathsep.join([str((trainer_dir / "src").resolve()), sub_env.get("PYTHONPATH", "")]).strip(os.pathsep)

    # 6. 执行离线双特征提取 (双离线缓存，禁止云端外联尝试)
    print_banner(f"Step 1/2: Extracting Text Embeddings (Device: {args.text_device.upper()})")
    subprocess.run(
        _build_kogine_cmd("run", "scripts/data/cache_text.py", "--config", f"configs/user/{args.lora_name}_local_data.py"),
        cwd=str(trainer_dir), env=sub_env, creationflags=_NO_WINDOW, check=True,
    )

    print_banner(f"Step 2/2: Extracting Image Latents (Device: {args.vae_device.upper()})")
    subprocess.run(
        _build_kogine_cmd("run", "scripts/data/cache_latents.py", "--config", f"configs/user/{args.lora_name}_local_data.py"),
        cwd=str(trainer_dir), env=sub_env, creationflags=_NO_WINDOW, check=True,
    )

    # 7. 物理级清洗配置文件中的临时离线编码器旋钮（按行整段清洗以兼容 cuda-ring 嵌套字典）
    print_banner("Sanitizing Configuration Knobs for moss.py Validation")
    raw_cfg = data_cfg_file.read_text(encoding="utf-8")
    sanitized_cfg = re.sub(r'(?m)^\s*TEXT_ENCODER_KWARGS\s*=.*$', '', raw_cfg)
    sanitized_cfg = re.sub(r'(?m)^\s*IMAGE_ENCODER_KWARGS\s*=.*$', '', sanitized_cfg)
    data_cfg_file.write_text(sanitized_cfg.strip() + "\n", encoding="utf-8")
    print(" [OK] Knobs TEXT_ENCODER_KWARGS and IMAGE_ENCODER_KWARGS cleanly sanitized.")

    # 8. 配置优雅暂停信号文件 & 后台实时同步守护线程
    pause_flag_file = workspace_dir / ".pause_request"
    if pause_flag_file.exists():
        try:
            pause_flag_file.unlink()
        except Exception:
            pass
    os.environ["KOHAKUMOSS_PAUSE_FILE"] = str(pause_flag_file)
    sub_env["KOHAKUMOSS_PAUSE_FILE"] = str(pause_flag_file)

    import threading
    stop_sync_event = threading.Event()

    def _realtime_checkpoint_sync_loop():
        while not stop_sync_event.wait(10.0):
            try:
                export_and_sync_weights(
                    trainer_dir,
                    args.lora_name,
                    lora_dedicated_folder,
                    effective_comfy_models,
                    args.copy_to_comfy_loras,
                    quiet=True
                )
            except Exception:
                pass

    sync_thread = threading.Thread(target=_realtime_checkpoint_sync_loop, daemon=True)
    sync_thread.start()

    # 8.5 启动主训练循环
    print_banner(f"Starting Local LoRA Training: '{args.lora_name}' (Mode: {train_mode.upper()}, Target Steps: {effective_steps})")
    start_time = time.time()
    train_cmd = _build_kogine_cmd(
        "run", "scripts/train/moss.py",
        "--config", f"configs/user/{args.lora_name}_local.py",
    )
    print(f"Executing: {' '.join(train_cmd)}")
    try:
        subprocess.run(train_cmd, cwd=str(trainer_dir), env=sub_env, creationflags=_NO_WINDOW, check=True)
    finally:
        stop_sync_event.set()
        shutil.rmtree(workspace_dir / "init_from_stage", ignore_errors=True)

    elapsed = time.time() - start_time

    # 9. 智能检索并按最新步数同步导出的 LoRA 权重至专属子文件夹与 ComfyUI
    print_banner(f"Locating and Exporting Latest LoRA Weights to '{lora_dedicated_folder}'")
    exported_files, actual_final_step = export_and_sync_weights(
        trainer_dir,
        args.lora_name,
        lora_dedicated_folder,
        effective_comfy_models,
        args.copy_to_comfy_loras,
        quiet=False
    )

    actual_ran_steps = max(1, (actual_final_step - resumed_step) if actual_final_step > resumed_step else (effective_steps - resumed_step))
    print(f" [OK] Training session ran {actual_ran_steps} steps in {elapsed / 60:.2f} minutes (~{elapsed / actual_ran_steps:.2f} s/step)!")

    is_paused_early = (actual_final_step > 0 and actual_final_step < effective_steps)
    status_label = f"paused_at_step_{actual_final_step}" if is_paused_early else "completed"

    # 生成训练摘要与触发词元数据文件
    lora_dedicated_folder.mkdir(parents=True, exist_ok=True)
    summary_file = lora_dedicated_folder / "training_summary.json"
    summary_data = {
        "lora_name": args.lora_name,
        "status": status_label,
        "train_mode": train_mode,
        "resume_info": resume_source_info,
        "completed_step": actual_final_step if actual_final_step > 0 else effective_steps,
        "target_steps": effective_steps,
        "trigger_word": args.trigger_word if args.trigger_word else "(None)",
        "output_folder": str(lora_dedicated_folder),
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
        "optimizer": args.optimizer,
        "learning_rate": args.lr,
        "lr_scheduler": args.lr_scheduler,
        "warmup_steps": warmup_steps,
        "weight_decay": weight_decay_val,
        "wd_rules": args.wd_rules,
        "ema": ema_val,
        "precision": args.precision,
        "base_precision": effective_base_prec,
        "memory_profile": resolved_profile_name,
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
        "vram_preset": effective_preset,
        "resolution": args.resolution,
        "resample": resample_val,
        "background": background_val,
        "tlora_min_rank": max(1, int(getattr(args, "tlora_min_rank", 1) or 1)),
        "tlora_alpha": float(getattr(args, "tlora_alpha", 1.0) or 1.0),
        "model_variant": model_variant,
        "text_device": args.text_device,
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
        "dataset_mode": "multi_subset" if multi_subset_summaries else "single",
        "subsets": multi_subset_summaries,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "comfyui_prompt_example": (
            f"A high quality digital painting of {args.trigger_word}, in the style of {args.lora_name}, masterpiece, cinematic lighting"
            if args.trigger_word else
            f"A high quality digital painting in the style of {args.lora_name}, masterpiece, cinematic lighting"
        )
    }
    summary_file.write_text(json.dumps(summary_data, indent=4, ensure_ascii=False), encoding="utf-8")
    print(f" [OK] Saved training summary & checkpoint metadata to: {summary_file}")

    if is_paused_early:
        print_banner(f"Training Safely Paused & Saved at Step {actual_final_step} / {effective_steps}!")
        print(f"Current weights exported to: {lora_dedicated_folder}")
        print("You can test the current LoRA in ComfyUI now, or resume training anytime using '--train_mode resume'!")
    else:
        print_banner("Training Pipeline Completed Successfully!")
        print(f"Trained weights are available in: {lora_dedicated_folder}")

if __name__ == "__main__":
    main()
