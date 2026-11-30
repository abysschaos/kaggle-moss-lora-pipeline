"""Cross-PC runtime discovery, zero-pollution overlay reuse, GPU/CUDA/XPU probing, safe cache paths, and uv isolation."""

import ctypes
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from .config_store import PROJECT_ROOT
from .trainer_runner import NO_WINDOW

TRAINER_REQUIRED_PACKAGES = (
    "kohaku-engine",
    "kohakuvault",
    "lycoris-lora",
    "anyschedule",
    "safetensors",
    "diffusers",
    "transformers",
    "accelerate",
    "pillow",
    "requests",
    "tqdm",
    "packaging",
)

EXCLUDED_MODEL_SUBDIRS = frozenset({
    "loras",
    "lora",
    "lycoris",
    "embeddings",
    "embedding",
    "controlnet",
    "hypernetworks",
    "upscale_models",
    "esrgan",
    "ipadapter",
    "insightface",
    "sams",
    "ultralytics",
    "animatediff_models",
    "configs",
})

MODEL_CATEGORY_ALIASES = frozenset({
    "diffusion_models",
    "diffusion_model",
    "unet",
    "checkpoints",
    "text_encoders",
    "text_encoder",
    "clip",
    "vae",
})


def list_windows_drives() -> list:
    """动态枚举本机全部真实本地磁盘盘符（支持 A~Z 全盘符，不硬编码 C~G）。"""
    if os.name != "nt":
        return ["/"]
    drives = []
    try:
        bitmask = ctypes.windll.kernel32.GetLogicalDrives()
        get_drive_type = ctypes.windll.kernel32.GetDriveTypeW
        for idx in range(26):
            if not (bitmask & (1 << idx)):
                continue
            letter = chr(ord("A") + idx)
            root = f"{letter}:\\"
            dtype = get_drive_type(root)
            # 2=Removable, 3=Fixed, 4=Remote(mapped), 6=RAMDisk; skip 0/1(invalid) & 5(CDROM)
            if dtype in (2, 3, 4, 6) and os.path.exists(root):
                drives.append(f"{letter}:/")
    except Exception:
        pass
    if not drives:
        for idx in range(2, 26):
            cand = f"{chr(ord('A') + idx)}:/"
            if os.path.exists(cand):
                drives.append(cand)
    return drives


def _strip_yaml_comment_and_quotes(val: str) -> str:
    s = str(val or "").strip()
    if not s:
        return ""
    # 提取引号包裹字符串并忽略引号外注释，如: "D:/AI/models" # comment
    if s[0] in ("'", '"'):
        quote = s[0]
        end_idx = s.find(quote, 1)
        if end_idx > 0:
            return s[1:end_idx].strip()
    if "#" in s:
        s = s.split("#", 1)[0].strip()
    if len(s) >= 2 and s[0] in ("'", '"') and s[-1] == s[0]:
        s = s[1:-1].strip()
    return s


def parse_comfy_extra_model_paths(comfy_root: Path) -> list:
    """
    无第三方 YAML 依赖解析 ComfyUI 根目录 extra_model_paths.yaml（支持 base_path、单行与多行列表）。
    提取存在且属于底模/文本编码器/VAE 类别的真实目录路径。
    """
    root = Path(comfy_root)
    yaml_file = None
    for cand_name in ("extra_model_paths.yaml", "extra_model_paths.yml"):
        cand = root / cand_name
        if cand.is_file():
            yaml_file = cand
            break
    if yaml_file is None:
        return []

    try:
        lines = yaml_file.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return []

    sections = []
    cur_section = None
    cur_key = None

    for raw_line in lines:
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" \t"))
        stripped = raw_line.strip()

        if indent == 0 and stripped.endswith(":") and not stripped.startswith("-"):
            cur_section = {"base_path": "", "entries": {}}
            sections.append(cur_section)
            cur_key = None
            continue

        if cur_section is None:
            continue

        if stripped.startswith("- "):
            item = _strip_yaml_comment_and_quotes(stripped[2:])
            if cur_key and item:
                cur_section["entries"].setdefault(cur_key, []).append(item)
            continue

        if ":" in stripped:
            k_part, v_part = stripped.split(":", 1)
            k_clean = _strip_yaml_comment_and_quotes(k_part).lower()
            v_clean = _strip_yaml_comment_and_quotes(v_part)
            if k_clean == "base_path":
                cur_section["base_path"] = v_clean
                cur_key = None
            else:
                cur_key = k_clean
                if v_clean:
                    for seg in v_clean.splitlines():
                        seg_c = seg.strip()
                        if seg_c:
                            cur_section["entries"].setdefault(k_clean, []).append(seg_c)

    resolved_roots = []
    seen = set()

    def _add_path(p_obj: Path):
        try:
            r = p_obj.resolve()
            key = str(r).lower()
            if r.is_dir() and key not in seen:
                seen.add(key)
                resolved_roots.append(r)
        except Exception:
            pass

    for sec in sections:
        base_str = sec.get("base_path", "")
        if base_str:
            bp = Path(base_str)
            if not bp.is_absolute():
                bp = root / bp
            if bp.is_dir():
                _add_path(bp)
        else:
            bp = root

        for key_name, rel_list in sec.get("entries", {}).items():
            if key_name not in MODEL_CATEGORY_ALIASES and not any(
                tag in key_name for tag in ("diffusion", "unet", "text_enc", "clip", "vae", "checkpoint")
            ):
                continue
            for rel_item in rel_list:
                cand_p = Path(rel_item)
                if not cand_p.is_absolute():
                    cand_p = bp / cand_p
                _add_path(cand_p)

    return resolved_roots


def _find_comfy_root_from_models_dir(models_dir: Path) -> Path:
    """从已知 ComfyUI/models 或整合包路径推断含 extra_model_paths.yaml 的 ComfyUI 根目录。"""
    cur = Path(models_dir)
    for cand in (cur, cur.parent, cur / "ComfyUI"):
        if (cand / "extra_model_paths.yaml").is_file() or (cand / "extra_model_paths.yml").is_file():
            return cand
    return cur


def discover_ai_model_roots(saved_comfy_dir: str = "", include_drive_scan: bool = True) -> list:
    """
    全盘宽域发现本地已有 AI 模型库根目录：
    覆盖显式设置、环境变量(COMFYUI_*/KOHAKUMOSS_WEIGHTS/HF_HOME)、extra_model_paths.yaml 共享库、
    ComfyUI Desktop / 秋叶 ComfyUI-aki / StabilityMatrix / Forge / Pinokio 与 HuggingFace 本地缓存。
    """
    roots = []
    seen = set()

    def _append_dir(path_obj: Path):
        try:
            resolved = path_obj.resolve()
            key = str(resolved).lower()
            if resolved.is_dir() and key not in seen:
                seen.add(key)
                roots.append(resolved)
        except Exception:
            pass

    def _register_comfy_base(base_dir: Path):
        if not base_dir.is_dir():
            return
        for m_pat in ("models", "ComfyUI/models", "*/ComfyUI/models", "Data/Models"):
            try:
                for m in base_dir.glob(m_pat):
                    _append_dir(m)
            except Exception:
                pass
        for yaml_host in (base_dir, base_dir / "ComfyUI"):
            for extra_dir in parse_comfy_extra_model_paths(yaml_host):
                _append_dir(extra_dir)

    # 1. 用户显式指定的 ComfyUI / 模型路径（及同级 extra_model_paths.yaml）
    if saved_comfy_dir and os.path.exists(saved_comfy_dir):
        saved_p = Path(saved_comfy_dir)
        _append_dir(saved_p)
        yaml_root = _find_comfy_root_from_models_dir(saved_p)
        for extra_dir in parse_comfy_extra_model_paths(yaml_root):
            _append_dir(extra_dir)

    # 2. 环境变量（含 HF_HOME 与 KOHAKUMOSS_WEIGHTS）
    for env_key in (
        "COMFYUI_PATH",
        "COMFY_PATH",
        "COMFYUI_MODELS",
        "KOHAKUMOSS_WEIGHTS",
        "HUGGINGFACE_HUB_CACHE",
    ):
        val = str(os.environ.get(env_key, "") or "").strip()
        if val and os.path.exists(val):
            vp = Path(val)
            _append_dir(vp)
            _register_comfy_base(vp)
    hf_home = str(os.environ.get("HF_HOME", "") or "").strip()
    if hf_home:
        hub_dir = Path(hf_home) / "hub"
        _append_dir(hub_dir if hub_dir.is_dir() else Path(hf_home))

    # 3. 项目内 ./models 及 ~/.cache/huggingface/hub
    _append_dir(PROJECT_ROOT / "models")
    default_hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    _append_dir(default_hf_hub)

    # 4. 项目同级与上级整合包、ComfyUI Desktop 与常见便携包目录
    desktop_candidates = [
        Path.home() / "Documents" / "ComfyUI",
        Path.home() / "Documents" / "ComfyUI_Desktop",
    ]
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        desktop_candidates.append(Path(local_app) / "Programs" / "@comfyorgcomfyui-electron")
    for dc in desktop_candidates:
        _register_comfy_base(dc)

    for parent in (PROJECT_ROOT, PROJECT_ROOT.parent, PROJECT_ROOT.parent.parent):
        for pat in ("*[Cc]omfy*", "*[Ss]tability[Mm]atrix*", "*[Ff]orge*", "*sd-webui*"):
            try:
                for p in parent.glob(pat):
                    if p.is_dir():
                        _register_comfy_base(p)
            except Exception:
                pass

    if include_drive_scan:
        base_search_roots = []
        for drv in list_windows_drives():
            base_search_roots.append(Path(drv))
        for sub in ("Downloads", "Desktop"):
            sp = Path.home() / sub
            if sp.is_dir():
                base_search_roots.append(sp)

        dir_globs = (
            "*[Cc]omfy*",
            "*/*[Cc]omfy*",
            "*[Ss]tability[Mm]atrix*",
            "*/*[Ss]tability[Mm]atrix*",
            "*[Pp]inokio*",
            "*sd-webui*",
            "*/*sd-webui*",
            "*[Ff]orge*",
        )
        for s_root in base_search_roots:
            if not s_root.exists():
                continue
            for pat in dir_globs:
                try:
                    for p in s_root.glob(pat):
                        if p.is_dir():
                            _register_comfy_base(p)
                except Exception:
                    pass

    return roots


def discover_python_candidates(
    saved_train_py: str = "",
    saved_comfy_dir: str = "",
    include_drive_scan: bool = True,
) -> list:
    """
    跨 PC 全面检索候选 Python 解释器（项目 venv / 运行时隔离 / 环境变量 / ComfyUI 便携包 /
    秋叶 / StabilityMatrix / Conda / 系统 PATH / 注册表），返回 [{"path": str, "source": str}]。
    """
    candidates = []
    seen = set()

    def _add(py_path, source: str):
        try:
            p = Path(str(py_path).strip().strip('"'))
            if p.name.lower() == "pythonw.exe":
                cli = p.with_name("python.exe")
                if cli.is_file():
                    p = cli
            if not p.is_file():
                return
            resolved = str(p.resolve())
            key = resolved.lower()
            if "windowsapps" in key:
                return
            if key not in seen:
                seen.add(key)
                candidates.append({"path": resolved, "source": source})
        except Exception:
            pass

    # 1. 上次记忆的训练解释器与项目包内独立 venv / runtime
    if saved_train_py:
        _add(saved_train_py, "已保存配置 (train_python)")
    _add(PROJECT_ROOT / "venv" / "Scripts" / "python.exe", "项目包内 venv")
    _add(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe", "项目包内 .venv")
    _add(PROJECT_ROOT / "runtime" / "venv" / "Scripts" / "python.exe", "项目 runtime/venv")
    rt_py_dir = PROJECT_ROOT / "runtime" / "python"
    if rt_py_dir.is_dir():
        for py in rt_py_dir.glob("**/python.exe"):
            _add(py, "项目包内便携 Python")

    # 2. 显式环境变量 COMFYUI_PYTHON
    env_py = str(os.environ.get("COMFYUI_PYTHON", "") or "").strip()
    if env_py:
        _add(env_py, "环境变量 COMFYUI_PYTHON")

    # 3. saved_comfy_dir 同级与上级整合包 Python
    py_rel_patterns = (
        "python/python.exe",
        "python_embeded/python.exe",
        "python_embedded/python.exe",
        "venv/Scripts/python.exe",
        ".venv/Scripts/python.exe",
        "*/python/python.exe",
        "*/python_embeded/python.exe",
        "*/python_embedded/python.exe",
        "*/venv/Scripts/python.exe",
        "*/.venv/Scripts/python.exe",
    )
    if saved_comfy_dir and os.path.exists(saved_comfy_dir):
        cur = Path(saved_comfy_dir).resolve()
        for _ in range(3):
            for rel in py_rel_patterns[:5]:
                _add(cur / rel, f"ComfyUI 目录推导 ({cur.name})")
            if cur.parent == cur:
                break
            cur = cur.parent

    # 4. 常见 AI 桌面版 / 整合包 / Conda / StabilityMatrix / Kohya
    if include_drive_scan:
        ai_roots = [
            PROJECT_ROOT.parent,
            Path.home() / "Documents" / "ComfyUI",
            Path.home() / "StabilityMatrix",
        ]
        for drv in list_windows_drives():
            ai_roots.append(Path(drv))
        for sp in (Path.home() / "Downloads", Path.home() / "Desktop"):
            if sp.is_dir():
                ai_roots.append(sp)

        dir_patterns = (
            "*[Cc]omfy*",
            "*/*[Cc]omfy*",
            "*[Ss]tability[Mm]atrix*",
            "*[Kk]ohya*",
            "*[Oo]ne[Tt]rainer*",
            "*sd-webui*",
            "*[Ff]orge*",
        )
        for ar in ai_roots:
            if not ar.exists():
                continue
            for rel in py_rel_patterns[:5]:
                _add(ar / rel, f"整合包环境 ({ar.name})")
            for dp in dir_patterns:
                try:
                    for folder in ar.glob(dp):
                        if not folder.is_dir():
                            continue
                        for rel in py_rel_patterns:
                            for py_file in folder.glob(rel):
                                _add(py_file, f"整合包 ({folder.name})")
                        stab_pkgs = folder / "Data" / "Packages"
                        if stab_pkgs.is_dir():
                            for pkg_dir in stab_pkgs.iterdir():
                                if pkg_dir.is_dir():
                                    for rel in py_rel_patterns[:5]:
                                        _add(pkg_dir / rel, f"StabilityMatrix ({pkg_dir.name})")
                except Exception:
                    pass

    # Conda / Mamba 环境
    conda_bases = [
        Path.home() / "miniconda3",
        Path.home() / "anaconda3",
        Path.home() / "miniforge3",
        Path.home() / "mambaforge",
    ]
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        conda_bases.extend([
            Path(local_app) / "miniconda3",
            Path(local_app) / "anaconda3",
            Path(local_app) / "miniforge3",
        ])
    for cb in conda_bases:
        if cb.is_dir():
            _add(cb / "python.exe", f"Conda base ({cb.name})")
            envs_dir = cb / "envs"
            if envs_dir.is_dir():
                for env_d in envs_dir.iterdir():
                    if env_d.is_dir():
                        _add(env_d / "python.exe", f"Conda env ({env_d.name})")

    # 5. 系统 PATH 与 当前解释器
    which_py = shutil.which("python")
    if which_py:
        _add(which_py, "系统 PATH Python")
    for p_dir in (os.environ.get("PATH", "") or "").split(";"):
        if p_dir.strip():
            _add(Path(p_dir.strip().strip('"')) / "python.exe", "系统 PATH")
    _add(sys.executable, "当前 GUI Python")

    # 6. Windows 注册表 PythonCore
    if os.name == "nt":
        try:
            import winreg

            for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                try:
                    with winreg.OpenKey(hive, r"SOFTWARE\Python\PythonCore") as core_key:
                        n_sub = winreg.QueryInfoKey(core_key)[0]
                        for idx in range(n_sub):
                            ver = winreg.EnumKey(core_key, idx)
                            try:
                                with winreg.OpenKey(core_key, f"{ver}\\InstallPath") as ip_key:
                                    exe_v, _ = winreg.QueryValueEx(ip_key, "ExecutablePath")
                                    _add(exe_v, f"系统安装 Python {ver}")
                            except OSError:
                                pass
                except OSError:
                    pass
        except Exception:
            pass

    return candidates


_PROBE_SNIPPET = r"""
import importlib.metadata, importlib.util, json, os, pathlib, sys
info = {
    "version": f"{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}",
    "version_tuple": [sys.version_info[0], sys.version_info[1]],
    "is_64bit": sys.maxsize > 2**32,
    "has_tkinter": importlib.util.find_spec("tkinter") is not None,
    "has_torch": False,
    "torch_version": "",
    "torch_cuda": "",
    "cuda_available": False,
    "xpu_available": False,
    "gpu_name": "",
    "gpu_arch": "",
    "vram_gb": 0.0,
    "has_kohakumoss": False,
    "has_pip": importlib.util.find_spec("pip") is not None,
    "has_kaggle": importlib.util.find_spec("kaggle") is not None,
    "has_hf_hub": importlib.util.find_spec("huggingface_hub") is not None,
    "missing_deps": [],
}
try:
    import tkinter  # noqa: F401
    info["has_tkinter"] = True
except Exception:
    info["has_tkinter"] = False
try:
    import torch
    info["has_torch"] = True
    info["torch_version"] = str(getattr(torch, "__version__", ""))
    info["torch_cuda"] = str(getattr(torch.version, "cuda", "") or "")
    info["cuda_available"] = bool(torch.cuda.is_available())
    if info["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = str(props.name)
        info["gpu_arch"] = f"sm{props.major}{props.minor}"
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        info["xpu_available"] = True
        props = torch.xpu.get_device_properties(0)
        info["gpu_name"] = str(props.name)
        info["gpu_arch"] = "xpu"
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
except Exception as err:
    info["torch_error"] = str(err)[:160]

info["has_kohakumoss"] = importlib.util.find_spec("kohakumoss") is not None
req_pkgs = json.loads(os.environ.get("KM_PROBE_REQS", "[]"))
for pkg in req_pkgs:
    try:
        importlib.metadata.distribution(pkg)
    except Exception:
        info["missing_deps"].append(pkg)
print(json.dumps(info, ensure_ascii=False))
"""


def get_overlay_site_dir(project_root: Path = PROJECT_ROOT) -> Path:
    """返回隔离覆盖依赖目录（runtime/overlay_site），确保复用他人整合包时零污染修改原环境。"""
    return Path(project_root) / "runtime" / "overlay_site"


def build_runtime_pythonpath(
    trainer_dir: Path = None,
    project_root: Path = PROJECT_ROOT,
    existing: str = "",
) -> str:
    """构建非侵入式子进程 PYTHONPATH：优先加载 KohakuMossTrainer/src 与包内隔离 overlay_site。"""
    parts = []
    if trainer_dir is not None:
        src_dir = Path(trainer_dir) / "src"
        if src_dir.is_dir():
            parts.append(str(src_dir.resolve()))
    overlay_dir = get_overlay_site_dir(project_root)
    if overlay_dir.is_dir():
        parts.append(str(overlay_dir.resolve()))
    if existing:
        for seg in existing.split(os.pathsep):
            seg_c = seg.strip()
            if seg_c and seg_c not in parts:
                parts.append(seg_c)
    return os.pathsep.join(parts)


def probe_python_runtime(
    py_exe: str,
    *,
    source: str = "",
    trainer_dir: Path = None,
    check_deps: bool = True,
    timeout: int = 12,
) -> dict:
    """以短超时子进程真实校验解释器版本、Tkinter、GPU/CUDA/XPU 可用性与训练依赖完整度。"""
    p = Path(str(py_exe).strip().strip('"'))
    base = {
        "path": str(p),
        "source": source,
        "exists": p.is_file(),
        "version": "",
        "version_tuple": [0, 0],
        "is_64bit": False,
        "has_tkinter": False,
        "has_torch": False,
        "torch_version": "",
        "torch_cuda": "",
        "cuda_available": False,
        "xpu_available": False,
        "gpu_name": "",
        "gpu_arch": "",
        "vram_gb": 0.0,
        "is_embeded": ("python_embed" in str(p).lower()) or any(p.parent.glob("python*._pth")),
        "has_kohakumoss": False,
        "has_pip": False,
        "has_kaggle": False,
        "has_hf_hub": False,
        "missing_deps": list(TRAINER_REQUIRED_PACKAGES),
        "usable_for_train": False,
        "usable_for_gui": False,
        "score": 0,
        "label": f"❌ 不可用 ({p})",
    }
    if not p.is_file():
        return base

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["KM_PROBE_REQS"] = json.dumps(list(TRAINER_REQUIRED_PACKAGES) if check_deps else [])
    if trainer_dir is not None or get_overlay_site_dir(PROJECT_ROOT).is_dir():
        env["PYTHONPATH"] = build_runtime_pythonpath(trainer_dir, PROJECT_ROOT, env.get("PYTHONPATH", ""))

    try:
        res = subprocess.run(
            [str(p), "-c", _PROBE_SNIPPET],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
            creationflags=NO_WINDOW,
        )
        if res.returncode == 0 and res.stdout.strip():
            parsed = json.loads(res.stdout.strip().splitlines()[-1])
            base.update(parsed)
    except Exception as err:
        base["probe_error"] = str(err)[:160]
        return base

    vt = tuple(base.get("version_tuple") or (0, 0))
    py_ok = base.get("is_64bit", False) and vt >= (3, 10)
    gpu_ok = bool(base.get("cuda_available") or base.get("xpu_available"))
    base["usable_for_train"] = bool(py_ok and gpu_ok)
    base["usable_for_gui"] = bool(py_ok and base.get("has_tkinter"))

    score = 0
    if py_ok:
        score += 20
    if gpu_ok:
        score += 100
    elif base.get("has_torch"):
        score += 10
    if "项目包内" in source or (str(PROJECT_ROOT / "venv").lower() in base["path"].lower()):
        score += 40
    if "已保存" in source:
        score += 15
    if base.get("has_kohakumoss"):
        score += 15
    score -= len(base.get("missing_deps") or []) * 2
    base["score"] = score

    if base["usable_for_train"]:
        miss_n = len(base.get("missing_deps") or [])
        miss_txt = "依赖齐全" if miss_n == 0 else f"缺 {miss_n} 项训练包(可零污染补齐)"
        base["label"] = (
            f"✅ {source or 'GPU环境'} | Py{base['version']} | Torch {base['torch_version']} "
            f"[{base['gpu_arch'] or 'CUDA'}] | {miss_txt}"
        )
    elif py_ok and base.get("has_torch"):
        base["label"] = f"⚠️ {source or 'CPU Torch'} | Py{base['version']} | PyTorch 仅 CPU 可用"
    elif base["usable_for_gui"]:
        base["label"] = f"🧩 {source or '标准Python'} | Py{base['version']} | 可驱动界面/云端(无Torch)"
    else:
        base["label"] = f"❌ {source or '不兼容'} | Py{base.get('version') or '?'}"

    return base


def _quick_looks_like_torch_env(py_path: str) -> bool:
    p = Path(py_path)
    py_dir = p.parent
    return (
        (py_dir / "Lib" / "site-packages" / "torch").is_dir()
        or (py_dir.parent / "Lib" / "site-packages" / "torch").is_dir()
        or "venv" in str(p).lower()
        or "python_embed" in str(p).lower()
    )


def select_best_train_python(
    saved_train_py: str = "",
    saved_comfy_dir: str = "",
    *,
    trainer_dir: Path = None,
    include_drive_scan: bool = True,
) -> dict:
    """
    自动择优选择训练 Python：
    优先复用包内 venv / 已保存可用环境 / 其他整合包 GPU CUDA/XPU Python；
    若无任何 GPU Python 但系统有 GUI Python，清晰标记 mode='cloud_only' 或 'needs_install'。
    """
    cands = discover_python_candidates(
        saved_train_py=saved_train_py,
        saved_comfy_dir=saved_comfy_dir,
        include_drive_scan=include_drive_scan,
    )
    probed = []
    for item in cands:
        if not _quick_looks_like_torch_env(item["path"]) and item["path"].lower() != str(Path(sys.executable).resolve()).lower():
            # 先快速探针，若前几轮已命中高分可用环境就免去大量多余探针开销
            pass
        info = probe_python_runtime(item["path"], source=item["source"], trainer_dir=trainer_dir)
        probed.append(info)
        if info["usable_for_train"] and ("项目包内" in item["source"] or "已保存" in item["source"]):
            if len(info["missing_deps"]) == 0:
                return {"mode": "ready", "selected": info, "candidates": probed}

    usable_gpu = sorted((x for x in probed if x["usable_for_train"]), key=lambda d: d["score"], reverse=True)
    if usable_gpu:
        best = usable_gpu[0]
        mode = "ready" if len(best["missing_deps"]) == 0 else "reuse_overlay"
        return {"mode": mode, "selected": best, "candidates": probed}

    gpus = detect_local_gpus()
    has_gpu_hw = any(g.get("kind") in ("nvidia", "xpu") for g in gpus)
    usable_gui = [x for x in probed if x["usable_for_gui"]]
    fallback = usable_gui[0] if usable_gui else (probed[0] if probed else {})
    return {
        "mode": "needs_install" if has_gpu_hw else "cloud_only",
        "selected": fallback,
        "candidates": probed,
        "gpus": gpus,
    }


def recommend_cuda_wheel_tag(cuda_ver_tuple: tuple) -> str:
    """按照 KohakuMossTrainer scripts/install/install.ps1 官方规则匹配 cu130 / cu128 / cu126。"""
    major, minor = int(cuda_ver_tuple[0]), int(cuda_ver_tuple[1])
    code = major * 100 + minor
    if code >= 1300:
        return "cu130"
    if code >= 1208:
        return "cu128"
    if code >= 1206:
        return "cu126"
    return "driver_too_old"


def detect_local_gpus() -> list:
    """探测本机 NVIDIA 多显卡（含 SM 算力、驱动 CUDA 版本）与 Intel Arc XPU。"""
    gpus = []
    driver_cuda = ""
    wheel_tag = "cu128"
    try:
        raw_smi = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=4,
            creationflags=NO_WINDOW,
        )
        if raw_smi.returncode == 0:
            m = re.search(r"CUDA\s+(?:UMD\s+)?Version:\s*(\d+)\.(\d+)", raw_smi.stdout)
            if m:
                driver_cuda = f"{m.group(1)}.{m.group(2)}"
                wheel_tag = recommend_cuda_wheel_tag((int(m.group(1)), int(m.group(2))))

        q_smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=4,
            creationflags=NO_WINDOW,
        )
        if q_smi.returncode == 0 and q_smi.stdout.strip():
            for line in q_smi.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 5:
                    continue
                idx = int(parts[0])
                name = parts[1]
                tot_gb = round(float(parts[2]) / 1024.0, 2)
                free_gb = round(float(parts[3]) / 1024.0, 2)
                cap_parts = parts[4].split(".")
                major = int(cap_parts[0])
                minor = int(cap_parts[1]) if len(cap_parts) > 1 else 0
                sm = major * 10 + minor
                gpus.append({
                    "index": idx,
                    "kind": "nvidia",
                    "name": name,
                    "total_gb": tot_gb,
                    "free_gb": free_gb,
                    "sm": sm,
                    "arch": f"sm{sm}",
                    "bf16": sm >= 80,
                    "fp8": sm >= 89,
                    "supported": sm >= 70,
                    "driver_cuda": driver_cuda,
                    "recommended_wheel": wheel_tag,
                })
    except Exception:
        pass

    if not gpus and os.name == "nt":
        try:
            ps_res = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_VideoController).Name",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                creationflags=NO_WINDOW,
            )
            if ps_res.returncode == 0:
                for line in ps_res.stdout.splitlines():
                    if "Intel(R) Arc" in line:
                        gpus.append({
                            "index": len(gpus),
                            "kind": "xpu",
                            "name": line.strip(),
                            "total_gb": 16.0,
                            "free_gb": 14.0,
                            "sm": 0,
                            "arch": "xpu",
                            "bf16": True,
                            "fp8": False,
                            "supported": True,
                            "driver_cuda": "",
                            "recommended_wheel": "xpu",
                        })
        except Exception:
            pass

    return gpus


def _is_pure_ascii_no_space(text: str) -> bool:
    return bool(text) and text.isascii() and (" " not in text)


def get_safe_ascii_cache_env(project_root: Path = PROJECT_ROOT, gpu_device: str = "auto") -> dict:
    """
    构造跨 PC 训练安全环境变量：
    1. 强制 CUDA_DEVICE_ORDER=PCI_BUS_ID（多卡序与 nvidia-smi 一致），按需设置 CUDA_VISIBLE_DEVICES；
    2. 当用户目录/项目路径含中文或空格时，将 Triton / TorchInductor 缓存重定向到纯 ASCII 路径，防 Windows 编译崩溃。
    """
    env_patch = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    dev_clean = str(gpu_device or "auto").strip().lower()
    if dev_clean and dev_clean not in ("auto", "all"):
        env_patch["CUDA_VISIBLE_DEVICES"] = str(gpu_device).strip()

    ws_cache = (Path(project_root) / "workspace" / ".cache").resolve()
    user_home = str(Path.home())
    needs_redirect = (not _is_pure_ascii_no_space(user_home)) or (not _is_pure_ascii_no_space(str(ws_cache)))
    if needs_redirect:
        ascii_root = None
        for cand in (
            Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "moss_trainer_cache",
            Path(tempfile.gettempdir()) / "moss_trainer_cache",
            Path(r"C:\moss_trainer_cache"),
        ):
            if _is_pure_ascii_no_space(str(cand)):
                try:
                    cand.mkdir(parents=True, exist_ok=True)
                    ascii_root = cand
                    break
                except Exception:
                    continue
        if ascii_root is None:
            ascii_root = ws_cache
            ascii_root.mkdir(parents=True, exist_ok=True)
    else:
        ascii_root = ws_cache
        ascii_root.mkdir(parents=True, exist_ok=True)

    triton_dir = ascii_root / "triton"
    inductor_dir = ascii_root / "torchinductor"
    triton_dir.mkdir(parents=True, exist_ok=True)
    inductor_dir.mkdir(parents=True, exist_ok=True)
    env_patch["TRITON_CACHE_DIR"] = str(triton_dir)
    env_patch["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_dir)
    return env_patch


def run_kohakumoss_doctor(
    train_python: str,
    trainer_dir: Path,
    *,
    clear_failures: bool = False,
    timeout: int = 30,
) -> dict:
    """调用 KohakuMossTrainer 内置 kohakumoss.cli.doctor 生成结构化硬件与工具链体检报告。"""
    py_exe = str(train_python or sys.executable).strip()
    if not Path(py_exe).is_file():
        return {"ok": False, "error": f"未找到训练 Python 解释器：{py_exe}"}
    if not (Path(trainer_dir) / "src" / "kohakumoss" / "cli" / "doctor.py").is_file():
        return {"ok": False, "error": "KohakuMossTrainer 尚未安装完整，无法运行 doctor 诊断。"}

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        rep_path = Path(tf.name)

    try:
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONPATH"] = build_runtime_pythonpath(trainer_dir, PROJECT_ROOT, env.get("PYTHONPATH", ""))
        env.update(get_safe_ascii_cache_env(PROJECT_ROOT))
        cmd = [py_exe, "-m", "kohakumoss.cli.doctor", "--json", str(rep_path)]
        if clear_failures:
            cmd.append("--clear-failures")
        res = subprocess.run(
            cmd,
            cwd=str(trainer_dir),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=NO_WINDOW,
        )
        if rep_path.is_file() and rep_path.stat().st_size > 0:
            report = json.loads(rep_path.read_text(encoding="utf-8", errors="ignore"))
            return {"ok": True, "report": report, "stdout": res.stdout, "stderr": res.stderr}
        return {
            "ok": False,
            "error": (res.stderr or res.stdout or f"doctor exited with {res.returncode}")[:600],
        }
    except Exception as err:
        return {"ok": False, "error": str(err)}
    finally:
        try:
            rep_path.unlink(missing_ok=True)
        except Exception:
            pass


def _detect_proxy_url_safe() -> str:
    try:
        from .kaggle_bridge import detect_system_proxy_url

        return detect_system_proxy_url()
    except Exception:
        return ""


def ensure_uv_binary(project_root: Path = PROJECT_ROOT, *, proxy_url: str = "", on_log=None) -> Path:
    """定位系统已有 uv 或自动下载独立单文件 uv.exe 到包内 runtime/uv.exe。"""
    which_uv = shutil.which("uv")
    if which_uv and Path(which_uv).is_file():
        return Path(which_uv)
    local_uv = Path(project_root) / "runtime" / "uv.exe"
    if local_uv.is_file() and local_uv.stat().st_size > 100000:
        return local_uv

    local_uv.parent.mkdir(parents=True, exist_ok=True)
    proxy = proxy_url or _detect_proxy_url_safe()
    urls = [
        "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip",
        "https://ghfast.top/https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip",
    ]
    tmp_zip = local_uv.parent / "uv_dl.zip"
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
        if proxy
        else urllib.request.build_opener()
    )
    for url in urls:
        try:
            if on_log:
                on_log(f"[包内引导] 正在获取便携包管理器 uv: {url}\n")
            req = urllib.request.Request(url, headers={"User-Agent": "MOSS-LoRA-Trainer/1.10"})
            with opener.open(req, timeout=60) as resp, open(tmp_zip, "wb") as out_f:
                shutil.copyfileobj(resp, out_f)
            with zipfile.ZipFile(tmp_zip, "r") as zf:
                for member in zf.namelist():
                    if member.lower().endswith("uv.exe"):
                        with zf.open(member) as src_f, open(local_uv, "wb") as dst_f:
                            shutil.copyfileobj(src_f, dst_f)
                        break
            tmp_zip.unlink(missing_ok=True)
            if local_uv.is_file():
                return local_uv
        except Exception as err:
            if on_log:
                on_log(f"  ↳ uv 下载通道失败 ({url}): {err}\n")
            tmp_zip.unlink(missing_ok=True)

    raise RuntimeError("未能自动获取 uv.exe，请检查网络或代理后重试。")


def _run_stream_cmd(cmd: list, *, cwd: Path = None, env: dict = None, on_log=None, cancel_event=None) -> int:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=NO_WINDOW,
    )
    for line in iter(proc.stdout.readline, ""):
        if cancel_event is not None and cancel_event.is_set():
            proc.kill()
            raise RuntimeError("用户取消了环境配置操作。")
        if line and on_log:
            on_log("  " + line)
    proc.stdout.close()
    return proc.wait()


def bootstrap_local_runtime(
    *,
    mode: str = "auto",
    target_python: str = "",
    trainer_dir: Path = None,
    project_root: Path = PROJECT_ROOT,
    on_log=None,
    cancel_event=None,
) -> dict:
    """
    三级智能运行环境自举器（绝不破坏他人整合包环境）：
    - reuse_overlay：复用他人 CUDA/XPU 整合包，将缺少的训练器依赖精准装入项目 runtime/overlay_site（绕开宿主 site-packages）
    - install_isolated：用 uv 在项目 runtime/python 拉取带 Tkinter 的独立 Python 3.12 建包内 ./venv，按硬件匹配 PyTorch
    - cloud_lightweight：纯核显无独显模式，仅补齐 Pillow / kaggle / huggingface_hub（免下 3GB PyTorch）
    """
    proj = Path(project_root)
    overlay_dir = get_overlay_site_dir(proj)
    proxy = _detect_proxy_url_safe()
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if proxy:
        env.setdefault("HTTP_PROXY", proxy)
        env.setdefault("HTTPS_PROXY", proxy)

    if mode == "cloud_lightweight":
        py = target_python or sys.executable
        uv_exe = ensure_uv_binary(proj, proxy_url=proxy, on_log=on_log)
        overlay_dir.mkdir(parents=True, exist_ok=True)
        cmd = [str(uv_exe), "pip", "install", "--python", py, "--target", str(overlay_dir), "pillow>=9.4", "kaggle", "huggingface_hub>=0.23.0"]
        if on_log:
            on_log("[轻量环境] 正在补齐云端遥控所需最小依赖 (Pillow / kaggle / huggingface_hub)...\n")
        rc = _run_stream_cmd(cmd, cwd=proj, env=env, on_log=on_log, cancel_event=cancel_event)
        if rc != 0:
            raise RuntimeError(f"轻量云端依赖安装失败（退出码 {rc}）")
        return {"ok": True, "mode": "cloud_lightweight", "train_python": py, "overlay_dir": str(overlay_dir)}

    if mode == "reuse_overlay" and target_python:
        probe = probe_python_runtime(target_python, trainer_dir=trainer_dir, check_deps=True)
        if not probe.get("usable_for_train"):
            raise RuntimeError(f"所选环境不具备可用 GPU/PyTorch：{probe.get('label')}")
        missing = list(probe.get("missing_deps") or [])
        if missing:
            overlay_dir.mkdir(parents=True, exist_ok=True)
            uv_exe = ensure_uv_binary(proj, proxy_url=proxy, on_log=on_log)
            # 按最低安全门槛映射缺失包名（绝不把宿主 torch/torchvision 重下进 overlay）
            spec_map = {
                "kohakuvault": "kohakuvault>=1.1",
                "lycoris-lora": "lycoris-lora>=4.1.3",
                "diffusers": "diffusers>=0.38",
                "transformers": "transformers>=5.3",
                "pillow": "pillow>=9.4",
            }
            install_specs = [spec_map.get(p, p) for p in missing]
            if on_log:
                on_log(f"[零污染复用] 仅将缺失训练依赖装入隔离层 {overlay_dir}：{', '.join(install_specs)}\n")
            cmd = [
                str(uv_exe), "pip", "install",
                "--python", target_python,
                "--target", str(overlay_dir),
                "--no-deps",
                *install_specs,
            ]
            # 对纯工具/训练插件先解析自身非 torch 子依赖：先过滤掉已有 torch/numpy，安全装入缺少的子依赖
            if any(k in missing for k in ("kohaku-engine", "kohakuvault", "lycoris-lora", "anyschedule")):
                cmd = [
                    str(uv_exe), "pip", "install",
                    "--python", target_python,
                    "--target", str(overlay_dir),
                    *install_specs,
                ]
            rc = _run_stream_cmd(cmd, cwd=proj, env=env, on_log=on_log, cancel_event=cancel_event)
            if rc != 0:
                raise RuntimeError(f"零污染隔离依赖补齐失败（退出码 {rc}）")
            # 清理可能被连带拉进 overlay_site 的重复 torch/torchvision，强制统一使用宿主整合包的 GPU PyTorch
            for dup_dir in ("torch", "torchvision", "torchaudio"):
                dp = overlay_dir / dup_dir
                if dp.exists():
                    shutil.rmtree(dp, ignore_errors=True)
        return {"ok": True, "mode": "reuse_overlay", "train_python": target_python, "overlay_dir": str(overlay_dir)}

    # install_isolated：包内独立 venv（自动用 uv 拉取含完整 Tkinter 的 Python 3.12 + 匹配本机驱动的 PyTorch）
    uv_exe = ensure_uv_binary(proj, proxy_url=proxy, on_log=on_log)
    uv_py_root = proj / "runtime" / "python"
    uv_py_root.mkdir(parents=True, exist_ok=True)
    env["UV_PYTHON_INSTALL_DIR"] = str(uv_py_root)
    env["UV_CACHE_DIR"] = str(proj / "runtime" / "uv_cache")

    venv_dir = proj / "venv"
    venv_py = venv_dir / "Scripts" / "python.exe"
    if not venv_py.is_file():
        if on_log:
            on_log("[包内环境] 正在使用 uv 部署自带 Tkinter 的独立 Python 3.12 并创建 ./venv...\n")
        rc_py = _run_stream_cmd([str(uv_exe), "python", "install", "3.12"], cwd=proj, env=env, on_log=on_log, cancel_event=cancel_event)
        if rc_py != 0:
            raise RuntimeError("uv 拉取 Python 3.12 失败")
        rc_venv = _run_stream_cmd([str(uv_exe), "venv", "--python", "3.12", str(venv_dir)], cwd=proj, env=env, on_log=on_log, cancel_event=cancel_event)
        if rc_venv != 0:
            raise RuntimeError("创建包内 ./venv 失败")

    gpus = detect_local_gpus()
    nv_gpus = [g for g in gpus if g.get("kind") == "nvidia"]
    xpu_gpus = [g for g in gpus if g.get("kind") == "xpu"]
    wheel_tag = "cpu"
    torch_spec = "torch>=2.13,<2.15"
    if nv_gpus:
        w = nv_gpus[0].get("recommended_wheel", "cu128")
        if w == "driver_too_old":
            raise RuntimeError(
                f"当前 NVIDIA 驱动支持 CUDA {nv_gpus[0].get('driver_cuda')} < 12.6，请先更新显卡驱动后再执行安装。"
            )
        wheel_tag = w
    elif xpu_gpus:
        wheel_tag = "xpu"
    else:
        return bootstrap_local_runtime(
            mode="cloud_lightweight",
            target_python=str(venv_py),
            trainer_dir=trainer_dir,
            project_root=proj,
            on_log=on_log,
            cancel_event=cancel_event,
        )

    index_url = f"https://download.pytorch.org/whl/{wheel_tag}"
    if on_log:
        on_log(f"[包内环境] 已匹配加速轮子源: {index_url}，正在安装 PyTorch 与引擎依赖...\n")
    rc_torch = _run_stream_cmd(
        [str(uv_exe), "pip", "install", "--python", str(venv_py), torch_spec, "torchvision", "--index-url", index_url],
        cwd=proj,
        env=env,
        on_log=on_log,
        cancel_event=cancel_event,
    )
    if rc_torch != 0:
        raise RuntimeError(f"PyTorch 安装失败（index={index_url}）")

    extra_pkgs = list(TRAINER_REQUIRED_PACKAGES)
    extra_pkgs[extra_pkgs.index("kohakuvault")] = "kohakuvault>=1.1"
    extra_pkgs[extra_pkgs.index("lycoris-lora")] = "lycoris-lora>=4.1.3"
    extra_pkgs[extra_pkgs.index("diffusers")] = "diffusers>=0.38"
    extra_pkgs[extra_pkgs.index("transformers")] = "transformers>=5.3"
    extra_pkgs[extra_pkgs.index("pillow")] = "pillow>=9.4"
    if nv_gpus:
        extra_pkgs.extend(["tilelang>=0.1.15", "triton-windows>=3.7,<3.9", "bitsandbytes"])
    extra_pkgs.extend(["kaggle", "huggingface_hub>=0.23.0"])

    rc_pkgs = _run_stream_cmd(
        [
            str(uv_exe), "pip", "install",
            "--python", str(venv_py),
            *extra_pkgs,
            torch_spec,
            "--extra-index-url", index_url,
            "--index-strategy", "unsafe-best-match",
        ],
        cwd=proj,
        env=env,
        on_log=on_log,
        cancel_event=cancel_event,
    )
    if rc_pkgs != 0:
        raise RuntimeError("包内辅助训练依赖安装失败")

    return {"ok": True, "mode": "install_isolated", "train_python": str(venv_py), "wheel_tag": wheel_tag}
