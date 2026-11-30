"""
OpenMOSS MOSS-Image 零黑框静默 GUI 启动引导器 (Windows 原生桌面体验)
支持“GUI 解释器”与“GPU 训练解释器”解耦：严选自带 tkinter 的解释器拉起 gui_local.py，
绝不让精简版 python_embeded (无 tkinter) 导致双击静默闪退。
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _prefer_pythonw(py_path: Path) -> Path:
    """优先返回同目录下的 pythonw.exe，确保启动 GUI 时不分配黑框控制台。"""
    pyw = py_path.with_name("pythonw.exe")
    return pyw if pyw.is_file() else py_path


def _has_tkinter(py_path: Path) -> bool:
    """校验解释器（含 venv 的 pyvenv.cfg base home）是否真正包含 _tkinter.pyd。"""
    if not py_path.is_file():
        return False
    py_dir = py_path.parent
    if (py_dir / "DLLs" / "_tkinter.pyd").is_file() or (py_dir / "_tkinter.pyd").is_file():
        return True
    parent = py_dir.parent
    if (parent / "DLLs" / "_tkinter.pyd").is_file():
        return True
    cfg = parent / "pyvenv.cfg"
    if cfg.is_file():
        try:
            for line in cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
                m = re.match(r"^\s*home\s*=\s*(.+)$", line, re.IGNORECASE)
                if m:
                    home = Path(m.group(1).strip().strip('"'))
                    if (home / "DLLs" / "_tkinter.pyd").is_file() or (home / "_tkinter.pyd").is_file():
                        return True
        except Exception:
            pass
    return False


def _has_torch(py_path: Path) -> bool:
    """零子进程快速检测解释器是否自带 torch（支持 portable python/ 与 venv/Scripts/）。"""
    if not py_path.is_file():
        return False
    py_dir = py_path.parent
    return (
        (py_dir / "Lib" / "site-packages" / "torch").is_dir()
        or (py_dir.parent / "Lib" / "site-packages" / "torch").is_dir()
    )


def resolve_best_python() -> Path:
    """检索最佳训练期 PyTorch Python（供 scripts/detect_env.py 调用，不强制要求 tkinter）。"""
    try:
        from core.env_manager import select_best_train_python

        saved_py = ""
        saved_models = ""
        cfg_file = PROJECT_ROOT / "local_config.json"
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            saved_py = str(cfg.get("train_python", "") or "").strip()
            saved_models = str(cfg.get("comfy_models_dir", "") or "").strip()
        res = select_best_train_python(
            saved_train_py=saved_py,
            saved_comfy_dir=saved_models,
            trainer_dir=PROJECT_ROOT / "KohakuMossTrainer",
            include_drive_scan=True,
        )
        sel = res.get("selected") or {}
        if sel.get("usable_for_train") and sel.get("path"):
            return _prefer_pythonw(Path(sel["path"]))
    except Exception:
        pass

    venv_py = PROJECT_ROOT / "venv" / "Scripts" / "python.exe"
    if _has_torch(venv_py):
        return _prefer_pythonw(venv_py)
    return _prefer_pythonw(Path(sys.executable))


def resolve_best_gui_python() -> Path:
    """严格选择具备完整 tkinter 的 Python 启动图形控制台，彻底规避无 Tk 整合包静默闪退。"""
    for cand in (
        PROJECT_ROOT / "venv" / "Scripts" / "python.exe",
        PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",
        PROJECT_ROOT / "runtime" / "venv" / "Scripts" / "python.exe",
    ):
        if _has_tkinter(cand) and _has_torch(cand):
            return _prefer_pythonw(cand)

    try:
        from core.env_manager import discover_python_candidates

        for item in discover_python_candidates("", "", include_drive_scan=True):
            p = Path(item["path"])
            if _has_tkinter(p):
                return _prefer_pythonw(p)
    except Exception:
        pass

    if _has_tkinter(PROJECT_ROOT / "venv" / "Scripts" / "python.exe"):
        return _prefer_pythonw(PROJECT_ROOT / "venv" / "Scripts" / "python.exe")

    return _prefer_pythonw(Path(sys.executable))


def main():
    target_py = resolve_best_gui_python()
    gui_script = PROJECT_ROOT / "gui_local.py"
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    env = os.environ.copy()
    py_dir = str(target_py.parent)
    scripts_dir = str(target_py.parent / "Scripts")
    env["PATH"] = f"{scripts_dir};{py_dir};{env.get('PATH', '')}"

    subprocess.Popen(
        [str(target_py), str(gui_script)],
        cwd=str(PROJECT_ROOT),
        env=env,
        creationflags=creation_flags,
        close_fds=True,
    )


if __name__ == "__main__":
    main()
