"""One-click GUI update checker, verified release downloader, atomic updater with rollback, and clean trainer sync."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

from .config_store import PROJECT_ROOT, is_trainer_ready
from .trainer_runner import NO_WINDOW

APP_REPO = "abysschaos/kaggle-moss-lora-pipeline"
TRAINER_REPO = "KohakuBlueleaf/KohakuMossTrainer"

# 热更新时严格保留不动的用户资产/运行环境白名单
PROTECTED_USER_PATHS = frozenset({
    "local_config.json",
    "task_profiles",
    "models",
    "dataset",
    "output",
    "workspace",
    "venv",
    ".venv",
    "runtime",
    "KohakuMossTrainer",
    ".git",
    ".kaggle",
    "kaggle.json",
    "r2_credentials.json",
})


def parse_semver(ver_str: str) -> tuple:
    """将 v1.10.0 / 1.9.1 解析为可比大小的 (major, minor, patch) 整数三元组。"""
    clean = str(ver_str or "").strip().lstrip("vV")
    m = re.match(r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?", clean)
    if not m:
        return (0, 0, 0)
    return (int(m.group(1)), int(m.group(2) or 0), int(m.group(3) or 0))


def is_newer_version(remote_ver: str, local_ver: str) -> bool:
    return parse_semver(remote_ver) > parse_semver(local_ver)


def _detect_proxy_url(proxy_url: str = "") -> str:
    if str(proxy_url or "").strip():
        return str(proxy_url).strip()
    try:
        from .kaggle_bridge import detect_system_proxy_url

        return detect_system_proxy_url()
    except Exception:
        return ""


def _http_get_text(url: str, *, proxy_url: str = "", timeout: int = 12) -> str:
    proxy = _detect_proxy_url(proxy_url)
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
        if proxy
        else urllib.request.build_opener()
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "MOSS-LoRA-Trainer-Updater/1.10",
            "Accept": "application/vnd.github+json",
        },
    )
    with opener.open(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def check_app_update(current_version: str, *, proxy_url: str = "") -> dict:
    """
    检查 GitHub Releases 最新版本（代理感知；API 限流/超时时自动降级读取镜像 VERSION + CHANGELOG）。
    """
    api_url = f"https://api.github.com/repos/{APP_REPO}/releases/latest"
    try:
        data = json.loads(_http_get_text(api_url, proxy_url=proxy_url, timeout=10))
        tag = str(data.get("tag_name", "") or "").strip()
        remote_ver = tag.lstrip("vV")
        assets = data.get("assets") or []
        zip_url = ""
        checksum_url = ""
        zip_name = ""
        for a in assets:
            aname = str(a.get("name", "") or "")
            dl = str(a.get("browser_download_url", "") or "")
            if aname.lower().endswith(".zip") and not zip_url:
                zip_url = dl
                zip_name = aname
            elif aname.lower() == "sha256sums.txt":
                checksum_url = dl
        if not zip_url:
            zip_url = str(data.get("zipball_url") or f"https://github.com/{APP_REPO}/archive/refs/tags/{tag}.zip")
            zip_name = f"{tag}.zip"
        return {
            "ok": True,
            "current_version": current_version,
            "remote_version": remote_ver,
            "tag": tag or f"v{remote_ver}",
            "has_update": is_newer_version(remote_ver, current_version),
            "title": str(data.get("name") or tag),
            "notes": str(data.get("body") or "").strip(),
            "html_url": str(data.get("html_url") or f"https://github.com/{APP_REPO}/releases/tag/{tag}"),
            "zip_url": zip_url,
            "zip_name": zip_name,
            "checksum_url": checksum_url,
            "source": "github_release_api",
        }
    except Exception as api_err:
        # 降级渠道：国内镜像 raw VERSION + CHANGELOG
        for raw_prefix in (
            f"https://ghfast.top/https://raw.githubusercontent.com/{APP_REPO}/main",
            f"https://raw.githubusercontent.com/{APP_REPO}/main",
        ):
            try:
                ver_txt = _http_get_text(f"{raw_prefix}/VERSION", proxy_url=proxy_url, timeout=10).strip()
                if not ver_txt or len(ver_txt) > 32:
                    continue
                tag = f"v{ver_txt.lstrip('vV')}"
                notes_txt = ""
                try:
                    chl = _http_get_text(f"{raw_prefix}/CHANGELOG.md", proxy_url=proxy_url, timeout=10)
                    sec_m = re.search(rf"## \[{re.escape(ver_txt.lstrip('vV'))}\][^\n]*\n(.*?)(?=\n## \[|\Z)", chl, re.S)
                    if sec_m:
                        notes_txt = sec_m.group(1).strip()
                except Exception:
                    pass
                return {
                    "ok": True,
                    "current_version": current_version,
                    "remote_version": ver_txt.lstrip("vV"),
                    "tag": tag,
                    "has_update": is_newer_version(ver_txt, current_version),
                    "title": f"{tag}（通过镜像通道检出）",
                    "notes": notes_txt or "已从仓库同步变更信息。",
                    "html_url": f"https://github.com/{APP_REPO}/releases/tag/{tag}",
                    "zip_url": f"https://github.com/{APP_REPO}/releases/download/{tag}/MOSS_LoRA_Trainer_{tag}_Windows.zip",
                    "zip_name": f"MOSS_LoRA_Trainer_{tag}_Windows.zip",
                    "checksum_url": f"https://github.com/{APP_REPO}/releases/download/{tag}/SHA256SUMS.txt",
                    "source": "raw_fallback",
                }
            except Exception:
                continue
        return {"ok": False, "error": f"检查更新失败：{api_err}"}


def get_local_trainer_sha(trainer_dir: Path) -> str:
    """读取本地 KohakuMossTrainer 的 Git HEAD 或离线标记 .upstream_sha。"""
    tdir = Path(trainer_dir)
    if (tdir / ".git").exists() and shutil.which("git"):
        try:
            res = subprocess.run(
                ["git", "-C", str(tdir), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=4,
                creationflags=NO_WINDOW,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
        except Exception:
            pass
    sha_file = tdir / ".upstream_sha"
    if sha_file.is_file():
        return sha_file.read_text(encoding="utf-8", errors="ignore").strip()
    return ""


def check_trainer_update(trainer_dir: Path, *, proxy_url: str = "") -> dict:
    local_sha = get_local_trainer_sha(trainer_dir)
    api_url = f"https://api.github.com/repos/{TRAINER_REPO}/commits/main"
    try:
        data = json.loads(_http_get_text(api_url, proxy_url=proxy_url, timeout=10))
        remote_sha = str(data.get("sha", "") or "").strip()
        msg = str((data.get("commit") or {}).get("message", "") or "").splitlines()[0]
        return {
            "ok": True,
            "installed": is_trainer_ready(Path(trainer_dir)),
            "local_sha": local_sha[:8] if local_sha else "未知",
            "remote_sha": remote_sha[:8] if remote_sha else "",
            "remote_sha_full": remote_sha,
            "commit_message": msg,
            "has_update": bool(remote_sha and (not local_sha or not remote_sha.startswith(local_sha[:8]))),
        }
    except Exception as err:
        return {
            "ok": False,
            "installed": is_trainer_ready(Path(trainer_dir)),
            "local_sha": local_sha[:8] if local_sha else "未知",
            "error": str(err),
        }


def _sha256_file(path_obj: Path) -> str:
    h = hashlib.sha256()
    with open(path_obj, "rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _parse_checksums(text: str, target_name: str) -> str:
    for line in str(text or "").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1].strip("*").lower() == target_name.lower():
            return parts[0].strip().lower()
    return ""


def _unwrap_single_root(extract_dir: Path) -> Path:
    entries = [p for p in extract_dir.iterdir() if p.name != "__MACOSX"]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return extract_dir


def download_and_verify_release_zip(
    update_info: dict,
    stage_dir: Path,
    *,
    proxy_url: str = "",
    on_progress=None,
    on_log=None,
    cancel_event=None,
) -> Path:
    """下载主程序发行包 ZIP（支持镜像回退与 SHA-256 验真），解压并返回可直接覆写的代码根目录。"""
    stage = Path(stage_dir)
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)

    proxy = _detect_proxy_url(proxy_url)
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
        if proxy
        else urllib.request.build_opener()
    )

    zip_url = str(update_info.get("zip_url") or "")
    tag = str(update_info.get("tag") or "")
    zip_name = str(update_info.get("zip_name") or f"{tag}.zip")
    fallback_src_zip = f"https://github.com/{APP_REPO}/archive/refs/tags/{tag}.zip"

    cand_urls = [zip_url, f"https://ghfast.top/{zip_url}"]
    if fallback_src_zip not in cand_urls:
        cand_urls.extend([fallback_src_zip, f"https://ghfast.top/{fallback_src_zip}"])

    expected_sha = ""
    csum_url = str(update_info.get("checksum_url") or "")
    if csum_url:
        for cu in (csum_url, f"https://ghfast.top/{csum_url}"):
            try:
                csum_txt = _http_get_text(cu, proxy_url=proxy, timeout=8)
                expected_sha = _parse_checksums(csum_txt, zip_name)
                if expected_sha:
                    break
            except Exception:
                continue

    dl_zip = stage / zip_name
    downloaded_from = ""
    last_err = None
    for url in cand_urls:
        if not url:
            continue
        try:
            if on_log:
                on_log(f"[更新下载] 拉取更新包: {url}\n")
            req = urllib.request.Request(url, headers={"User-Agent": "MOSS-LoRA-Trainer-Updater/1.10"})
            with opener.open(req, timeout=45) as resp, open(dl_zip, "wb") as out_f:
                clen = resp.headers.get("Content-Length", "")
                total_b = int(clen) if clen.isdigit() else 0
                got_b = 0
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError("用户取消了更新下载。")
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    got_b += len(chunk)
                    if on_progress:
                        on_progress(got_b, total_b, zip_name)
            downloaded_from = url
            break
        except Exception as err:
            last_err = str(err)
            if on_log:
                on_log(f"  ↳ 通道失败 ({last_err})，切换下一地址...\n")

    if not downloaded_from or not dl_zip.is_file():
        raise RuntimeError(f"更新包下载失败：{last_err}")

    # 仅对命中同包名的二进制发布 ZIP 做严格 SHA256 核验
    if expected_sha and zip_name.lower() in downloaded_from.lower():
        actual_sha = _sha256_file(dl_zip)
        if actual_sha != expected_sha:
            raise RuntimeError(f"SHA-256 校验未通过！期望 {expected_sha}，实际 {actual_sha}")
        if on_log:
            on_log(f"[更新验真] SHA-256 校验通过 ({actual_sha[:12]}...)\n")

    extract_dir = stage / "unpacked"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dl_zip, "r") as zf:
        zf.extractall(extract_dir)

    root_dir = _unwrap_single_root(extract_dir)
    for sentinel in ("VERSION", "gui_local.py", "train_local.py"):
        if not (root_dir / sentinel).is_file():
            raise RuntimeError(f"更新包结构不完整，缺少关键文件：{sentinel}")
    return root_dir


def generate_apply_update_script(
    unpacked_dir: Path,
    project_root: Path,
    current_ver: str,
    target_ver: str,
    parent_pid: int,
    relaunch_cmd: list = None,
) -> Path:
    """
    生成独立 PowerShell 热替换脚本：
    等待旧 GUI 退出释放文件锁 -> 仅备份代码资产 -> 按保护清单覆写新版文件（绝不动用户数据与 venv）-> 失败回滚 -> 重启。
    """
    proj = Path(project_root).resolve()
    src = Path(unpacked_dir).resolve()
    backup_dir = proj / "workspace" / f"_update_backup_v{current_ver}"
    script_path = proj / "workspace" / "_apply_update.ps1"
    script_path.parent.mkdir(parents=True, exist_ok=True)

    protected_ps = ", ".join(f'"{x}"' for x in sorted(PROTECTED_USER_PATHS))
    relaunch_exe = ""
    relaunch_args = ""
    if relaunch_cmd:
        relaunch_exe = str(relaunch_cmd[0]).replace("'", "''")
        if len(relaunch_cmd) > 1:
            relaunch_args = " ".join(f'"{str(a)}"' for a in relaunch_cmd[1:]).replace("'", "''")
    else:
        exe_cand = proj / "MOSS_LoRA_Trainer.exe"
        relaunch_exe = str(exe_cand if exe_cand.is_file() else (proj / "launch_ui.vbs")).replace("'", "''")

    ps_code = f"""$ErrorActionPreference = 'Stop'
$ParentPid = {int(parent_pid)}
$SrcDir = '{str(src).replace("'", "''")}'
$DstDir = '{str(proj).replace("'", "''")}'
$BackupDir = '{str(backup_dir).replace("'", "''")}'
$Protected = @({protected_ps})

# 1. 等待旧控制台进程彻底退出（最多 20 秒）
for ($i = 0; $i -lt 40; $i++) {{
    if (-not (Get-Process -Id $ParentPid -ErrorAction SilentlyContinue)) {{ break }}
    Start-Sleep -Milliseconds 500
}}
Start-Sleep -Milliseconds 300

if (Test-Path $BackupDir) {{ Remove-Item -Path $BackupDir -Recurse -Force -ErrorAction SilentlyContinue }}
New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null

# 2. 仅备份会被更新的源码与根目录入口（绝不触碰 models / dataset / task_profiles / local_config.json / venv）
Get-ChildItem -Path $DstDir -Force | ForEach-Object {{
    if ($Protected -contains $_.Name) {{ return }}
    $bTarget = Join-Path $BackupDir $_.Name
    Copy-Item -Path $_.FullName -Destination $bTarget -Recurse -Force
}}

# 3. 原子替换，任何失败立即回滚
try {{
    Get-ChildItem -Path $SrcDir -Force | ForEach-Object {{
        if ($Protected -contains $_.Name) {{ return }}
        $dest = Join-Path $DstDir $_.Name
        if ($_.PSIsContainer) {{
            if (Test-Path $dest) {{ Remove-Item -Path $dest -Recurse -Force }}
            Copy-Item -Path $_.FullName -Destination $dest -Recurse -Force
        }} else {{
            Copy-Item -Path $_.FullName -Destination $dest -Force
        }}
    }}
}} catch {{
    # 回滚备份
    Get-ChildItem -Path $BackupDir -Force | ForEach-Object {{
        $rDest = Join-Path $DstDir $_.Name
        Copy-Item -Path $_.FullName -Destination $rDest -Recurse -Force -ErrorAction SilentlyContinue
    }}
    Add-Type -AssemblyName System.Windows.Forms
    [System.Windows.Forms.MessageBox]::Show("更新应用失败并已自动回滚至 v{current_ver}：`n$($_.Exception.Message)", "MOSS LoRA 更新回滚", 0, 16) | Out-Null
    exit 1
}}

Remove-Item -Path (Join-Path $DstDir 'workspace\\_update_stage') -Recurse -Force -ErrorAction SilentlyContinue

# 4. 重启新版控制台
$RelaunchExe = '{relaunch_exe}'
$RelaunchArgs = '{relaunch_args}'
if ($RelaunchArgs) {{
    Start-Process -FilePath $RelaunchExe -ArgumentList $RelaunchArgs -WorkingDirectory $DstDir
}} else {{
    Start-Process -FilePath $RelaunchExe -WorkingDirectory $DstDir
}}
"""
    script_path.write_text(ps_code, encoding="utf-8-sig")
    return script_path


def update_trainer_engine_clean(
    trainer_dir: Path,
    project_root: Path = PROJECT_ROOT,
    *,
    proxy_url: str = "",
    on_log=None,
) -> dict:
    """
    无损更新 KohakuMossTrainer（兼容本地补丁造成的 Git 脏工作区：先备份 runs/ 与 configs/user/，
    Git 仓执行 fetch + reset --hard，非 Git 仓走系统代理下载 ZIP 暂存切换并重打兼容补丁）。
    """
    tdir = Path(trainer_dir)
    proj = Path(project_root)
    backup_dir = proj / "workspace" / "_trainer_preserve"
    shutil.rmtree(backup_dir, ignore_errors=True)
    for rel in ("runs", os.path.join("configs", "user")):
        src = tdir / rel
        if src.exists():
            dst = backup_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst, dirs_exist_ok=True)

    proxy = _detect_proxy_url(proxy_url)
    updated_ok = False
    used_mode = ""

    if is_trainer_ready(tdir) and (tdir / ".git").exists() and shutil.which("git"):
        git_prefix = ["git"]
        if proxy:
            git_prefix.extend(["-c", f"http.proxy={proxy}", "-c", f"https.proxy={proxy}"])
        f_res = subprocess.run(
            [*git_prefix, "-C", str(tdir), "fetch", "--depth", "1", "origin", "main"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW,
        )
        if f_res.returncode == 0:
            r_res = subprocess.run(
                ["git", "-C", str(tdir), "reset", "--hard", "origin/main"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW,
            )
            if r_res.returncode == 0 and is_trainer_ready(tdir):
                updated_ok = True
                used_mode = "git_fetch_reset"

    if not updated_ok:
        stage_dir = proj / "workspace" / "_trainer_stage"
        shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        if shutil.which("git"):
            cmds = []
            if proxy:
                cmds.append(["git", "-c", f"http.proxy={proxy}", "-c", f"https.proxy={proxy}", "clone", "--depth", "1", f"https://github.com/{TRAINER_REPO}.git", str(stage_dir)])
            cmds.extend([
                ["git", "clone", "--depth", "1", f"https://github.com/{TRAINER_REPO}.git", str(stage_dir)],
                ["git", "clone", "--depth", "1", f"https://ghfast.top/https://github.com/{TRAINER_REPO}.git", str(stage_dir)],
            ])
            for cmd in cmds:
                shutil.rmtree(stage_dir, ignore_errors=True)
                res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
                if res.returncode == 0 and is_trainer_ready(stage_dir):
                    updated_ok = True
                    used_mode = "git_clone"
                    break

        if not updated_ok:
            tmp_zip = proj / "workspace" / "trainer_main.zip"
            ext_dir = proj / "workspace" / "_trainer_extract"
            opener = (
                urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
                if proxy
                else urllib.request.build_opener()
            )
            for zurl in (
                f"https://github.com/{TRAINER_REPO}/archive/refs/heads/main.zip",
                f"https://ghfast.top/https://github.com/{TRAINER_REPO}/archive/refs/heads/main.zip",
            ):
                try:
                    shutil.rmtree(ext_dir, ignore_errors=True)
                    shutil.rmtree(stage_dir, ignore_errors=True)
                    req = urllib.request.Request(zurl, headers={"User-Agent": "Mozilla/5.0"})
                    with opener.open(req, timeout=45) as resp, open(tmp_zip, "wb") as out_f:
                        shutil.copyfileobj(resp, out_f)
                    with zipfile.ZipFile(tmp_zip, "r") as zf:
                        zf.extractall(ext_dir)
                    sub = ext_dir / "KohakuMossTrainer-main"
                    if sub.is_dir():
                        shutil.move(str(sub), str(stage_dir))
                    if is_trainer_ready(stage_dir):
                        updated_ok = True
                        used_mode = "zip"
                        break
                except Exception:
                    pass
                finally:
                    shutil.rmtree(ext_dir, ignore_errors=True)
                    tmp_zip.unlink(missing_ok=True)

        if updated_ok:
            shutil.rmtree(tdir, ignore_errors=True)
            shutil.move(str(stage_dir), str(tdir))

    # 恢复 runs/ 与 configs/user/
    for rel in ("runs", os.path.join("configs", "user")):
        src = backup_dir / rel
        if src.exists():
            dst = tdir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst, dirs_exist_ok=True)
    shutil.rmtree(backup_dir, ignore_errors=True)

    if not updated_ok:
        return {"ok": False, "error": "全部 Git / 镜像通道均同步失败，原有 KohakuMossTrainer 目录完整保留。"}

    try:
        info = check_trainer_update(tdir, proxy_url=proxy)
        if info.get("remote_sha_full"):
            (tdir / ".upstream_sha").write_text(info["remote_sha_full"], encoding="utf-8")
    except Exception:
        pass

    import train_local

    train_local.apply_compatibility_patches(tdir)
    if on_log:
        on_log(f"[引擎同步] KohakuMossTrainer 更新完成 ({used_mode}) 并已重打兼容补丁。\n")
    return {"ok": True, "mode": used_mode, "sha": get_local_trainer_sha(tdir)}
