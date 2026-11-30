"""Hugging Face & CN mirror resumable downloader for MOSS-Image Transformer, Qwen3.5-9B TE, and FLUX.2 VAE."""

import os
import urllib.error
import urllib.request
from pathlib import Path

from .config_store import PROJECT_ROOT

MODEL_CATALOG = {
    "heal_int8": {
        "category": "diffusion_models",
        "repo_id": "KBlueLeaf/MOSS-Image-heal",
        "remote_path": "comfyui/moss_image_heal_int8_convrot.safetensors",
        "filename": "moss_image_heal_int8_convrot.safetensors",
        "size_hint": "~5.8 GB",
        "label": "MOSS-Image-heal INT8 (推荐 6G~16G)",
    },
    "heal_bf16": {
        "category": "diffusion_models",
        "repo_id": "KBlueLeaf/MOSS-Image-heal",
        "remote_path": "comfyui/moss_image_heal_bf16.safetensors",
        "filename": "moss_image_heal_bf16.safetensors",
        "size_hint": "~10.0 GB",
        "label": "MOSS-Image-heal BF16 (24G+/FP8微调推荐)",
    },
    "base_int8": {
        "category": "diffusion_models",
        "repo_id": "Comfy-Org/MOSS-Image",
        "remote_path": "diffusion_models/moss_image_base_int8_convrot.safetensors",
        "filename": "moss_image_base_int8_convrot.safetensors",
        "size_hint": "~5.8 GB",
        "label": "MOSS-Image-Base INT8",
    },
    "base_bf16": {
        "category": "diffusion_models",
        "repo_id": "Comfy-Org/MOSS-Image",
        "remote_path": "diffusion_models/moss_image_base_bf16.safetensors",
        "filename": "moss_image_base_bf16.safetensors",
        "size_hint": "~10.0 GB",
        "label": "MOSS-Image-Base BF16",
    },
    "te_int8": {
        "category": "text_encoders",
        "repo_id": "Comfy-Org/MOSS-Image",
        "remote_path": "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
        "filename": "qwen3.5_9b_int8_convrot.safetensors",
        "size_hint": "~9.7 GB",
        "label": "Qwen3.5-9B INT8 (省内存推荐)",
    },
    "te_bf16": {
        "category": "text_encoders",
        "repo_id": "Comfy-Org/MOSS-Image",
        "remote_path": "text_encoders/qwen3.5_9b_bf16.safetensors",
        "filename": "qwen3.5_9b_bf16.safetensors",
        "size_hint": "~18.0 GB",
        "label": "Qwen3.5-9B BF16 (32G+ 内存首选)",
    },
    "vae_small": {
        "category": "vae",
        "repo_id": "Comfy-Org/MOSS-Image",
        "remote_path": "vae/flux2-vae_small.safetensors",
        "filename": "flux2-vae_small.safetensors",
        "size_hint": "~168 MB",
        "label": "FLUX.2 VAE Small (必需，约 168 MB)",
    },
}


def build_hf_download_urls(repo_id: str, remote_path: str, mirror_mode: str = "auto", proxy_url: str = "") -> list:
    """按直连 / HF-Mirror 国内镜像偏好生成候选下载 URL 列表。"""
    clean_repo = str(repo_id).strip().strip("/")
    clean_file = str(remote_path).strip().lstrip("/")
    hf_url = f"https://huggingface.co/{clean_repo}/resolve/main/{clean_file}"
    mirror_url = f"https://hf-mirror.com/{clean_repo}/resolve/main/{clean_file}"

    mode = str(mirror_mode or "auto").strip().lower()
    if mode == "hf_mirror":
        return [mirror_url, hf_url]
    if mode == "huggingface":
        return [hf_url, mirror_url]
    # auto: 检测到本地代理时优先官方，否则优先 hf-mirror 再回退官方
    return [hf_url, mirror_url] if str(proxy_url or "").strip() else [mirror_url, hf_url]


def _build_opener(proxy_url: str = ""):
    if str(proxy_url or "").strip():
        return urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url}))
    return urllib.request.build_opener()


def download_model_file(
    repo_id: str,
    remote_path: str,
    dest_path: Path,
    *,
    mirror_mode: str = "auto",
    hf_token: str = "",
    proxy_url: str = "",
    on_progress=None,
    on_log=None,
    cancel_event=None,
) -> dict:
    """
    从 HuggingFace 或国内镜像流式下载单个底模权重（支持 .part 断点续传与安全取消）。
    """
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1024:
        return {"ok": True, "path": str(dest), "skipped": True, "bytes": dest.stat().st_size}

    part_path = dest.with_name(dest.name + ".part")
    if not proxy_url:
        try:
            from .kaggle_bridge import detect_system_proxy_url

            proxy_url = detect_system_proxy_url()
        except Exception:
            proxy_url = ""

    urls = build_hf_download_urls(repo_id, remote_path, mirror_mode=mirror_mode, proxy_url=proxy_url)
    opener = _build_opener(proxy_url)
    last_err = None

    for url in urls:
        existing_bytes = part_path.stat().st_size if part_path.is_file() else 0
        headers = {"User-Agent": "MOSS-LoRA-Trainer/1.10"}
        if str(hf_token or "").strip():
            headers["Authorization"] = f"Bearer {hf_token.strip()}"
        if existing_bytes > 0:
            headers["Range"] = f"bytes={existing_bytes}-"

        if on_log:
            resume_note = f" (断点续传自 {existing_bytes / (1024**2):.1f} MB)" if existing_bytes > 0 else ""
            on_log(f"[底模拉取] 连接源: {url}{resume_note}\n")

        try:
            req = urllib.request.Request(url, headers=headers)
            with opener.open(req, timeout=30) as resp:
                status_code = getattr(resp, "status", 200)
                if status_code != 206 and existing_bytes > 0:
                    existing_bytes = 0
                clen_raw = resp.headers.get("Content-Length", "")
                content_len = int(clen_raw) if clen_raw.isdigit() else 0
                total_bytes = (existing_bytes + content_len) if (status_code == 206 and content_len > 0) else content_len
                downloaded = existing_bytes
                mode = "ab" if (status_code == 206 and existing_bytes > 0) else "wb"

                with open(part_path, mode) as out_f:
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            return {"ok": False, "cancelled": True, "error": "用户已取消下载（已保存 .part 断点）"}
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        downloaded += len(chunk)
                        if on_progress:
                            on_progress(downloaded, total_bytes, dest.name)

            if part_path.is_file() and part_path.stat().st_size > 0:
                os.replace(str(part_path), str(dest))
                if on_log:
                    on_log(f"[底模就绪] {dest.name} ({dest.stat().st_size / (1024**2):.1f} MB)\n")
                return {"ok": True, "path": str(dest), "skipped": False, "bytes": dest.stat().st_size}
        except urllib.error.HTTPError as http_err:
            if http_err.code == 416 and part_path.is_file() and part_path.stat().st_size > 0:
                os.replace(str(part_path), str(dest))
                return {"ok": True, "path": str(dest), "skipped": False, "bytes": dest.stat().st_size}
            last_err = f"HTTP {http_err.code}: {http_err.reason}"
            if on_log:
                on_log(f"  ↳ 通道失败 ({last_err})，尝试下一镜像...\n")
        except Exception as err:
            last_err = str(err)
            if on_log:
                on_log(f"  ↳ 通道异常 ({last_err})，尝试下一镜像...\n")

    return {"ok": False, "error": f"全部下载镜像均失败: {last_err}"}


def download_missing_models(
    item_keys: list,
    *,
    target_root: Path = PROJECT_ROOT / "models",
    mirror_mode: str = "auto",
    hf_token: str = "",
    proxy_url: str = "",
    on_progress=None,
    on_log=None,
    cancel_event=None,
) -> dict:
    """批量拉取选中的缺失核心底模文件，返回 {ok, downloaded: {slot: path}, errors: list}。"""
    slot_map = {
        "diffusion_models": "transformer",
        "text_encoders": "text_encoder",
        "vae": "vae",
    }
    downloaded = {}
    errors = []
    root = Path(target_root)

    for key in item_keys:
        meta = MODEL_CATALOG.get(key)
        if not meta:
            errors.append(f"未知模型目录项: {key}")
            continue
        dest = root / meta["category"] / meta["filename"]
        res = download_model_file(
            meta["repo_id"],
            meta["remote_path"],
            dest,
            mirror_mode=mirror_mode,
            hf_token=hf_token,
            proxy_url=proxy_url,
            on_progress=on_progress,
            on_log=on_log,
            cancel_event=cancel_event,
        )
        if res.get("cancelled"):
            return {"ok": False, "cancelled": True, "downloaded": downloaded, "errors": [res.get("error", "")]}
        if res.get("ok"):
            slot = slot_map.get(meta["category"], key)
            downloaded[slot] = res["path"]
        else:
            errors.append(f"{meta['filename']}: {res.get('error')}")

    return {"ok": len(errors) == 0, "downloaded": downloaded, "errors": errors}
