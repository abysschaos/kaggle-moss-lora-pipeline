"""Unit tests for v1.10.0 cross-PC portability, extra_model_paths.yaml, model downloader, safe cache env, dual-interpreter CLI, cloud alignment, and GUI updater."""

import functools
import hashlib
import http.server
import json
import os
import re
import socketserver
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import train_local
from core import (
    KAGGLE_ACCELERATORS,
    MODEL_CATALOG,
    PROTECTED_USER_PATHS,
    build_hf_download_urls,
    build_runtime_pythonpath,
    build_train_command,
    check_app_update,
    download_and_verify_release_zip,
    download_model_file,
    find_kaggle_cli,
    generate_apply_update_script,
    get_safe_ascii_cache_env,
    is_newer_version,
    parse_comfy_extra_model_paths,
    parse_semver,
    recommend_cuda_wheel_tag,
    validate_training_params,
)
from core.presets import ADVANCED_DEFAULTS


class _RangeRequestHandler(http.server.BaseHTTPRequestHandler):
    """支持 HTTP 200 全量下载与 206 Range 断点续传校验的本地测试服务端。"""

    payload_map = {}

    def do_GET(self):
        data = self.payload_map.get(self.path)
        if data is None:
            self.send_response(404)
            self.end_headers()
            return
        rng = self.headers.get("Range", "")
        if rng.startswith("bytes="):
            start_str = rng.replace("bytes=", "").split("-", 1)[0]
            start = int(start_str) if start_str.isdigit() else 0
            if start >= len(data):
                self.send_response(416)
                self.end_headers()
                return
            chunk = data[start:]
            self.send_response(206)
            self.send_header("Content-Length", str(len(chunk)))
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            self.end_headers()
            self.wfile.write(chunk)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        return


class PortabilityAndUpdaterTests(unittest.TestCase):
    def test_parse_extra_model_paths_and_lora_exclusion_and_ae_vae(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            comfy_root = root / "ComfyUI-aki"
            shared = root / "SharedModels"
            (shared / "diffusion_models").mkdir(parents=True)
            (shared / "text_encoders").mkdir(parents=True)
            (shared / "vae").mkdir(parents=True)
            (shared / "loras").mkdir(parents=True)
            comfy_root.mkdir(parents=True)

            # extra_model_paths.yaml 含 base_path、单行路径、多行列表与注释
            (comfy_root / "extra_model_paths.yaml").write_text(
                f"""
sdwebui:
  base_path: "{shared.as_posix()}" # 共享库根目录
  diffusion_models: diffusion_models
  text_encoders:
    - text_encoders
  vae: vae
  loras: loras
""",
                encoding="utf-8",
            )

            extra_dirs = parse_comfy_extra_model_paths(comfy_root)
            resolved_names = {p.name for p in extra_dirs}
            self.assertIn("diffusion_models", resolved_names)
            self.assertIn("text_encoders", resolved_names)
            self.assertIn("vae", resolved_names)
            self.assertNotIn("loras", resolved_names)

            # 在 loras/ 下故意放一个叫 moss_image_style_v1.safetensors 的伪 LoRA，不能误认为 5B 底模
            (shared / "loras" / "moss_image_style_v1.safetensors").write_bytes(b"FAKE_LORA")
            # 真正的模型在各自标准目录下（含 ae.safetensors 别名 VAE）
            (shared / "diffusion_models" / "moss_image_heal_int8_convrot.safetensors").write_bytes(b"DIT")
            (shared / "text_encoders" / "qwen3.5_9b_int8_convrot.safetensors").write_bytes(b"TE")
            (shared / "vae" / "ae.safetensors").write_bytes(b"VAE")

            with mock.patch("train_local.find_broad_comfy_paths", return_value=([], [])):
                found = train_local.probe_local_models(str(comfy_root), prefer_bf16_te=False, enforce_min_size=False)
                self.assertIsNotNone(found["transformer"])
                self.assertEqual(found["transformer"].name, "moss_image_heal_int8_convrot.safetensors")
                self.assertEqual(found["text_encoder"].name, "qwen3.5_9b_int8_convrot.safetensors")
                self.assertEqual(found["vae"].name, "ae.safetensors")

                # enforce_min_size=True 下，只有几字节的假文件不会冒充 5B/9B 底模
                found_strict = train_local.probe_local_models(str(comfy_root), prefer_bf16_te=False, enforce_min_size=True)
                self.assertIsNone(found_strict["transformer"])
                self.assertIsNone(found_strict["text_encoder"])
                self.assertIsNone(found_strict["vae"])

                # 仅存在 loras 假文件时也必须跳过，不得误命中
                (shared / "diffusion_models" / "moss_image_heal_int8_convrot.safetensors").unlink()
                found_only_lora = train_local.probe_local_models(str(shared), enforce_min_size=False)
                self.assertIsNone(found_only_lora["transformer"])

    def test_pyproject_torch_pin_patch_and_cuda_wheel_mapping_and_safe_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            trn = Path(tmp) / "KohakuMossTrainer"
            trn.mkdir()
            (trn / "pyproject.toml").write_text(
                'dependencies = [\n    "torch>=2.13,<2.15",\n    "numpy",\n]\n',
                encoding="utf-8",
            )
            train_local.apply_compatibility_patches(trn)
            patched = (trn / "pyproject.toml").read_text(encoding="utf-8")
            self.assertIn('"torch>=2.0"', patched)
            self.assertNotIn("2.15", patched)

            # CUDA driver -> wheel 映射与上游 install.ps1 一致
            self.assertEqual(recommend_cuda_wheel_tag((13, 1)), "cu130")
            self.assertEqual(recommend_cuda_wheel_tag((12, 8)), "cu128")
            self.assertEqual(recommend_cuda_wheel_tag((12, 6)), "cu126")
            self.assertEqual(recommend_cuda_wheel_tag((12, 4)), "driver_too_old")

            # 中文路径触发 ASCII 缓存重定向 + PCI_BUS_ID 多卡序
            cn_proj = Path(tmp) / "中文 测试目录"
            cn_proj.mkdir()
            env_patch = get_safe_ascii_cache_env(cn_proj, gpu_device="1")
            self.assertEqual(env_patch["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
            self.assertEqual(env_patch["CUDA_VISIBLE_DEVICES"], "1")
            self.assertTrue(env_patch["TRITON_CACHE_DIR"].isascii())
            self.assertTrue(env_patch["TORCHINDUCTOR_CACHE_DIR"].isascii())

            # build_runtime_pythonpath 优先级与 zero-copy CLI 构建
            (trn / "src").mkdir()
            pp = build_runtime_pythonpath(trn, Path(tmp), existing="C:/existing")
            self.assertTrue(pp.startswith(str((trn / "src").resolve())))

    def test_dual_interpreter_cli_and_cloud_ref_and_p100_warning(self):
        from core.presets import resolve_preset_for_target

        style_vals, _ = resolve_preset_for_target("style", "local")
        raw = {
            "data_dir": str(PROJECT_ROOT),
            "multi_subset": False,
            "subsets": [],
            "comfy_models_dir": "",
            "output_dir": "./output",
            "lora_name": "dual_py_test",
            "trigger_word": "",
            "precision": "bf16",
            "base_precision": "auto",
            "vram_preset": "auto",
            "resolution": "1024",
            "text_device": "cpu",
            "vae_device": "cuda",
            "steps": "200",
            "save_every": "50",
            "tune": "off",
            "copy_to_comfy_loras": False,
            **ADVANCED_DEFAULTS,
            **style_vals,
        }
        cleaned, err = validate_training_params(raw)
        self.assertIsNone(err)
        fake_train_py = sys.executable
        cmd = build_train_command(cleaned, "fresh", train_python=fake_train_py, gpu_device="1")
        self.assertEqual(cmd[0], fake_train_py)
        self.assertIn("--gpu_device", cmd)
        self.assertEqual(cmd[cmd.index("--gpu_device") + 1], "1")

        # Kaggle 加速卡下拉菜单标注 P100 (sm60) 兼容性警示
        p100_labels = [lbl for key, lbl in KAGGLE_ACCELERATORS if key == "NvidiaTeslaP100"]
        self.assertEqual(len(p100_labels), 1)
        self.assertIn("sm60", p100_labels[0])

        # train_moss --dry_config_check 支持 --kohakumoss_ref
        proc = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "train_moss.py"),
                "--kohakumoss_ref", "deadbeef1234",
                "--dry_config_check",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed["kohakumoss_ref"], "deadbeef1234")

        # 核验零拷贝策略：train_local.py 已去除将模型 shutil.copyfile 到 workspace/models 的旧逻辑
        src_tl = (PROJECT_ROOT / "train_local.py").read_text(encoding="utf-8")
        self.assertNotIn("shutil.copyfile(str(src), str(dst))", src_tl)
        self.assertIn("TRANSFORMER = \"{transformer_abs_path}\"", src_tl)

    def test_model_downloader_catalog_and_range_resume(self):
        self.assertIn("heal_int8", MODEL_CATALOG)
        self.assertIn("te_int8", MODEL_CATALOG)
        self.assertIn("vae_small", MODEL_CATALOG)

        urls_cn = build_hf_download_urls("Org/Repo", "a/b.safetensors", mirror_mode="auto", proxy_url="")
        self.assertTrue(urls_cn[0].startswith("https://hf-mirror.com/"))
        urls_proxy = build_hf_download_urls("Org/Repo", "a/b.safetensors", mirror_mode="auto", proxy_url="http://127.0.0.1:7890")
        self.assertTrue(urls_proxy[0].startswith("https://huggingface.co/"))

        payload = b"MOSS_SAFE_HEADER_" + (b"0123456789ABCDEF" * 2048)
        _RangeRequestHandler.payload_map = {"/test/model.safetensors": payload}

        with socketserver.TCPServer(("127.0.0.1", 0), _RangeRequestHandler) as srv:
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    dst = Path(tmp) / "models" / "vae" / "flux2-vae_small.safetensors"
                    part = dst.with_name(dst.name + ".part")
                    part.parent.mkdir(parents=True, exist_ok=True)
                    # 预先写入前 100 字节模拟断点续传
                    part.write_bytes(payload[:100])
                    url = f"http://127.0.0.1:{port}/test/model.safetensors"
                    with mock.patch("core.model_downloader.build_hf_download_urls", return_value=[url]):
                        res = download_model_file("Org/Repo", "vae/flux2-vae_small.safetensors", dst, mirror_mode="auto")
                    self.assertTrue(res["ok"], res)
                    self.assertTrue(dst.is_file())
                    self.assertFalse(part.exists())
                    self.assertEqual(dst.read_bytes(), payload)
            finally:
                srv.shutdown()

    def test_updater_semver_verify_zip_and_atomic_script_protection(self):
        self.assertEqual(parse_semver("v1.10.2"), (1, 10, 2))
        self.assertTrue(is_newer_version("v1.10.0", "1.9.1"))
        self.assertFalse(is_newer_version("1.9.1", "1.10.0"))
        self.assertIn("local_config.json", PROTECTED_USER_PATHS)
        self.assertIn("task_profiles", PROTECTED_USER_PATHS)
        self.assertIn("models", PROTECTED_USER_PATHS)

        # Mock GitHub Release API 检出更新
        api_body = json.dumps({
            "tag_name": "v2.0.0",
            "name": "v2.0.0",
            "body": "Major upgrade notes",
            "html_url": "https://example.invalid/releases/v2.0.0",
            "assets": [
                {"name": "MOSS_LoRA_Trainer_v2.0.0_Windows.zip", "browser_download_url": "https://example.invalid/v2.zip"},
                {"name": "SHA256SUMS.txt", "browser_download_url": "https://example.invalid/SHA256SUMS.txt"},
            ],
        })
        with mock.patch("core.updater._http_get_text", return_value=api_body):
            upd = check_app_update("1.10.0")
        self.assertTrue(upd["ok"])
        self.assertTrue(upd["has_update"])
        self.assertEqual(upd["remote_version"], "2.0.0")
        self.assertEqual(upd["zip_name"], "MOSS_LoRA_Trainer_v2.0.0_Windows.zip")

        # 端到端通过本地 HTTP Server 下载 Release ZIP + 校验 SHA256SUMS.txt + 生成热替换脚本
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg_src = root / "pkg_src"
            (pkg_src / "core").mkdir(parents=True)
            (pkg_src / "VERSION").write_text("2.0.0\n", encoding="utf-8")
            (pkg_src / "gui_local.py").write_text("# new gui\n", encoding="utf-8")
            (pkg_src / "train_local.py").write_text("# new local\n", encoding="utf-8")
            zip_path = root / "MOSS_LoRA_Trainer_v2.0.0_Windows.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                for f in pkg_src.rglob("*"):
                    if f.is_file():
                        zf.write(f, f"MOSS_LoRA_Trainer_v2.0.0/{f.relative_to(pkg_src).as_posix()}")

            zip_bytes = zip_path.read_bytes()
            sha_hex = hashlib.sha256(zip_bytes).hexdigest().lower()
            sums_bytes = f"{sha_hex}  MOSS_LoRA_Trainer_v2.0.0_Windows.zip\n".encode("utf-8")
            _RangeRequestHandler.payload_map = {
                "/rel/MOSS_LoRA_Trainer_v2.0.0_Windows.zip": zip_bytes,
                "/rel/SHA256SUMS.txt": sums_bytes,
            }
            with socketserver.TCPServer(("127.0.0.1", 0), _RangeRequestHandler) as srv:
                port = srv.server_address[1]
                t = threading.Thread(target=srv.serve_forever, daemon=True)
                t.start()
                try:
                    local_upd = {
                        "tag": "v2.0.0",
                        "zip_name": "MOSS_LoRA_Trainer_v2.0.0_Windows.zip",
                        "zip_url": f"http://127.0.0.1:{port}/rel/MOSS_LoRA_Trainer_v2.0.0_Windows.zip",
                        "checksum_url": f"http://127.0.0.1:{port}/rel/SHA256SUMS.txt",
                    }
                    unpacked = download_and_verify_release_zip(local_upd, root / "stage")
                    self.assertEqual((unpacked / "VERSION").read_text(encoding="utf-8").strip(), "2.0.0")

                    ps_file = generate_apply_update_script(unpacked, root, "1.10.0", "2.0.0", os.getpid())
                    ps_txt = ps_file.read_text(encoding="utf-8-sig")
                    self.assertIn("local_config.json", ps_txt)
                    self.assertIn("task_profiles", ps_txt)
                    self.assertIn("_update_backup_v1.10.0", ps_txt)
                finally:
                    srv.shutdown()

    def test_gui_new_portability_and_update_buttons_exist(self):
        import tkinter as tk
        from ui.app import ModernLocalTrainerGUI

        root = tk.Tk()
        root.withdraw()
        try:
            with (
                mock.patch.object(ModernLocalTrainerGUI, "_start_background_probes", lambda self: None),
                mock.patch.object(ModernLocalTrainerGUI, "save_local_config", lambda self: None),
            ):
                app = ModernLocalTrainerGUI(root)
                self.assertTrue(hasattr(app, "btn_check_update"))
                self.assertTrue(hasattr(app, "var_train_python"))
                self.assertTrue(hasattr(app, "var_gpu_device"))
                self.assertTrue(callable(app.open_model_download_dialog))
                self.assertTrue(callable(app.run_hardware_doctor_dialog))
                self.assertTrue(callable(app.check_for_updates))
                root.update_idletasks()
        finally:
            try:
                root.destroy()
            except Exception:
                pass


if __name__ == "__main__":
    unittest.main()
