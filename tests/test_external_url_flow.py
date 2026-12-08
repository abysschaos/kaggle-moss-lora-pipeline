"""Unit tests for external-URL dataset staging, Kaggle metadata/payload injection, fallback download, and 403 precheck handling."""

import ast
import datetime
import http.server
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import (
    PROJECT_ROOT as CORE_ROOT,
    OperationCancelledError,
    build_cloud_config_payload,
    cleanup_workspace_staging,
    derive_interactive_kernel_slug,
    detect_system_proxy_url,
    diagnose_kaggle_queue_blockers,
    extract_kaggle_outputs_from_dir,
    fetch_kaggle_kernel_status,
    generate_r2_presigned_url,
    pull_and_extract_kaggle_outputs,
    push_kaggle_kernel,
    read_r2_credentials,
    sanitize_external_dataset_url,
    save_r2_credentials,
    stage_external_dataset_zip,
    stage_interactive_notebook_bundle,
    stage_kernel_bundle,
    upload_dataset_to_cloudflare_r2,
    upload_dataset_to_hf_repo,
    upload_external_dataset,
    upload_kaggle_dataset,
    upload_zip_to_external_mirrors,
    validate_training_params,
)


def _make_fake_popen(handler):
    """构造与 _run_curl_upload_with_progress 兼容的 Popen 替身工厂。"""

    def _popen(cmd, **kwargs):
        res = handler(cmd, **kwargs)
        rc = getattr(res, "returncode", 0)
        out_txt = getattr(res, "stdout", "") or ""
        err_txt = getattr(res, "stderr", "") or ""
        out_bytes = out_txt.encode("utf-8") if isinstance(out_txt, str) else out_txt
        err_bytes = err_txt.encode("utf-8") if isinstance(err_txt, str) else err_txt

        proc = mock.Mock()
        proc.pid = 42424
        proc.stdout = io.BytesIO(out_bytes)
        proc.stderr = io.BytesIO(err_bytes)
        proc.returncode = rc
        proc.poll.return_value = rc
        proc.wait.return_value = rc
        return proc

    return _popen


def _sample_cleaned_and_raw(data_dir: Path, multi_subset: bool = False, subsets: list = None):
    raw = {
        "data_dir": str(data_dir),
        "multi_subset": multi_subset,
        "subsets": subsets or [],
        "comfy_models_dir": "",
        "output_dir": str(data_dir / "out"),
        "lora_name": "test_ext_style",
        "trigger_word": "test_trig",
        "transformer_path": "",
        "text_encoder_path": "",
        "vae_path": "",
        "copy_to_comfy_loras": False,
        "precision": "bf16",
        "base_precision": "auto",
        "vram_preset": "auto",
        "resolution": "1024",
        "text_device": "cpu",
        "vae_device": "cuda",
        "algo": "lokr",
        "dora": False,
        "target_preset": "attn-mlp+modulation",
        "loraplus_ratio": "1.0",
        "rank": "32",
        "alpha": "32.0",
        "lr": "1.3e-4",
        "repeats": "6",
        "epochs": "8",
        "steps": "540",
        "save_every": "50",
        "grad_acc": "1",
        "timestep_mu": "-1.09",
        "tune": "off",
        "lokr_factor": "8",
        "lokr_full_matrix": False,
        "lokr_decompose_both": False,
        "train_norms": False,
        "rank_dropout": "0.0",
        "module_dropout": "0.0",
        "input_dropout": "0.0",
        "optimizer": "adamw",
        "lr_scheduler": "cosine",
        "warmup_steps": "-1",
        "weight_decay": "0.01",
        "wd_rules": "moss",
        "ema": "0.97",
        "timestep": "moss",
        "text_drop": "0.05",
        "flip": False,
        "seed": "0",
        "save_format": "both",
        "train_mode": "fresh",
        "resume_path": "",
    }
    cleaned, err = validate_training_params(raw)
    assert not err, err
    return cleaned, raw


class ExternalUrlFlowTests(unittest.TestCase):
    def test_stage_external_dataset_zip_single_and_multi(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds1 = root / "ds1"
            ds1.mkdir()
            (ds1 / "img_one.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
            (ds1 / "img_one.txt").write_text("style caption one", encoding="utf-8")

            stage_out = root / "stage"
            _, raw_single = _sample_cleaned_and_raw(ds1)
            zpath, stats = stage_external_dataset_zip(raw_single, "test-ext-data", stage_root=stage_out)
            self.assertTrue(zpath.is_file())
            self.assertEqual(stats["mode"], "single")
            self.assertEqual(stats["images"], 1)
            self.assertEqual(stats["captions"], 1)
            with zipfile.ZipFile(zpath, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("images/sample_0001.png", names)
                self.assertIn("images/sample_0001.txt", names)
                self.assertIn("cloud_dataset_manifest.json", names)

            ds2 = root / "ds2"
            ds2.mkdir()
            (ds2 / "two.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"1" * 64)
            (ds2 / "two.txt").write_text("second subset", encoding="utf-8")
            _, raw_multi = _sample_cleaned_and_raw(
                ds1,
                multi_subset=True,
                subsets=[
                    {"name": "sub_a", "path": str(ds1), "repeats": 4, "trigger": "trig_a", "enabled": True},
                    {"name": "sub_b", "path": str(ds2), "repeats": 8, "trigger": "trig_b", "enabled": True},
                ],
            )
            zpath_m, stats_m = stage_external_dataset_zip(raw_multi, "test-ext-multi", stage_root=stage_out)
            self.assertEqual(stats_m["mode"], "multi_subset")
            self.assertEqual(stats_m["images"], 2)
            with zipfile.ZipFile(zpath_m, "r") as zf:
                names_m = set(zf.namelist())
                self.assertIn("subsets_cloud.json", names_m)
                manifest = json.loads(zf.read("subsets_cloud.json").decode("utf-8"))
                self.assertEqual(len(manifest), 2)

    def test_payload_and_kernel_bundle_external_url_and_dry_check(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = root / "ds"
            ds.mkdir()
            (ds / "a.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
            (ds / "a.txt").write_text("cap", encoding="utf-8")

            cleaned, _raw = _sample_cleaned_and_raw(ds)
            ext_url = "https://temp.sh/abc/test.zip|https://filebin.net/moss-1234/test.zip"
            opts_url = {
                "accelerator": "NvidiaTeslaT4",
                "variant": "heal",
                "base_quant": "auto",
                "max_run_minutes": 540,
                "dataset_source": "url",
                "dataset_url": ext_url,
            }
            payload = build_cloud_config_payload(cleaned, opts_url)
            self.assertEqual(payload.get("dataset_url"), ext_url)

            payload_local = build_cloud_config_payload(
                cleaned,
                {"accelerator": "NvidiaTeslaT4", "dataset_source": "local", "dataset_url": ext_url},
            )
            self.assertNotIn("dataset_url", payload_local)

            kdir, kinfo = stage_kernel_bundle(
                cleaned,
                opts_url,
                username="testuser",
                dataset_id="testuser/unused-ds",
                kernel_slug="test-ext-kernel",
                stage_root=root / "kstage",
            )
            self.assertEqual(kinfo["metadata"]["dataset_sources"], [])
            self.assertEqual(kinfo["metadata"]["enable_internet"], "true")

            dry = subprocess.run(
                [sys.executable, str(kdir / "train_moss.py"), "--dry_config_check"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            parsed = json.loads(dry.stdout)
            self.assertEqual(parsed["dataset_url"], ext_url)
            self.assertEqual(parsed["algo"], "lokr")
            self.assertEqual(parsed["steps"], 540)

    def test_403_precheck_ignored_when_dataset_op_succeeds(self):
        with tempfile.TemporaryDirectory() as td:
            stage_dir = Path(td)
            (stage_dir / "dataset-metadata.json").write_text("{}", encoding="utf-8")
            fake_cli = {"found": True, "cmd": ["kaggle"], "exe_path": "kaggle", "version": "2.2.5", "source": "test"}

            precheck_403_output = (
                '[Kaggle API HTTP 403] {"error":{"code":403,"message":"Permission \\u0027datasets.get\\u0027 was denied","status":"PERMISSION_DENIED"}}\n'
                "Upload successful: images.zip (36MB)\n"
                "Dataset operation succeeded: https://www.kaggle.com/datasets/user/slug\n"
            )
            fake_status_404 = mock.Mock(returncode=1, stdout="", stderr="403 Forbidden")
            with (
                mock.patch("core.kaggle_bridge.subprocess.run", return_value=fake_status_404),
                mock.patch("core.kaggle_bridge._run_kaggle_dataset_op", return_value=(0, precheck_403_output)),
            ):
                ok, msg = upload_kaggle_dataset(
                    stage_dir,
                    "user/slug",
                    cli_info=fake_cli,
                    verify_poll_attempts=0,
                )
            self.assertTrue(ok, msg)
            self.assertIn("user/slug", msg)

    def test_train_moss_download_dataset_archive_mirror_fallback(self):
        src = (CORE_ROOT / "train_moss.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        ns = {
            "os": __import__("os"),
            "re": __import__("re"),
            "subprocess": subprocess,
            "zipfile": zipfile,
            "Path": Path,
        }
        want = {"_run_curl_download", "_download_dataset_archive"}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in want:
                mod = ast.Module(body=[node], type_ignores=[])
                exec(compile(mod, str(CORE_ROOT / "train_moss.py"), "exec"), ns)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            zip_payload_file = root / "valid.zip"
            with zipfile.ZipFile(zip_payload_file, "w") as zf:
                zf.writestr("images/sample_0001.jpg", b"\xff\xd8\xff\xe0" + b"x" * 512)
                zf.writestr("images/sample_0001.txt", "my_trig, crisp artwork")
            zip_bytes = zip_payload_file.read_bytes()

            class _Handler(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    if self.path == "/bad":
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html")
                        self.end_headers()
                        self.wfile.write(b"<html>not a zip</html>")
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.end_headers()
                    self.wfile.write(zip_bytes)

                def log_message(self, format, *args):
                    pass

            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                dest_zip = str(root / "out.zip")
                spec = f"https://x0.at/blocked.zip|http://127.0.0.1:{port}/bad|http://127.0.0.1:{port}/good.zip"
                used = ns["_download_dataset_archive"](spec, dest_zip)
                self.assertTrue(used.endswith("/good.zip"))
                self.assertTrue(zipfile.is_zipfile(dest_zip))
                with self.assertRaises(RuntimeError):
                    ns["_download_dataset_archive"]("https://x0.at/only.zip", dest_zip)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_r2_presigned_url_sigv4_format_and_dry_check_masking(self):
        fixed_ts = datetime.datetime(2026, 11, 23, 4, 0, 0, tzinfo=datetime.timezone.utc)
        url1 = generate_r2_presigned_url(
            account_id="acct123456",
            access_key_id="ak_test_key",
            secret_access_key="sk_test_secret_value",
            bucket="moss-private",
            object_key="moss-datasets/my_data.zip",
            method="GET",
            expires_seconds=604800,
            now_utc=fixed_ts,
        )
        url2 = generate_r2_presigned_url(
            account_id="acct123456",
            access_key_id="ak_test_key",
            secret_access_key="sk_test_secret_value",
            bucket="moss-private",
            object_key="moss-datasets/my_data.zip",
            method="GET",
            expires_seconds=604800,
            now_utc=fixed_ts,
        )
        self.assertEqual(url1, url2)
        self.assertIn("https://acct123456.r2.cloudflarestorage.com/moss-private/moss-datasets/my_data.zip?", url1)
        self.assertIn("X-Amz-Algorithm=AWS4-HMAC-SHA256", url1)
        self.assertIn("ak_test_key%2F20261123%2Fauto%2Fs3%2Faws4_request", url1)
        self.assertIn("X-Amz-Expires=604800", url1)
        self.assertRegex(url1, r"X-Amz-Signature=[0-9a-f]{64}$")

        dry = subprocess.run(
            [sys.executable, str(CORE_ROOT / "train_moss.py"), "--dry_config_check", "--dataset_url", url1],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        parsed = json.loads(dry.stdout)
        self.assertIn("X-Amz-Signature=***", parsed["dataset_url"])
        self.assertNotIn(url1.split("X-Amz-Signature=")[1], parsed["dataset_url"])

    def test_upload_dataset_to_cloudflare_r2_mocked_put(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = root / "ds"
            ds.mkdir()
            (ds / "art.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"a" * 64)
            (ds / "art.txt").write_text("clean brushwork", encoding="utf-8")

            r2_cred_file = root / "r2_credentials.json"
            ok_save, msg_save = save_r2_credentials(
                "acct999", "ak999", "sk999", bucket="my-bucket", r2_json_path=r2_cred_file
            )
            self.assertTrue(ok_save, msg_save)
            snap = read_r2_credentials(r2_json_path=r2_cred_file)
            self.assertTrue(snap["has_secret"])
            self.assertEqual(snap["bucket"], "my-bucket")

            cleaned, raw = _sample_cleaned_and_raw(ds)
            fake_put = mock.Mock(returncode=0, stdout="\n__HTTP_CODE__:200\n", stderr="")
            with mock.patch("core.kaggle_bridge.detect_system_proxy_url", return_value="http://127.0.0.1:7890"), \
                 mock.patch("core.kaggle_bridge.subprocess.Popen", side_effect=_make_fake_popen(lambda *_a, **_k: fake_put)) as m_popen:
                ok, signed_url, stats = upload_dataset_to_cloudflare_r2(
                    raw,
                    {
                        "account_id": "acct999",
                        "access_key_id": "ak999",
                        "secret_access_key": "sk999",
                        "bucket": "my-bucket",
                        "prefix": "style-zips",
                    },
                    dataset_slug="r2-style",
                    stage_root=root / "stage",
                )
            self.assertTrue(ok, signed_url)
            self.assertIn("X-Amz-Signature=", signed_url)
            self.assertEqual(stats["r2_bucket"], "my-bucket")
            put_cmd = m_popen.call_args[0][0]
            self.assertIn("-X", put_cmd)
            self.assertIn("PUT", put_cmd)
            self.assertIn("-4", put_cmd)
            self.assertIn("-x", put_cmd)
            self.assertIn("http://127.0.0.1:7890", put_cmd)

            kdir, kinfo = stage_kernel_bundle(
                cleaned,
                {"accelerator": "NvidiaTeslaT4", "dataset_source": "r2", "dataset_url": signed_url},
                username="testuser",
                dataset_id="testuser/unused",
                kernel_slug="r2-kernel-test",
                stage_root=root / "kstage",
            )
            self.assertEqual(kinfo["metadata"]["dataset_sources"], [])
            self.assertTrue((kdir / "train_moss.py").is_file())

    def test_upload_dataset_to_hf_repo_mocked_hf_api(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = root / "ds"
            ds.mkdir()
            (ds / "sample.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"b" * 64)
            (ds / "sample.txt").write_text("painted style", encoding="utf-8")
            _, raw = _sample_cleaned_and_raw(ds)

            captured = {}

            class _FakeHfApi:
                def __init__(self, token=None):
                    captured["token"] = token

                def whoami(self):
                    return {"name": "mockuser"}

                def create_repo(self, **kwargs):
                    captured["create_repo"] = kwargs

                def upload_folder(self, **kwargs):
                    captured["upload_folder"] = kwargs
                    staged = Path(kwargs["folder_path"])
                    captured["files"] = sorted(p.relative_to(staged).as_posix() for p in staged.rglob("*") if p.is_file())

            fake_mod = types.SimpleNamespace(HfApi=_FakeHfApi)
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_mod}):
                ok, repo_out, stats = upload_dataset_to_hf_repo(
                    raw,
                    repo_id="https://huggingface.co/datasets/alice/my-private-style",
                    hf_token="hf_test_write_tok",
                    subdir="v1_subset",
                    private=True,
                    stage_root=root / "hf_stage",
                )
                self.assertTrue(ok, repo_out)
                self.assertEqual(repo_out, "alice/my-private-style")
                self.assertEqual(stats["images"], 1)
                self.assertEqual(captured["token"], "hf_test_write_tok")
                self.assertEqual(captured["create_repo"]["repo_type"], "dataset")
                self.assertTrue(captured["create_repo"]["private"])
                self.assertTrue(captured["create_repo"]["exist_ok"])
                self.assertEqual(captured["upload_folder"]["path_in_repo"], "v1_subset")
                self.assertIn("images/sample_0001.jpg", captured["files"])
                self.assertIn("images/sample_0001.txt", captured["files"])

                # 仓库框留空时自动从 Token 反查用户名并创建 <username>/moss-lora-datasets + <lora_name> 子目录
                captured.clear()
                ok2, repo_out2, stats2 = upload_dataset_to_hf_repo(
                    raw,
                    repo_id="",
                    hf_token="hf_test_write_tok",
                    subdir="",
                    private=True,
                    stage_root=root / "hf_stage_auto",
                )
            self.assertTrue(ok2, repo_out2)
            self.assertEqual(repo_out2, "mockuser/moss-lora-datasets")
            self.assertEqual(stats2["repo_id"], "mockuser/moss-lora-datasets")
            self.assertEqual(stats2["subdir"], "test-ext-style")
            self.assertEqual(captured["create_repo"]["repo_id"], "mockuser/moss-lora-datasets")
            self.assertTrue(captured["create_repo"]["private"])
            self.assertEqual(captured["upload_folder"]["path_in_repo"], "test-ext-style")

    def test_5_mirror_rotation_parsers_exclude_x0at(self):
        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "pack.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("hello.txt", "ok")

            called_urls = []

            def _fake_subproc(cmd, **kwargs):
                joined = " ".join(str(x) for x in cmd)
                called_urls.append(joined)
                if "temp.sh/upload" in joined:
                    return mock.Mock(returncode=0, stdout="https://temp.sh/AbC12/pack.zip\n", stderr="")
                if "filebin.net" in joined:
                    return mock.Mock(returncode=0, stdout='{"bin":{"id":"moss-12345678"}}', stderr="")
                if "transfer.whalebone.io" in joined:
                    return mock.Mock(returncode=0, stdout="https://transfer.whalebone.io/Wk99z/pack.zip\n", stderr="")
                if "ul.sto.care" in joined:
                    return mock.Mock(returncode=0, stdout='{"url":"https://trystocare.com/abc123xyz"}', stderr="")
                if "tmpfiles.org" in joined:
                    return mock.Mock(returncode=0, stdout='{"status":"success","data":{"url":"https://tmpfiles.org/999/pack.zip"}}', stderr="")
                return mock.Mock(returncode=1, stdout="", stderr="unknown")

            with mock.patch("core.kaggle_bridge.detect_system_proxy_url", return_value="http://127.0.0.1:7890"), \
                 mock.patch("core.kaggle_bridge.subprocess.Popen", side_effect=_make_fake_popen(_fake_subproc)):
                ok, combined, mirrors = upload_zip_to_external_mirrors(zpath, max_mirrors=6)
            self.assertTrue(ok, combined)
            self.assertEqual(len(mirrors), 5)
            self.assertEqual(
                [m["host"] for m in mirrors],
                ["temp.sh", "filebin.net", "transfer.whalebone.io", "trystocare.com", "tmpfiles.org"],
            )
            self.assertFalse(any("x0.at" in u for u in called_urls))
            filebin_cmds = [u for u in called_urls if "filebin.net" in u]
            self.assertEqual(len(filebin_cmds), 1)
            self.assertIn(" -T ", filebin_cmds[0])
            self.assertNotIn("--data-binary", filebin_cmds[0])
            self.assertIn("-4", filebin_cmds[0])
            self.assertIn("-x http://127.0.0.1:7890", filebin_cmds[0])
            self.assertIn("--speed-limit 20480", filebin_cmds[0])
            self.assertIn("--speed-time 20", filebin_cmds[0])

    def test_external_mirrors_default_stops_after_first_success_and_falls_back(self):
        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "pack.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("hello.txt", "ok")

            # 1) 默认调用且首站 temp.sh 成功时：仅执行 1 次上传即停止，返回纯单条直链（无 '|'）
            calls_1 = []

            def _first_ok(cmd, **kwargs):
                joined = " ".join(str(x) for x in cmd)
                calls_1.append(joined)
                return mock.Mock(returncode=0, stdout="https://temp.sh/FirstOk/pack.zip\n", stderr="")

            with mock.patch("core.kaggle_bridge.detect_system_proxy_url", return_value=""), \
                 mock.patch("core.kaggle_bridge.subprocess.Popen", side_effect=_make_fake_popen(_first_ok)):
                ok1, url1, mirrors1 = upload_zip_to_external_mirrors(zpath)
            self.assertTrue(ok1, url1)
            self.assertEqual(len(calls_1), 1)
            self.assertEqual(len(mirrors1), 1)
            self.assertEqual(mirrors1[0]["host"], "temp.sh")
            self.assertEqual(url1, "https://temp.sh/FirstOk/pack.zip")
            self.assertNotIn("|", url1)

            # 2) 首站 temp.sh 失败时自动顺延第 2 站 filebin.net，成功即止不再尝试后续 3 站
            calls_2 = []
            logs_2 = []

            def _second_ok(cmd, **kwargs):
                joined = " ".join(str(x) for x in cmd)
                calls_2.append(joined)
                if "temp.sh/upload" in joined:
                    return mock.Mock(returncode=28, stdout="", stderr="Connection timed out")
                if "filebin.net" in joined:
                    return mock.Mock(returncode=0, stdout='{"bin":{"id":"moss-9988"}}', stderr="")
                return mock.Mock(returncode=1, stdout="", stderr="should not run")

            with mock.patch("core.kaggle_bridge.detect_system_proxy_url", return_value=""), \
                 mock.patch("core.kaggle_bridge.subprocess.Popen", side_effect=_make_fake_popen(_second_ok)):
                ok2, url2, mirrors2 = upload_zip_to_external_mirrors(zpath, on_log=logs_2.append)
            self.assertTrue(ok2, url2)
            self.assertEqual(len(calls_2), 2)
            self.assertIn("temp.sh", calls_2[0])
            self.assertIn("filebin.net", calls_2[1])
            self.assertEqual(len(mirrors2), 1)
            self.assertEqual(mirrors2[0]["host"], "filebin.net")
            self.assertNotIn("|", url2)
            self.assertTrue(any("自动顺延" in line for line in logs_2))

            # 3) upload_external_dataset 默认透传单站即止语义
            ds = Path(td) / "ds"
            ds.mkdir()
            (ds / "img.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
            (ds / "img.txt").write_text("clean style", encoding="utf-8")
            _, raw = _sample_cleaned_and_raw(ds)
            calls_3 = []

            def _ds_first_ok(cmd, **kwargs):
                calls_3.append(" ".join(str(x) for x in cmd))
                return mock.Mock(returncode=0, stdout="https://temp.sh/DsOne/test.zip\n", stderr="")

            with mock.patch("core.kaggle_bridge.detect_system_proxy_url", return_value=""), \
                 mock.patch("core.kaggle_bridge.subprocess.Popen", side_effect=_make_fake_popen(_ds_first_ok)):
                ok3, url3, stats3 = upload_external_dataset(raw, dataset_slug="single-stop", stage_root=Path(td) / "stg")
            self.assertTrue(ok3, url3)
            self.assertEqual(len(calls_3), 1)
            self.assertEqual(len(stats3["mirrors"]), 1)
            self.assertEqual(url3, "https://temp.sh/DsOne/test.zip")

    def test_sanitize_x0at_and_kernel_failure_message_surfacing(self):
        raw_spec = "https://x0.at/agQX.zip|https://filebin.net/moss-1/a.zip|https://transfer.whalebone.io/2/a.zip"
        expected = "https://filebin.net/moss-1/a.zip|https://transfer.whalebone.io/2/a.zip"
        self.assertEqual(sanitize_external_dataset_url(raw_spec), expected)
        self.assertEqual(sanitize_external_dataset_url("https://x0.at/only.zip"), "")

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td)
            (ds / "img.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
            (ds / "img.txt").write_text("clean art", encoding="utf-8")
            cleaned, _ = _sample_cleaned_and_raw(ds)
            payload = build_cloud_config_payload(
                cleaned,
                {"accelerator": "NvidiaTeslaT4", "dataset_source": "url", "dataset_url": raw_spec},
            )
            self.assertEqual(payload.get("dataset_url"), expected)

        fake_cli = {"found": True, "cmd": ["kaggle"], "exe_path": "kaggle", "version": "2.2.5", "source": "test"}
        cancel_stdout = 'norrisgavincortni/moss-train-d1a has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"\n'
        with (
            mock.patch("core.kaggle_bridge.subprocess.run", return_value=mock.Mock(returncode=0, stdout=cancel_stdout, stderr="")),
            mock.patch("core.kaggle_bridge._probe_kernel_failure_message", return_value="Canceled by backend."),
        ):
            st = fetch_kaggle_kernel_status("norrisgavincortni/moss-train-d1a", cli_info=fake_cli)
        self.assertEqual(st["state"], "cancel")
        self.assertEqual(st["failure_message"], "Canceled by backend.")
        self.assertIn("Canceled by backend.", st["label"])

    def test_extract_prefers_latest_step_and_archives_checkpoints_without_zip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dl_dir = root / "dl"
            out_dir = root / "out"
            comfy_dir = root / "comfy"
            (comfy_dir / "models" / "loras").mkdir(parents=True)
            lora = "my_test_style"

            snap_dir = dl_dir / "runs" / "moss" / lora / "ema_snapshots"
            snap_dir.mkdir(parents=True)
            (snap_dir / "step_00000540.safetensors").write_bytes(b"SNAP_INTERNAL")

            resume_dir = dl_dir / "resume_latest" / lora / "step_00000540"
            resume_dir.mkdir(parents=True)
            (resume_dir / "optim.safetensors").write_bytes(b"RESUME_OPT_INTERNAL")

            for step_num, tag in ((350, b"OLD_350"), (540, b"NEW_540")):
                ck_dir = dl_dir / "runs" / "moss" / lora / "checkpoints" / f"step_{step_num:08d}"
                exp_dir = ck_dir / "export"
                exp_dir.mkdir(parents=True)
                (ck_dir / "state.json").write_text(json.dumps({"step": step_num}), encoding="utf-8")
                (ck_dir / "optim.pt").write_bytes(b"OPT" * 100)
                (ck_dir / "optim.safetensors").write_bytes(b"OPT_SF" * 50)
                (ck_dir / "trainable.safetensors").write_bytes(b"TRN_" + tag)
                (ck_dir / "ema.safetensors").write_bytes(b"EMA_" + tag)
                (exp_dir / f"{lora}-comfy.safetensors").write_bytes(b"COMFY_" + tag)
                (exp_dir / f"{lora}-lycoris.safetensors").write_bytes(b"LYCO_" + tag)
                (exp_dir / f"{lora}-power0.05-comfy.safetensors").write_bytes(b"P005C_" + tag)
                (exp_dir / f"{lora}-power0.1-comfy.safetensors").write_bytes(b"P010C_" + tag)
                (exp_dir / f"{lora}-power0.05-lycoris.safetensors").write_bytes(b"P005L_" + tag)

            res = extract_kaggle_outputs_from_dir(
                dl_dir,
                lora_name=lora,
                output_dir=str(out_dir),
                comfy_models_dir=str(comfy_dir),
                copy_to_comfy=True,
            )
            self.assertTrue(res["ok"])
            lora_out = out_dir / lora
            self.assertEqual((lora_out / f"{lora}-comfy.safetensors").read_bytes(), b"COMFY_NEW_540")
            self.assertEqual((lora_out / f"{lora}-lycoris.safetensors").read_bytes(), b"LYCO_NEW_540")
            self.assertEqual((lora_out / f"{lora}-power0.05-comfy.safetensors").read_bytes(), b"P005C_NEW_540")
            self.assertEqual((lora_out / f"{lora}-power0.1-comfy.safetensors").read_bytes(), b"P010C_NEW_540")
            self.assertEqual((lora_out / f"{lora}-power0.05-lycoris.safetensors").read_bytes(), b"P005L_NEW_540")
            self.assertEqual((lora_out / f"{lora}-trainable.safetensors").read_bytes(), b"TRN_NEW_540")
            # 绝不将内部 ema.safetensors / optim* / ema_snapshots 泄漏进成品目录
            self.assertFalse((lora_out / "ema.safetensors").exists())
            self.assertFalse((lora_out / "optim.safetensors").exists())
            self.assertFalse((lora_out / "step_00000540.safetensors").exists())
            # 阶段性 checkpoints/ 同步保留独立的 Power EMA 文件名，互不覆盖
            self.assertEqual((lora_out / "checkpoints" / f"{lora}_step000350-comfy.safetensors").read_bytes(), b"COMFY_OLD_350")
            self.assertEqual((lora_out / "checkpoints" / f"{lora}_step000540-comfy.safetensors").read_bytes(), b"COMFY_NEW_540")
            self.assertEqual((lora_out / "checkpoints" / f"{lora}_step000540-power0.05-comfy.safetensors").read_bytes(), b"P005C_NEW_540")
            # ComfyUI 目录在存在 -comfy 时仅同步 -comfy 家族（含 Power EMA），跳过重复 -lycoris
            comfy_lora_sub = comfy_dir / "models" / "loras" / lora
            self.assertTrue((comfy_lora_sub / f"{lora}-comfy.safetensors").is_file())
            self.assertTrue((comfy_lora_sub / f"{lora}-power0.05-comfy.safetensors").is_file())
            self.assertTrue((comfy_lora_sub / f"{lora}-power0.1-comfy.safetensors").is_file())
            self.assertFalse((comfy_lora_sub / f"{lora}-lycoris.safetensors").exists())
            self.assertFalse((comfy_lora_sub / f"{lora}-power0.05-lycoris.safetensors").exists())
            # 验证已精简掉旧步数、ema_snapshots 与 optim*，保留 step_00000540 用于断点续炼
            self.assertFalse((dl_dir / "runs" / "moss" / lora / "checkpoints" / "step_00000350").exists())
            self.assertFalse(snap_dir.exists())
            self.assertFalse((dl_dir / "resume_latest").exists())
            kept_latest = dl_dir / "runs" / "moss" / lora / "checkpoints" / "step_00000540"
            self.assertTrue((kept_latest / "state.json").is_file())
            self.assertTrue((kept_latest / "trainable.safetensors").is_file())
            self.assertFalse((kept_latest / "optim.pt").exists())
            self.assertFalse((kept_latest / "optim.safetensors").exists())

    def test_pull_recovers_weights_when_cli_fails_with_partial_and_zero_byte_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_proj = root / "proj"
            dl_dir = fake_proj / "workspace" / "kaggle_outputs" / "partial_lora"
            dl_dir.mkdir(parents=True)
            out_dir = fake_proj / "output"

            zip_path = dl_dir / "partial_lora_lora_results.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("partial_lora-comfy.safetensors", b"ZIP_COMFY_OK")
                zf.writestr("partial_lora-lycoris.safetensors", b"ZIP_LYCO_OK")
                zf.writestr("metrics.jsonl", '{"step": 1, "loss": 0.3}\n')

            top_exp = dl_dir / "runs" / "moss" / "partial_lora" / "export"
            top_exp.mkdir(parents=True)
            (top_exp / "partial_lora-lycoris.safetensors").write_bytes(b"")
            (top_exp / "partial_lora-lycoris.safetensors.kaggle-partial").write_text('{"size": 123}', encoding="utf-8")

            fake_cli = {"found": True, "cmd": ["kaggle"], "exe_path": "kaggle", "version": "2.2.5", "source": "test"}
            with (
                mock.patch("core.kaggle_bridge.PROJECT_ROOT", fake_proj),
                mock.patch("core.kaggle_bridge._stream_subprocess", return_value=(1, "ReadTimeout on .kaggle-partial")),
            ):
                res = pull_and_extract_kaggle_outputs("user/kernel", "partial_lora", str(out_dir), cli_info=fake_cli)

            self.assertTrue(res["ok"], res)
            self.assertIn("partial_warning", res)
            self.assertEqual((out_dir / "partial_lora" / "partial_lora-comfy.safetensors").read_bytes(), b"ZIP_COMFY_OK")
            self.assertEqual((out_dir / "partial_lora" / "partial_lora-lycoris.safetensors").read_bytes(), b"ZIP_LYCO_OK")
            self.assertTrue(Path(res["metrics_path"]).is_file())
            self.assertFalse((top_exp / "partial_lora-lycoris.safetensors.kaggle-partial").exists())
            self.assertFalse(zip_path.exists())

    def test_upload_external_and_r2_clean_temporary_zip_after_upload(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = root / "ds"
            ds.mkdir()
            (ds / "img.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
            (ds / "img.txt").write_text("clean style", encoding="utf-8")
            _, raw = _sample_cleaned_and_raw(ds)
            stage_root = root / "kaggle_dataset_stage"

            with mock.patch("core.kaggle_bridge.upload_zip_to_external_mirrors", return_value=(True, "https://temp.sh/abc/x.zip", [])):
                ok_ext, _url_ext, _ = upload_external_dataset(raw, dataset_slug="ext-clean", stage_root=stage_root)
            self.assertTrue(ok_ext)
            self.assertEqual(list(stage_root.glob("*.zip")), [])

            fake_put = mock.Mock(returncode=0, stdout="\n__HTTP_CODE__:200\n", stderr="")
            with mock.patch("core.kaggle_bridge.detect_system_proxy_url", return_value=""), \
                 mock.patch("core.kaggle_bridge.subprocess.Popen", side_effect=_make_fake_popen(lambda *_a, **_k: fake_put)):
                ok_r2, _url_r2, _ = upload_dataset_to_cloudflare_r2(
                    raw,
                    {"account_id": "a", "access_key_id": "b", "secret_access_key": "c", "bucket": "bkt"},
                    dataset_slug="r2-clean",
                    stage_root=stage_root,
                )
            self.assertTrue(ok_r2)
            self.assertEqual(list(stage_root.glob("*.zip")), [])

    def test_cleanup_workspace_staging_rescues_outputs_removes_empty_and_protects_models(self):
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            ws = proj / "workspace"
            out = proj / "output"

            # 保护目录与有效成品
            (ws / "models" / "vae").mkdir(parents=True)
            (ws / "models" / "vae" / "kept.safetensors").write_bytes(b"MODEL_OK")
            (ws / "temp").mkdir(parents=True)
            (ws / "temp" / "inductor.txt").write_text("ok", encoding="utf-8")
            (out / "valid_lora").mkdir(parents=True)
            (out / "valid_lora" / "valid_lora-comfy.safetensors").write_bytes(b"VALID")

            # 待清理空目录与过期中转
            (out / "empty_old").mkdir(parents=True)
            (ws / "kaggle_dataset_stage" / "old").mkdir(parents=True)
            (ws / "kaggle_dataset_stage" / "old" / "junk.zip").write_bytes(b"J" * 1024)
            (ws / "kaggle_kernel_stage" / "old_k").mkdir(parents=True)
            (ws / "kaggle_kernel_stage" / "old_k" / "train_moss.py").write_text("x", encoding="utf-8")
            (ws / "init_from_stage" / "old_init").mkdir(parents=True)
            (ws / "init_from_stage" / "old_init" / "trainable.safetensors").write_bytes(b"T" * 1024)
            (ws / "trainer_main.zip").write_bytes(b"")

            # 待自愈归档的云端拉回缓存
            ko = ws / "kaggle_outputs" / "unpacked_style"
            ko.mkdir(parents=True)
            with zipfile.ZipFile(ko / "unpacked_style_lora_results.zip", "w") as zf:
                zf.writestr("unpacked_style-comfy.safetensors", b"RESCUED_COMFY")

            report = cleanup_workspace_staging(project_root=proj, output_dir=str(out))
            self.assertIn("unpacked_style", report["rescued_loras"])
            self.assertTrue((out / "unpacked_style" / "unpacked_style-comfy.safetensors").is_file())
            self.assertTrue((out / "valid_lora" / "valid_lora-comfy.safetensors").is_file())
            self.assertTrue((ws / "models" / "vae" / "kept.safetensors").is_file())
            self.assertTrue((ws / "temp" / "inductor.txt").is_file())
            self.assertFalse((out / "empty_old").exists())
            self.assertFalse((ws / "kaggle_dataset_stage").exists())
            self.assertFalse((ws / "kaggle_kernel_stage").exists())
            self.assertFalse((ws / "init_from_stage").exists())
            self.assertFalse((ws / "trainer_main.zip").exists())
            self.assertFalse((ko / "unpacked_style_lora_results.zip").exists())

    def test_interactive_notebook_bundle_no_run_and_queue_blocker_hint(self):
        self.assertEqual(derive_interactive_kernel_slug("d1a2-train"), "d1a2-train-nb")
        self.assertEqual(derive_interactive_kernel_slug("d1a2-train-nb"), "d1a2-train-nb")
        self.assertLessEqual(len(derive_interactive_kernel_slug("a" * 50)), 50)
        self.assertTrue(derive_interactive_kernel_slug("a" * 50).endswith("-nb"))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cleaned, _ = _sample_cleaned_and_raw(root)
            cleaned["lora_name"] = "d1a"
            stage_dir, info = stage_interactive_notebook_bundle(
                cleaned_params=cleaned,
                cloud_opts={
                    "dataset_source": "url",
                    "accelerator": "NvidiaTeslaT4",
                    "dataset_url": "https://example.com/moss-data-d1a_direct.zip",
                    "max_run_minutes": 520,
                    "base_variant": "heal",
                    "parallel": "ddp",
                    "gpus": "auto",
                },
                username="testuser",
                dataset_id="testuser/d1a-data",
                kernel_slug="moss-train-d1a-nb",
                stage_root=root,
            )
            self.assertEqual(info["kernel_id"], "testuser/moss-train-d1a-nb")
            nb_path = stage_dir / "train_moss_interactive.ipynb"
            self.assertTrue(nb_path.is_file())
            nb_obj = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb_obj["nbformat"], 4)
            self.assertEqual(len(nb_obj["cells"]), 4)
            guide_src = "".join(nb_obj["cells"][0]["source"])
            self.assertIn("Edit", guide_src)

            payload_cell = nb_obj["cells"][1]
            self.assertTrue(payload_cell["metadata"].get("_kg_hide-input"))
            payload_src = "".join(payload_cell["source"])
            self.assertTrue(payload_src.startswith("%%writefile /kaggle/working/train_moss.py\n"))
            self.assertNotIn("base64", payload_src)
            self.assertNotIn("zlib", payload_src)
            self.assertIn("moss-data-d1a_direct.zip", payload_src)
            self.assertIn("d1a", payload_src)

            runner_src = "".join(nb_obj["cells"][2]["source"])
            self.assertIn("subprocess.Popen", runner_src)
            self.assertIn("train_moss.py", runner_src)

            dl_src = "".join(nb_obj["cells"][3]["source"])
            self.assertIn("FileLink", dl_src)

            meta = json.loads((stage_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["kernel_type"], "notebook")
            self.assertEqual(meta["code_file"], "train_moss_interactive.ipynb")
            self.assertEqual(meta["dataset_sources"], [])

            seen_cmds = []
            ok_cli_out = "Kernel version 1 successfully saved without running.  See https://www.kaggle.com/code/testuser/moss-train-d1a-nb\n"
            with mock.patch("core.kaggle_bridge.find_kaggle_cli", return_value={"found": True, "cmd": ["kaggle"]}), \
                 mock.patch("core.kaggle_bridge._stream_subprocess", side_effect=lambda cmd, cwd, **kw: (seen_cmds.append(list(cmd)), (0, ok_cli_out))[1]):
                ok, url, msg = push_kaggle_kernel(stage_dir, accelerator="NvidiaTeslaT4", no_run=True)
            self.assertTrue(ok)
            self.assertEqual(url, "https://www.kaggle.com/code/testuser/moss-train-d1a-nb/edit")
            self.assertIn("--no-run", seen_cmds[0])
            self.assertIn("免排队", msg)

            with mock.patch("core.kaggle_bridge.find_kaggle_cli", return_value={"found": True, "cmd": ["kaggle"]}), \
                 mock.patch("core.kaggle_bridge._stream_subprocess", return_value=(0, "Kernel push error: Notebook not found\n")):
                ok_err, _url_err, msg_err = push_kaggle_kernel(stage_dir, accelerator="NvidiaTeslaT4", no_run=True)
            self.assertFalse(ok_err)
            self.assertIn("Notebook not found", msg_err)

        diag_payload = json.dumps({
            "active_commits": ["testuser/old-job (QUEUED)"],
            "interactive_gpu_drafts": ["testuser/notebookf3d6dacb8f (NvidiaTeslaT4)"],
        })
        cli_mock = {"found": True, "cmd": ["kaggle"]}
        mock_status_res = mock.Mock(returncode=0, stdout='testuser/moss-train-d1a has status "KernelWorkerStatus.QUEUED"', stderr="")
        mock_diag_res = mock.Mock(returncode=0, stdout=diag_payload, stderr="")
        with mock.patch("core.kaggle_bridge.find_kaggle_cli", return_value=cli_mock), \
             mock.patch("core.kaggle_bridge._resolve_kaggle_python_exe", return_value="python"), \
             mock.patch("core.kaggle_bridge.subprocess.run", side_effect=[mock_status_res, mock_diag_res]):
            st = fetch_kaggle_kernel_status("testuser/moss-train-d1a", cli_info=cli_mock)
        self.assertTrue(st["ok"])
        self.assertEqual(st["state"], "queued")
        self.assertIn("notebookf3d6dacb8f", st["queue_hint"])
        self.assertIn("old-job", st["label"])

    def test_push_kaggle_kernel_retries_and_curl_fallback_on_10054(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cleaned, _ = _sample_cleaned_and_raw(root)
            p_zero = build_cloud_config_payload(cleaned, {"max_run_minutes": 0})
            self.assertEqual(p_zero["max_run_minutes"], 0)
            p_empty = build_cloud_config_payload(cleaned, {"max_run_minutes": ""})
            self.assertEqual(p_empty["max_run_minutes"], 540)

            stage_dir = root / "stage"
            stage_dir.mkdir()
            (stage_dir / "train_moss.py").write_text("print('hi')\n", encoding="utf-8")
            (stage_dir / "kernel-metadata.json").write_text(json.dumps({
                "id": "testuser/k1",
                "title": "k1",
                "code_file": "train_moss.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": "true",
                "enable_gpu": "true",
                "enable_tpu": "false",
                "enable_internet": "true",
                "dataset_sources": [],
                "competition_sources": [],
                "kernel_sources": [],
                "machine_shape": "NvidiaTeslaT4",
            }), encoding="utf-8")
            kj = root / "kaggle.json"
            kj.write_text(json.dumps({"username": "testuser", "key": "secret_key_val"}), encoding="utf-8")

            cli_mock = {"found": True, "cmd": ["kaggle"]}
            err_10054 = (1, "('Connection aborted.', ConnectionResetError(10054, 'reset', None, 10054, None))\n")
            ok_out = (0, "Kernel version 1 successfully pushed.  Please check progress at https://www.kaggle.com/code/testuser/k1\n")

            with mock.patch("core.kaggle_bridge.find_kaggle_cli", return_value=cli_mock), \
                 mock.patch("core.kaggle_bridge.time.sleep") as m_sleep, \
                 mock.patch("core.kaggle_bridge._stream_subprocess", side_effect=[err_10054, ok_out]):
                ok1, url1, _msg1 = push_kaggle_kernel(stage_dir, accelerator="NvidiaTeslaT4", kaggle_json_path=kj)
            self.assertTrue(ok1)
            self.assertEqual(url1, "https://www.kaggle.com/code/testuser/k1")
            m_sleep.assert_called_once()

            seen_curl = []

            def _fake_curl(cmd, **kw):
                seen_curl.append((list(cmd), kw.get("input", "")))
                return mock.Mock(
                    returncode=0,
                    stdout='{"url": "https://www.kaggle.com/code/testuser/k1", "versionNumber": 2}\n__HTTP_CODE__:200\n',
                    stderr="",
                )

            with mock.patch("core.kaggle_bridge.find_kaggle_cli", return_value=cli_mock), \
                 mock.patch("core.kaggle_bridge.time.sleep"), \
                 mock.patch("core.kaggle_bridge.shutil.which", return_value="curl.exe"), \
                 mock.patch("core.kaggle_bridge._stream_subprocess", side_effect=[err_10054, err_10054, err_10054]), \
                 mock.patch("core.kaggle_bridge.subprocess.run", side_effect=_fake_curl):
                ok2, url2, msg2 = push_kaggle_kernel(stage_dir, accelerator="NvidiaTeslaT4", kaggle_json_path=kj)
            self.assertTrue(ok2)
            self.assertEqual(url2, "https://www.kaggle.com/code/testuser/k1")
            self.assertIn("v2", msg2)
            self.assertEqual(len(seen_curl), 1)
            self.assertTrue(all("secret_key_val" not in arg for arg in seen_curl[0][0]))
            self.assertIn("secret_key_val", seen_curl[0][1])

            def _fake_curl_err(cmd, **kw):
                return mock.Mock(
                    returncode=0,
                    stdout='{"error": "Max GPU session count reached"}\n__HTTP_CODE__:400\n',
                    stderr="",
                )

            with mock.patch("core.kaggle_bridge.find_kaggle_cli", return_value=cli_mock), \
                 mock.patch("core.kaggle_bridge.time.sleep"), \
                 mock.patch("core.kaggle_bridge.shutil.which", return_value="curl.exe"), \
                 mock.patch("core.kaggle_bridge._stream_subprocess", side_effect=[err_10054, err_10054, err_10054]), \
                 mock.patch("core.kaggle_bridge.subprocess.run", side_effect=_fake_curl_err):
                ok3, _url3, msg3 = push_kaggle_kernel(stage_dir, accelerator="NvidiaTeslaT4", kaggle_json_path=kj)
            self.assertFalse(ok3)
            self.assertIn("Max GPU session count reached", msg3)

            with mock.patch("core.kaggle_bridge.find_kaggle_cli", return_value=cli_mock), \
                 mock.patch("core.kaggle_bridge.time.sleep") as m_sleep_nt, \
                 mock.patch("core.kaggle_bridge._stream_subprocess", return_value=(0, "Kernel push error: Notebook not found\n")) as m_sub_nt, \
                 mock.patch("core.kaggle_bridge.subprocess.run") as m_curl_nt:
                ok4, _url4, msg4 = push_kaggle_kernel(stage_dir, accelerator="NvidiaTeslaT4", kaggle_json_path=kj)
            self.assertFalse(ok4)
            self.assertIn("Notebook not found", msg4)
            m_sleep_nt.assert_not_called()
            self.assertEqual(m_sub_nt.call_count, 1)
            m_curl_nt.assert_not_called()

    def test_detect_system_proxy_and_curl_progress_and_cancel_abort(self):
        # 1) 环境变量优先、其次 urllib.request.getproxies()、裸 host:port 自动补全 http://
        with mock.patch.dict(os.environ, {"HTTPS_PROXY": "127.0.0.1:7890"}, clear=True):
            self.assertEqual(detect_system_proxy_url(), "http://127.0.0.1:7890")
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch("core.kaggle_bridge.urllib.request.getproxies", return_value={"http": "http://127.0.0.1:7897", "https": "127.0.0.1:7897"}):
            self.assertEqual(detect_system_proxy_url(), "http://127.0.0.1:7897")
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch("core.kaggle_bridge.urllib.request.getproxies", return_value={}):
            self.assertEqual(detect_system_proxy_url(), "")

        # 2) 解析 curl stderr 进度行并实时回调 on_log
        from core.kaggle_bridge import _run_curl_upload_with_progress

        curl_prog = (
            "  % Total    % Received % Xferd  Average Speed   Time    Time     Time  Current\r"
            "                                 Dload  Upload   Total   Spent    Left  Speed\r"
            " 50  100M    0     0   50 50.0M      0  10.0M  0:00:10  0:00:05  0:00:05 12.5M\r"
        )
        prog_logs = []
        with mock.patch(
            "core.kaggle_bridge.subprocess.Popen",
            side_effect=_make_fake_popen(lambda *_a, **_k: mock.Mock(returncode=0, stdout="ok", stderr=curl_prog)),
        ):
            res = _run_curl_upload_with_progress(
                ["curl", "-S", "https://example.com"],
                label="filebin.net",
                total_bytes=100 * 1024 * 1024,
                on_log=prog_logs.append,
            )
        self.assertEqual(res.returncode, 0)
        self.assertTrue(any("[上传进度] filebin.net: 50%" in s and "12.5M/s" in s for s in prog_logs), prog_logs)

        # 3) 中途触发 cancel_event 时强杀进程且严禁顺延下一镜像
        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "pack.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("hello.txt", "ok")

            cancel_ev = threading.Event()
            attempted = []
            seen_procs = []

            class _SlowPopen:
                def __init__(self, cmd, **kwargs):
                    attempted.append(" ".join(str(x) for x in cmd))
                    self.pid = 98765
                    self.stdout = io.BytesIO(b"")
                    self.stderr = io.BytesIO(b"")
                    self._killed = False

                def poll(self):
                    return -99 if self._killed else None

                def kill(self):
                    self._killed = True

                def wait(self, timeout=None):
                    return -99

            def _trigger_cancel_later():
                time.sleep(0.1)
                cancel_ev.set()

            threading.Thread(target=_trigger_cancel_later, daemon=True).start()
            with mock.patch("core.kaggle_bridge.detect_system_proxy_url", return_value=""), \
                 mock.patch("core.kaggle_bridge.force_kill_process_tree") as m_kill, \
                 mock.patch("core.kaggle_bridge.subprocess.Popen", side_effect=lambda *a, **kw: _SlowPopen(*a, **kw)):
                ok, err, mirrors = upload_zip_to_external_mirrors(
                    zpath, cancel_event=cancel_ev, on_proc=seen_procs.append
                )
            self.assertFalse(ok)
            self.assertIn("手动停止", err)
            self.assertEqual(mirrors, [])
            self.assertEqual(len(attempted), 1)
            m_kill.assert_called_with(98765)
            self.assertIsNotNone(seen_procs[0])
            self.assertIsNone(seen_procs[-1])

    def test_gui_stop_upload_button_state_and_cancel_handler(self):
        import tkinter as tk
        from ui.app import ModernLocalTrainerGUI

        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"No GUI display available: {exc}")
            return

        root.withdraw()
        app = None
        try:
            with mock.patch("ui.app.save_local_config"), mock.patch("ui.app.messagebox.showinfo"):
                app = ModernLocalTrainerGUI(root)
                self.assertEqual(str(app.btn_cloud_stop_upload.cget("state")), "disabled")

                app._cloud_cancel_event = threading.Event()
                fake_proc = mock.Mock(pid=77889)
                app._register_cloud_proc(fake_proc)
                app._set_cloud_busy(True)
                self.assertEqual(str(app.btn_cloud_stop_upload.cget("state")), "normal")

                with mock.patch("ui.app.force_kill_process_tree") as m_kill_tree:
                    app.cloud_stop_active_upload()
                self.assertTrue(app._cloud_cancel_event.is_set())
                m_kill_tree.assert_called_once_with(77889)
                fake_proc.kill.assert_called_once()
                self.assertEqual(str(app.btn_cloud_stop_upload.cget("state")), "disabled")

                app._set_cloud_busy(False)
                self.assertEqual(str(app.btn_cloud_stop_upload.cget("state")), "disabled")
                root.update_idletasks()
        finally:
            if app is not None:
                app._closing = True
                for job_attr in ("_ui_queue_job", "_dirty_check_job", "_cloud_poll_job"):
                    job = getattr(app, job_attr, None)
                    if job is not None:
                        try:
                            root.after_cancel(job)
                        except Exception:
                            pass
                try:
                    app.monitor.stop_metrics_polling()
                except Exception:
                    pass
            try:
                root.destroy()
            except Exception:
                pass

    def test_hf_upload_survives_pythonw_none_std_streams_and_propagates_proxy(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = root / "ds"
            ds.mkdir()
            (ds / "sample.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"c" * 64)
            (ds / "sample.txt").write_text("clean portrait", encoding="utf-8")
            _, raw = _sample_cleaned_and_raw(ds)

            observed = {}

            class _FakeTtyHfApi:
                def __init__(self, token=None):
                    observed["token"] = token

                def whoami(self):
                    observed["whoami_isatty"] = (sys.stdout.isatty(), sys.stderr.isatty())
                    return {"name": "pywuser"}

                def create_repo(self, **kwargs):
                    observed["create_isatty"] = (sys.stdout.isatty(), sys.stderr.isatty())
                    observed["create_repo"] = kwargs

                def upload_folder(self, **kwargs):
                    observed["upload_isatty"] = (sys.stdout.isatty(), sys.stderr.isatty())
                    sys.stderr.write("progress line\n")
                    sys.stderr.flush()
                    observed["upload_env"] = {
                        "HF_HUB_DISABLE_PROGRESS_BARS": os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS"),
                        "HTTP_PROXY": os.environ.get("HTTP_PROXY"),
                        "HTTPS_PROXY": os.environ.get("HTTPS_PROXY"),
                    }
                    observed["upload_folder"] = kwargs

            fake_hf_mod = types.ModuleType("huggingface_hub")
            fake_hf_mod.HfApi = _FakeTtyHfApi

            with (
                mock.patch.object(sys, "stdout", None),
                mock.patch.object(sys, "stderr", None),
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch("core.kaggle_bridge.detect_system_proxy_url", return_value="http://127.0.0.1:7890"),
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf_mod}),
            ):
                ok, repo_out, stats = upload_dataset_to_hf_repo(
                    raw,
                    repo_id="",
                    hf_token="hf_test_pyw_token",
                    stage_root=root / "hf_stage",
                )
                self.assertIsNone(sys.stdout)
                self.assertIsNone(sys.stderr)

            self.assertTrue(ok, repo_out)
            self.assertEqual(repo_out, "pywuser/moss-lora-datasets")
            self.assertEqual(observed["whoami_isatty"], (False, False))
            self.assertEqual(observed["create_isatty"], (False, False))
            self.assertEqual(observed["upload_isatty"], (False, False))
            self.assertEqual(
                observed["upload_env"],
                {
                    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                    "HTTP_PROXY": "http://127.0.0.1:7890",
                    "HTTPS_PROXY": "http://127.0.0.1:7890",
                },
            )
            self.assertEqual(stats.get("repo_id"), "pywuser/moss-lora-datasets")

    def test_pull_uses_file_pattern_and_falls_back_for_legacy_checkpoints(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_proj = root / "proj"
            out_dir = fake_proj / "output"
            fake_cli = {"found": True, "cmd": ["kaggle"], "exe_path": "kaggle", "version": "2.2.5", "source": "test"}

            calls = []

            def _fake_stream(cmd, cwd, on_log=None, env=None):
                calls.append(list(cmd))
                p_idx = cmd.index("-p") + 1
                dl_target = Path(cmd[p_idx])
                if len(calls) == 1:
                    # 首轮使用严格 comfy 过滤规则时模拟老式失败任务仅在 checkpoints/step_*/export/ 有产出
                    return 0, ""
                exp = dl_target / "runs" / "moss" / "legacy_lora" / "checkpoints" / "step_00000400" / "export"
                exp.mkdir(parents=True, exist_ok=True)
                (exp / "legacy_lora-power0.05-comfy.safetensors").write_bytes(b"LEGACY_P005")
                return 0, ""

            with (
                mock.patch("core.kaggle_bridge.PROJECT_ROOT", fake_proj),
                mock.patch("core.kaggle_bridge._stream_subprocess", side_effect=_fake_stream),
            ):
                res = pull_and_extract_kaggle_outputs(
                    "owner/legacy-kernel",
                    "legacy_lora",
                    str(out_dir),
                    cli_info=fake_cli,
                    pull_scope="comfy",
                )

            self.assertTrue(res["ok"], res)
            self.assertEqual(len(calls), 2)
            self.assertIn("--page-size", calls[0])
            self.assertIn("--file-pattern", calls[0])
            self.assertIn("resume_latest", calls[0][calls[0].index("--file-pattern") + 1])
            self.assertNotIn("checkpoints|", calls[1][calls[1].index("--file-pattern") + 1])
            self.assertEqual(
                (out_dir / "legacy_lora" / "legacy_lora-power0.05-comfy.safetensors").read_bytes(),
                b"LEGACY_P005",
            )

            # 再测旧版 Kaggle CLI 不识别 --file-pattern 时自动回退无过滤模式
            calls.clear()
            shutil.rmtree(fake_proj, ignore_errors=True)

            def _fake_old_cli(cmd, cwd, on_log=None, env=None):
                calls.append(list(cmd))
                if "--file-pattern" in cmd:
                    return 2, "kaggle kernels output: error: unrecognized arguments: --file-pattern"
                p_idx = cmd.index("-p") + 1
                dl_target = Path(cmd[p_idx])
                out_d = dl_target / "output" / "oldcli_lora"
                out_d.mkdir(parents=True, exist_ok=True)
                (out_d / "oldcli_lora-comfy.safetensors").write_bytes(b"OLD_CLI_OK")
                return 0, ""

            with (
                mock.patch("core.kaggle_bridge.PROJECT_ROOT", fake_proj),
                mock.patch("core.kaggle_bridge._stream_subprocess", side_effect=_fake_old_cli),
            ):
                res2 = pull_and_extract_kaggle_outputs(
                    "owner/old-cli",
                    "oldcli_lora",
                    str(out_dir),
                    cli_info=fake_cli,
                    pull_scope="all_exports",
                )

            self.assertTrue(res2["ok"], res2)
            self.assertEqual(len(calls), 2)
            self.assertIn("--file-pattern", calls[0])
            self.assertNotIn("--file-pattern", calls[1])

    def test_cloud_hot_cold_storage_and_keep_resume_dry_check(self):
        moss_src = (PROJECT_ROOT / "train_moss.py").read_text(encoding="utf-8")
        local_src = (PROJECT_ROOT / "train_local.py").read_text(encoding="utf-8")

        self.assertIn('os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"', moss_src)
        self.assertNotIn("HF_HUB_ENABLE_HF_TRANSFER", moss_src)
        self.assertNotIn("os.symlink(working_runs", moss_src)
        self.assertIn("/kaggle/working/resume_latest", moss_src)
        self.assertIn("SAVE_MINUTES = 0", moss_src)
        self.assertIn("KEEP_LAST = 2", moss_src)
        self.assertIn("SAVE_MINUTES = 0", local_src)
        self.assertIn("KEEP_LAST = 2", local_src)

        proc = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "train_moss.py"), "--dry_config_check", "--keep_cloud_resume"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        parsed = json.loads(proc.stdout)
        self.assertTrue(parsed.get("keep_cloud_resume"))

    def test_pull_outputs_cancel_kills_process_skips_fallbacks_and_cleans_partials(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_proj = root / "proj"
            out_dir = fake_proj / "output"
            fake_cli = {"found": True, "cmd": ["kaggle"], "exe_path": "kaggle", "version": "2.2.5", "source": "test"}

            cancel_ev = threading.Event()
            seen_procs = []
            popen_cmds = []
            logs = []

            class _SlowPullPopen:
                def __init__(self, cmd, **kwargs):
                    popen_cmds.append(list(cmd))
                    p_idx = cmd.index("-p") + 1
                    dl_target = Path(cmd[p_idx])
                    part = dl_target / "runs" / "moss" / "pull_cancel_lora" / "export" / "big.safetensors.kaggle-partial"
                    part.parent.mkdir(parents=True, exist_ok=True)
                    part.write_text("partial", encoding="utf-8")
                    self.pid = 55443
                    self.stdout = io.BytesIO(b"downloading chunk...\n")
                    self._killed = False

                def poll(self):
                    return -99 if self._killed else None

                def kill(self):
                    self._killed = True

                def wait(self, timeout=None):
                    return -99

            def _cancel_soon():
                time.sleep(0.1)
                cancel_ev.set()

            threading.Thread(target=_cancel_soon, daemon=True).start()
            with (
                mock.patch("core.kaggle_bridge.PROJECT_ROOT", fake_proj),
                mock.patch("core.kaggle_bridge.force_kill_process_tree") as m_kill,
                mock.patch("core.kaggle_bridge.subprocess.Popen", side_effect=lambda *a, **kw: _SlowPullPopen(*a, **kw)),
            ):
                res = pull_and_extract_kaggle_outputs(
                    "user/slow-kernel",
                    "pull_cancel_lora",
                    str(out_dir),
                    cli_info=fake_cli,
                    on_log=logs.append,
                    pull_scope="comfy",
                    cancel_event=cancel_ev,
                    on_proc=seen_procs.append,
                )

            self.assertFalse(res.get("ok"))
            self.assertTrue(res.get("cancelled"), res)
            self.assertEqual(len(popen_cmds), 1)
            m_kill.assert_called_with(55443)
            self.assertIsNotNone(seen_procs[0])
            self.assertIsNone(seen_procs[-1])
            dl_dir = fake_proj / "workspace" / "kaggle_outputs" / "pull_cancel_lora"
            self.assertEqual(list(dl_dir.rglob("*.kaggle-partial")), [])

    def test_hf_upload_real_package_runs_in_killable_subprocess_and_cancels(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = root / "ds"
            ds.mkdir()
            (ds / "sample.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"h" * 64)
            (ds / "sample.txt").write_text("painted style", encoding="utf-8")
            _, raw = _sample_cleaned_and_raw(ds)

            fake_real_hf = types.ModuleType("huggingface_hub")
            fake_real_hf.__file__ = str(root / "site-packages" / "huggingface_hub" / "__init__.py")

            cancel_ev = threading.Event()
            seen_procs = []
            seen_cmds = []
            seen_envs = []

            class _SlowHfPopen:
                def __init__(self, cmd, **kwargs):
                    seen_cmds.append(list(cmd))
                    seen_envs.append(dict(kwargs.get("env") or {}))
                    self.pid = 66554
                    self.stdout = io.BytesIO(b"[HF] uploading...\n")
                    self._killed = False

                def poll(self):
                    return -99 if self._killed else None

                def kill(self):
                    self._killed = True

                def wait(self, timeout=None):
                    return -99

            def _cancel_soon():
                time.sleep(0.1)
                cancel_ev.set()

            threading.Thread(target=_cancel_soon, daemon=True).start()
            with (
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_real_hf}),
                mock.patch("core.kaggle_bridge._resolve_hf_hub_python", return_value="C:/Python312/python.exe"),
                mock.patch("core.kaggle_bridge.force_kill_process_tree") as m_kill,
                mock.patch("core.kaggle_bridge.subprocess.Popen", side_effect=lambda *a, **kw: _SlowHfPopen(*a, **kw)),
            ):
                ok, msg, _stats = upload_dataset_to_hf_repo(
                    raw,
                    repo_id="alice/private-style",
                    hf_token="hf_test_subproc_tok",
                    stage_root=root / "hf_stage",
                    cancel_event=cancel_ev,
                    on_proc=seen_procs.append,
                )

            self.assertFalse(ok)
            self.assertIn("手动停止", msg)
            self.assertEqual(len(seen_cmds), 1)
            self.assertEqual(seen_cmds[0][0], "C:/Python312/python.exe")
            self.assertEqual(seen_envs[0].get("HF_HUB_DISABLE_XET"), "1")
            self.assertIsNone(seen_envs[0].get("HF_XET_HIGH_PERFORMANCE"))
            self.assertIn("CommitOperationAdd", seen_cmds[0][3])
            self.assertIn("create_commit", seen_cmds[0][3])
            m_kill.assert_called_with(66554)
            self.assertIsNotNone(seen_procs[0])
            self.assertIsNone(seen_procs[-1])

    def test_stage_external_dataset_zip_uses_stored_for_images_and_aborts_on_cancel(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = root / "ds"
            ds.mkdir()
            (ds / "img1.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"a" * 128)
            (ds / "img1.txt").write_text("clean style lighting", encoding="utf-8")
            (ds / "img2.bmp").write_bytes(b"BM" + b"\x00" * 128)
            (ds / "img2.txt").write_text("pixel sprite", encoding="utf-8")
            _, raw = _sample_cleaned_and_raw(ds)

            stage_dir = root / "stg"
            zip_path, stats = stage_external_dataset_zip(raw, dataset_slug="fast-zip", stage_root=stage_dir)
            self.assertTrue(zip_path.is_file())
            self.assertEqual(stats["images"], 2)
            with zipfile.ZipFile(zip_path, "r") as zf:
                infos = {info.filename: info for info in zf.infolist()}
                self.assertEqual(infos["images/sample_0001.jpg"].compress_type, zipfile.ZIP_STORED)
                self.assertEqual(infos["images/sample_0002.bmp"].compress_type, zipfile.ZIP_DEFLATED)
                self.assertEqual(infos["images/sample_0001.txt"].compress_type, zipfile.ZIP_DEFLATED)

            cancel_ev = threading.Event()
            cancel_ev.set()
            with self.assertRaises(OperationCancelledError):
                stage_external_dataset_zip(raw, dataset_slug="abort-zip", stage_root=stage_dir, cancel_event=cancel_ev)
            self.assertFalse((stage_dir / "abort-zip_direct.zip").exists())
            self.assertFalse((stage_dir / "abort-zip_ext_stage").exists())

    def test_gui_pull_stop_and_flatbutton_bounce_and_spawn_after_cancel(self):
        import tkinter as tk
        from ui.app import ModernLocalTrainerGUI

        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"No GUI display available: {exc}")
            return

        root.withdraw()
        app = None
        try:
            with mock.patch("ui.app.save_local_config"), mock.patch("ui.app.messagebox.showinfo"):
                app = ModernLocalTrainerGUI(root)

                # 1) 测试 _set_cloud_busy(..., task_kind="pull") 与按钮禁用/回弹恢复
                app._cloud_cancel_event = threading.Event()
                app._cloud_worker_gen = 5
                app._set_cloud_busy(True, task_kind="pull")
                self.assertEqual(str(app.btn_cloud_pull.cget("state")), "disabled")
                self.assertEqual(str(app.btn_cloud_pull.cget("cursor")), "arrow")
                self.assertEqual(str(app.btn_cloud_stop_upload.cget("state")), "normal")
                self.assertIn("强制中止拉回权重", app.btn_cloud_stop_upload.cget("text"))

                # 2) 已取消后延迟注册的残留子进程须立即被强杀，绝不残留
                app._cloud_cancel_event.set()
                late_proc = mock.Mock(pid=88991)
                with mock.patch("ui.app.force_kill_process_tree") as m_late_kill:
                    app._register_cloud_proc(late_proc)
                m_late_kill.assert_called_once_with(88991)
                late_proc.kill.assert_called_once()
                self.assertEqual(len(app._cloud_active_procs), 0)

                # 3) 取消看门狗超时兜底后按钮全量回弹恢复正常
                app._recover_stuck_cloud_cancel(5)
                self.assertFalse(app._cloud_busy)
                self.assertEqual(str(app.btn_cloud_pull.cget("state")), "normal")
                self.assertEqual(str(app.btn_cloud_pull.cget("cursor")), "hand2")
                self.assertEqual(str(app.btn_cloud_pull.cget("relief")), "flat")
                self.assertEqual(str(app.btn_cloud_stop_upload.cget("state")), "disabled")
                root.update_idletasks()
        finally:
            if app is not None:
                app._closing = True
                for job_attr in ("_ui_queue_job", "_dirty_check_job", "_cloud_poll_job", "_cloud_cancel_watchdog"):
                    job = getattr(app, job_attr, None)
                    if job is not None:
                        try:
                            root.after_cancel(job)
                        except Exception:
                            pass
                try:
                    app.monitor.stop_metrics_polling()
                except Exception:
                    pass
            try:
                root.destroy()
            except Exception:
                pass

    def test_train_moss_hf_429_xet_fallback_helpers(self):
        """校验 train_moss.py 中底模与数据集 HF 下载在遇到 429/CAS 异常时自动切换 HF_HUB_DISABLE_XET=1 子进程重试。"""
        import ast

        moss_src = (PROJECT_ROOT / "train_moss.py").read_text(encoding="utf-8")
        tree = ast.parse(moss_src)
        func_nodes = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in (
                "_hf_download_with_xet_fallback",
                "_hf_snapshot_download_with_xet_fallback",
            ):
                func_nodes[node.name] = ast.get_source_segment(moss_src, node)

        self.assertIn("_hf_download_with_xet_fallback", func_nodes)
        self.assertIn("_hf_snapshot_download_with_xet_fallback", func_nodes)
        self.assertNotIn("hf_hub_download(\n    repo_id=", moss_src)

        ns = {
            "os": os,
            "sys": sys,
            "subprocess": subprocess,
            "hf_hub_download": mock.Mock(
                side_effect=RuntimeError("CAS Client Error: HTTP status client error (429 Too Many Requests)")
            ),
        }
        exec(func_nodes["_hf_download_with_xet_fallback"], ns)

        fake_proc = mock.Mock(returncode=0, stdout="DOWNLOADED_PATH=/tmp/models/test.safetensors\n", stderr="")
        with mock.patch.dict(os.environ, {"HF_XET_HIGH_PERFORMANCE": "1"}, clear=False), \
             mock.patch("subprocess.run", return_value=fake_proc) as m_run, \
             mock.patch("time.sleep") as m_sleep:
            out_path = ns["_hf_download_with_xet_fallback"](
                "Comfy-Org/MOSS-Image",
                "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
                "/tmp/models",
                token="hf_test_secret_token",
                max_retries=3,
            )

        self.assertEqual(out_path, "/tmp/models/test.safetensors")
        m_sleep.assert_called_once_with(5)
        m_run.assert_called_once()
        call_kwargs = m_run.call_args.kwargs
        self.assertEqual(call_kwargs["env"]["HF_HUB_DISABLE_XET"], "1")
        self.assertNotIn("HF_XET_HIGH_PERFORMANCE", call_kwargs["env"])
        self.assertEqual(call_kwargs["env"]["HF_TOKEN"], "hf_test_secret_token")
        self.assertNotIn("hf_test_secret_token", " ".join(m_run.call_args.args[0]))


if __name__ == "__main__":
    unittest.main()
