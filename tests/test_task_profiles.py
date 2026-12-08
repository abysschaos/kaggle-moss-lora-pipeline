#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
针对每 LoRA 独立任务档案管理模板（local + cloud）的自动化测试套件：
涵盖路径穿越与 Windows 保留名防护、凭据强剥离与便携导出脱敏、CRUD / 续炼派生 / 差异比对、
以及真实 Tkinter 6-Tab GUI 跨任务切换、未保存修改拦截与训练期切档阻断。
所有测试均在本地临时目录运行，零外部网络请求、零真实配置文件污染。
"""

import ast
import builtins
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.kaggle_bridge import delete_hf_token, get_hf_token_path, read_hf_token, save_hf_token
from core.presets import ADVANCED_DEFAULTS
from core.task_profiles import (
    FORBIDDEN_SECRET_KEYS,
    PORTABLE_STRIP_KEYS,
    PROFILE_SCHEMA_VERSION,
    audit_profile_privacy,
    build_config_from_preset,
    compute_profile_diff,
    create_continue_task_profile,
    delete_task_profile,
    duplicate_task_profile,
    export_task_profile_to_file,
    format_profile_summary,
    import_task_profile_from_file,
    list_task_profiles,
    load_task_profile,
    record_profile_kaggle_project,
    remove_profile_kaggle_project,
    rename_task_profile,
    sanitize_profile_config,
    sanitize_profile_id,
    save_task_profile,
    toggle_pin_task_profile,
)


class TaskProfilesTests(unittest.TestCase):
    def test_sanitize_profile_id_and_path_traversal_protection(self):
        self.assertEqual(sanitize_profile_id("CON"), "task_CON")
        self.assertEqual(sanitize_profile_id("nul"), "task_nul")
        self.assertEqual(sanitize_profile_id("COM1"), "task_COM1")
        self.assertEqual(sanitize_profile_id("角色_Rani v2 / 测试"), "角色_Rani_v2_测试")

        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "profiles"
            for bad_id in ("../evil", "..\\evil", "dir/sub", "a\\b", "", "   "):
                with self.assertRaises(ValueError):
                    load_task_profile(bad_id, pdir)
                with self.assertRaises(ValueError):
                    delete_task_profile(bad_id, pdir)

            r1 = save_task_profile(name="same_name", config={"lora_name": "a"}, profiles_dir=pdir)
            r2 = save_task_profile(name="same_name", config={"lora_name": "b"}, profiles_dir=pdir)
            r3 = save_task_profile(name="same_name", config={"lora_name": "c"}, profiles_dir=pdir)
            self.assertEqual(r1["id"], "same_name")
            self.assertEqual(r2["id"], "same_name_2")
            self.assertEqual(r3["id"], "same_name_3")

    def test_secret_stripping_and_portable_export(self):
        dirty_cfg = {
            "lora_name": "secret_guard_style",
            "target_compute": "kaggle_t4x2",
            "algo": "lokr",
            "lokr_factor": "16",
            "lokr_full_matrix": True,
            "data_dir": "D:/my_datasets/art1",
            "output_dir": "D:/my_outputs/moss_lora",
            "comfy_models_dir": "C:/ComfyUI/models",
            "transformer_path": "C:/ComfyUI/models/moss.safetensors",
            "kaggle_username": "my_user",
            "kaggle_dataset_slug": "alice-ds",
            "kaggle_kernel_slug": "alice-train",
            "hf_dataset_repo": "alice/moss-lora-datasets",
            "hf_dataset_subdir": "my_style",
            "r2_account_id": "acct123",
            "r2_bucket": "private-bkt",
            "r2_prefix": "my-prefix",
            "r2_access_key_id": "AKIA_PUBLIC",
            "kaggle_api_key": "KAGGLE_SECRET_SHOULD_VANISH",
            "hf_token": "hf_secret_token_should_vanish",
            "r2_secret_access_key": "R2_SECRET_SHOULD_VANISH",
            "r2_dataset_url": "https://r2.example.com/signed?X-Amz-Signature=deadbeef",
            "api_key": "generic_secret",
            "custom_access_token": "custom_tok_should_vanish",
            "external_dataset_url": "https://x0.at/abc.zip|https://temp.sh/good.zip",
            "multi_subset": True,
            "subsets": [
                {"name": "s1", "path": "D:/ds/s1", "repeats": 4, "trigger": "trig1", "enabled": True}
            ],
            "active_profile_id": "should_not_nest",
        }
        cleaned = sanitize_profile_config(dirty_cfg)
        for sec_k in FORBIDDEN_SECRET_KEYS | {"active_profile_id", "custom_access_token"}:
            self.assertNotIn(sec_k, cleaned)
        self.assertEqual(cleaned["external_dataset_url"], "https://temp.sh/good.zip")

        # 含 AWS SigV4 签名的 external_dataset_url 也必须清零
        sig_cleaned = sanitize_profile_config(
            {"external_dataset_url": "https://bucket.r2.cloudflarestorage.com/a.zip?X-Amz-Signature=12345"}
        )
        self.assertEqual(sig_cleaned["external_dataset_url"], "")

        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "profiles"
            rec = save_task_profile(
                name="隐私核验档案",
                config=dirty_cfg,
                profiles_dir=pdir,
                category="lokr",
                tags=["画风", "双卡"],
                notes="本地目录 C:\\Users\\Alice\\ds 与项目 https://www.kaggle.com/code/my_user/alice-train 以及仓 https://huggingface.co/datasets/alice/moss-lora-datasets",
                kaggle_projects=[{"kernel_id": "my_user/alice-train", "url": "https://www.kaggle.com/code/my_user/alice-train"}],
            )
            disk_raw = (pdir / f"{rec['id']}.json").read_text(encoding="utf-8")
            for secret_val in ("KAGGLE_SECRET_SHOULD_VANISH", "hf_secret_token_should_vanish", "R2_SECRET_SHOULD_VANISH", "custom_tok_should_vanish", "x0.at", "deadbeef"):
                self.assertNotIn(secret_val, disk_raw)

            raw_findings = audit_profile_privacy(rec)
            self.assertTrue(len(raw_findings) >= 4, raw_findings)

            portable_file = Path(tmp) / "share_template.json"
            export_task_profile_to_file(rec, portable_file, portable=True)
            exported = json.loads(portable_file.read_text(encoding="utf-8"))
            self.assertEqual(exported["schema_version"], PROFILE_SCHEMA_VERSION)
            for k in PORTABLE_STRIP_KEYS:
                self.assertEqual(exported["config"][k], "", f"portable export leaked {k}")
            self.assertEqual(exported["kaggle_projects"], [])
            self.assertEqual(exported["last_loaded_at"], "")
            self.assertNotIn("C:\\Users\\Alice", exported["notes"])
            self.assertNotIn("https://www.kaggle.com/code/my_user", exported["notes"])
            self.assertNotIn("https://huggingface.co/datasets/alice", exported["notes"])
            self.assertEqual(audit_profile_privacy(exported), [])
            self.assertEqual(exported["config"]["subsets"][0]["path"], "")
            self.assertEqual(exported["config"]["subsets"][0]["trigger"], "trig1")
            self.assertEqual(exported["config"]["algo"], "lokr")
            self.assertEqual(exported["config"]["lokr_factor"], "16")
            self.assertTrue(exported["config"]["lokr_full_matrix"])
            self.assertEqual(exported["config"]["target_compute"], "kaggle_t4x2")

    def test_crud_rename_duplicate_continue_pin_filter_and_delete_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdir = root / "task_profiles"
            out_dir = root / "output" / "char_a"
            ds_dir = root / "dataset" / "char_a"
            out_dir.mkdir(parents=True)
            ds_dir.mkdir(parents=True)
            weight_file = out_dir / "char_a-comfy.safetensors"
            img_file = ds_dir / "01.png"
            weight_file.write_bytes(b"weights")
            img_file.write_bytes(b"image")

            p1 = save_task_profile(
                name="角色A_本机",
                config={
                    "lora_name": "char_a",
                    "trigger_word": "char_a",
                    "target_compute": "local",
                    "algo": "lora",
                    "dora": True,
                    "rank": "24",
                    "alpha": "24.0",
                    "target_preset": "attn-mlp",
                    "data_dir": str(ds_dir),
                    "output_dir": str(root / "output"),
                    "kaggle_accelerator": "NvidiaTeslaT4",
                    "kaggle_variant": "heal",
                },
                profiles_dir=pdir,
                category="character",
                tags=["character", "dora"],
            )
            p2 = save_task_profile(
                name="画风B_双卡HF",
                config={
                    "lora_name": "style_b",
                    "target_compute": "kaggle_t4x2",
                    "algo": "lokr",
                    "lokr_factor": "16",
                    "lokr_full_matrix": True,
                    "kaggle_dataset_source": "hf",
                    "hf_dataset_repo": "owner/style-b",
                },
                profiles_dir=pdir,
                category="lokr",
                tags="style, lokr",
            )

            # 写入一个损坏 JSON 文件，验证 list_task_profiles 容错
            (pdir / "broken.json").write_text("{not valid json", encoding="utf-8")
            warns = []
            all_list = list_task_profiles(pdir, warnings=warns)
            self.assertEqual(len(all_list), 2)
            self.assertEqual(len(warns), 1)
            self.assertIn("broken.json", warns[0])

            # 置顶与过滤
            toggle_pin_task_profile(p1["id"], pdir)
            pinned_first = list_task_profiles(pdir)
            self.assertEqual(pinned_first[0]["id"], p1["id"])
            self.assertEqual(len(list_task_profiles(pdir, compute_filter="kaggle_t4x2")), 1)
            self.assertEqual(len(list_task_profiles(pdir, category_filter="character")), 1)
            self.assertEqual(len(list_task_profiles(pdir, query="owner/style-b")), 1)

            # 重命名与复制
            renamed = rename_task_profile(
                p2["id"],
                "画风B_正式版",
                pdir,
                update_lora_name=True,
                update_cloud_slugs=True,
            )
            self.assertFalse((pdir / f"{p2['id']}.json").exists())
            self.assertTrue((pdir / f"{renamed['id']}.json").exists())
            self.assertEqual(renamed["config"]["lora_name"], "画风B_正式版")

            dup = duplicate_task_profile(p1["id"], "角色A_副本", profiles_dir=pdir)
            self.assertNotEqual(dup["id"], p1["id"])
            self.assertEqual(dup["config"]["rank"], "24")

            # 派生续炼任务：继承全部架构与云端参数，生成独立 lora_name 与 Slug
            cont = create_continue_task_profile(
                p1["id"],
                new_name="char_a_round2",
                train_mode="init_from",
                resume_path=str(weight_file),
                steps="220",
                lr="5e-5",
                profiles_dir=pdir,
            )
            self.assertEqual(cont["category"], "continue")
            self.assertEqual(cont["config"]["train_mode"], "init_from")
            self.assertEqual(cont["config"]["resume_path"], str(weight_file))
            self.assertEqual(cont["config"]["steps"], "220")
            self.assertEqual(cont["config"]["lr"], "5e-5")
            self.assertEqual(cont["config"]["algo"], "lora")
            self.assertTrue(cont["config"]["dora"])
            self.assertEqual(cont["config"]["rank"], "24")
            self.assertEqual(cont["config"]["lora_name"], "char_a_round2")
            self.assertIn("char-a-round2", cont["config"]["kaggle_kernel_slug"])

            # 验证摘要格式与删除安全（仅删配置 JSON，不删数据集和产出权重）
            summary = format_profile_summary(cont)
            self.assertIn("char_a_round2", summary["detail_text"])
            self.assertTrue(delete_task_profile(p1["id"], pdir))
            self.assertTrue(weight_file.is_file())
            self.assertTrue(img_file.is_file())

    def test_import_legacy_local_config_and_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            legacy_file = Path(tmp) / "local_config.json"
            legacy_file.write_text(
                json.dumps(
                    {
                        "lora_name": "legacy_lora",
                        "target_compute": "kaggle_t4x1",
                        "rank": 48,
                        "alpha": 48.0,
                        "kaggle_api_key": "leak_attempt",
                        "active_profile_id": "old_id",
                    }
                ),
                encoding="utf-8",
            )
            pdir = Path(tmp) / "profiles"
            imported = import_task_profile_from_file(legacy_file, pdir)
            self.assertEqual(imported["schema_version"], PROFILE_SCHEMA_VERSION)
            self.assertEqual(imported["name"], "legacy_lora")
            for k, v in ADVANCED_DEFAULTS.items():
                self.assertIn(k, imported["config"])
                self.assertEqual(imported["config"][k], v)
            self.assertNotIn("kaggle_api_key", imported["config"])

            # 等价配置（int/str 混合）不触发误报差异
            same_with_int = dict(imported["config"])
            same_with_int["rank"] = 48
            self.assertEqual(compute_profile_diff(imported["config"], same_with_int), [])

            changed = dict(imported["config"])
            changed["lr"] = "5e-5"
            diffs = compute_profile_diff(imported["config"], changed)
            self.assertEqual(len(diffs), 1)
            self.assertEqual(diffs[0][0], "lr")

    def test_build_config_from_preset_local_and_dual_t4(self):
        cfg = build_config_from_preset(
            "lokr_style",
            "kaggle_t4x2",
            {"output_dir": "./output"},
            lora_name="ink_master",
            trigger_word="in the style of ink",
        )
        self.assertEqual(cfg["target_compute"], "kaggle_t4x2")
        self.assertEqual(cfg["kaggle_accelerator"], "NvidiaTeslaT4")
        self.assertEqual(cfg["algo"], "lokr")
        self.assertEqual(cfg["lokr_factor"], "8")
        self.assertTrue(cfg["lokr_full_matrix"])
        self.assertEqual(cfg["grad_acc"], "1")
        self.assertEqual(cfg["lr"], "4e-4")
        self.assertEqual(cfg["lora_name"], "ink_master")
        self.assertEqual(cfg["trigger_word"], "in the style of ink")

    def test_real_gui_profile_switching_dirty_check_and_busy_guard(self):
        import tkinter as tk
        from ui.app import ModernLocalTrainerGUI

        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"No GUI display available: {exc}")
            return

        root.withdraw()
        app = None
        with tempfile.TemporaryDirectory() as tmp:
            tmp_pdir = Path(tmp) / "task_profiles"
            try:
                with mock.patch("ui.app.save_local_config"), mock.patch("ui.app.messagebox.showinfo"):
                    app = ModernLocalTrainerGUI(root)
                    app.profiles_dir = tmp_pdir
                    app.active_profile_id = ""
                    app._active_profile_record = None
                    app._active_profile_snapshot = None

                    # 1. 验证 6 个 Tab 与任务档案页挂载正常
                    self.assertEqual(len(app.tab_frames), 6)
                    self.assertIn("profiles", app.tab_index_map)
                    self.assertEqual(app.tab_index_map["profiles"], 4)
                    self.assertEqual(app.tab_index_map["help"], 5)
                    self.assertTrue(hasattr(app, "profile_tree"))
                    self.assertTrue(hasattr(app, "cb_quick_profile"))

                    # 2. 构造两份迥异任务档案（本地 LoKr 多子集 vs 云端双卡 T4 HF + init_from）
                    local_cfg = build_config_from_preset(
                        "lokr_style",
                        "local",
                        app._collect_raw_params(),
                        lora_name="local_ink_lokr",
                        trigger_word="ink_brush",
                    )
                    local_cfg["multi_subset"] = True
                    local_cfg["subsets"] = [
                        {"name": "sub_a", "path": str(PROJECT_ROOT), "repeats": 5, "trigger": "ink_a", "enabled": True}
                    ]
                    prof_local = save_task_profile(
                        name="本地水墨LoKr",
                        config=local_cfg,
                        profiles_dir=tmp_pdir,
                        category="lokr",
                        preset_id="lokr_style",
                    )

                    cloud_cfg = build_config_from_preset(
                        "character",
                        "kaggle_t4x2",
                        app._collect_raw_params(),
                        lora_name="cloud_char_t4",
                        trigger_word="hero_girl",
                    )
                    cloud_cfg["train_mode"] = "init_from"
                    cloud_cfg["rank"] = "16"
                    cloud_cfg["alpha"] = "8.0"
                    cloud_cfg["kaggle_dataset_source"] = "hf"
                    cloud_cfg["hf_dataset_repo"] = "user/hero-char-ds"
                    cloud_cfg["kaggle_variant"] = "base"
                    cloud_cfg["comfy_models_dir"] = "Z:/nonexistent_other_machine/ComfyUI/models"
                    prof_cloud = save_task_profile(
                        name="云端双卡角色",
                        config=cloud_cfg,
                        profiles_dir=tmp_pdir,
                        category="character",
                        preset_id="character",
                    )

                    # 3. 载入本地档案并注入一条临时 R2 签名链接，再切换至云端档案，校验全量参数切换与临时 R2 清理
                    self.assertTrue(app.load_profile_by_id(prof_local["id"], skip_dirty_check=True))
                    app.var_r2_dataset_url.set("https://r2.example.com/temp?X-Amz-Signature=abc")
                    self.assertFalse(app.has_unsaved_profile_changes())

                    self.assertTrue(app.load_profile_by_id(prof_cloud["id"], switch_to_tab="cloud"))
                    self.assertEqual(app.active_profile_id, prof_cloud["id"])
                    self.assertEqual(app.var_lora_name.get(), "cloud_char_t4")
                    self.assertEqual(app.var_target_compute.get(), "kaggle_t4x2")
                    self.assertEqual(app.var_kaggle_dataset_source.get(), "hf")
                    self.assertEqual(app.var_hf_dataset_repo.get(), "user/hero-char-ds")
                    self.assertEqual(app.var_kaggle_variant.get(), "base")
                    self.assertEqual(app.var_train_mode.get(), "init_from")
                    self.assertEqual(app.var_rank.get(), "16")
                    self.assertEqual(app.var_alpha.get(), "8.0")
                    self.assertEqual(app.var_r2_dataset_url.get(), "")
                    self.assertFalse(app.has_unsaved_profile_changes())
                    self.assertEqual(app.notebook.index(app.notebook.select()), app.tab_index_map["cloud"])

                    # 4. 未保存修改拦截测试（选取消留原地、选是自动保存再切换）
                    app.var_lr.set("5e-5")
                    self.assertTrue(app.has_unsaved_profile_changes())
                    with mock.patch("ui.app.messagebox.askyesnocancel", return_value=None):
                        self.assertFalse(app.load_profile_by_id(prof_local["id"]))
                        self.assertEqual(app.active_profile_id, prof_cloud["id"])
                    with mock.patch("ui.app.messagebox.askyesnocancel", return_value=True):
                        self.assertTrue(app.load_profile_by_id(prof_local["id"]))
                        self.assertEqual(app.active_profile_id, prof_local["id"])
                    reloaded_cloud = load_task_profile(prof_cloud["id"], tmp_pdir)
                    self.assertEqual(reloaded_cloud["config"]["lr"], "5e-5")
                    self.assertTrue(app.var_multi_subset.get())
                    self.assertEqual(app.var_algo.get(), "lokr")
                    self.assertEqual(app.var_lokr_factor.get(), "8")

                    # 5. 训练进行中严格禁止切换档案
                    app.is_training = True
                    with mock.patch("ui.app.messagebox.showwarning") as warn_mock:
                        self.assertFalse(app.load_profile_by_id(prof_cloud["id"], skip_dirty_check=True))
                        self.assertTrue(warn_mock.called)
                    app.is_training = False

                    # 6. 新建 / 另存任务档案弹窗（current / preset / copy 三分支含 LoRA 名对齐同步创建验证）
                    def _find_top_dialog():
                        tops = [w for w in root.winfo_children() if w.winfo_class() == "Toplevel"]
                        self.assertTrue(tops, "新建任务档案弹窗未打开")
                        return tops[-1]

                    def _walk_widgets(widget):
                        yield widget
                        for child in widget.winfo_children():
                            yield from _walk_widgets(child)

                    with mock.patch("ui.app.messagebox.showerror") as err_mock:
                        for mode_idx, target_mode in enumerate(("current", "preset", "copy")):
                            app.open_create_profile_dialog(default_source=target_mode)
                            dlg = _find_top_dialog()
                            all_w = list(_walk_widgets(dlg))
                            seg_labels = [
                                str(w.cget("text"))
                                for w in all_w
                                if w.winfo_class() == "Label" and str(w.cget("text")) in (
                                    "保存当前参数",
                                    "基于 9 套黄金预设",
                                    "复制已有档案",
                                )
                            ]
                            self.assertEqual(
                                len(seg_labels),
                                3,
                                f"初始化来源分段按钮缺失或仍包含过时文案：{seg_labels}",
                            )
                            entries = [w for w in all_w if w.winfo_class() == "Entry"]
                            self.assertTrue(entries)
                            entries[0].delete(0, "end")
                            entries[0].insert(0, f"sample_task_{target_mode}_{mode_idx}")
                            submit_btns = [
                                w for w in all_w
                                if w.winfo_class() == "Button" and str(w.cget("text")) == "创建档案"
                            ]
                            self.assertEqual(len(submit_btns), 1)
                            submit_btns[0].invoke()
                            root.update_idletasks()
                            self.assertFalse(
                                err_mock.called,
                                f"模式 {target_mode} 点击创建档案时意外弹出错误：{err_mock.call_args}",
                            )
                            created_rec = load_task_profile(f"sample_task_{target_mode}_{mode_idx}", tmp_pdir)
                            self.assertEqual(
                                created_rec["config"]["lora_name"],
                                f"sample_task_{target_mode}_{mode_idx}",
                            )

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

    def test_no_undefined_names_in_ui_and_core_modules(self):
        """静态 AST 守卫：确保 ui/ 与 core/ 全模块不存在未导入/未定义符号（防止类似 NameError）。"""
        import ui.app as ui_app

        self.assertTrue(callable(getattr(ui_app, "sanitize_profile_id", None)))

        builtin_names = set(dir(builtins)) | {"__file__", "__name__", "__package__", "__doc__", "__spec__"}
        targets = sorted((PROJECT_ROOT / "ui").glob("*.py")) + sorted((PROJECT_ROOT / "core").glob("*.py"))
        targets.append(PROJECT_ROOT / "gui_local.py")

        undefined_hits = []
        for path in targets:
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))

            def collect_scope_defs(node, inherited):
                defs = set(inherited)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                        defs.add(a.arg)
                    if node.args.vararg:
                        defs.add(node.args.vararg.arg)
                    if node.args.kwarg:
                        defs.add(node.args.kwarg.arg)

                def gather(cur):
                    for ch in ast.iter_child_nodes(cur):
                        if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            defs.add(ch.name)
                            continue
                        if isinstance(ch, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                            continue
                        if isinstance(ch, ast.Import):
                            for a in ch.names:
                                defs.add(a.asname or a.name.split(".")[0])
                        elif isinstance(ch, ast.ImportFrom):
                            for a in ch.names:
                                defs.add(a.asname or a.name)
                        elif isinstance(ch, ast.Name) and isinstance(ch.ctx, (ast.Store, ast.Del)):
                            defs.add(ch.id)
                        elif isinstance(ch, ast.ExceptHandler) and ch.name:
                            defs.add(ch.name)
                        gather(ch)

                gather(node)
                return defs

            def scan(cur, scope_defs):
                for ch in ast.iter_child_nodes(cur):
                    if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        for d in ch.decorator_list:
                            scan(d, scope_defs)
                        for d in ch.args.defaults + [x for x in ch.args.kw_defaults if x is not None]:
                            scan(d, scope_defs)
                        sub_defs = collect_scope_defs(ch, scope_defs)
                        scan(ch, sub_defs)
                        continue
                    if isinstance(ch, ast.ClassDef):
                        for b in ch.bases:
                            scan(b, scope_defs)
                        sub_defs = collect_scope_defs(ch, scope_defs)
                        scan(ch, sub_defs)
                        continue
                    if isinstance(ch, ast.Lambda):
                        lam_defs = set(scope_defs)
                        for a in ch.args.posonlyargs + ch.args.args + ch.args.kwonlyargs:
                            lam_defs.add(a.arg)
                        if ch.args.vararg:
                            lam_defs.add(ch.args.vararg.arg)
                        if ch.args.kwarg:
                            lam_defs.add(ch.args.kwarg.arg)
                        scan(ch.body, lam_defs)
                        continue
                    if isinstance(ch, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                        comp_defs = set(scope_defs)
                        for gen in ch.generators:
                            scan(gen.iter, comp_defs)
                            for t in ast.walk(gen.target):
                                if isinstance(t, ast.Name):
                                    comp_defs.add(t.id)
                            for if_c in gen.ifs:
                                scan(if_c, comp_defs)
                        for field_name in ("elt", "key", "value"):
                            if hasattr(ch, field_name):
                                scan(getattr(ch, field_name), comp_defs)
                        continue
                    if isinstance(ch, ast.Name) and isinstance(ch.ctx, ast.Load):
                        if ch.id not in scope_defs:
                            undefined_hits.append(f"{path.relative_to(PROJECT_ROOT)}:{ch.lineno}:{ch.id}")
                    scan(ch, scope_defs)

            top_defs = collect_scope_defs(tree, builtin_names)
            scan(tree, top_defs)

        self.assertEqual(undefined_hits, [], f"发现未定义符号：{undefined_hits}")

    def test_no_hardcoded_version_labels_in_ui_widgets(self):
        """回归守卫：ui/*.py 字符串字面量中不得出现硬编码 vX.Y 版本标签（仅主标题使用动态 APP_VERSION）。"""
        import re

        pat = re.compile(r"v\d+\.\d+(?:\.\d+)?", re.IGNORECASE)
        hits = []
        for path in sorted((PROJECT_ROOT / "ui").glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if pat.search(node.value):
                        hits.append(f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}:{node.value!r}")
        self.assertEqual(hits, [], f"发现硬编码 UI 版本文案：{hits}")

    def test_hf_token_standard_storage_and_kaggle_projects_crud(self):
        """验证 HF Token 本机标准路径读写删隔离，以及档案级 Kaggle 项目网址登记、保留、便携导出脱敏与移除。"""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pdir = tmp_dir / "task_profiles"
            tok_file = tmp_dir / "hf_home" / "token"

            with mock.patch.dict(os.environ, {"HF_TOKEN_PATH": str(tok_file)}, clear=False):
                self.assertEqual(get_hf_token_path(), tok_file)
                self.assertFalse(read_hf_token(tok_file)["has_token"])

                ok, msg = save_hf_token("hf_TestTokenSecret123456")
                self.assertTrue(ok, msg)
                self.assertTrue(tok_file.is_file())
                snap = read_hf_token()
                self.assertTrue(snap["has_token"])
                self.assertEqual(snap["token"], "hf_TestTokenSecret123456")
                self.assertIn("hf_T", snap["token_masked"])

                ok_del, _ = delete_hf_token()
                self.assertTrue(ok_del)
                self.assertFalse(tok_file.exists())

            rec = save_task_profile(
                name="demo_style",
                config={"lora_name": "demo_v1", "hf_token": "hf_MUST_NEVER_LEAK"},
                profiles_dir=pdir,
                category="lokr",
            )
            self.assertEqual(rec["kaggle_projects"], [])
            self.assertNotIn("hf_token", rec["config"])

            rec = record_profile_kaggle_project(
                rec["id"],
                kernel_id="alice/demo-v1-train",
                lora_name="demo_v1",
                mode="batch",
                accelerator="NvidiaTeslaT4",
                profiles_dir=pdir,
            )
            self.assertEqual(len(rec["kaggle_projects"]), 1)
            self.assertEqual(rec["kaggle_projects"][0]["url"], "https://www.kaggle.com/code/alice/demo-v1-train")

            rec = record_profile_kaggle_project(
                rec["id"],
                kernel_id="alice/demo-v1-train-nb",
                url="https://www.kaggle.com/code/alice/demo-v1-train-nb",
                lora_name="demo_v1",
                mode="interactive",
                profiles_dir=pdir,
            )
            self.assertEqual(len(rec["kaggle_projects"]), 2)
            sm = format_profile_summary(rec)
            self.assertEqual(sm["kaggle_projects_count"], 2)
            self.assertIn("https://www.kaggle.com/code/alice/demo-v1-train-nb", sm["detail_text"])

            # 普通保存配置更新与重命名应完整保留关联项目历史
            rec2 = save_task_profile(
                name=rec["name"],
                profile_id=rec["id"],
                config={"lora_name": "demo_v1_upd", "lr": "2e-4"},
                profiles_dir=pdir,
            )
            self.assertEqual(len(rec2["kaggle_projects"]), 2)
            renamed = rename_task_profile(rec["id"], "demo_style_renamed", pdir)
            self.assertEqual(len(renamed["kaggle_projects"]), 2)

            # 便携导出自动剥离关联 Kaggle 项目（保护个人用户名）
            portable_fp = tmp_dir / "portable.json"
            export_task_profile_to_file(renamed, portable_fp, portable=True)
            portable_data = json.loads(portable_fp.read_text(encoding="utf-8"))
            self.assertEqual(portable_data["kaggle_projects"], [])

            # 移除单条关联项目记录
            after_rem, removed = remove_profile_kaggle_project(renamed["id"], "alice/demo-v1-train", profiles_dir=pdir)
            self.assertTrue(removed)
            self.assertEqual(len(after_rem["kaggle_projects"]), 1)
            self.assertEqual(after_rem["kaggle_projects"][0]["kernel_id"], "alice/demo-v1-train-nb")

    def test_gui_hf_token_persistence_and_profile_kaggle_projects_panel(self):
        """真实 Tkinter GUI 测试：HF Token 自动读取/保存清除 + Tab 5 关联 Kaggle 项目自动登记、同步与双模式删除。"""
        import tkinter as tk
        from ui.app import ModernLocalTrainerGUI

        try:
            root = tk.Tk()
        except tk.TclError as err:
            self.skipTest(f"当前无图形显示环境：{err}")

        root.withdraw()
        app = None
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tmp_pdir = tmp_dir / "task_profiles"
            tok_file = tmp_dir / "hf_cache" / "token"
            tok_file.parent.mkdir(parents=True, exist_ok=True)
            tok_file.write_text("hf_PreloadedToken9999\n", encoding="utf-8")

            try:
                with mock.patch.dict(os.environ, {"HF_TOKEN_PATH": str(tok_file)}, clear=False), \
                     mock.patch("ui.app.save_local_config"), \
                     mock.patch("ui.app.messagebox.showinfo"):
                    app = ModernLocalTrainerGUI(root)
                    app.profiles_dir = tmp_pdir
                    app.active_profile_id = ""
                    app._active_profile_record = None
                    app._active_profile_snapshot = None

                    # 1. 启动自动读取本机 HF Token
                    self.assertEqual(app.var_hf_token.get(), "hf_PreloadedToken9999")
                    self.assertIn("hf_P", app.var_hf_token_status.get())

                    # 修改并点保存 HF Token -> 写回标准路径
                    app.var_hf_token.set("hf_UpdatedToken8888")
                    app.save_hf_token_ui()
                    self.assertEqual(tok_file.read_text(encoding="utf-8").strip(), "hf_UpdatedToken8888")

                    # 点清除 HF Token -> 删除标准路径文件并清空变量
                    with mock.patch("ui.app.messagebox.askyesno", return_value=True):
                        app.clear_hf_token_ui()
                    self.assertEqual(app.var_hf_token.get(), "")
                    self.assertFalse(tok_file.exists())

                    # 2. 创建并激活档案 -> 自动登记 Kaggle 项目 -> 验证 Tab 5 Treeview 展示、载入云端页与仅删本地记录
                    prof = save_task_profile(
                        name="gui_kproj_demo",
                        config={"lora_name": "gui_demo_lora"},
                        profiles_dir=tmp_pdir,
                    )
                    self.assertTrue(app.load_profile_by_id(prof["id"], skip_dirty_check=True))

                    app._record_active_profile_kaggle_project(
                        kernel_id="tester/gui-demo-train",
                        url="https://www.kaggle.com/code/tester/gui-demo-train",
                        lora_name="gui_demo_lora",
                        mode="batch",
                        accelerator="NvidiaTeslaT4",
                    )
                    app._record_active_profile_kaggle_project(
                        kernel_id="tester/gui-demo-train-nb",
                        url="https://www.kaggle.com/code/tester/gui-demo-train-nb",
                        lora_name="gui_demo_lora",
                        mode="interactive",
                        accelerator="NvidiaTeslaT4",
                    )

                    self.assertEqual(len(app.profile_kproj_tree.get_children()), 2)
                    self.assertIn("共 2 个", app.var_profile_kproj_title.get())

                    # 测试一键载入云端页（将选中的 Kaggle 项目用户名与 Slug 同步到 Tab 4）
                    app.sync_selected_profile_kaggle_project_to_cloud()
                    self.assertEqual(app.var_kaggle_username.get(), "tester")
                    self.assertEqual(app.var_kaggle_kernel_slug.get(), "gui-demo-train-nb")
                    self.assertEqual(app.notebook.index(app.notebook.select()), app.tab_index_map["cloud"])

                    # 切回档案页并测试【仅删本地记录】
                    app.select_tab("profiles")
                    with mock.patch("ui.app.messagebox.askyesno", return_value=True):
                        app.remove_selected_profile_kaggle_project_local()
                    self.assertEqual(len(app.profile_kproj_tree.get_children()), 1)
                    reloaded = load_task_profile(prof["id"], tmp_pdir)
                    self.assertEqual(len(reloaded["kaggle_projects"]), 1)
                    self.assertEqual(reloaded["kaggle_projects"][0]["kernel_id"], "tester/gui-demo-train")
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


if __name__ == "__main__":
    unittest.main()
