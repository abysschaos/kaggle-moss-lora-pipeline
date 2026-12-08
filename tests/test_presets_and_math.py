#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
针对 v1.9.0 九大场景黄金预设矩阵、EDM2 Power EMA、JSONL/mix 多粒度标注、8GB 预览强制锁定、
Teacher 显存门槛、cuda-ring / 24G 档位及真实双卡/单卡参数校核的自动化单元测试套件。
所有测试均在本地临时目录运行，零外部网络请求、零真实账号写操作。
"""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import train_local
from core.config_store import (
    can_enable_teacher_distill,
    compute_exposure_summary,
    is_low_vram_preview_blocked,
    load_app_version,
    resolve_effective_vram_label,
)
from core.kaggle_bridge import _copy_image_txt_pairs, build_cloud_config_payload
from core.presets import (
    ADVANCED_DEFAULTS,
    CLOUD_T4X2_OVERRIDES,
    DEFAULT_LEGACY_TRIGGERS,
    DEFAULT_PLACEHOLDER_LORA_NAMES,
    MIN_RECOMMENDED_STEPS_LOKR,
    MIN_RECOMMENDED_STEPS_MULTI,
    MIN_RECOMMENDED_STEPS_SINGLE,
    PRESET_ORDER,
    PRESETS,
    get_preset_by_id,
    recommend_min_steps,
    recommend_save_every_and_ema,
    resolve_preset_for_target,
)
from core.trainer_runner import validate_training_params


class _VarStub:
    """无窗口轻量 Tk Variable 替身，用于直接验证 ModernLocalTrainerGUI.apply_preset 逻辑契约。"""

    def __init__(self, value=None):
        self._val = value

    def get(self):
        return self._val

    def set(self, val):
        self._val = val


class PresetsAndMathTest(unittest.TestCase):
    def test_version_alignment(self):
        ver = load_app_version()
        self.assertEqual(ver, "1.10.6")
        self.assertEqual(train_local._load_app_version(), "1.10.6")

    def test_all_nine_presets_validate_and_align_with_upstream_specs(self):
        self.assertIsInstance(PRESETS, list)
        self.assertEqual(len(PRESETS), 9)
        self.assertEqual(len(PRESET_ORDER), 9)
        required_ui_keys = {
            "id",
            "row",
            "label",
            "bg",
            "fg_key",
            "active_bg_key",
            "multi_subset",
            "align_steps",
            "values",
            "dialog_title",
            "dialog_message",
        }
        for preset in PRESETS:
            self.assertTrue(required_ui_keys.issubset(preset.keys()), f"preset missing UI keys: {preset.get('id')}")
            self.assertIn(preset["row"], (1, 2))
        for pid in PRESET_ORDER:
            preset_obj = get_preset_by_id(pid)
            self.assertIsNotNone(preset_obj)
            self.assertIn(pid, CLOUD_T4X2_OVERRIDES)

            expected_ema = "power" if pid in ("style", "multi_style", "lokr_style", "pixel_style", "muon_style") else "0.0"
            expected_loraplus = (
                "4.0" if pid in ("character", "multi_char", "concept")
                else ("2.0" if pid == "antifit_char" else None)
            )
            for target in ("local", "kaggle_t4x2"):
                vals, notes = resolve_preset_for_target(pid, target)
                self.assertTrue(vals, f"preset {pid} resolved empty")
                self.assertEqual(vals.get("ema"), expected_ema, f"preset {pid} EMA mismatch")
                if expected_loraplus is not None:
                    self.assertEqual(vals.get("loraplus_ratio"), expected_loraplus, f"preset {pid} LoRA+ mismatch")
                if pid == "pixel_style":
                    self.assertEqual(vals.get("resample"), "nearest")
                self.assertEqual(vals.get("trigger_word"), "", f"preset {pid} should not hardcode fake trigger")

                raw = {
                    "data_dir": str(PROJECT_ROOT),
                    "multi_subset": bool(preset_obj.get("multi_subset", False)),
                    "subsets": [
                        {"name": "s1", "path": str(PROJECT_ROOT), "repeats": 4, "trigger": "t1", "enabled": True},
                        {"name": "s2", "path": str(PROJECT_ROOT), "repeats": 4, "trigger": "t2", "enabled": True},
                    ],
                    "comfy_models_dir": "",
                    "output_dir": "./output",
                    "precision": "bf16",
                    "base_precision": "auto",
                    "vram_preset": "auto",
                    "resolution": "1024",
                    "text_device": "cpu",
                    "vae_device": "cuda",
                    "steps": "240",
                    "save_every": "100",
                    "tune": "off",
                    "copy_to_comfy_loras": False,
                    **ADVANCED_DEFAULTS,
                    **vals,
                }
                cleaned, err = validate_training_params(raw)
                self.assertIsNone(err, f"validate_training_params failed for {pid}/{target}: {err}")
                self.assertIsNotNone(cleaned)
                if target == "kaggle_t4x2":
                    self.assertEqual(cleaned["grad_acc"], 1)

        # 关键预设架构断言：lokr_style 满秩 R10000 factor=8 alpha=1.0 mu=-0.45；pixel_style R10000 mu=-0.35；antifit_char 半秩 16/8.0 + text_drop=0.06
        lokr_local, _ = resolve_preset_for_target("lokr_style", "local")
        lokr_t4, _ = resolve_preset_for_target("lokr_style", "kaggle_t4x2")
        self.assertEqual(lokr_local["algo"], "lokr")
        self.assertEqual(lokr_local["rank"], "10000")
        self.assertEqual(lokr_local["alpha"], "1.0")
        self.assertEqual(lokr_local["lokr_factor"], "8")
        self.assertTrue(lokr_local["lokr_full_matrix"])
        self.assertEqual(lokr_local["lr"], "3e-4")
        self.assertEqual(lokr_t4["lr"], "4e-4")
        self.assertEqual(lokr_local["timestep_mu"], "-0.45")
        self.assertEqual(lokr_local["text_drop"], "0.10")

        pix_local, _ = resolve_preset_for_target("pixel_style", "local")
        pix_t4, _ = resolve_preset_for_target("pixel_style", "kaggle_t4x2")
        self.assertEqual(pix_local["algo"], "lokr")
        self.assertEqual(pix_local["rank"], "10000")
        self.assertEqual(pix_local["timestep_mu"], "-0.35")
        self.assertEqual(pix_t4["lr"], "4e-4")

        anti_local, _ = resolve_preset_for_target("antifit_char", "local")
        anti_t4, _ = resolve_preset_for_target("antifit_char", "kaggle_t4x2")
        self.assertEqual(anti_local["rank"], "16")
        self.assertEqual(anti_local["alpha"], "8.0")
        self.assertTrue(anti_local["dora"])
        self.assertEqual(anti_local["rank_dropout"], "0.05")
        self.assertEqual(anti_local["module_dropout"], "0.05")
        self.assertEqual(anti_local["text_drop"], "0.06")
        self.assertEqual(anti_local["lr"], "8e-5")
        self.assertEqual(anti_t4["lr"], "1e-4")

        muon_local, _ = resolve_preset_for_target("muon_style", "local")
        muon_t4, _ = resolve_preset_for_target("muon_style", "kaggle_t4x2")
        self.assertEqual(muon_local["optimizer"], "muon")
        self.assertEqual(muon_local["weight_decay"], "0.02")
        self.assertEqual(muon_local["timestep_mu"], "-0.45")
        self.assertEqual(muon_t4["lr"], "1.3e-4")

    def test_cloud_dry_config_check_for_upgraded_lokr_and_antifit_presets(self):
        lokr_t4, _ = resolve_preset_for_target("lokr_style", "kaggle_t4x2")
        raw = {
            "data_dir": str(PROJECT_ROOT),
            "multi_subset": False,
            "subsets": [],
            "comfy_models_dir": "",
            "output_dir": "./output",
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
            **lokr_t4,
        }
        cleaned, err = validate_training_params(raw)
        self.assertIsNone(err)
        payload = build_cloud_config_payload(cleaned, {"accelerator": "NvidiaTeslaT4", "variant": "heal"})
        res = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "train_moss.py"), "--config_json", json.dumps(payload), "--dry_config_check"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        parsed = json.loads(res.stdout)
        self.assertEqual(parsed["algo"], "lokr")
        self.assertEqual(int(parsed["rank"]), 10000)
        self.assertEqual(int(parsed["lokr_factor"]), 8)
        self.assertTrue(bool(parsed["lokr_full_matrix"]))
        self.assertAlmostEqual(float(parsed["lr"]), 4e-4, places=8)
        self.assertAlmostEqual(float(parsed["timestep_mu"]), -0.45, places=5)

    def test_v190_vram_tiers_preview_and_teacher_guards_and_jsonl_power_ema(self):
        self.assertEqual(resolve_effective_vram_label("auto", 6.0), ("6g", 4352))
        self.assertEqual(resolve_effective_vram_label("auto", 8.0), ("8g", 4352))
        self.assertEqual(resolve_effective_vram_label("auto", 12.0), ("12g", 6144))
        self.assertEqual(resolve_effective_vram_label("auto", 16.0), ("16g", 8192))
        self.assertEqual(resolve_effective_vram_label("auto", 24.0), ("24g", 12288))

        # 6G/8G 本地强制关闭预览；12G/云端允许预览
        self.assertTrue(is_low_vram_preview_blocked("auto", 8.0, "local"))
        self.assertTrue(is_low_vram_preview_blocked("8g", 16.0, "local"))
        self.assertFalse(is_low_vram_preview_blocked("12g", 12.0, "local"))
        self.assertFalse(is_low_vram_preview_blocked("auto", 8.0, "kaggle_t4x2"))

        # Teacher <=12G 禁用，16G 锁 int8，24G+ 允许 auto
        ok8, _, _ = can_enable_teacher_distill("auto", 8.0, "local")
        ok12, _, _ = can_enable_teacher_distill("12g", 12.0, "local")
        ok16, p16, _ = can_enable_teacher_distill("16g", 16.0, "local")
        ok24, p24, _ = can_enable_teacher_distill("24g", 24.0, "local")
        self.assertFalse(ok8)
        self.assertFalse(ok12)
        self.assertTrue(ok16)
        self.assertEqual(p16, "int8")
        self.assertTrue(ok24)
        self.assertEqual(p24, "auto")

        # Power EMA 保留 + train.jsonl 同步与精确触发词边界保护
        se, ema_out, _ = recommend_save_every_and_ema(180, "power")
        self.assertEqual(se, "50")
        self.assertEqual(ema_out, "power")

        self.assertTrue(train_local._caption_has_trigger_prefix("mychar, a girl", "mychar"))
        self.assertFalse(train_local._caption_has_trigger_prefix("mychar_alt style, a girl", "mychar"))

        with tempfile.TemporaryDirectory() as tmp:
            src_ds = Path(tmp) / "src_ds"
            dst_stage = Path(tmp) / "stage_ds"
            src_ds.mkdir()
            (src_ds / "cat_01.png").write_bytes(b"PNGDATA")
            (src_ds / "train.jsonl").write_text(
                json.dumps({"image": "cat_01.png", "caption": "a cute cat", "tags": ["1girl", "cat"], "weight": 0.7}) + "\n",
                encoding="utf-8",
            )
            img_c, txt_c, _ = _copy_image_txt_pairs(src_ds, dst_stage)
            self.assertEqual(img_c, 1)
            self.assertEqual(txt_c, 1)
            staged_rec = json.loads((dst_stage / "train.jsonl").read_text(encoding="utf-8").strip())
            self.assertEqual(staged_rec["image"], "sample_0001.png")

            ws_ds = Path(tmp) / "ws_ds"
            train_local.prepare_dataset_structure(src_ds, ws_ds, 5, "cat_lora", "my_trig")
            ws_rec = json.loads((ws_ds / "5_cat_lora" / "train.jsonl").read_text(encoding="utf-8").strip())
            self.assertTrue(ws_rec["caption"].startswith("my_trig,"))
            self.assertEqual(ws_rec["tags"][0], "my_trig")

        # 验证 train_moss --dry_config_check 支持 v1.9.0 全部新字段
        raw_v19 = {
            "data_dir": str(PROJECT_ROOT),
            "multi_subset": False,
            "subsets": [],
            "comfy_models_dir": "",
            "output_dir": "./output",
            "precision": "bf16",
            "base_precision": "auto",
            "vram_preset": "24g",
            "resolution": "1024",
            "text_device": "cuda-ring",
            "vae_device": "cuda",
            "steps": "300",
            "save_every": "50",
            "tune": "off",
            "copy_to_comfy_loras": False,
            **ADVANCED_DEFAULTS,
            "algo": "oft",
            "optimizer": "adamw16",
            "ema": "power",
            "caption_template": "mix",
            "caption_p_nl": "0.75",
            "caption_variants": "4",
            "int8_compute": True,
            "compile_mode": "block",
            "step_release": "10",
            "sample_every": "50",
            "sample_prompt": "test preview prompt",
            "teacher_mode": "weights",
            "distill_weight": "0.05",
            "lora_name": "test_v19_oft",
            "trigger_word": "",
            "repeats": "4",
            "epochs": "5",
            "rank": "32",
            "alpha": "32.0",
            "dora": False,
            "target_preset": "attn-mlp",
            "loraplus_ratio": "1.0",
            "lr": "1e-4",
            "grad_acc": "1",
            "timestep_mu": "-0.45",
        }
        cleaned_v19, err_v19 = validate_training_params(raw_v19)
        self.assertIsNone(err_v19)
        payload_v19 = build_cloud_config_payload(cleaned_v19, {"accelerator": "NvidiaTeslaT4", "variant": "heal"})
        res_v19 = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "train_moss.py"), "--config_json", json.dumps(payload_v19), "--dry_config_check"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        parsed_v19 = json.loads(res_v19.stdout)
        self.assertEqual(parsed_v19["algo"], "oft")
        self.assertEqual(parsed_v19["optimizer"], "adamw16")
        self.assertEqual(parsed_v19["ema"], "power")
        self.assertEqual(parsed_v19["caption_template"], "mix")
        self.assertTrue(bool(parsed_v19["int8_compute"]))
        self.assertEqual(parsed_v19["compile_mode"], "block")
        self.assertEqual(parsed_v19["step_release"], "10")
        self.assertEqual(int(parsed_v19["sample_every"]), 50)
        self.assertEqual(parsed_v19["teacher_mode"], "weights")

    def test_step_floor_prevents_small_dataset_underfitting_on_dual_t4(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = Path(tmp) / "small_char"
            ds.mkdir()
            for idx in range(15):
                (ds / f"img_{idx:02d}.png").write_bytes(b"fake")

            # 15 图 * 7 repeats * 4 epochs = 420 次曝光；Dual-T4 下 4 图/步，原始公式仅 105 步 -> 必须触发 180 步保底
            res_single = compute_exposure_summary(
                multi_subset=False,
                subsets=[],
                data_dir=str(ds),
                repeats=7,
                epochs=4,
                vram_preset="auto",
                detected_vram_gb=16.0,
                resolution=1024,
                grad_acc=1,
                timestep_mu=0.35,
                active_gpus=2,
                max_tokens_override=9216,
                algo="lora",
            )
            self.assertEqual(res_single[1], 15)
            self.assertEqual(res_single[4], 420)
            self.assertEqual(res_single[6], 4)
            self.assertEqual(res_single[5], MIN_RECOMMENDED_STEPS_SINGLE)

            # LoKr 单图集触发 200 步保底
            res_lokr = compute_exposure_summary(
                multi_subset=False,
                subsets=[],
                data_dir=str(ds),
                repeats=5,
                epochs=5,
                vram_preset="auto",
                detected_vram_gb=16.0,
                resolution=1024,
                grad_acc=1,
                timestep_mu=-0.30,
                active_gpus=2,
                max_tokens_override=9216,
                algo="lokr",
            )
            self.assertEqual(res_lokr[5], MIN_RECOMMENDED_STEPS_LOKR)

            # 多子集过滤 enabled=False 子集，并触发 240 步保底
            disabled_dir = Path(tmp) / "disabled_big"
            disabled_dir.mkdir()
            for idx in range(40):
                (disabled_dir / f"d_{idx:02d}.jpg").write_bytes(b"fake")

            res_multi = compute_exposure_summary(
                multi_subset=True,
                subsets=[
                    {"name": "a", "path": str(ds), "repeats": 4, "enabled": True},
                    {"name": "off", "path": str(disabled_dir), "repeats": 10, "enabled": False},
                ],
                data_dir="",
                repeats=1,
                epochs=4,
                vram_preset="auto",
                detected_vram_gb=16.0,
                resolution=1024,
                grad_acc=1,
                timestep_mu=0.35,
                active_gpus=2,
                max_tokens_override=9216,
                algo="lora",
            )
            self.assertEqual(res_multi[1], 15)
            self.assertEqual(res_multi[4], 240)
            self.assertEqual(res_multi[5], MIN_RECOMMENDED_STEPS_MULTI)

            # 大图集超出下限时严格走 math.ceil(total_exposures / eff_batch)
            res_large = compute_exposure_summary(
                multi_subset=False,
                subsets=[],
                data_dir=str(ds),
                repeats=5,
                epochs=5,
                vram_preset="auto",
                detected_vram_gb=16.0,
                resolution=1024,
                grad_acc=1,
                timestep_mu=-0.85,
                active_gpus=2,
                max_tokens_override=9216,
                img_count_override=61,
                algo="lora",
            )
            # 61 * 5 * 5 = 1525; ceil(1525 / 4) = 382
            self.assertEqual(res_large[5], 382)

            # 空图集保持向后兼容返回 1
            empty_dir = Path(tmp) / "empty"
            empty_dir.mkdir()
            res_empty = compute_exposure_summary(
                multi_subset=False,
                subsets=[],
                data_dir=str(empty_dir),
                repeats=4,
                epochs=6,
                vram_preset="auto",
                detected_vram_gb=8.0,
                resolution=1024,
                grad_acc=1,
                timestep_mu=-0.85,
            )
            self.assertEqual(res_empty[5], 1)

    def test_apply_preset_preserves_user_custom_name_and_trigger(self):
        from ui.app import ModernLocalTrainerGUI

        dummy = ModernLocalTrainerGUI.__new__(ModernLocalTrainerGUI)
        for attr, default_v in [
            ("var_multi_subset", False),
            ("var_target_compute", "local"),
            ("var_repeats", "4"),
            ("var_epochs", "6"),
            ("var_rank", "32"),
            ("var_alpha", "32.0"),
            ("var_algo", "lora"),
            ("var_dora", False),
            ("var_target_preset", "attn-mlp"),
            ("var_loraplus_ratio", "1.0"),
            ("var_lr", "1e-4"),
            ("var_grad_acc", "1"),
            ("var_timestep_mu", "-0.85"),
            ("var_lora_name", "rani3_style_v2"),
            ("var_trigger", "by rani3"),
            ("var_lokr_factor", "8"),
            ("var_lokr_full_matrix", False),
            ("var_lokr_decompose_both", False),
            ("var_train_norms", False),
            ("var_rank_dropout", "0.0"),
            ("var_module_dropout", "0.0"),
            ("var_input_dropout", "0.0"),
            ("var_text_drop", "0.05"),
            ("var_ema", "0.0"),
            ("var_optimizer", "adamw"),
            ("var_lr_scheduler", "cosine"),
            ("var_warmup_steps", "-1"),
            ("var_weight_decay", "0.01"),
            ("var_wd_rules", "moss"),
            ("var_timestep", "moss"),
            ("var_flip", False),
            ("var_seed", "0"),
            ("var_save_format", "both"),
            ("var_save_every", "100"),
        ]:
            setattr(dummy, attr, _VarStub(default_v))

        dummy._apply_subset_panel_visibility = lambda: None
        dummy.align_steps_by_formula = lambda silent=False: None
        dummy.on_dynamic_controls_changed = lambda: None
        dummy.recalculate_math = lambda: None
        dummy.update_quick_status_summary = lambda: None
        dummy.highlight_active_preset = lambda pid: None

        with mock.patch("ui.app.messagebox.showinfo"):
            dummy.apply_preset("lokr_style")
            self.assertEqual(dummy.var_lora_name.get(), "rani3_style_v2")
            self.assertEqual(dummy.var_trigger.get(), "by rani3")
            self.assertEqual(dummy.var_lokr_factor.get(), "8")
            self.assertTrue(dummy.var_lokr_full_matrix.get())
            self.assertEqual(dummy.var_timestep_mu.get(), "-0.45")

            dummy.apply_preset("muon_style")
            self.assertEqual(dummy.var_optimizer.get(), "muon")
            self.assertEqual(dummy.var_weight_decay.get(), "0.02")
            self.assertEqual(dummy.var_lora_name.get(), "rani3_style_v2")
            self.assertEqual(dummy.var_trigger.get(), "by rani3")

            # 当处于系统默认占位符时，正常替换为新预设默认名并清空旧版假触发词
            dummy.var_lora_name.set("my_moss_lora")
            dummy.var_trigger.set("in the style of my_art_style")
            dummy.apply_preset("character")
            self.assertEqual(dummy.var_lora_name.get(), "my_character")
            self.assertEqual(dummy.var_trigger.get(), "")

    def test_ema_export_patch_idempotency_and_separate_sync(self):
        with tempfile.TemporaryDirectory() as tmp:
            t_dir = Path(tmp) / "KohakuMossTrainer"
            entry_py = t_dir / "src" / "kohakumoss" / "training" / "entry.py"
            entry_py.parent.mkdir(parents=True)
            entry_py.write_text(
                "def export_into(k, layout, built, parts, step, root, is_main):\n"
                "    with layout.full_weights(built.backbone):\n"
                "        if is_main:\n"
                '            meta = {"kohakumoss_step": str(step), "kohakumoss_algo": str(k["ALGO"])}\n'
                "            try:\n"
                "                for path in export(k, built, root, meta):\n"
                '                    log.info(f"exported {path}")\n'
                "            except OSError as err:\n"
                '                log.error(f"export of step {step} into {root} failed: {err}")\n',
                encoding="utf-8",
            )
            train_local.apply_compatibility_patches(t_dir)
            first_patched = entry_py.read_text(encoding="utf-8")
            self.assertIn("MOSS_PIPELINE_PATCH_EMA_EXPORT", first_patched)
            compile(first_patched, str(entry_py), "exec")

            # 二次调用严格幂等
            train_local.apply_compatibility_patches(t_dir)
            self.assertEqual(entry_py.read_text(encoding="utf-8"), first_patched)

            # 验证 export_and_sync_weights 同时保留 raw 与 -ema 权重且互不覆盖，且 ComfyUI 同步优选 -comfy
            ck_exp_dir = t_dir / "runs" / "moss" / "demo_lora" / "checkpoints" / "step_00000100" / "export"
            ck_exp_dir.mkdir(parents=True)
            (t_dir / "runs" / "moss" / "demo_lora" / "checkpoints" / "step_00000100" / "state.json").write_text(
                json.dumps({"step": 100}), encoding="utf-8"
            )
            step_p005 = self._make_minimal_safetensors({"a": [2, 2]}, {"kohakumoss_step": "100"})
            (ck_exp_dir / "demo_lora-comfy.safetensors").write_bytes(step_p005)
            (ck_exp_dir / "demo_lora-power0.05-comfy.safetensors").write_bytes(step_p005 + b"STEP100_P005")

            exp_dir = t_dir / "runs" / "moss" / "demo_lora" / "export"
            exp_dir.mkdir(parents=True)
            raw_bytes = self._make_minimal_safetensors({"a": [2, 2]}, {"kohakumoss_step": "200"})
            lyco_bytes = self._make_minimal_safetensors({"a": [2, 2]}, {"kohakumoss_step": "200"}) + b"LYCO"
            ema_bytes = self._make_minimal_safetensors({"a": [2, 2]}, {"kohakumoss_step": "200", "kohakumoss_ema": "ema0.97"}) + b"EMA"
            (exp_dir / "demo_lora-comfy.safetensors").write_bytes(raw_bytes)
            (exp_dir / "demo_lora-lycoris.safetensors").write_bytes(lyco_bytes)
            (exp_dir / "demo_lora-ema0.97-comfy.safetensors").write_bytes(ema_bytes)

            comfy_root = Path(tmp) / "comfy"
            (comfy_root / "models" / "loras").mkdir(parents=True)
            out_folder = Path(tmp) / "output" / "demo_lora"
            exported, step_num = train_local.export_and_sync_weights(
                t_dir, "demo_lora", out_folder, comfy_models_dir=str(comfy_root), copy_to_comfy=True, quiet=True
            )
            self.assertEqual(step_num, 200)
            self.assertEqual((out_folder / "demo_lora-comfy.safetensors").read_bytes(), raw_bytes)
            self.assertEqual((out_folder / "demo_lora-lycoris.safetensors").read_bytes(), lyco_bytes)
            self.assertEqual((out_folder / "demo_lora-ema0.97-comfy.safetensors").read_bytes(), ema_bytes)
            self.assertEqual(
                (out_folder / "checkpoints" / "demo_lora_step000100-power0.05-comfy.safetensors").read_bytes(),
                step_p005 + b"STEP100_P005",
            )
            self.assertEqual(len(exported), 3)
            comfy_sub = comfy_root / "models" / "loras" / "demo_lora"
            self.assertTrue((comfy_sub / "demo_lora-comfy.safetensors").is_file())
            self.assertTrue((comfy_sub / "demo_lora-ema0.97-comfy.safetensors").is_file())
            self.assertFalse((comfy_sub / "demo_lora-lycoris.safetensors").exists())

    def test_inspect_safetensors_full_matrix_lokr_without_spec_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            sf_p = Path(tmp) / "ext_lokr_full.safetensors"
            sf_p.write_bytes(
                self._make_minimal_safetensors(
                    {
                        "lora_unet_blocks_0_mlp_fc1.lokr_w1": [16, 16],
                        "lora_unet_blocks_0_mlp_fc1.lokr_w2": [240, 240],
                    },
                    {},
                )
            )
            info = train_local.inspect_safetensors_lora(sf_p)
            self.assertEqual(info["algo"], "lokr")
            self.assertTrue(info["lokr_full_matrix"])
            self.assertEqual(info["lokr_factor"], 16)
            self.assertEqual(info["rank"], 32)
            self.assertEqual(info["alpha"], 1.0)

            # 同时验证 KohakuMossTrainer 导出的 -comfy.safetensors 头（含 ss_network_dim="32" 与 ss_network_args，不含 kohakumoss_spec）
            sf_comfy = Path(tmp) / "exported-comfy.safetensors"
            sf_comfy.write_bytes(
                self._make_minimal_safetensors(
                    {
                        "lora_unet_layers_0_proj_k.lokr_w1": [16, 16],
                        "lora_unet_layers_0_proj_k.lokr_w2": [192, 192],
                    },
                    {
                        "ss_network_dim": "32",
                        "ss_network_alpha": "32.0",
                        "ss_network_args": json.dumps({"algo": "lokr", "factor": 16, "full_matrix": True}),
                    },
                )
            )
            info_c = train_local.inspect_safetensors_lora(sf_comfy)
            self.assertEqual(info_c["algo"], "lokr")
            self.assertEqual(info_c["rank"], 32)
            self.assertEqual(info_c["alpha"], 32.0)
            self.assertEqual(info_c["lokr_factor"], 16)
            self.assertTrue(info_c["lokr_full_matrix"])

            # 验证 prepare_init_from_checkpoint 点选 -comfy.safetensors 时自动优先选用同目录 -trainable.safetensors
            sf_train = Path(tmp) / "exported-trainable.safetensors"
            raw_train_bytes = self._make_minimal_safetensors({"lora_unet_layers_0_proj_k.lokr_w1": [16, 16]}, {"kohakumoss_raw_state": "1"}) + b"RAW"
            sf_train.write_bytes(raw_train_bytes)
            staged_dir, _ = train_local.prepare_init_from_checkpoint(
                str(sf_comfy), Path(tmp) / "ws", "exported", Path(tmp), Path(tmp)
            )
            self.assertEqual((staged_dir / "trainable.safetensors").read_bytes(), raw_train_bytes)

    def test_real_gui_startup_and_preset_buttons(self):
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
            # 阻止后台初始化自动覆写本地 local_config.json 与弹出窗口
            with mock.patch("ui.app.save_local_config"), mock.patch("ui.app.messagebox.showinfo"):
                app = ModernLocalTrainerGUI(root)
                self.assertEqual(len(app.preset_buttons), 9)
                for pid in PRESET_ORDER:
                    self.assertIn(pid, app.preset_buttons)
                    app.apply_preset(pid)
                # 8G 本机显卡模式下强制禁用训练中出图预览 (SAMPLE_EVERY=0) 与 <=12G Teacher 蒸馏
                app.detected_vram_gb = 8.0
                app.var_target_compute.set("local")
                app.var_vram_preset.set("8g")
                app.var_sample_every.set("50")
                app.var_teacher_mode.set("weights")
                app.on_dynamic_controls_changed()
                self.assertEqual(app.var_sample_every.get(), "0")
                self.assertEqual(app.var_teacher_mode.get(), "none")
                # pixel_style 自动切入 nearest；OFT/T-LoRA 自动锁定 DoRA=False & LoRA+=1.0
                app.apply_preset("pixel_style")
                self.assertEqual(app.var_resample.get(), "nearest")
                app.var_dora.set(True)
                app.var_loraplus_ratio.set("2.0")
                app.var_algo.set("oft")
                app.on_dynamic_controls_changed()
                self.assertFalse(app.var_dora.get())
                self.assertEqual(app.var_loraplus_ratio.get(), "1.0")
                root.update_idletasks()
        finally:
            if app is not None:
                app._closing = True
                if getattr(app, "_ui_queue_job", None) is not None:
                    try:
                        root.after_cancel(app._ui_queue_job)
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

    def test_bugfix_nearest_resample_jsonl_short_and_tag_trigger_lock(self):
        import io
        import shutil
        import importlib.util
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            t_dir = Path(tmp) / "KohakuMossTrainer"
            # 复制最小可导入引擎包验证真实兼容补丁、幂等性与解码/模板渲染行为
            for pkg_rel in ("src/kohakumoss_data", "src/kohakumoss_common"):
                real_pkg = PROJECT_ROOT / "KohakuMossTrainer" / pkg_rel
                if real_pkg.is_dir():
                    shutil.copytree(real_pkg, t_dir / pkg_rel)
            entry_dst = t_dir / "src/kohakumoss/training/entry.py"
            entry_src = PROJECT_ROOT / "KohakuMossTrainer" / "src/kohakumoss/training/entry.py"
            if entry_src.is_file():
                entry_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(entry_src, entry_dst)

            train_local.apply_compatibility_patches(t_dir)
            patched_dec = (t_dir / "src/kohakumoss_data/loader/decode.py").read_text(encoding="utf-8")
            patched_tpl = (t_dir / "src/kohakumoss_data/caption/template.py").read_text(encoding="utf-8")
            self.assertIn("MOSS_PIPELINE_PATCH_NEAREST_RESAMPLE", patched_dec)
            self.assertIn("MOSS_PIPELINE_PATCH_JSONL_SHORT_NL", patched_tpl)
            compile(patched_dec, "decode.py", "exec")
            compile(patched_tpl, "template.py", "exec")
            # 二次补丁严格幂等
            train_local.apply_compatibility_patches(t_dir)
            self.assertEqual((t_dir / "src/kohakumoss_data/loader/decode.py").read_text(encoding="utf-8"), patched_dec)
            self.assertEqual((t_dir / "src/kohakumoss_data/caption/template.py").read_text(encoding="utf-8"), patched_tpl)

            # 实测补丁后 Decoder(resample="nearest") 缩图保持硬边像素且无 reducing_gap ValueError
            import types as _py_types
            sys_bak = list(sys.path)
            saved_mods = {
                k: sys.modules.pop(k)
                for k in list(sys.modules)
                if k == "torch" or k.startswith("kohakumoss")
            }
            try:
                src_base = t_dir / "src"
                sys.path.insert(0, str(src_base))
                fake_torch = _py_types.ModuleType("torch")
                fake_torch.Tensor = type("Tensor", (), {})
                fake_torch.dtype = type("dtype", (), {})
                sys.modules["torch"] = fake_torch

                def _pkg_stub(name: str, rel_dir: str):
                    m = _py_types.ModuleType(name)
                    m.__path__ = [str(src_base / rel_dir)]
                    sys.modules[name] = m

                def _load_mod(name: str, rel_file: str):
                    spec = importlib.util.spec_from_file_location(name, str(src_base / rel_file))
                    mod = importlib.util.module_from_spec(spec)
                    sys.modules[name] = mod
                    spec.loader.exec_module(mod)
                    return mod

                _pkg_stub("kohakumoss_common", "kohakumoss_common")
                _pkg_stub("kohakumoss_data", "kohakumoss_data")
                _pkg_stub("kohakumoss_data.format", "kohakumoss_data/format")
                _pkg_stub("kohakumoss_data.loader", "kohakumoss_data/loader")
                _pkg_stub("kohakumoss_data.caption", "kohakumoss_data/caption")

                _load_mod("kohakumoss_common.registry", "kohakumoss_common/registry.py")
                _load_mod("kohakumoss_data.types", "kohakumoss_data/types.py")
                _load_mod("kohakumoss_data.registry", "kohakumoss_data/registry.py")
                _load_mod("kohakumoss_data.format.header", "kohakumoss_data/format/header.py")
                decode_mod = _load_mod("kohakumoss_data.loader.decode", "kohakumoss_data/loader/decode.py")
                _load_mod("kohakumoss_data.caption.tags", "kohakumoss_data/caption/tags.py")
                _load_mod("kohakumoss_data.caption.json_text", "kohakumoss_data/caption/json_text.py")
                tpl_mod = _load_mod("kohakumoss_data.caption.template", "kohakumoss_data/caption/template.py")

                Decoder = decode_mod.Decoder
                MixTemplate = tpl_mod.MixTemplate
                NaturalTemplate = tpl_mod.NaturalTemplate
                TagTemplate = tpl_mod.TagTemplate
                CatalogRow = sys.modules["kohakumoss_data.types"].CatalogRow
                import numpy as np

                px_img = Image.new("RGB", (16, 16), (0, 0, 0))
                px_img.putpixel((0, 0), (255, 0, 0))
                buf = io.BytesIO()
                px_img.save(buf, format="PNG")
                dec = Decoder(resample="nearest")
                arr = dec(buf.getvalue(), (0, 0, 16, 16), (32, 32), flip=False)
                self.assertEqual(arr.shape, (32, 32, 3))
                self.assertEqual(tuple(int(x) for x in arr[0, 0]), (255, 0, 0))
                self.assertEqual(tuple(int(x) for x in arr[2, 2]), (0, 0, 0))

                # 实测 TagTemplate(keep_first=1, underscores=False) 50 次采样触发词下划线与 0 号位 100% 不丢失
                row = CatalogRow(
                    id=0,
                    locator="sample_01.png",
                    w=1024,
                    h=1024,
                    tags=["sample_artist_style", "1girl", "blue_hair", "rainy_street"],
                    caption_nl="sample_artist_style, A long natural language scene.",
                    json={"short": "sample_artist_style, A short portrait."},
                )
                tag_tpl = TagTemplate(keep_first=1, underscores=False, shuffle=True, tag_dropout=0.25)
                rng = np.random.default_rng(42)
                for _ in range(50):
                    rendered = tag_tpl.render(row, rng)
                    self.assertTrue(rendered.startswith("sample_artist_style"), rendered)

                # 实测 MixTemplate + NaturalTemplate(p_short=0.35) 在多次变体渲染下同时命中完整 caption、short 与 tags
                nl_tpl = NaturalTemplate(p_short=0.35)
                nl_seen = {nl_tpl.render(row, np.random.default_rng(seed)) for seed in range(24)}
                self.assertIn("sample_artist_style, A long natural language scene.", nl_seen)
                self.assertIn("sample_artist_style, A short portrait.", nl_seen)

                mix_tpl = MixTemplate(
                    p_nl=0.75,
                    nl={"template": "nl", "p_short": 0.35},
                    tags={"template": "tags", "keep_first": 1, "underscores": False, "shuffle": True, "tag_dropout": 0.1},
                )
                mix_seen = [mix_tpl.render(row, np.random.default_rng(seed)) for seed in range(30)]
                self.assertTrue(all(x.startswith("sample_artist_style") for x in mix_seen))
                self.assertIn("sample_artist_style, A short portrait.", mix_seen)
                self.assertIn("sample_artist_style, A long natural language scene.", mix_seen)
            finally:
                sys.path[:] = sys_bak
                for mname in list(sys.modules):
                    if mname == "torch" or mname.startswith("kohakumoss"):
                        sys.modules.pop(mname, None)
                sys.modules.update(saved_mods)

        # 验证 _sync_jsonl_with_trigger 同步注入 short 字段并保持 1 行输入 -> 1 行输出
        with tempfile.TemporaryDirectory() as tmp:
            p_src = Path(tmp) / "src.jsonl"
            p_dst = Path(tmp) / "dst.jsonl"
            p_src.write_text(
                json.dumps({
                    "image": "a.png",
                    "caption": "detailed scene",
                    "short": "concise portrait",
                    "tags": ["1girl", "solo"],
                }) + "\n",
                encoding="utf-8",
            )
            n = train_local._sync_jsonl_with_trigger(p_src, p_dst, {"a.png"}, "my_trig")
            self.assertEqual(n, 1)
            out_rec = json.loads(p_dst.read_text(encoding="utf-8").strip())
            self.assertEqual(out_rec["caption"], "my_trig, detailed scene")
            self.assertEqual(out_rec["short"], "my_trig, concise portrait")
            self.assertEqual(out_rec["tags"][0], "my_trig")

    def test_bugfix_oft_tlora_dora_guard_cloud_payload_notebook_and_ddp_teacher_guard(self):
        from core.kaggle_bridge import _build_configured_notebook_json, build_cloud_config_payload
        from core.trainer_runner import build_train_command, validate_training_params
        import ast

        # 1. OFT / T-LoRA 强制禁用 DoRA，且 OFT 锁定 loraplus_ratio=1.0
        base_raw = {
            "data_dir": str(PROJECT_ROOT),
            "multi_subset": False,
            "subsets": [],
            "comfy_models_dir": "",
            "output_dir": "./output",
            "lora_name": "oft_test",
            "trigger_word": "",
            "precision": "bf16",
            "base_precision": "fp8_compute",
            "vram_preset": "24g",
            "resolution": "1024",
            "text_device": "cuda-ring",
            "vae_device": "cuda",
            "algo": "oft",
            "dora": True,
            "target_preset": "attn-mlp",
            "loraplus_ratio": "3.0",
            "rank": "8",
            "alpha": "32.0",
            "lr": "1e-4",
            "repeats": "4",
            "epochs": "4",
            "steps": "200",
            "save_every": "50",
            "grad_acc": "1",
            "timestep_mu": "-0.45",
            "tune": "off",
            "copy_to_comfy_loras": False,
            **ADVANCED_DEFAULTS,
            "resample": "nearest",
            "background": "gray",
            "tlora_min_rank": "2",
            "tlora_alpha": "1.5",
        }
        cleaned_oft, err_oft = validate_training_params(base_raw)
        self.assertIsNone(err_oft)
        self.assertFalse(cleaned_oft["dora"])
        self.assertEqual(cleaned_oft["loraplus_ratio"], "1.0")
        self.assertEqual(cleaned_oft["resample"], "nearest")
        self.assertEqual(cleaned_oft["background"], "gray")
        self.assertEqual(cleaned_oft["tlora_min_rank"], 2)
        self.assertEqual(cleaned_oft["tlora_alpha"], 1.5)
        cmd = build_train_command(cleaned_oft, "fresh")
        self.assertNotIn("--dora", cmd)
        self.assertIn("--resample", cmd)
        self.assertEqual(cmd[cmd.index("--resample") + 1], "nearest")
        self.assertIn("--background", cmd)
        self.assertEqual(cmd[cmd.index("--background") + 1], "gray")
        self.assertIn("--tlora_min_rank", cmd)
        self.assertEqual(cmd[cmd.index("--tlora_min_rank") + 1], "2")
        self.assertIn("--tlora_alpha", cmd)
        self.assertEqual(cmd[cmd.index("--tlora_alpha") + 1], "1.5")

        # T-LoRA 参数穿透 + 同步禁用 DoRA，但保留 LoRA+ 比例
        tlora_raw = {**base_raw, "algo": "tlora", "dora": True, "loraplus_ratio": "3.0", "rank": "32"}
        cleaned_tl, err_tl = validate_training_params(tlora_raw)
        self.assertIsNone(err_tl)
        self.assertFalse(cleaned_tl["dora"])
        self.assertEqual(cleaned_tl["loraplus_ratio"], "3.0")

        # 2. safetensors 无 metadata 时识别 OFT / T-LoRA
        with tempfile.TemporaryDirectory() as tmp:
            sf_oft = Path(tmp) / "m_oft.safetensors"
            sf_oft.write_bytes(self._make_minimal_safetensors({"lora_unet_b0.oft_blocks": [8, 64, 64]}, {}))
            i_oft = train_local.inspect_safetensors_lora(sf_oft)
            self.assertEqual(i_oft["algo"], "oft")
            self.assertEqual(i_oft["rank"], 8)
            self.assertEqual(i_oft["alpha"], 0.0)

            sf_tl = Path(tmp) / "m_tlora.safetensors"
            sf_tl.write_bytes(self._make_minimal_safetensors({
                "lora_unet_b0.p_layer.weight": [16, 128],
                "lora_unet_b0.lambda_layer": [16],
            }, {}))
            i_tl = train_local.inspect_safetensors_lora(sf_tl)
            self.assertEqual(i_tl["algo"], "tlora")
            self.assertEqual(i_tl["rank"], 16)

        # 3. build_cloud_config_payload 保留高显存/compute/cuda-ring/resample，同时归一本机 8g/cpu 到 auto
        payload_hi = build_cloud_config_payload(cleaned_oft, {"accelerator": "NvidiaTeslaT4", "variant": "heal"})
        self.assertEqual(payload_hi["vram_preset"], "24g")
        self.assertEqual(payload_hi["base_precision"], "fp8_compute")
        self.assertEqual(payload_hi["text_device"], "cuda-ring")
        self.assertEqual(payload_hi["resample"], "nearest")
        self.assertEqual(payload_hi["background"], "gray")
        self.assertEqual(payload_hi["tlora_min_rank"], 2)
        self.assertEqual(payload_hi["tlora_alpha"], 1.5)

        low_raw = {**base_raw, "algo": "lora", "vram_preset": "8g", "text_device": "cpu", "base_precision": "auto"}
        cleaned_low, _ = validate_training_params(low_raw)
        payload_low = build_cloud_config_payload(cleaned_low, {"accelerator": "NvidiaTeslaT4"})
        self.assertEqual(payload_low["vram_preset"], "auto")
        self.assertEqual(payload_low["text_device"], "auto")

        # 4. kaggle_moss_lora_training.ipynb 合法 JSON 且完整同步注入 v1.9.0 参数
        nb_file = PROJECT_ROOT / "notebooks" / "kaggle_moss_lora_training.ipynb"
        nb_raw = json.loads(nb_file.read_text(encoding="utf-8"))
        self.assertEqual(nb_raw["nbformat"], 4)
        p_nb = build_cloud_config_payload(cleaned_oft, {"accelerator": "NvidiaTeslaT4", "variant": "heal"})
        p_nb["caption_template"] = "mix"
        p_nb["int8_compute"] = True
        p_nb["sample_every"] = 50
        p_nb["teacher_mode"] = "weights"
        nb_injected = _build_configured_notebook_json(nb_file, p_nb, low_raw)
        cfg_src = "".join(nb_injected["cells"][3]["source"])
        self.assertIn("RESAMPLE = 'nearest'", cfg_src)
        self.assertIn("BACKGROUND = 'gray'", cfg_src)
        self.assertIn("TLORA_MIN_RANK = 2", cfg_src)
        self.assertIn("TLORA_ALPHA = 1.5", cfg_src)
        self.assertIn("CAPTION_TEMPLATE = 'mix'", cfg_src)
        self.assertIn("INT8_COMPUTE = True", cfg_src)
        self.assertIn("SAMPLE_EVERY = 50", cfg_src)
        self.assertIn("TEACHER_MODE = 'weights'", cfg_src)

        # 验证 train_moss.py --dry_config_check 完整穿透 v1.9.1 新参数
        p_tl = build_cloud_config_payload(cleaned_tl, {"accelerator": "NvidiaTeslaT4", "variant": "heal"})
        dry_proc = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "train_moss.py"),
                "--config_json",
                json.dumps(p_tl),
                "--dry_config_check",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
        self.assertEqual(dry_proc.returncode, 0, dry_proc.stderr)
        dry_payload = json.loads(dry_proc.stdout)
        self.assertEqual(dry_payload["algo"], "tlora")
        self.assertEqual(dry_payload["resample"], "nearest")
        self.assertEqual(dry_payload["background"], "gray")
        self.assertEqual(int(dry_payload["tlora_min_rank"]), 2)
        self.assertAlmostEqual(float(dry_payload["tlora_alpha"]), 1.5, places=5)
        self.assertFalse(bool(dry_payload["dora"]))

        # 多子集 loss_weight 档案规范化 + 钳制 + 云端计划穿透
        from core.task_profiles import sanitize_profile_config
        from core.kaggle_bridge import _build_subset_plan
        prof = sanitize_profile_config({
            "multi_subset": True,
            "subsets": [
                {"name": "main", "path": str(PROJECT_ROOT), "repeats": 4, "trigger": "t1", "loss_weight": 0.35, "enabled": True},
                {"name": "reg", "path": str(PROJECT_ROOT), "repeats": 1, "trigger": "", "loss_weight": 99.0, "enabled": True},
            ],
        })
        self.assertAlmostEqual(prof["subsets"][0]["loss_weight"], 0.35)
        self.assertAlmostEqual(prof["subsets"][1]["loss_weight"], 5.0)
        plan = _build_subset_plan({"multi_subset": True, "subsets": prof["subsets"], "trigger_word": ""})
        self.assertAlmostEqual(plan[0]["loss_weight"], 0.35)
        self.assertAlmostEqual(plan[1]["loss_weight"], 5.0)

        # 5. train_moss Dual-T4 DDP + Teacher Guard 必须降级到 low / 6144 防 OOM
        src_moss = (PROJECT_ROOT / "train_moss.py").read_text(encoding="utf-8")
        tree_m = ast.parse(src_moss)
        ns_m = {}
        for node in tree_m.body:
            if isinstance(node, ast.FunctionDef) and node.name == "_resolve_ddp_16g_profile":
                exec(compile(ast.Module(body=[node], type_ignores=[]), "train_moss.py", "exec"), ns_m)
        self.assertEqual(ns_m["_resolve_ddp_16g_profile"]("weights", 0)[:2], ("low", 6144))
        self.assertEqual(ns_m["_resolve_ddp_16g_profile"]("none", 50)[:2], ("low", 8192))
        self.assertEqual(ns_m["_resolve_ddp_16g_profile"]("none", 0)[:2], ("ckpt-resident", 9216))

    def test_bugfix_bmp_support_and_enhanced_dataset_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "ds"
            ws = root / "ws"
            ds.mkdir()
            from PIL import Image

            # 生成 .bmp 测试图与 6 张同质句首重复 + 否定词 + 完全重复 MD5 图片，验证全部新审计维度
            base_im = Image.new("RGB", (800, 800), (40, 80, 120))
            bmp_p = ds / "pix_00.bmp"
            base_im.save(bmp_p, format="BMP")
            (ds / "pix_00.txt").write_text('A crisp portrait with "no problem" in a sign.', encoding="utf-8")  # 引号内 no 不应误报！

            dup_im = Image.new("RGB", (800, 800), (200, 100, 50))
            for idx in range(1, 7):
                p = ds / f"img_{idx:02d}.png"
                if idx <= 2:
                    dup_im.save(p, format="PNG")  # img_01 与 img_02 内容字节完全一致
                else:
                    Image.new("RGB", (800, 800), (20 * idx, 50, 90)).save(p, format="PNG")
                cap = (
                    "A digital illustration of a young girl standing without accessories in studio."
                    if idx == 1 else
                    "A digital illustration of a young girl standing in a quiet sunlit room."
                )
                (ds / f"img_{idx:02d}.txt").write_text(cap, encoding="utf-8")

            train_local.prepare_dataset_structure(ds, ws, 4, "bmp_lora", "pix_trig")
            self.assertTrue((ws / "4_bmp_lora" / "pix_00.bmp").is_file())

            audit = train_local.audit_dataset_directories(
                [{"name": "ds", "path": str(ds), "trigger": "pix_trig", "enabled": True}],
                max_tokens=8192,
                resolution=1024,
            )
            self.assertEqual(audit["total_images"], 7)
            self.assertEqual(len(audit["negation_captions"]), 1)
            self.assertIn("img_01.png", audit["negation_captions"][0])
            self.assertEqual(len(audit["high_ngram_overlap"]), 1)
            self.assertGreaterEqual(len(audit["duplicate_images"]), 1)
            self.assertIn("corrupt_exif", audit)
            self.assertIsInstance(audit["corrupt_exif"], list)

    @staticmethod
    def _make_minimal_safetensors(shapes: dict, metadata: dict) -> bytes:
        header = {"__metadata__": metadata}
        offset = 0
        for name, shp in shapes.items():
            numel = 1
            for d in shp:
                numel *= d
            nbytes = numel * 2
            header[name] = {"dtype": "BF16", "shape": shp, "data_offsets": [offset, offset + nbytes]}
            offset += nbytes
        hdr_bytes = json.dumps(header).encode("utf-8")
        return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + (b"\x00" * offset)

    def test_generated_python_configs_use_valid_python_booleans_not_json(self):
        """回归守卫：train_moss / train_local 生成 *_data.py 与 *.py 配置必须使用 Python repr/pformat（False/True），严禁用 json.dumps 输出 false/true。"""
        import pprint

        for rel in ("train_moss.py", "train_local.py"):
            src = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("json.dumps(nl_tpl_dict", src, f"{rel} 仍使用 json.dumps 写 nl_tpl_dict")
            self.assertNotIn("json.dumps(tags_tpl_dict", src, f"{rel} 仍使用 json.dumps 写 tags_tpl_dict")
            self.assertNotIn("json.dumps(cloud_dataset_entries", src)
            self.assertNotIn("json.dumps(dataset_entries", src)
            self.assertNotIn("json.dumps([resolved_sample_prompt]", src)

        nl_tpl_dict = {"template": "nl", "p_short": 0.35}
        tags_tpl_dict = {
            "template": "tags",
            "keep_first": 1,
            "underscores": False,
            "shuffle": True,
            "tag_dropout": 0.1,
        }
        entries = [{"name": "demo", "path": "demo_dir", "repeats": 4, "loss_weight": 1.0, "is_enabled": True}]
        sample_prompt = "A girl, 'calm' smile"
        code = (
            "CAPTION = {\n"
            '    "template": "mix",\n'
            '    "p_nl": 0.75,\n'
            f'    "nl": {repr(nl_tpl_dict)},\n'
            f'    "tags": {repr(tags_tpl_dict)},\n'
            "}\n"
            f"DATASETS = {pprint.pformat(entries, indent=4, width=120, sort_dicts=False)}\n"
            f"SAMPLE_PROMPTS = {repr([sample_prompt])}\n"
        )
        self.assertIn(": False", code)
        self.assertIn(": True", code)
        self.assertNotIn(": false", code)
        self.assertNotIn(": true", code)
        ns = {}
        exec(compile(code, "<generated_cfg>", "exec"), ns)
        self.assertIs(ns["CAPTION"]["tags"]["underscores"], False)
        self.assertIs(ns["CAPTION"]["tags"]["shuffle"], True)
        self.assertEqual(ns["CAPTION"]["nl"]["p_short"], 0.35)
        self.assertIs(ns["DATASETS"][0]["is_enabled"], True)
        self.assertEqual(ns["SAMPLE_PROMPTS"], [sample_prompt])

    def test_slide_timestep_patch_idempotency_math_and_cloud_dry_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            t_dir = Path(tmp) / "KohakuMossTrainer"
            ts_dir = t_dir / "src" / "kohakumoss" / "diffusion" / "timestep"
            ts_dir.mkdir(parents=True)
            simple_py = ts_dir / "simple.py"
            init_py = ts_dir / "__init__.py"
            simple_py.write_text(
                'from functools import partial\n'
                'import torch\n'
                'from torch import Tensor\n\n'
                'def bind_shift(shift: float):\n'
                '    return lambda x: x\n\n'
                'class UniformTimestep:\n'
                '    pass\n\n'
                'class LogitNormalTimestep:\n'
                '    pass\n',
                encoding="utf-8",
            )
            init_py.write_text(
                'from kohakumoss.diffusion.timestep.moss import TECH_REPORT_STAGE3, MossTimestep, moss_pmf\n'
                'from kohakumoss.diffusion.timestep.shift import shift_sigma\n'
                'from kohakumoss.diffusion.timestep.simple import LogitNormalTimestep, UniformTimestep\n'
                'from kohakumoss_common.registry import Registry\n\n'
                'TIMESTEPS = Registry("timestep sampler")\n'
                'TIMESTEPS.add("moss", MossTimestep)\n'
                'TIMESTEPS.add("uniform", UniformTimestep)\n'
                'TIMESTEPS.add("logit_normal", LogitNormalTimestep)\n\n'
                '__all__ = [\n'
                '    "TECH_REPORT_STAGE3",\n'
                '    "TIMESTEPS",\n'
                '    "LogitNormalTimestep",\n'
                '    "MossTimestep",\n'
                '    "UniformTimestep",\n'
                '    "moss_pmf",\n'
                '    "shift_sigma",\n'
                ']\n',
                encoding="utf-8",
            )
            train_local.apply_compatibility_patches(t_dir)
            s_once = simple_py.read_text(encoding="utf-8")
            i_once = init_py.read_text(encoding="utf-8")
            self.assertIn("MOSS_PIPELINE_PATCH_SLIDE_TIMESTEP", s_once)
            self.assertIn("class SlideTimestep:", s_once)
            self.assertIn("MOSS_PIPELINE_PATCH_SLIDE_TIMESTEP", i_once)
            self.assertIn('TIMESTEPS.add("slide", SlideTimestep)', i_once)
            self.assertIn('"SlideTimestep"', i_once)
            compile(s_once, str(simple_py), "exec")
            compile(i_once, str(init_py), "exec")

            # 二次调用严格幂等
            train_local.apply_compatibility_patches(t_dir)
            self.assertEqual(simple_py.read_text(encoding="utf-8"), s_once)
            self.assertEqual(init_py.read_text(encoding="utf-8"), i_once)

            # 验证 _build_timestep_cfg("slide", ...) 生成合法配置字典
            ts_mode, ts_code = train_local._build_timestep_cfg(
                "slide", -0.85, mu_end=0.35, slide_window=0.6, total_steps=500
            )
            self.assertEqual(ts_mode, "slide")
            ns_cfg = {}
            exec(compile(ts_code, "<slide_cfg>", "exec"), ns_cfg)
            kw = ns_cfg["TIMESTEP_KWARGS"]
            self.assertEqual(kw["mu_start"], -0.85)
            self.assertEqual(kw["mu_end"], 0.35)
            self.assertEqual(kw["total_steps"], 500)
            self.assertAlmostEqual(kw["low_start"], 0.4)
            self.assertAlmostEqual(kw["high_end"], 0.6)

            # 验证 SlideTimestep 数值动力学契约（step=0 高噪均值 > step=T 低噪均值 + 硬截断滑窗边界）
            try:
                import torch
            except Exception:
                torch = None
            if torch is not None:
                ns_mod = {}
                exec(compile(s_once, str(simple_py), "exec"), ns_mod)
                SlideTimestep = ns_mod["SlideTimestep"]
                drift = SlideTimestep(mu_start=-0.85, mu_end=0.35, total_steps=1000, uniform_mix=0.0)
                gen0 = torch.Generator().manual_seed(42)
                gen1 = torch.Generator().manual_seed(42)
                sig_start = drift.sample(512, gen0, 0)
                sig_end = drift.sample(512, gen1, 1000)
                self.assertGreater(float(sig_start.mean()), float(sig_end.mean()) + 0.15)

                win_sampler = SlideTimestep(
                    mu_start=-0.85,
                    mu_end=0.35,
                    total_steps=1000,
                    low_start=0.4,
                    high_start=0.999,
                    low_end=0.001,
                    high_end=0.6,
                    uniform_mix=0.0,
                )
                w0 = win_sampler.sample(256, torch.Generator().manual_seed(7), 0)
                w1 = win_sampler.sample(256, torch.Generator().manual_seed(7), 1000)
                self.assertGreaterEqual(float(w0.min()), 0.4 - 1e-5)
                self.assertLessEqual(float(w0.max()), 0.999 + 1e-5)
                self.assertGreaterEqual(float(w1.min()), 0.001 - 1e-5)
                self.assertLessEqual(float(w1.max()), 0.6 + 1e-5)

            # 验证参数校验 + CLI 传参 + Cloud Payload + train_moss --dry_config_check 全链路
            from core.kaggle_bridge import build_cloud_config_payload
            from core.trainer_runner import build_train_command, validate_training_params

            raw = {
                "data_dir": tmp,
                "comfy_models_dir": "",
                "output_dir": tmp,
                "lora_name": "slide_demo",
                "trigger_word": "",
                "algo": "lokr",
                "dora": False,
                "target_preset": "attn-mlp+modulation",
                "loraplus_ratio": "1.0",
                "repeats": "5",
                "epochs": "5",
                "steps": "500",
                "rank": "10000",
                "alpha": "1.0",
                "lr": "4e-4",
                "save_every": "100",
                "grad_acc": "1",
                "timestep": "slide",
                "timestep_mu": "-0.65",
                "timestep_mu_end": "-0.15",
                "timestep_slide_window": "0.6",
                "lokr_factor": "8",
                "lokr_full_matrix": True,
                "lokr_decompose_both": False,
                "train_norms": True,
                "rank_dropout": "0.0",
                "module_dropout": "0.0",
                "input_dropout": "0.0",
                "warmup_steps": "40",
                "weight_decay": "0.01",
                "wd_rules": "moss",
                "ema": "power",
                "text_drop": "0.10",
                "seed": "0",
                "precision": "bf16",
                "base_precision": "auto",
                "vram_preset": "auto",
                "resolution": "1024",
                "text_device": "cpu",
                "vae_device": "cuda",
                "save_format": "both",
                "tune": "off",
                "lr_scheduler": "constant",
            }
            cleaned, err = validate_training_params(raw)
            self.assertIsNone(err)
            self.assertEqual(cleaned["timestep"], "slide")
            self.assertEqual(cleaned["timestep_mu_end"], -0.15)
            self.assertEqual(cleaned["timestep_slide_window"], 0.6)
            cmd = build_train_command(cleaned, "fresh")
            self.assertIn("--timestep_mu_end", cmd)
            self.assertIn("--timestep_slide_window", cmd)
            payload = build_cloud_config_payload(cleaned, {"accelerator": "NvidiaTeslaT4"})
            self.assertEqual(payload["timestep"], "slide")
            self.assertEqual(payload["timestep_mu_end"], -0.15)
            self.assertEqual(payload["timestep_slide_window"], 0.6)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "train_moss.py"),
                    "--dry_config_check",
                    "--timestep", "slide",
                    "--timestep_mu", "-0.65",
                    "--timestep_mu_end", "-0.15",
                    "--timestep_slide_window", "0.6",
                ],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            dry_json = json.loads(proc.stdout)
            self.assertEqual(dry_json["timestep"], "slide")
            self.assertEqual(dry_json["timestep_mu"], -0.65)
            self.assertEqual(dry_json["timestep_mu_end"], -0.15)
            self.assertEqual(dry_json["timestep_slide_window"], 0.6)

    def test_dual_track_data_config_syncs_seed_for_offline_text_cache(self):
        """确保云端与本地双轨生成的 _data.py 离线缓存配置均包含 SEED={seed_val}，杜绝非零种子触发 CacheMiss。"""
        import re

        moss_src = (PROJECT_ROOT / "train_moss.py").read_text(encoding="utf-8")
        local_src = (PROJECT_ROOT / "train_local.py").read_text(encoding="utf-8")

        m_cloud = re.search(r'data_cfg_content = f"""(.*?)"""', moss_src, re.S)
        self.assertIsNotNone(m_cloud, "train_moss.py missing data_cfg_content")
        self.assertIn("SEED = {seed_val}", m_cloud.group(1))
        self.assertIn("TEXT_CACHE = \"offline\"", m_cloud.group(1))

        m_local = re.search(r'data_cfg_code = f"""(.*?)"""', local_src, re.S)
        self.assertIsNotNone(m_local, "train_local.py missing data_cfg_code")
        self.assertIn("SEED = {seed_val}", m_local.group(1))
        self.assertIn("TEXT_CACHE = \"offline\"", m_local.group(1))


if __name__ == "__main__":
    unittest.main()
