"""
CPU-only unit & regression tests for Stable-Diffusion-Webui-Civitai-Helper.

Covers:
- Audit findings C1, C2, C3, C4
- Symlink cycles, unresponsive root after root probe, .sft extension
- All 7 existing regression cases

Runnable on both Python 3.14 (pytest or unittest) and Python 3.12 (unittest / direct script).
Never touches any GPU or external network.
"""
from __future__ import annotations

import atexit
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
import warnings

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

EXT_ROOT = Path(__file__).resolve().parent.parent


def _locate_reforge_root() -> Path:
    candidates = []
    if os.environ.get("REFORGE_ROOT"):
        candidates.append(Path(os.environ["REFORGE_ROOT"]))
    sd_parent = EXT_ROOT.parent.parent
    candidates.extend([
        sd_parent / "reforge-dev",
        sd_parent / "main",
        sd_parent / "achange",
    ])
    for cand in candidates:
        if (cand / "modules_forge" / "bootstrap.py").is_file():
            return cand
    raise RuntimeError(f"Could not locate reForge core root; tried {candidates}")


_BOOTSTRAPPED = False
_BOOT_DATA_DIR: Path | None = None


def _ensure_bootstrapped():
    global _BOOTSTRAPPED, _BOOT_DATA_DIR
    if _BOOTSTRAPPED:
        return
    core = _locate_reforge_root()
    _BOOT_DATA_DIR = Path(tempfile.mkdtemp(prefix="ch_test_boot_"))
    atexit.register(shutil.rmtree, _BOOT_DATA_DIR, True)
    os.environ["SD_WEBUI_CACHE_DIR"] = str(_BOOT_DATA_DIR / "cache")
    for p in (str(EXT_ROOT), str(core)):
        if p not in sys.path:
            sys.path.insert(0, p)

    prev_argv = sys.argv[:]
    prev_cwd = os.getcwd()
    try:
        os.chdir(core)
        sys.argv = [
            "launch.py",
            "--always-cpu",
            "--skip-prepare-environment",
            "--data-dir",
            str(_BOOT_DATA_DIR),
            "--no-download-sd-model",
        ]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        from modules import processing, gradio_extensions, model_dirs, sd_models, shared  # noqa: F401
    finally:
        sys.argv = prev_argv
        os.chdir(prev_cwd)

    from ch_lib import util
    util.script_dir = str(EXT_ROOT)
    _BOOTSTRAPPED = True


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _make_safetensors_bytes(metadata: dict | None = None, payload: bytes = b"\x00" * 16) -> bytes:
    header_obj = {
        "__metadata__": metadata or {},
        "w": {"dtype": "F32", "shape": [4], "data_offsets": [0, len(payload)]},
    }
    hdr = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    hdr += b" " * (-len(hdr) % 8)
    return len(hdr).to_bytes(8, "little") + hdr + payload


class CivitaiHelperBaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ensure_bootstrapped()

    def setUp(self):
        from modules import cache, catalog_scan, model_dirs, sd_models, shared
        from ch_lib import model, util

        self.tmp = Path(tempfile.mkdtemp(prefix="ch_unit_"))
        self.models_dir = self.tmp / "models"
        for sub in ("Stable-diffusion", "Lora", "LyCORIS", "VAE", "ControlNet", "adetailer", "hypernetworks", "diffusion_models"):
            (self.models_dir / sub).mkdir(parents=True, exist_ok=True)
        (self.tmp / "embeddings").mkdir(parents=True, exist_ok=True)

        self._orig_folders = dict(model.folders)
        self._orig_root_path = model.ROOT_PATH
        self._orig_models_path = model.MODELS_PATH
        self._orig_opts = dict(shared.opts.data)
        self._orig_ckpts = dict(sd_models.checkpoints_list)

        model.ROOT_PATH = str(self.tmp)
        model.MODELS_PATH = str(self.models_dir)
        model.folders.update({
            "ti": str(self.tmp / "embeddings"),
            "hyper": str(self.models_dir / "hypernetworks"),
            "ckp": str(self.models_dir / "Stable-diffusion"),
            "lora": str(self.models_dir / "Lora"),
            "lycoris": str(self.models_dir / "LyCORIS"),
            "vae": str(self.models_dir / "VAE"),
            "controlnet": str(self.models_dir / "ControlNet"),
            "detection": str(self.models_dir / "adetailer"),
        })

        shared.opts.data.update({
            "ch_autov3": False,
            "ch_dl_lyco_to_lora": False,
            "ch_nsfw_threshold": "PG",
            "ch_max_size_preview": True,
            "ch_dl_webui_metadata": True,
            "ch_clean_html": False,
            "ch_download_examples": False,
            "ch_civiai_api_key": "",
            "dit_checkpoints": False,
            "extra_ckpt_dirs": "",
            "extra_diffusion_models_dirs": "",
            "extra_lora_dirs": "",
            "extra_vae_dirs": "",
            "extra_detection_dirs": "",
            "control_net_models_path": "",
        })
        sd_models.checkpoints_list.clear()

        # Clear hash cache subsections between tests
        for sub in ("hashes", "hashes-addnet"):
            try:
                cache.cache(sub).clear()
            except Exception:
                pass
        util.script_dir = str(EXT_ROOT)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)
        catalog_scan.reset_all_state()

    def tearDown(self):
        from modules import cache, catalog_scan, model_dirs, sd_models, shared
        from ch_lib import model

        model.ROOT_PATH = self._orig_root_path
        model.MODELS_PATH = self._orig_models_path
        model.folders.clear()
        model.folders.update(self._orig_folders)

        shared.opts.data.clear()
        shared.opts.data.update(self._orig_opts)

        sd_models.checkpoints_list.clear()
        sd_models.checkpoints_list.update(self._orig_ckpts)

        for sub in ("hashes", "hashes-addnet"):
            try:
                cache.cache(sub).clear()
            except Exception:
                pass

        model_dirs.invalidate_probe_cache(clear_scan_state=True)
        catalog_scan.reset_all_state()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_model_with_info(self, root: Path, rel: str, content: bytes, model_id: int, mtime: int = 1700000000) -> Path:
        from ch_lib import model
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        os.utime(path, (mtime, mtime))
        meta = {
            "id": model_id,
            "modelId": model_id,
            "model": {"name": path.stem, "description": f"desc-{model_id}"},
            "files": [{"name": path.name, "hashes": {"SHA256": _sha256_bytes(content)}}],
        }
        info_path, _ = model.get_model_info_paths(str(path))
        Path(info_path).write_text(json.dumps(meta), encoding="utf-8")
        return path

    def _mock_js_action(self, payload: dict):
        from ch_lib import js_action_civitai as js
        op = payload["action"]
        msg = json.dumps(payload)
        with patch.object(js.os, "rename") as mv, \
             patch.object(js.os, "remove") as rm, \
             patch.object(js.util, "info"), \
             patch.object(js.util, "error"):
            ret = (js.remove_model_by_path if op == "remove_card" else js.rename_model_by_path)(msg)
            calls = (mv if op == "rename_card" else rm).call_args_list
            return ret, [Path(c.args[0]) for c in calls]


class TestExistingRegressions(CivitaiHelperBaseTest):
    """Covers all 7 existing regression scenarios from the audit baseline."""

    def test_reg1_scan_pt_404_writes_skeleton_and_skips_requery(self):
        from ch_lib import civitai, model, model_action_civitai as ac

        det_dir = Path(model.folders["detection"])
        pt_file = det_dir / "face_yolov8n.pt"
        pt_file.write_bytes(b"fake-yolo-weights-12345")

        calls = []

        def fake_by_hash(h):
            calls.append(h)
            return {}  # confirmed version-by-hash 404

        with patch.object(civitai, "get_model_info_by_hash", side_effect=fake_by_hash):
            out1 = list(ac.scan_model(["detection"], refetch_old=False))[-1]
            self.assertIn("1 not found", out1)
            info_path, sd15_path = model.get_model_info_paths(str(pt_file))
            self.assertTrue(Path(info_path).is_file())
            self.assertTrue(Path(sd15_path).is_file())
            loaded = json.loads(Path(info_path).read_text(encoding="utf-8"))
            self.assertTrue(loaded.get("skeleton_file"))
            self.assertEqual(len(calls), 1)

            # Second scan should skip re-querying Civitai
            out2 = list(ac.scan_model(["detection"], refetch_old=False))[-1]
            self.assertIn("1 skipped", out2)
            self.assertEqual(len(calls), 1)

    def test_reg2_dummy_model_info_corrupt_safetensors_and_tag_frequency(self):
        from ch_lib import model_action_civitai as ac

        lora_dir = Path(self.models_dir / "Lora")

        corrupt = lora_dir / "corrupt.safetensors"
        corrupt.write_bytes(b"not-a-valid-safetensors")
        info_corrupt = ac.dummy_model_info(str(corrupt), _sha256_file(corrupt), "lora")
        self.assertEqual(info_corrupt["model"]["name"], "corrupt.safetensors")
        self.assertEqual(info_corrupt["trainedWords"], [])

        str_meta = lora_dir / "str_tag.safetensors"
        str_meta.write_bytes(_make_safetensors_bytes({"ss_tag_frequency": "15_anime_style"}))
        info_str = ac.dummy_model_info(str(str_meta), _sha256_file(str_meta), "lora")
        self.assertEqual(info_str["trainedWords"], ["anime_style"])

        dict_meta = lora_dir / "dict_tag.safetensors"
        dict_meta.write_bytes(
            _make_safetensors_bytes(
                {"ss_tag_frequency": json.dumps({"10_hero": {"cape,": 5, "sword": 3, "": 1}})}
            )
        )
        info_dict = ac.dummy_model_info(str(dict_meta), _sha256_file(dict_meta), "lora")
        self.assertEqual(info_dict["trainedWords"], ["hero"])
        self.assertEqual(info_dict["tags"], ["cape", "sword"])

    def test_reg3_extra_dirs_live_discovery_dedupe_and_case_insensitive_ext(self):
        from modules import model_dirs, shared
        from ch_lib import civitai, model

        ext = self.tmp / "external_models"
        for sub in ("ckpts", "dits/sub", "loras", "vaes", "dets", "cns"):
            (ext / sub).mkdir(parents=True, exist_ok=True)
        (ext / "ckpts" / "extra_ckpt.ckpt").write_bytes(b"c")
        (ext / "dits" / "sub" / "my dit model.safetensors").write_bytes(b"d")
        (ext / "loras" / "extra_lora.SAFETENSORS").write_bytes(b"l")
        (ext / "vaes" / "extra_vae.pt").write_bytes(b"v")
        (ext / "dets" / "extra_det.pt").write_bytes(b"dt")
        (ext / "cns" / "extra_cn.safetensors").write_bytes(b"cn")

        # Duplicate symlink pointing to same loras dir should dedupe cleanly
        lora_sym = self.tmp / "loras_alias"
        lora_sym.symlink_to(ext / "loras", target_is_directory=True)

        shared.opts.data.update({
            "dit_checkpoints": True,
            "extra_ckpt_dirs": str(ext / "ckpts"),
            "extra_diffusion_models_dirs": str(ext / "dits"),
            "extra_lora_dirs": f"{ext / 'loras'}\n{lora_sym}",
            "extra_vae_dirs": str(ext / "vaes"),
            "extra_detection_dirs": str(ext / "dets"),
            "control_net_models_path": str(ext / "cns"),
        })
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        self.assertEqual(
            model.get_model_path_by_type_and_name("ckp", "my dit model.safetensors"),
            str(ext / "dits" / "sub" / "my dit model.safetensors"),
        )
        self.assertIn("extra_ckpt.ckpt", civitai.get_model_names_by_input("ckp", False))
        lora_names = civitai.get_model_names_by_input("lora", False)
        self.assertEqual(lora_names.count("extra_lora.SAFETENSORS"), 1)
        self.assertIn("extra_vae.pt", civitai.get_model_names_by_input("vae", False))
        self.assertIn("extra_det.pt", civitai.get_model_names_by_input("detection", False))
        self.assertIn("extra_cn.safetensors", civitai.get_model_names_by_input("controlnet", False))

    def test_reg4_scan_and_duplicate_check_in_extra_lora_dirs(self):
        from modules import model_dirs, shared
        from ch_lib import civitai, duplicate_check, model, model_action_civitai as ac

        ext_lora = self.tmp / "external_loras"
        ext_lora.mkdir()
        lora_file = ext_lora / "extra_lora.SAFETENSORS"
        lora_file.write_bytes(_make_safetensors_bytes(payload=b"abcd" * 4))

        shared.opts.data["extra_lora_dirs"] = str(ext_lora)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        with patch.object(civitai, "get_model_info_by_hash", return_value={}):
            out = list(ac.scan_model(["lora"], refetch_old=False))[-1]
        self.assertIn("1 not found", out)

        info_path, sd15_path = model.get_model_info_paths(str(lora_file))
        self.assertTrue(Path(info_path).is_file())
        self.assertTrue(Path(sd15_path).is_file())

        data_map = list(duplicate_check.gather_model_data(["lora"], cached_hash=False))[-1]
        self.assertEqual(len(data_map["lora"]), 1)
        self.assertEqual(data_map["lora"][0]["model_path"], str(lora_file))
        self.assertEqual(data_map["lora"][0]["hash"].lower(), _sha256_file(lora_file))

    def test_reg5_windows_backslashes_and_spaces_in_extra_dirs(self):
        from modules import model_dirs, shared
        from ch_lib import civitai, model

        ext_dit = self.tmp / "external_dits"
        dit_file = self._write_model_with_info(
            ext_dit,
            "sub/my dit model.safetensors",
            _make_safetensors_bytes(payload=b"1234" * 4),
            model_id=777,
        )

        shared.opts.data.update({
            "dit_checkpoints": True,
            "extra_diffusion_models_dirs": str(ext_dit),
        })
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        for term in (
            r"\sub\my dit model.safetensors deadbeef12345678",
            r"sub\my dit model.safetensors",
            "/sub/my dit model.safetensors deadbeef12345678",
        ):
            self.assertEqual(model.get_model_path_by_search_term("ckp", term), str(dit_file))
            loaded = civitai.load_model_info_by_search_term("ckp", term)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["modelId"], 777)

    def test_reg6_calculate_sha256_addnet_pt_safetensors_and_zero_byte(self):
        from ch_lib import util

        pt = self.tmp / "m.pt"
        pt.write_bytes(b"pt-binary-payload")
        with open(pt, "rb") as fh:
            pt_hash = list(util.calculate_sha256(fh, use_addnet_hash=True))[-1]
        self.assertEqual(pt_hash, _sha256_bytes(b"pt-binary-payload"))

        payload = b"safetensors-weights-payload-0123"
        st = self.tmp / "m.safetensors"
        st.write_bytes(_make_safetensors_bytes({"k": "v"}, payload=payload))
        with open(st, "rb") as fh:
            st_hash = list(util.calculate_sha256(fh, use_addnet_hash=True))[-1]
        self.assertEqual(st_hash, _sha256_bytes(payload))

        zero = self.tmp / "empty.safetensors"
        zero.write_bytes(b"")
        with open(zero, "rb") as fh:
            zero_hash = list(util.calculate_sha256(fh, use_addnet_hash=True))[-1]
        self.assertEqual(zero_hash, _sha256_bytes(b""))

    def test_reg7_gradio6_ui_builds_zero_dropdown_warnings_refresh_and_download_section(self):
        import gradio as gr
        from modules import model_dirs, shared
        from ch_lib import sections

        ext_ckp = self.tmp / "ext_ckp"
        ext_ckp.mkdir()
        (ext_ckp / "live_added.safetensors").write_bytes(b"ckp")
        shared.opts.data["extra_ckpt_dirs"] = str(ext_ckp)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with gr.Blocks(analytics_enabled=False) as demo:
                sections.get_model_info_by_url_section()
                sections.download_section()

        dropdown_warnings = [str(w.message) for w in caught if "dropdown" in str(w.message).lower()]
        self.assertEqual(dropdown_warnings, [])

        refresh_fn = next(
            b.fn for b in demo.fns.values() if getattr(b.fn, "__name__", "") == "get_model_names_by_input"
        )
        updated = refresh_fn("ckp", False)
        self.assertIsInstance(updated, gr.Dropdown)
        labels = [c[0] for c in updated.choices]
        values = [c[1] for c in updated.choices]
        self.assertIn("live_added.safetensors", labels)
        self.assertTrue(all(v.startswith("chid:") for v in values))

        # Verify download_section update_dl_inputs returns valid gr.Row / gr.Textbox components
        update_dl_fn = next(
            b.fn for b in demo.fns.values() if getattr(b.fn, "__name__", "") == "update_dl_inputs"
        )
        fake_state = {
            "filenames": {"v1_1": "demo.safetensors"},
            "base_models": {"v1_1": "SDXL 1.0"},
            "previews": {"v1_1": []},
            "files": {
                "v1_1": {
                    "Model": (True, {"id": 1, "name": "demo.safetensors"}),
                    "Config": False,
                    "VAE": False,
                    "unhandled_files": None,
                }
            },
            "files_count": {"v1_1": 1},
            "filtered_previews": [],
        }
        res = update_dl_fn(fake_state, "v1_1", 0)
        self.assertIsInstance(res[1], gr.Textbox)
        self.assertIsInstance(res[5], gr.Row)


class TestAuditC1IdentityAndResolution(CivitaiHelperBaseTest):
    """C1: Canonical per-file ID, disambiguation, family tags, JS integration, and strict destructive checks."""

    def test_c1_disambiguate_identical_names_across_roots_and_selector_roundtrip(self):
        from modules import model_dirs, shared
        from ch_lib import civitai, model

        root = Path(model.folders["lora"])
        external = self.tmp / "Other Volume" / "LoRA"
        a = self._write_model_with_info(root, "style/identical-name.safetensors", _make_safetensors_bytes(payload=b"\x01" * 16), 100)
        b = self._write_model_with_info(external, "style/identical-name.safetensors", _make_safetensors_bytes(payload=b"\x02" * 16), 200)

        shared.opts.data["extra_lora_dirs"] = str(external)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        names = civitai.get_model_names_by_input("lora", False)
        self.assertEqual(len(names), 2)
        self.assertEqual(len(set(names)), 2)

        # Bare ambiguous filename must NOT silently resolve to A
        self.assertIsNone(model.get_model_path_by_type_and_name("lora", "identical-name.safetensors"))

        # Each disambiguated display_name resolves unambiguously
        resolved = {model.get_model_path_by_type_and_name("lora", n) for n in names}
        self.assertEqual(resolved, {str(a), str(b)})

        # Selector choices carry stable canonical IDs that resolve unambiguously
        choices = civitai.get_model_selector_choices("lora", False)
        self.assertEqual(len(choices), 2)
        cids = [cid for _, cid in choices]
        self.assertEqual(len(set(cids)), 2)
        self.assertTrue(all(cid.startswith("chid:") for cid in cids))
        resolved_by_cid = {model.get_model_path_by_type_and_name("lora", cid) for cid in cids}
        self.assertEqual(resolved_by_cid, {str(a), str(b)})

    def test_c1_homonyms_lookup_delete_rename_target_only_selected_file(self):
        from modules import model_dirs, shared
        from ch_lib import civitai, duplicate_check, model

        root = Path(model.folders["lora"])
        other = self.tmp / "B" / "loras"
        other.mkdir(parents=True)
        shared.opts.data["extra_lora_dirs"] = str(other)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        for label, b_mtime in (("same", 1700000000), ("older", 1650000000), ("newer", 1750000000)):
            a = self._write_model_with_info(root, f"group/{label}.pt", f"A-{label}".encode(), 10, 1700000000)
            b = self._write_model_with_info(other, f"group/{label}.pt", f"B-{label}".encode(), 20, b_mtime)

            data_map = list(duplicate_check.gather_model_data(["lora"], cached_hash=False))[-1]
            records = [r for r in data_map["lora"] if r["model_name"] == label]
            self.assertEqual(len(records), 2)
            record_b = next(r for r in records if Path(r["model_path"]) == b)
            term_b = record_b["search_term"]
            self.assertTrue(term_b.startswith("chid:"))
            self.assertEqual(term_b.split()[-1], _sha256_file(b))

            for op in ("remove_card", "rename_card"):
                ret, targets = self._mock_js_action({
                    "action": op,
                    "model_type": "lora",
                    "search_term": term_b,
                    "new_name": "illustration",
                })
                self.assertEqual(ret, "Done")
                self.assertNotIn(a, targets)
                self.assertIn(b, targets)

            info_b = civitai.load_model_info_by_search_term("lora", term_b)
            self.assertEqual(info_b["modelId"], 20)

            # Non-destructive JS action (open_model_url) also uses unified resolution -> modelId 20
            from ch_lib import js_action_civitai as js
            shared.opts.data["ch_open_url_with_js"] = True
            py_msg = js.open_model_url(json.dumps({
                "action": "open_url",
                "model_type": "lora",
                "search_term": term_b,
            }))
            self.assertIn("/models/20", py_msg)
            self.assertNotIn("/models/10", py_msg)

            # Also verify legacy search_term without chid: disambiguates by hash
            legacy_term_b = f"/group/{label}.pt {_sha256_file(b)}"
            self.assertEqual(model.get_model_path_by_search_term("lora", legacy_term_b), str(b))
            self.assertEqual(civitai.load_model_info_by_search_term("lora", legacy_term_b)["modelId"], 20)
            ret, targets = self._mock_js_action({
                "action": "remove_card",
                "model_type": "lora",
                "search_term": legacy_term_b,
            })
            self.assertEqual(ret, "Done")
            self.assertIn(b, targets)
            self.assertNotIn(a, targets)

    def test_c1_true_duplicates_same_relpath_and_hash_cancel_without_canonical_id(self):
        from modules import model_dirs, shared
        from ch_lib import duplicate_check, model

        root = Path(model.folders["lora"])
        other = self.tmp / "B" / "loras"
        other.mkdir(parents=True)
        shared.opts.data["extra_lora_dirs"] = str(other)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        same_bytes = b"identical-duplicate-weights"
        a = self._write_model_with_info(root, "group/dup.pt", same_bytes, 10)
        b = self._write_model_with_info(other, "group/dup.pt", same_bytes, 20)

        data_map = list(duplicate_check.gather_model_data(["lora"], cached_hash=False))[-1]
        dups = duplicate_check.check_for_dups(data_map)["lora"]
        self.assertEqual(len(dups), 1)
        group = next(iter(dups.values()))
        rec_b = next(r for r in group if Path(r["model_path"]) == b)

        # With canonical_id from duplicate card -> targets ONLY B
        ret, targets = self._mock_js_action({
            "action": "remove_card",
            "model_type": "lora",
            "search_term": rec_b["search_term"],
        })
        self.assertEqual(ret, "Done")
        self.assertIn(b, targets)
        self.assertNotIn(a, targets)

        # Without canonical_id or model_path -> genuinely ambiguous -> CANCELLED!
        ambiguous_term = f"/group/dup.pt {_sha256_bytes(same_bytes)}"
        ret2, targets2 = self._mock_js_action({
            "action": "remove_card",
            "model_type": "lora",
            "search_term": ambiguous_term,
        })
        self.assertNotEqual(ret2, "Done")
        self.assertIn("ambiguous", ret2.lower())
        self.assertEqual(targets2, [])

    def test_c1_real_js_anima_family_cards_and_backend_family_handling(self):
        from modules import model_dirs, shared
        from modules.ui_extra_networks import ExtraNetworksPage
        from ch_lib import model

        root = Path(model.folders["lora"])
        external = self.tmp / "Other Volume" / "LoRA"
        a = self._write_model_with_info(root, "style/identical-name.safetensors", _make_safetensors_bytes(payload=b"\x01" * 16), 100)
        b = self._write_model_with_info(external, "style/identical-name.safetensors", _make_safetensors_bytes(payload=b"\x02" * 16), 200)
        unique = self._write_model_with_info(external, "style/only-b.safetensors", _make_safetensors_bytes(payload=b"\x03" * 16), 300)

        shared.opts.data["extra_lora_dirs"] = str(external)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        source = (EXT_ROOT / "javascript" / "civitai_helper.js").read_text(encoding="utf-8")
        js_slice = source[source.index("function cardSearchTerm("):source.index("const cardSelector =")]
        js_runner = (
            "(function(){"
            "const all=JSON.parse(process.argv[1]);"
            "const card={querySelectorAll:()=>all.map(t=>({textContent:t,classList:{contains:()=>true}}))};"
            + js_slice
            + "process.stdout.write(cardSearchTerm(card));"
            "})()"
        )

        rel_b = ExtraNetworksPage.search_terms_from_path(None, str(b), [str(root), str(external)])
        dig_b = _sha256_file(b)

        cases = [
            [rel_b, dig_b],
            [rel_b],
            [rel_b, dig_b, "Anima"],
            [rel_b, "Anima"],
            ["Anima", rel_b, dig_b],
            ["Anima", rel_b],
            [rel_b, "Krea2"],
            [rel_b, dig_b, "Krea2"],
        ]
        for terms in cases:
            out = subprocess.run(
                ["/usr/bin/node", "-e", js_runner, json.dumps(terms)],
                check=True,
                capture_output=True,
                text=True,
                timeout=8,
            ).stdout
            got = model.get_model_path_by_search_term("lora", out)
            self.assertEqual(got, str(b), f"Failed for JS terms={terms!r} -> {out!r}")

        # Backend directly handles trailing family tags + bracketed family prefixes
        self.assertEqual(model.get_model_path_by_search_term("lora", f"style/identical-name.safetensors {dig_b} Anima"), str(b))
        self.assertIsNone(model.get_model_path_by_search_term("lora", "style/identical-name.safetensors Anima"))
        self.assertEqual(model.get_model_path_by_search_term("lora", "style/only-b.safetensors Anima"), str(unique))
        self.assertEqual(model.get_model_path_by_search_term("lora", "[Anima] style/only-b.safetensors"), str(unique))
        self.assertNotEqual(str(a), str(b))

    def test_c1_disconnected_root_and_no_basename_fallback_cancel_destructive_ops(self):
        from modules import model_dirs, shared
        from ch_lib import civitai, duplicate_check, model

        root = Path(model.folders["lora"])
        other = self.tmp / "B" / "loras"
        different = self._write_model_with_info(root, "different/fallback.pt", b"primary-A", 40)
        stale = self._write_model_with_info(other, "subdir/fallback.pt", b"external-B", 50)
        primary_other = self._write_model_with_info(root, "deleted-from-extra.safetensors", b"primary-only", 60)

        shared.opts.data["extra_lora_dirs"] = str(other)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        old_term = duplicate_check.make_search_term("lora", str(stale), _sha256_file(stale), model_folder=str(other))
        legacy_term = f"/subdir/fallback.pt {_sha256_file(stale)}"
        self.assertEqual(model.get_model_path_by_search_term("lora", old_term), str(stale))

        # Remove extra root from Settings
        shared.opts.data["extra_lora_dirs"] = ""
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        for term in (old_term, legacy_term):
            self.assertIsNone(model.get_model_path_by_search_term("lora", term))
            self.assertIsNone(civitai.load_model_info_by_search_term("lora", term))
            for op in ("remove_card", "rename_card"):
                ret, targets = self._mock_js_action({
                    "action": op,
                    "model_type": "lora",
                    "search_term": term,
                    "new_name": "renamed",
                })
                self.assertNotEqual(ret, "Done")
                self.assertEqual(targets, [])

        # Card path hint from disconnected root must also cancel instead of falling back
        ret, targets = self._mock_js_action({
            "action": "remove_card",
            "model_type": "lora",
            "search_term": "/different/fallback.pt",
            "model_path": str(stale),
        })
        self.assertNotEqual(ret, "Done")
        self.assertEqual(targets, [])

        # Stale missing subdir path must NEVER fall back by basename to primary root file
        stale_missing = f"/gone/deleted-from-extra.safetensors {_sha256_bytes(b'prior')}"
        self.assertIsNone(model.get_model_path_by_search_term("lora", stale_missing))
        self.assertTrue(different.is_file() and stale.is_file() and primary_other.is_file())

    def test_c1_destructive_revalidation_cancels_on_hash_mismatch_collision_and_unmounted_volume(self):
        from modules import model_dirs
        from ch_lib import duplicate_check, model

        root = Path(model.folders["lora"])
        target = self._write_model_with_info(root, "pack/model_a.pt", b"original-bytes-v1", 10, 1700000000)
        existing_dest = self._write_model_with_info(root, "pack/already_here.pt", b"other-model", 11, 1700000000)

        term = duplicate_check.make_search_term("lora", str(target), _sha256_file(target), model_folder=str(root))

        # Rename collision cancels before modifying disk
        ret, calls = self._mock_js_action({
            "action": "rename_card",
            "model_type": "lora",
            "search_term": term,
            "new_name": "already_here",
        })
        self.assertIn("target_exists", ret)
        self.assertEqual(calls, [])

        # Volume unavailable right at confirmation cancels
        with patch.object(model_dirs, "is_path_volume_available", return_value=False):
            ret, calls = self._mock_js_action({
                "action": "remove_card",
                "model_type": "lora",
                "search_term": term,
            })
        self.assertIn("root_unavailable", ret)
        self.assertEqual(calls, [])

        # Mutate file contents with SAME length and SAME mtime -> fresh disk hash revalidation MUST cancel
        target.write_bytes(b"TAMPERED-bytes-v2")
        os.utime(target, (1700000000, 1700000000))
        for op in ("remove_card", "rename_card"):
            ret, calls = self._mock_js_action({
                "action": op,
                "model_type": "lora",
                "search_term": term,
                "new_name": "brand_new_name",
            })
            self.assertIn("hash_mismatch", ret)
            self.assertEqual(calls, [])
        self.assertTrue(existing_dest.is_file())

    def test_c1_symlink_lexical_identity_across_active_and_removed_roots(self):
        from modules import model_dirs, shared
        from ch_lib import duplicate_check, model

        root_a = self.tmp / "driveA" / "loras"
        root_b = self.tmp / "driveB" / "loras"
        root_a.mkdir(parents=True)
        root_b.mkdir(parents=True)

        orig_a = self._write_model_with_info(root_a, "group/test.pt", b"symlink-target-weights", 101)
        link_b = root_b / "group" / "test.pt"
        link_b.parent.mkdir(parents=True, exist_ok=True)
        link_b.symlink_to(orig_a)
        link_info_b = Path(model.get_model_info_paths(str(link_b))[0])
        link_info_b.write_text(
            json.dumps({
                "id": 202,
                "modelId": 202,
                "model": {"name": "test", "description": "alias"},
                "files": [{"name": "test.pt", "hashes": {"SHA256": _sha256_file(orig_a)}}],
            }),
            encoding="utf-8",
        )

        # Build card while only B is active
        shared.opts.data["extra_lora_dirs"] = str(root_b)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        term_b = duplicate_check.make_search_term("lora", str(link_b), _sha256_file(link_b), model_folder=str(root_b))
        term_a = duplicate_check.make_search_term("lora", str(orig_a), _sha256_file(orig_a), model_folder=str(root_a))
        self.assertNotEqual(term_b.split()[0], term_a.split()[0])

        ret, targets = self._mock_js_action({
            "action": "remove_card",
            "model_type": "lora",
            "search_term": term_b,
        })
        self.assertEqual(ret, "Done")
        self.assertIn(link_b, targets)
        self.assertNotIn(orig_a, targets)

        # Enable A BEFORE B: catalog MUST keep BOTH distinct lexical entries and card B MUST stay on B
        shared.opts.data["extra_lora_dirs"] = f"{root_a}\n{root_b}"
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        entries = model.build_catalog("lora")
        lex_paths = {e.path for e in entries}
        self.assertIn(str(orig_a), lex_paths)
        self.assertIn(str(link_b), lex_paths)

        for payload in (
            {"action": "remove_card", "model_type": "lora", "search_term": term_b},
            {"action": "rename_card", "model_type": "lora", "search_term": term_b, "new_name": "alias_new"},
            {"action": "remove_card", "model_type": "lora", "search_term": f"loras/group/test.pt {_sha256_file(link_b)}", "model_path": str(link_b)},
            {"action": "rename_card", "model_type": "lora", "search_term": f"loras/group/test.pt {_sha256_file(link_b)}", "model_path": str(link_b), "new_name": "alias_new"},
        ):
            ret, targets = self._mock_js_action(payload)
            self.assertEqual(ret, "Done", f"Expected Done for {payload}")
            self.assertIn(link_b, targets)
            self.assertNotIn(orig_a, targets)

        # Remove B from Settings while symlink B STILL exists on disk -> MUST cancel and NEVER touch A
        shared.opts.data["extra_lora_dirs"] = str(root_a)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        for op in ("remove_card", "rename_card"):
            for payload in (
                {"action": op, "model_type": "lora", "search_term": term_b, "new_name": "alias_new"},
                {"action": op, "model_type": "lora", "search_term": f"loras/group/test.pt {_sha256_file(link_b)}", "model_path": str(link_b), "new_name": "alias_new"},
            ):
                ret, targets = self._mock_js_action(payload)
                self.assertNotEqual(ret, "Done")
                self.assertEqual(targets, [])

        # Symlink target drift right before mutation MUST fail live verification
        shared.opts.data["extra_lora_dirs"] = str(root_b)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)
        entry_b = model.resolve_model("lora", term_b, strict_hash=True, revalidate_disk=True).entry
        self.assertIsNotNone(entry_b)
        self.assertTrue(entry_b.is_symlink)
        other_target = self._write_model_with_info(root_a, "group/other.pt", b"symlink-target-weights", 103)
        link_b.unlink()
        link_b.symlink_to(other_target)
        ok_live, reason_live = model.verify_entry_identity_live(entry_b, "lora")
        self.assertFalse(ok_live)
        self.assertIn("target changed", reason_live.lower())

    def test_c1_legacy_bare_name_and_hashless_replaced_file_rejected(self):
        from modules import model_dirs, shared
        from ch_lib import model

        root_a = self.tmp / "driveA" / "loras"
        root_b = self.tmp / "driveB" / "loras"
        root_a.mkdir(parents=True)
        root_b.mkdir(parents=True)
        shared.opts.data["extra_lora_dirs"] = str(root_a)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        nested = self._write_model_with_info(root_a, "sub/legacy.pt", b"nested-legacy-data", 301)

        # Legacy bare name `/legacy.pt` MUST NOT resolve to `sub/legacy.pt` via unique display_name
        self.assertIsNone(model.get_model_path_by_search_term("lora", "/legacy.pt"))
        for op in ("remove_card", "rename_card"):
            ret, targets = self._mock_js_action({
                "action": op,
                "model_type": "lora",
                "search_term": "/legacy.pt",
                "new_name": "renamed_legacy",
            })
            self.assertNotEqual(ret, "Done")
            self.assertEqual(targets, [])

            ret_hint, targets_hint = self._mock_js_action({
                "action": op,
                "model_type": "lora",
                "search_term": "/legacy.pt",
                "model_path": str(root_b / "legacy.pt"),
                "new_name": "renamed_legacy",
            })
            self.assertNotEqual(ret_hint, "Done")
            self.assertEqual(targets_hint, [])

        # Silently replaced file at same path: rejected both WITH hash and WITHOUT hash
        changed = self._write_model_with_info(root_a, "group/changed.pt", b"original-v1", 302)
        old_sha = _sha256_file(changed)
        changed.write_bytes(b"replaced-v2-bytes")

        for term in (f"/group/changed.pt {old_sha}", "/group/changed.pt"):
            for op in ("remove_card", "rename_card"):
                ret, targets = self._mock_js_action({
                    "action": op,
                    "model_type": "lora",
                    "search_term": term,
                    "model_path": str(changed),
                    "new_name": "changed_renamed",
                })
                self.assertIn("hash_mismatch", ret)
                self.assertEqual(targets, [])

        # Hashless destructive card on a file without any sidecar hash MUST also refuse
        no_info = root_a / "group" / "unhashed.pt"
        no_info.write_bytes(b"unverified-model")
        ret_unver, targets_unver = self._mock_js_action({
            "action": "remove_card",
            "model_type": "lora",
            "search_term": "/group/unhashed.pt",
            "model_path": str(no_info),
        })
        self.assertIn("unverified_identity", ret_unver)
        self.assertEqual(targets_unver, [])
        self.assertTrue(nested.is_file() and changed.is_file() and no_info.is_file())

    def test_c1_shared_sidecar_preserved_when_same_stem_sibling_exists(self):
        from modules import model_dirs, shared
        from ch_lib import model

        root_a = Path(model.folders["lora"])
        shared_pt = self._write_model_with_info(root_a, "group/shared.pt", b"pt-weights", 401)
        shared_st = root_a / "group" / "shared.safetensors"
        shared_st.write_bytes(b"safetensors-weights")
        shared_info = Path(model.get_model_info_paths(str(shared_pt))[0])
        shared_preview = root_a / "group" / "shared.preview.png"
        shared_preview.write_bytes(b"PNG")
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        self.assertTrue(model.has_sibling_model_same_stem(str(shared_pt)))
        self.assertEqual(model.get_model_files_from_model_path(str(shared_pt)), [str(shared_pt)])

        for op in ("remove_card", "rename_card"):
            ret, targets = self._mock_js_action({
                "action": op,
                "model_type": "lora",
                "search_term": f"/group/shared.pt {_sha256_file(shared_pt)}",
                "model_path": str(shared_pt),
                "new_name": "shared_renamed",
            })
            self.assertEqual(ret, "Done")
            self.assertEqual(targets, [shared_pt])
            self.assertNotIn(shared_info, targets)
            self.assertNotIn(shared_preview, targets)

        # Once sibling is gone, sidecar and preview are included normally
        shared_st.unlink()
        self.assertFalse(model.has_sibling_model_same_stem(str(shared_pt)))
        ret_alone, targets_alone = self._mock_js_action({
            "action": "remove_card",
            "model_type": "lora",
            "search_term": f"/group/shared.pt {_sha256_file(shared_pt)}",
            "model_path": str(shared_pt),
        })
        self.assertEqual(ret_alone, "Done")
        self.assertIn(shared_pt, targets_alone)
        self.assertIn(shared_info, targets_alone)
        self.assertIn(shared_preview, targets_alone)

    def test_c1_duplicate_survivor_check_and_card_root_path_info(self):
        from modules import model_dirs, shared
        from ch_lib import duplicate_check

        root_a = self.tmp / "driveA" / "loras"
        root_b = self.tmp / "driveB" / "loras"
        root_a.mkdir(parents=True)
        root_b.mkdir(parents=True)
        shared.opts.data["extra_lora_dirs"] = f"{root_a}\n{root_b}"
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        copy_a = self._write_model_with_info(root_a, "group/copyA.pt", b"identical-duplicate-body", 501)
        copy_b = self._write_model_with_info(root_b, "group/copyB.pt", b"identical-duplicate-body", 502)

        html_out = duplicate_check.scan_for_dups(["lora"], cached_hash=False, progress=lambda *a, **kw: None)
        self.assertEqual(html_out.count("remove_dup_card("), 2)
        self.assertIn(str(root_a), html_out)
        self.assertIn(str(copy_a), html_out)
        self.assertIn(str(root_b), html_out)
        self.assertIn(str(copy_b), html_out)

        full = list(duplicate_check.gather_model_data(["lora"], cached_hash=False))[-1]
        dups = duplicate_check.check_for_dups(full)["lora"]
        pair = dups[_sha256_file(copy_a).upper()]
        term_a = next(r["search_term"] for r in pair if r["model_path"] == str(copy_a))

        # While copyB still survives in active root B -> permitted
        ret_ok, targets_ok = self._mock_js_action({
            "action": "remove_card",
            "model_type": "lora",
            "search_term": term_a,
        })
        self.assertEqual(ret_ok, "Done")
        self.assertIn(copy_a, targets_ok)

        # Remove root B from Settings -> no surviving cataloged copy -> MUST CANCEL
        shared.opts.data["extra_lora_dirs"] = str(root_a)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)
        ret_missing, targets_missing = self._mock_js_action({
            "action": "remove_card",
            "model_type": "lora",
            "search_term": term_a,
        })
        self.assertIn("no_duplicate_survivor", ret_missing)
        self.assertEqual(targets_missing, [])

        # Restore root B, but replace copyB with a symlink pointing to copyA -> NOT a surviving physical copy!
        shared.opts.data["extra_lora_dirs"] = f"{root_a}\n{root_b}"
        model_dirs.invalidate_probe_cache(clear_scan_state=True)
        copy_b.unlink()
        copy_b.symlink_to(copy_a)
        ret_sym, targets_sym = self._mock_js_action({
            "action": "remove_card",
            "model_type": "lora",
            "search_term": term_a,
        })
        self.assertIn("no_duplicate_survivor", ret_sym)
        self.assertEqual(targets_sym, [])

        # Restore real copyB with DIFFERENT bytes -> hash no longer matches -> MUST CANCEL
        copy_b.unlink()
        copy_b.write_bytes(b"different-content-now")
        ret_diff, targets_diff = self._mock_js_action({
            "action": "remove_card",
            "model_type": "lora",
            "search_term": term_a,
        })
        self.assertIn("no_duplicate_survivor", ret_diff)
        self.assertEqual(targets_diff, [])

    def test_c1_category_organizer_never_overwrites_existing_destination(self):
        from ch_lib import civitai, model

        root = Path(model.folders["lora"])
        tag = next(iter(k for k in sorted(civitai.MODEL_CATEGORIES) if k not in str(root) and "/" not in k))
        src = self._write_model_with_info(root, "example.pt", b"alpha-bytes", 601)
        dst = self._write_model_with_info(root, f"{tag}/example.pt", b"beta-different-bytes", 602)

        with patch.object(civitai, "civitai_get", return_value={"tags": [tag]}), \
             patch.object(os, "rename") as mock_rename:
            returned = civitai.move_model_to_subfolder(str(src), {"modelId": 601})

        self.assertFalse(mock_rename.called)
        self.assertEqual(returned, str(src))
        self.assertEqual(src.read_bytes(), b"alpha-bytes")
        self.assertEqual(dst.read_bytes(), b"beta-different-bytes")

        # When destination does NOT exist, move succeeds cleanly
        dst.unlink()
        with patch.object(civitai, "civitai_get", return_value={"tags": [tag]}):
            moved = civitai.move_model_to_subfolder(str(src), {"modelId": 601})
        self.assertEqual(moved, str(dst))
        self.assertTrue(dst.is_file())
        self.assertEqual(dst.read_bytes(), b"alpha-bytes")
        self.assertFalse(src.exists())


class TestAuditC2HashCacheAndDuplicates(CivitaiHelperBaseTest):
    """C2: Isolated hash cache keys, exact size/mtime_ns validation, model_type, real recompute."""

    def test_c2_no_false_duplicates_across_same_older_newer_mtimes(self):
        from modules import model_dirs, shared
        from ch_lib import duplicate_check, model, util

        root = Path(model.folders["lora"])
        other = self.tmp / "B" / "loras"
        other.mkdir(parents=True)
        shared.opts.data["extra_lora_dirs"] = str(other)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        for label, b_mtime in (("same", 1700000000), ("older", 1650000000), ("newer", 1750000000)):
            a = self._write_model_with_info(root, f"group/{label}.pt", f"content-A-{label}".encode(), 10, 1700000000)
            b = self._write_model_with_info(other, f"group/{label}.pt", f"content-B-{label}".encode(), 20, b_mtime)
            self.assertNotEqual(util.get_name(str(a), "lora"), util.get_name(str(b), "lora"))

            data_map = list(duplicate_check.gather_model_data(["lora"], cached_hash=False))[-1]
            records = [r for r in data_map["lora"] if r["model_name"] == label]
            dups = duplicate_check.check_for_dups({"lora": records})["lora"]
            self.assertEqual(dups, {}, f"False duplicate detected for mtime={label}")

    def test_c2_cache_validates_exact_size_precise_mtime_and_hash_mode(self):
        from ch_lib import model, util

        f = Path(model.folders["lora"]) / "precision.safetensors"
        p1 = _make_safetensors_bytes({"ver": "1"}, payload=b"0123456789abcdef")
        f.write_bytes(p1)
        os.utime(f, ns=(1700000000_000_000_000, 1700000000_000_000_000))

        h_full_1 = list(util.gen_file_sha256(str(f), model_type="lora", use_addnet_hash=False))[-1]
        h_add_1 = list(util.gen_file_sha256(str(f), model_type="lora", use_addnet_hash=True))[-1]
        self.assertEqual(h_full_1, _sha256_bytes(p1))
        self.assertEqual(h_add_1, _sha256_bytes(b"0123456789abcdef"))
        self.assertNotEqual(h_full_1, h_add_1)
        self.assertNotEqual(
            util.get_name(str(f), "lora", use_addnet_hash=False),
            util.get_name(str(f), "lora", use_addnet_hash=True),
        )

        # Unmodified file MUST hit diskcache.Cache cleanly without recalculating
        with patch.object(util, "calculate_sha256", side_effect=AssertionError("expected cache hit")):
            self.assertEqual(
                list(util.gen_file_sha256(str(f), model_type="lora", use_addnet_hash=False))[-1],
                h_full_1,
            )
            self.assertEqual(
                list(util.gen_file_sha256(str(f), model_type="lora", use_addnet_hash=True))[-1],
                h_add_1,
            )

        # Older mtime with different content MUST invalidate cache (not blindly accept older mtime)
        p2 = _make_safetensors_bytes({"ver": "2"}, payload=b"fedcba9876543210")
        f.write_bytes(p2)
        os.utime(f, ns=(1650000000_000_000_000, 1650000000_000_000_000))
        h_full_2 = list(util.gen_file_sha256(str(f), model_type="lora", use_addnet_hash=False))[-1]
        self.assertEqual(h_full_2, _sha256_bytes(p2))

        # Different size with SAME mtime MUST invalidate cache
        p3 = p2 + b"EXTRA_BYTES"
        f.write_bytes(p3)
        os.utime(f, ns=(1650000000_000_000_000, 1650000000_000_000_000))
        h_full_3 = list(util.gen_file_sha256(str(f), model_type="lora", use_addnet_hash=False))[-1]
        self.assertEqual(h_full_3, _sha256_bytes(p3))

        # Precise nanosecond mtime change with same size MUST invalidate cache
        p4 = p2 + b"OTHER_BYTES"
        self.assertEqual(len(p4), len(p3))
        f.write_bytes(p4)
        os.utime(f, ns=(1650000000_000_001_000, 1650000000_000_001_000))
        h_full_4 = list(util.gen_file_sha256(str(f), model_type="lora", use_addnet_hash=False))[-1]
        self.assertEqual(h_full_4, _sha256_bytes(p4))

    def test_c2_scan_single_model_passes_model_type_and_recalc_ignores_poisoned_cache(self):
        from modules import cache, model_dirs, shared
        from ch_lib import civitai, duplicate_check, model, model_action_civitai as ac, util

        root = Path(model.folders["lora"])
        external = self.tmp / "ext_lora"
        external.mkdir()
        shared.opts.data["extra_lora_dirs"] = str(external)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        first = root / "twins.pt"
        second = external / "twins.pt"
        first.write_bytes(b"twin-file-0")
        second.write_bytes(b"twin-file-1")
        os.utime(first, (1710000000, 1710000000))
        os.utime(second, (1710000000, 1710000000))

        seen_model_types = []
        orig_gen = util.gen_file_sha256

        def spy_gen(filename, model_type="lora", use_addnet_hash=False, use_cache=True):
            seen_model_types.append(model_type)
            yield from orig_gen(filename, model_type=model_type, use_addnet_hash=use_addnet_hash, use_cache=use_cache)

        queried_hashes = []
        with patch.object(util, "gen_file_sha256", side_effect=spy_gen), \
             patch.object(civitai, "get_model_info_by_hash", side_effect=lambda h: queried_hashes.append(h) or {}), \
             patch.object(model, "process_model_info"):
            self.assertTrue(list(ac.scan_single_model(str(first), "ckp", False, False, 0))[-1])
            self.assertTrue(list(ac.scan_single_model(str(second), "lora", False, False, 0))[-1])

        self.assertEqual(seen_model_types, ["ckp", "lora"])
        self.assertEqual(queried_hashes, [_sha256_file(first), _sha256_file(second)])

        # Poison the isolated cache entry for `second` with matching size & mtime_ns
        st = os.stat(second)
        key = util.get_name(str(second), "lora", use_addnet_hash=False)
        cache.cache("hashes")[key] = {
            "path": util.canonical_file_path(str(second)),
            "mode": "sha256",
            "size": st.st_size,
            "mtime": st.st_mtime,
            "mtime_ns": st.st_mtime_ns,
            "sha256": "dead" * 16,
        }
        # cached_hash=False MUST bypass BOTH metadata hash and poisoned cache -> true disk recompute
        recalc = list(duplicate_check.get_hash(str(second), {"hashes": {"SHA256": "0" * 64}}, "lora", cached_hash=False))[-1]
        self.assertEqual(recalc.lower(), _sha256_file(second))

    def test_c2_no_hashing_yields_none_zero_false_duplicates_and_refuses_dup_delete(self):
        from modules import model_dirs, shared
        from ch_lib import duplicate_check

        root_a = self.tmp / "driveA" / "loras"
        root_b = self.tmp / "driveB" / "loras"
        root_a.mkdir(parents=True)
        root_b.mkdir(parents=True)
        shared.opts.data["extra_lora_dirs"] = f"{root_a}\n{root_b}"
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        one = self._write_model_with_info(root_a, "apple.pt", b"apple-distinct-1", 701)
        two = self._write_model_with_info(root_b, "orange.pt", b"orange-distinct-2", 702)
        same_a = self._write_model_with_info(root_a, "twinA.pt", b"twin-bytes", 703)
        same_b = self._write_model_with_info(root_b, "twinB.pt", b"twin-bytes", 704)

        with patch.object(shared.cmd_opts, "no_hashing", True):
            # get_hash MUST yield None (never coerce to "")
            h_one = list(duplicate_check.get_hash(str(one), {}, "lora", cached_hash=False))[-1]
            self.assertIsNone(h_one)

            # gather_model_data + check_for_dups MUST exclude unverified None hashes -> zero groups
            gathered = list(duplicate_check.gather_model_data(["lora"], cached_hash=False))[-1]
            self.assertEqual(len(gathered["lora"]), 4)
            self.assertTrue(all(e["hash"] is None for e in gathered["lora"]))
            self.assertEqual(duplicate_check.check_for_dups(gathered)["lora"], {})
            self.assertEqual(duplicate_check.count_unverified_models(gathered)["lora"], 4)

            # scan_for_dups HTML MUST emit 0 duplicate cards and report 4 unverified files
            html_out = duplicate_check.scan_for_dups(["lora"], cached_hash=False, progress=lambda *a, **kw: None)
            self.assertEqual(html_out.count("remove_dup_card("), 0)
            self.assertIn("Could not verify 4 lora file(s)", html_out)

            # Even with a valid pre-computed duplicate search_term, duplicate deletion MUST be refused under --no-hashing
            dup_term = duplicate_check.make_search_term(
                "lora",
                str(same_a),
                _sha256_file(same_a),
                model_folder=str(root_a),
                duplicate_mode=True,
            )
            ret, targets = self._mock_js_action({
                "action": "remove_card",
                "model_type": "lora",
                "search_term": dup_term,
                "duplicate_delete": True,
            })
            self.assertIn("hashing_disabled", ret)
            self.assertEqual(targets, [])

        self.assertTrue(one.is_file() and two.is_file() and same_a.is_file() and same_b.is_file())


class TestAuditC3StartupLoopsUnresponsiveAndSft(CivitaiHelperBaseTest):
    """C3: Non-blocking UI build, symlink cycle detection, unresponsive root handling, .sft support."""

    def test_c3_ui_build_is_non_blocking_and_reuses_in_memory_core_catalog(self):
        import gradio as gr
        from modules import model_dirs, sd_models, shared
        from ch_lib import civitai, sections

        extra = self.tmp / "slow_volume" / "sub"
        extra.mkdir(parents=True)
        (extra / "slow.safetensors").write_bytes(b"slow-ckpt")
        shared.opts.data["extra_ckpt_dirs"] = str(extra.parent)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        orig_scandir = os.scandir
        slow_calls = []

        def slow_scandir(path):
            if str(path) == str(extra):
                slow_calls.append(threading.current_thread().name)
                time.sleep(0.5)
            return orig_scandir(path)

        with patch.object(os, "scandir", side_effect=slow_scandir):
            t0 = time.monotonic()
            with gr.Blocks(analytics_enabled=False):
                sections.get_model_info_by_url_section()
            elapsed = time.monotonic() - t0

        self.assertEqual(slow_calls, [])
        self.assertLess(elapsed, 0.3)

        # In-memory core catalog reuse produces choices with ZERO scandir calls
        mem_file = self.tmp / "models" / "Stable-diffusion" / "inmem.safetensors"
        mem_file.write_bytes(b"inmem")
        fake_ckpt = types.SimpleNamespace(filename=str(mem_file), _realpath=os.path.realpath(mem_file))
        sd_models.checkpoints_list["inmem.safetensors"] = fake_ckpt
        with patch.object(os, "scandir", side_effect=AssertionError("must not call scandir during UI build")):
            initial = civitai.get_initial_model_selector_choices("ckp")
        self.assertEqual(len(initial), 1)
        self.assertEqual(initial[0][0], "inmem.safetensors")
        self.assertTrue(initial[0][1].startswith("chid:"))

        # Verify lazy_load_model_names populates on first focus and is a no-op once loaded
        with gr.Blocks(analytics_enabled=False) as demo:
            sections.get_model_info_by_url_section()
        lazy_fn = next(
            b.fn for b in demo.fns.values() if getattr(b.fn, "__name__", "") == "lazy_load_model_names"
        )
        drop_upd, loaded_flag = lazy_fn("ckp", False, None, False)
        self.assertTrue(loaded_flag)
        self.assertIn("slow.safetensors", [c[0] for c in drop_upd.choices])
        with patch.object(os, "scandir", side_effect=AssertionError("must not rescan once loaded")):
            noop_upd, still_loaded = lazy_fn("ckp", False, None, True)
        self.assertTrue(still_loaded)
        self.assertIsInstance(noop_upd, dict)

    def test_c3_symlink_cycles_bounded_by_dev_ino(self):
        from modules import model_dirs, shared
        from ch_lib import civitai

        extra = self.tmp / "cycle_root" / "sub"
        dir_a = extra / "a"
        dir_b = extra / "b"
        dir_a.mkdir(parents=True)
        dir_b.mkdir(parents=True)
        (extra / "ok.safetensors").write_bytes(b"ok")
        (dir_a / "m1.safetensors").write_bytes(b"m1")
        (dir_b / "m2.safetensors").write_bytes(b"m2")

        # Self cycle, parent cycle, and mutual cycle
        (extra / "self_alias").symlink_to(extra, target_is_directory=True)
        (extra / "up_alias").symlink_to(extra.parent, target_is_directory=True)
        (dir_a / "to_b").symlink_to(dir_b, target_is_directory=True)
        (dir_b / "to_a").symlink_to(dir_a, target_is_directory=True)

        shared.opts.data["extra_ckpt_dirs"] = str(extra.parent)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        orig_scandir = os.scandir
        visits = []

        def counting_scandir(path):
            if str(path).startswith(str(extra)):
                visits.append(str(path))
                if len(visits) >= 10:
                    raise OSError("symlink cycle escaped bound")
            return orig_scandir(path)

        with patch.object(os, "scandir", side_effect=counting_scandir):
            names = civitai.get_model_names_by_input("ckp", False)

        # Exactly 3 real directories under `extra`: extra, extra/a, extra/b
        self.assertEqual(len(visits), 3)
        self.assertEqual(set(names), {"ok.safetensors", "m1.safetensors", "m2.safetensors"})

        # Verify util.get_subfolders and non-reForge walk_dir_safe fallback also bound cycles cleanly
        from ch_lib import util
        subfolders = util.get_subfolders(str(extra.parent))
        self.assertGreaterEqual(len(subfolders), 3)

        visits_fallback = []

        def counting_scandir_fb(path):
            if str(path).startswith(str(extra)):
                visits_fallback.append(str(path))
                if len(visits_fallback) >= 10:
                    raise OSError("fallback symlink cycle escaped bound")
            return orig_scandir(path)

        with patch.object(util, "_get_catalog_scan_module", return_value=None), \
             patch.object(os, "scandir", side_effect=counting_scandir_fb):
            fb_names = civitai.get_model_names_by_input("ckp", False)
        self.assertEqual(len(visits_fallback), 3)
        self.assertEqual(set(fb_names), {"ok.safetensors", "m1.safetensors", "m2.safetensors"})

    def test_c3_unresponsive_root_after_root_probe_handled_gracefully(self):
        from modules import model_dirs, shared
        from ch_lib import model

        primary = Path(model.folders["ckp"])
        healthy_file = primary / "healthy.safetensors"
        healthy_file.write_bytes(b"healthy")

        # Subcase A: extra root passes root probe, then subdir raises EIO
        err_root = self.tmp / "eio_root"
        err_sub = err_root / "bad_sub"
        err_sub.mkdir(parents=True)
        (err_root / "top_ok.safetensors").write_bytes(b"top")

        shared.opts.data["extra_ckpt_dirs"] = str(err_root)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        orig_scandir = os.scandir

        def eio_scandir(path):
            if str(path) == str(err_sub):
                raise OSError(errno.EIO, "Simulated storage disconnect")
            return orig_scandir(path)

        with patch.object(os, "scandir", side_effect=eio_scandir):
            entries = model.build_catalog("ckp")
        found_paths = {e.path for e in entries}
        self.assertIn(str(healthy_file), found_paths)
        self.assertIn(str(err_root / "top_ok.safetensors"), found_paths)

        # Subcase B: extra root passes root probe, then subdir HANGS indefinitely
        hang_root = self.tmp / "hang_root"
        hang_sub = hang_root / "stuck_sub"
        hang_sub.mkdir(parents=True)
        shared.opts.data["extra_ckpt_dirs"] = str(hang_root)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        release_hang = threading.Event()
        entered_hang = threading.Event()

        def hanging_scandir(path):
            if str(path) == str(hang_sub):
                entered_hang.set()
                release_hang.wait(timeout=5.0)
                return orig_scandir(path)
            return orig_scandir(path)

        try:
            with patch.object(os, "scandir", side_effect=hanging_scandir):
                t0 = time.monotonic()
                entries_b = model.build_catalog("ckp", stall_timeout=0.15)
                elapsed = time.monotonic() - t0
        finally:
            release_hang.set()

        self.assertTrue(entered_hang.is_set())
        self.assertLess(elapsed, 2.0)
        self.assertEqual({e.path for e in entries_b}, {str(healthy_file)})

    def test_c3_sft_extension_supported_everywhere(self):
        from ch_lib import civitai, model

        self.assertIn(".sft", model.EXTS)
        sft_file = Path(model.folders["lora"]) / "test.sft"
        sft_file.write_bytes(_make_safetensors_bytes(payload=b"sft-data-0123456"))

        names = civitai.get_model_names_by_input("lora", False)
        self.assertIn("test.sft", names)
        self.assertEqual(model.get_model_path_by_type_and_name("lora", "test.sft"), str(sft_file))

    def test_c3_partial_in_memory_preload_still_scans_on_first_focus_and_finds_sft(self):
        import gradio as gr
        from modules import model_dirs, sd_models, shared
        from ch_lib import sections

        base = Path(self.models_dir / "Stable-diffusion")
        extra = self.tmp / "second" / "extra"
        extra.mkdir(parents=True)
        mem_ckpt = base / "mem.safetensors"
        mem_ckpt.write_bytes(b"mem-ckpt")
        extra_sft = extra / "new.sft"
        extra_sft.write_bytes(b"extra-sft")

        shared.opts.data["extra_ckpt_dirs"] = str(extra)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)
        sd_models.checkpoints_list.clear()
        sd_models.checkpoints_list[mem_ckpt.name] = types.SimpleNamespace(
            filename=str(mem_ckpt),
            _realpath=str(mem_ckpt),
        )

        # UI build must not scan disk AND must keep model_list_loaded=False despite partial preload
        with patch.object(os, "scandir", side_effect=AssertionError("must not call scandir during UI build")):
            with gr.Blocks(analytics_enabled=False) as demo:
                sections.get_model_info_by_url_section()

        focus_binding = next(
            b for b in demo.fns.values() if getattr(b.fn, "__name__", "") == "lazy_load_model_names"
        )
        initial_choices = focus_binding.inputs[-2].choices
        initial_loaded = focus_binding.inputs[-1].value
        self.assertEqual([c[0] for c in initial_choices], ["mem.safetensors"])
        self.assertFalse(initial_loaded)

        # First focus completes full catalog scan and discovers new.sft without Refresh
        upd, loaded_after = focus_binding.fn("ckp", False, None, initial_loaded)
        self.assertTrue(loaded_after)
        self.assertEqual({c[0] for c in upd.choices}, {"mem.safetensors", "new.sft"})

        # Second focus is a no-op once full scan completed
        with patch.object(os, "scandir", side_effect=AssertionError("must not rescan once loaded")):
            upd2, loaded_after2 = focus_binding.fn("ckp", False, None, loaded_after)
        self.assertTrue(loaded_after2)
        self.assertIsInstance(upd2, dict)

    def test_c3_post_scan_realpath_and_sidecar_isfile_isolated_inside_timeout_worker(self):
        from modules import catalog_scan, model_dirs, shared
        from ch_lib import civitai

        base = Path(self.models_dir / "Stable-diffusion")
        extra = self.tmp / "slow_post_scan"
        extra.mkdir(parents=True)
        healthy = base / "healthy.safetensors"
        healthy.write_bytes(b"healthy")
        slow_sft = extra / "slow.sft"
        slow_sft.write_bytes(b"slow-sft")

        shared.opts.data["extra_ckpt_dirs"] = str(extra)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)
        catalog_scan.reset_all_state()

        # 1) Unfiltered scan MUST skip sidecar .civitai.info isfile checks completely
        orig_isfile = os.path.isfile
        sidecar_target = str(slow_sft.with_suffix(".civitai.info"))
        sidecar_visits = []

        def spy_isfile(p):
            if str(p) == sidecar_target:
                sidecar_visits.append(threading.current_thread().name)
            return orig_isfile(p)

        with patch.object(os.path, "isfile", side_effect=spy_isfile):
            entries = civitai._filter_catalog_entries("ckp", {}, stall_timeout=0.08)
        self.assertEqual(sidecar_visits, [])
        self.assertEqual({e.path for e in entries}, {str(healthy), str(slow_sft)})

        # 2) Slow realpath on slow.sft runs strictly off MainThread and is bounded by stall_timeout
        extra_rp = self.tmp / "slow_post_scan_rp"
        extra_rp.mkdir(parents=True)
        slow_rp_sft = extra_rp / "slow_rp.sft"
        slow_rp_sft.write_bytes(b"slow-rp-sft")
        shared.opts.data["extra_ckpt_dirs"] = str(extra_rp)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)
        catalog_scan.reset_all_state()

        orig_realpath = os.path.realpath
        rp_threads = []
        rp_release = threading.Event()

        def slow_realpath(p, *a, **kw):
            if str(p) == str(slow_rp_sft):
                rp_threads.append(threading.current_thread().name)
                if threading.current_thread() is threading.main_thread():
                    raise AssertionError("realpath must not run on MainThread")
                rp_release.wait(timeout=2.0)
            return orig_realpath(p, *a, **kw)

        try:
            with patch.object(os.path, "realpath", side_effect=slow_realpath):
                t0 = time.monotonic()
                entries_rp = civitai._filter_catalog_entries("ckp", {}, stall_timeout=0.06)
                elapsed_rp = time.monotonic() - t0
        finally:
            rp_release.set()

        self.assertTrue(rp_threads)
        self.assertNotIn("MainThread", rp_threads)
        self.assertLess(elapsed_rp, 0.8)
        self.assertEqual({e.path for e in entries_rp}, {str(healthy)})

        # 3) Filtered scan (empty_info_only=True) runs sidecar isfile strictly off MainThread and bounds hangs
        extra_isfile = self.tmp / "slow_post_scan_isfile"
        extra_isfile.mkdir(parents=True)
        slow_isfile_sft = extra_isfile / "slow_isfile.sft"
        slow_isfile_sft.write_bytes(b"slow-isfile-sft")
        slow_isfile_sidecar = str(slow_isfile_sft.with_suffix(".civitai.info"))
        shared.opts.data["extra_ckpt_dirs"] = str(extra_isfile)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)
        catalog_scan.reset_all_state()

        isfile_threads = []
        isfile_release = threading.Event()

        def slow_isfile(p):
            if str(p) == slow_isfile_sidecar:
                isfile_threads.append(threading.current_thread().name)
                if threading.current_thread() is threading.main_thread():
                    raise AssertionError("sidecar isfile must not run on MainThread")
                isfile_release.wait(timeout=2.0)
            return orig_isfile(p)

        try:
            with patch.object(os.path, "isfile", side_effect=slow_isfile):
                t0 = time.monotonic()
                entries_filt = civitai._filter_catalog_entries(
                    "ckp",
                    {"empty_info_only": True},
                    stall_timeout=0.06,
                )
                elapsed_filt = time.monotonic() - t0
        finally:
            isfile_release.set()

        self.assertTrue(isfile_threads)
        self.assertNotIn("MainThread", isfile_threads)
        self.assertLess(elapsed_filt, 0.8)
        self.assertEqual({e.path for e in entries_filt}, {str(healthy)})


class TestAuditC4BrowserFixes(CivitaiHelperBaseTest):
    """C4: Gradio 6 4-output validation on error, cursor reset on new search, URL encoding."""

    def _build_browser(self):
        from browser import browser as br
        demo = br.civitai_search()
        bindings = [obj for obj in demo.fns.values() if getattr(obj.fn, "__name__", "") == "perform_search"]
        self.assertEqual(len(bindings), 3)
        fn = bindings[0].fn
        ns = dict(zip(fn.__code__.co_freevars, [c.cell_contents for c in fn.__closure__]))

        def invoke(state, action, query, tag="", base_models=None, types_arg=None):
            target = ns.get(f"ch_{action}_btn", object())
            return fn(
                state,
                query,
                tag,
                "AllTime",
                "Newest",
                base_models or [],
                types_arg or [],
                False,
                types.SimpleNamespace(target=target),
            )

        return demo, bindings[0], invoke

    def test_c4_error_or_none_response_always_returns_4_valid_gradio_outputs(self):
        from ch_lib import civitai

        demo, binding, invoke = self._build_browser()
        for bad_resp in (None, {}, {"error": "upstream down"}):
            with patch.object(civitai, "civitai_get", return_value=bad_resp):
                resp = invoke({"current_page": 0, "pages": []}, "search", "First")
            self.assertEqual(len(resp), len(binding.outputs))
            self.assertEqual(len(resp), 4)
            demo.validate_outputs(binding, resp)
            self.assertIsInstance(resp[0], dict)
            self.assertIn("current_page", resp[0])
            self.assertIn("pages", resp[0])

    def test_c4_new_search_resets_page_index_and_cursor_history(self):
        from ch_lib import civitai

        _demo, _binding, invoke = self._build_browser()
        seen_urls = []

        def serve(url):
            seen_urls.append(url)
            tag = "First" if "First" in url else "Second"
            nxt = None if "/next/" in url else f"https://example.invalid/next/{tag}"
            return {"items": [], "metadata": {"nextPage": nxt}}

        with patch.object(civitai, "civitai_get", side_effect=serve):
            state = invoke({"current_page": 0, "pages": []}, "search", "First")[0]
            state = invoke(state, "next", "First")[0]
            self.assertEqual(seen_urls[-1], "https://example.invalid/next/First")
            self.assertEqual(state["current_page"], 1)

            # New search MUST reset page index to 0 and clear First's cursors
            state = invoke(state, "search", "Second")[0]
            self.assertEqual(state["current_page"], 0)
            self.assertEqual(len(state["pages"]), 2)
            self.assertNotIn("First", " ".join(state["pages"]))

            # Next MUST follow Second's cursor, NOT First's!
            state = invoke(state, "next", "Second")[0]
            self.assertEqual(seen_urls[-1], "https://example.invalid/next/Second")
            self.assertEqual(state["current_page"], 1)

            # Prev goes back to page 0 of Second without duplicating pages
            state = invoke(state, "prev", "Second")[0]
            self.assertEqual(state["current_page"], 0)
            self.assertIn("query=Second", seen_urls[-1])
            self.assertEqual(len(state["pages"]), 2)

            # Out-of-bounds Prev returns 4 valid outputs without crashing
            oob = invoke(state, "prev", "Second")
            self.assertEqual(len(oob), 4)
            self.assertEqual(oob[0]["current_page"], 0)

    def test_c4_make_params_url_encodes_special_chars_and_repeated_keys(self):
        from browser import browser as br
        from ch_lib import civitai

        encoded = br.make_params({
            "query": "A&B + Moon",
            "period": "AllTime",
            "tag": "red #1",
            "types": ["LORA", "Checkpoint"],
            "baseModels": ["SDXL 1.0", "Flux.1 D"],
            "empty": "",
            "none_val": None,
        })
        self.assertNotIn("#", encoded)
        self.assertNotIn(" ", encoded)

        parsed = parse_qs(urlsplit(civitai.URLS["query"] + encoded).query)
        self.assertEqual(parsed["query"], ["A&B + Moon"])
        self.assertEqual(parsed["period"], ["AllTime"])
        self.assertEqual(parsed["tag"], ["red #1"])
        self.assertEqual(parsed["types"], ["LORA", "Checkpoint"])
        self.assertEqual(parsed["baseModels"], ["SDXL 1.0", "Flux.1 D"])
        self.assertNotIn("empty", parsed)
        self.assertNotIn("none_val", parsed)

    def test_c4_real_gradio6_session_state_pagination_network_errors_and_503_cap(self):
        import asyncio
        import requests
        from gradio.state_holder import SessionState
        from gradio.route_utils import prepare_event_data
        from gradio.data_classes import PredictBodyInternal
        from browser import browser as br
        from ch_lib import civitai, downloader

        demo = br.civitai_search()
        state = SessionState(demo)
        functions = [
            (i, v)
            for i, v in demo.fns.items()
            if getattr(v.fn, "__name__", "") == "perform_search"
        ]
        self.assertEqual(len(functions), 3)

        calls = []

        async def hit(btn_idx: int, term: str):
            fn_index, fn = functions[btn_idx]
            tid = fn.targets[0][0]
            args = [None, term, "", "AllTime", "Newest", [], [], False]
            body = PredictBodyInternal(data=args, trigger_id=tid, fn_index=fn_index, session_hash="local")
            event = prepare_event_data(state.blocks_config, body)
            res = await demo.process_api(fn_index, args, state=state, event_data=event, session_hash="local")
            return res, state[fn.inputs[0]._id]

        def fake_get(url):
            calls.append(url)
            key = "A" if ("query=A" in url or "/A" in url) else "B"
            return {
                "items": [],
                "metadata": {} if "/p2/" in url else {"nextPage": f"https://example.invalid/p2/{key}"},
            }

        async def scenario():
            # Real Gradio 6.33 SessionState: Search A -> Search B -> Next -> Prev -> Next
            with patch.object(civitai, "civitai_get", side_effect=fake_get):
                res_a, st_a = await hit(0, "A")
                self.assertEqual(len(res_a["data"]), 4)
                self.assertEqual(st_a["current_page"], 0)
                self.assertIn("query=A", calls[-1])

                res_b, st_b = await hit(0, "B")
                self.assertEqual(len(res_b["data"]), 4)
                self.assertEqual(st_b["current_page"], 0)
                self.assertIn("query=B", calls[-1])

                # Next MUST advance to page 1 of B even though Gradio replaced the button instance in SessionState
                res_next, st_next = await hit(2, "B")
                self.assertEqual(len(res_next["data"]), 4)
                self.assertEqual(st_next["current_page"], 1)
                self.assertEqual(calls[-1], "https://example.invalid/p2/B")

                # Prev MUST step back to page 0 of B
                res_prev, st_prev = await hit(1, "B")
                self.assertEqual(len(res_prev["data"]), 4)
                self.assertEqual(st_prev["current_page"], 0)
                self.assertIn("query=B", calls[-1])

                # Next again advances back to page 1 of B
                res_next2, st_next2 = await hit(2, "B")
                self.assertEqual(len(res_next2["data"]), 4)
                self.assertEqual(st_next2["current_page"], 1)
                self.assertEqual(calls[-1], "https://example.invalid/p2/B")

            # Timeout, ConnectionError, and generic RequestException MUST be caught and yield 4 valid outputs
            for exc in (
                requests.exceptions.Timeout("simulated timeout"),
                requests.exceptions.ConnectionError("simulated disconnect"),
                requests.exceptions.RequestException("simulated generic error"),
            ):
                with patch("requests.get", side_effect=exc):
                    res_err, st_err = await hit(0, "A")
                    self.assertEqual(len(res_err["data"]), 4)
                    self.assertEqual(st_err["current_page"], 0)

                # Also verify Browser itself catches exceptions if civitai_get raises directly
                with patch.object(civitai, "civitai_get", side_effect=exc):
                    res_err2, st_err2 = await hit(0, "A")
                    self.assertEqual(len(res_err2["data"]), 4)
                    self.assertEqual(st_err2["current_page"], 0)

            # Persistent 503 MUST cap retry attempts and total backoff sleep tightly for Browser
            fake_503 = types.SimpleNamespace(ok=False, reason="Service Unavailable", status_code=503)
            with patch("requests.get", return_value=fake_503) as mock_req, \
                 patch("ch_lib.downloader.time.sleep") as mock_sleep:
                res_503, st_503 = await hit(0, "A")
                self.assertEqual(len(res_503["data"]), 4)
                self.assertEqual(st_503["current_page"], 0)
                self.assertEqual(mock_req.call_count, downloader.BROWSER_MAX_RETRIES + 1)
                self.assertLessEqual(mock_req.call_count, 5)
                total_sleep = sum(c.args[0] for c in mock_sleep.call_args_list if c.args)
                self.assertLessEqual(total_sleep, downloader.BROWSER_MAX_BACKOFF_SECONDS)
                self.assertLess(total_sleep, 30)

        asyncio.run(scenario())


class TestAuditR3RemainingFindings(CivitaiHelperBaseTest):
    """Covers the 3 remaining Civitai Helper audit findings:
    1) Concurrent replacement TOCTOU race during duplicate deletion / destructive ops
    2) Storage timeout recovery on 1st Refresh (single root & multi-root)
    3) Duplicate survivor st_size pre-filter + group priority & JS/Python request_id correlation
    """

    def test_r3_toctou_concurrent_replacement_same_size_new_inode_cancels_deletion(self):
        from modules import model_dirs, shared
        from ch_lib import catalog, duplicate_check, js_action_civitai as js

        root_a = self.tmp / "driveA" / "loras"
        root_b = self.tmp / "driveB" / "loras"
        root_a.mkdir(parents=True)
        root_b.mkdir(parents=True)
        shared.opts.data["extra_lora_dirs"] = f"{root_a}\n{root_b}"
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        a = self._write_model_with_info(root_a, "local/item.pt", b"alpha", 801)
        b = self._write_model_with_info(root_b, "remote/item.pt", b"alpha", 802)
        orig_sha = _sha256_file(a)
        orig_ino = a.stat().st_ino

        term = duplicate_check.make_search_term("lora", str(a), orig_sha, model_folder=str(root_a), duplicate_mode=True)
        msg = json.dumps({
            "action": "remove_card",
            "model_type": "lora",
            "search_term": term,
            "model_path": str(a),
            "duplicate_delete": True,
        })

        # Subcase 1: Concurrent thread atomically replaces A with SAME-SIZE different-inode file while B is being read
        read_b = threading.Event()
        synced = threading.Event()
        real_compute = catalog._compute_file_hash

        def racing_compute(path, *args, **kwargs):
            if Path(path) == b and not read_b.is_set():
                read_b.set()
                if not synced.wait(4.0):
                    raise RuntimeError("sync thread timeout")
            return real_compute(path, *args, **kwargs)

        def sync_client():
            if read_b.wait(4.0):
                tmp_in = root_a / "incoming.tmp"
                tmp_in.write_bytes(b"bravo")  # exact same 5-byte length, brand-new inode
                tmp_in.replace(a)
            synced.set()

        t = threading.Thread(target=sync_client)
        t.start()
        try:
            with patch.object(catalog, "_compute_file_hash", side_effect=racing_compute), \
                 patch.object(js.os, "remove") as rm, \
                 patch.object(js.os, "rename") as mv, \
                 patch.object(js.util, "info"), \
                 patch.object(js.util, "error"):
                reply = js.remove_model_by_path(msg)
        finally:
            read_b.set()
            t.join(5.0)

        self.assertFalse(t.is_alive())
        self.assertIn("Cancelled (identity_changed)", reply)
        self.assertEqual(rm.call_args_list, [])
        self.assertFalse(mv.called)
        self.assertNotEqual(a.stat().st_ino, orig_ino)
        self.assertEqual(a.read_bytes(), b"bravo")
        self.assertEqual(b.read_bytes(), b"alpha")

        # Subcase 2: Different-size replacement during survivor B read also cancels cleanly
        a.write_bytes(b"alpha")
        term2 = duplicate_check.make_search_term("lora", str(a), _sha256_file(a), model_folder=str(root_a), duplicate_mode=True)
        msg2 = json.dumps({
            "action": "remove_card",
            "model_type": "lora",
            "search_term": term2,
            "model_path": str(a),
            "duplicate_delete": True,
        })

        def replace_diff_size(path, *args, **kwargs):
            if Path(path) == b:
                tmp_in = root_a / "incoming2.tmp"
                tmp_in.write_bytes(b"newly synced different length payload")
                tmp_in.replace(a)
            return real_compute(path, *args, **kwargs)

        with patch.object(catalog, "_compute_file_hash", side_effect=replace_diff_size), \
             patch.object(js.os, "remove") as rm2, \
             patch.object(js.os, "rename") as mv2, \
             patch.object(js.util, "info"), \
             patch.object(js.util, "error"):
            reply2 = js.remove_model_by_path(msg2)

        self.assertIn("Cancelled (identity_changed)", reply2)
        self.assertEqual(rm2.call_args_list, [])
        self.assertFalse(mv2.called)

        # Subcase 3: Concurrent replacement also cancels rename_card before os.rename
        a.write_bytes(b"alpha")
        term3 = duplicate_check.make_search_term("lora", str(a), _sha256_file(a), model_folder=str(root_a))
        rename_msg = json.dumps({
            "action": "rename_card",
            "model_type": "lora",
            "search_term": term3,
            "model_path": str(a),
            "new_name": "renamed_item",
        })
        orig_get_files = js.model.get_model_files_from_model_path

        def replace_before_rename(model_path):
            files = orig_get_files(model_path)
            tmp_in = root_a / "incoming3.tmp"
            tmp_in.write_bytes(b"delta")
            tmp_in.replace(a)
            return files

        with patch.object(js.model, "get_model_files_from_model_path", side_effect=replace_before_rename), \
             patch.object(js.os, "rename") as mv3, \
             patch.object(js.util, "info"), \
             patch.object(js.util, "error"):
            reply3 = js.rename_model_by_path(rename_msg)

        self.assertIn("Cancelled (identity_changed)", reply3)
        self.assertFalse(mv3.called)

    def test_r3_storage_timeout_recovery_single_and_multi_root_first_refresh(self):
        import gradio as gr
        from modules import catalog_scan, model_dirs, shared
        from ch_lib import civitai, model, sections

        base = Path(self.models_dir / "Stable-diffusion")
        single_file = base / "a.safetensors"
        single_file.write_bytes(b"ckpt-single")

        with gr.Blocks(analytics_enabled=False) as demo:
            sections.get_model_info_by_url_section()
        refresh_fn = next(
            b.fn for b in demo.fns.values() if getattr(b.fn, "__name__", "") == "get_model_names_by_input"
        )

        # Case 1: Single default root hits stall timeout, then recovers on the VERY FIRST Refresh
        shared.opts.data.update(extra_ckpt_dirs="", dit_checkpoints=False)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)
        catalog_scan.reset_all_state()
        self.assertEqual([c[0] for c in refresh_fn("ckp", False).choices], ["a.safetensors"])

        gate = threading.Event()
        entered = threading.Event()
        orig_realpath = os.path.realpath

        def stalled_single(path, *args, **kwargs):
            if str(path) == str(single_file):
                entered.set()
                gate.wait(timeout=3.0)
            return orig_realpath(path, *args, **kwargs)

        try:
            with patch.object(os.path, "realpath", side_effect=stalled_single):
                timed_out = civitai._filter_catalog_entries("ckp", {}, stall_timeout=0.07)
                self.assertEqual(timed_out, [])
                self.assertTrue(entered.wait(1.0))
                # While worker is STILL stalled in OS I/O, Refresh stays bounded/empty and preserves timeout barrier
                still_blocked = [c[0] for c in refresh_fn("ckp", False).choices]
                self.assertEqual(still_blocked, [])
                self.assertIsNotNone(catalog_scan.find_blocked_origin_for_path(str(single_file)))
        finally:
            gate.set()

        # Wait briefly for the stalled worker thread to exit and clear _STALLED_ORIGINS
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            health = [h for h in catalog_scan.get_origin_health("ch_ckp") if h.origin == str(base)]
            if health and not health[0].in_flight:
                break
            time.sleep(0.02)

        # VERY FIRST Refresh MUST recover single default root without resetting catalog_scan state
        first_refresh_names = [c[0] for c in refresh_fn("ckp", False).choices]
        self.assertEqual(first_refresh_names, ["a.safetensors"])
        health_after = [h for h in catalog_scan.get_origin_health("ch_ckp") if h.origin == str(base)]
        self.assertTrue(health_after and health_after[0].status == "ok")

        # Case 2: Two roots (healthy default + stalled extra) -> extra recovers on the VERY FIRST Refresh
        extra = self.tmp / "second" / "extra"
        extra.mkdir(parents=True)
        extra_sft = extra / "new.sft"
        extra_sft.write_bytes(b"ckpt-extra")
        shared.opts.data["extra_ckpt_dirs"] = str(extra)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)
        catalog_scan.reset_all_state()

        done_multi = threading.Event()

        def stalled_extra(path, *args, **kwargs):
            if str(path) == str(extra_sft):
                time.sleep(0.22)
                done_multi.set()
            return orig_realpath(path, *args, **kwargs)

        with patch.object(os.path, "realpath", side_effect=stalled_extra):
            res_stall = civitai._filter_catalog_entries("ckp", {}, stall_timeout=0.06)
            self.assertEqual([e.filename for e in res_stall], ["a.safetensors"])
            self.assertTrue(done_multi.wait(1.5))

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            h_ext = [h for h in catalog_scan.get_origin_health("ch_ckp") if h.origin == str(extra)]
            if h_ext and not h_ext[0].in_flight:
                break
            time.sleep(0.02)

        first_multi = [c[0] for c in refresh_fn("ckp", False).choices]
        self.assertEqual(set(first_multi), {"a.safetensors", "new.sft"})
        h_ext_ok = [h for h in catalog_scan.get_origin_health("ch_ckp") if h.origin == str(extra)]
        self.assertTrue(h_ext_ok and h_ext_ok[0].status == "ok")

        # Case 3: Single extra root (default folders nonexistent) recovers on 1st Refresh AND stays bounded if still stalled
        with patch.dict(model.folders, {"ckp": str(self.tmp / "unused")}), \
             patch.object(model, "MODELS_PATH", str(self.tmp / "missing-defaults")):
            model_dirs.invalidate_probe_cache(clear_scan_state=True)
            catalog_scan.reset_all_state()

            done_only = threading.Event()

            def stalled_only(path, *args, **kwargs):
                if str(path) == str(extra_sft):
                    time.sleep(0.22)
                    done_only.set()
                return orig_realpath(path, *args, **kwargs)

            with patch.object(os.path, "realpath", side_effect=stalled_only):
                res_only = civitai._filter_catalog_entries("ckp", {}, stall_timeout=0.06)
                self.assertEqual(res_only, [])
                self.assertTrue(done_only.wait(1.5))

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                h_only = [h for h in catalog_scan.get_origin_health("ch_ckp") if h.origin == str(extra)]
                if h_only and not h_only[0].in_flight:
                    break
                time.sleep(0.02)

            # If storage is STILL stalled during retry, bounded timeout protection still holds
            retry_gate = threading.Event()

            def still_stalled(path, *args, **kwargs):
                if str(path) == str(extra_sft):
                    retry_gate.wait(timeout=3.0)
                return orig_realpath(path, *args, **kwargs)

            try:
                with patch.object(os.path, "realpath", side_effect=still_stalled):
                    t0 = time.monotonic()
                    res_retry_stall = civitai._filter_catalog_entries("ckp", {}, stall_timeout=0.06)
                    elapsed_retry = time.monotonic() - t0
                    self.assertEqual(res_retry_stall, [])
                    self.assertLess(elapsed_retry, 0.8)
                    self.assertIsNotNone(catalog_scan.find_blocked_origin_for_path(str(extra_sft)))
            finally:
                retry_gate.set()

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                h_only = [h for h in catalog_scan.get_origin_health("ch_ckp") if h.origin == str(extra)]
                if h_only and not h_only[0].in_flight:
                    break
                time.sleep(0.02)

            # Now recovered: VERY FIRST Refresh restores new.sft
            first_only = [c[0] for c in refresh_fn("ckp", False).choices]
            self.assertEqual(first_only, ["new.sft"])

    def test_r3_duplicate_survivor_size_prefilter_and_group_priority(self):
        from modules import model_dirs, shared
        from ch_lib import catalog, duplicate_check, js_action_civitai as js

        root_a = self.tmp / "driveA" / "loras"
        root_b = self.tmp / "driveB" / "loras"
        root_a.mkdir(parents=True)
        root_b.mkdir(parents=True)
        shared.opts.data["extra_lora_dirs"] = f"{root_a}\n{root_b}"
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        # 16 irrelevant models of different byte lengths
        for n in range(16):
            self._write_model_with_info(root_a, f"prefix/{n:03d}.pt", b"irrelevant" + bytes([n]) * (n + 2), 900 + n)
        # 2 unrelated models with the EXACT SAME 4-byte length as the duplicate pair, sorting alphabetically before uniqueB
        self._write_model_with_info(root_a, "aaa_same_len_1.pt", b"diff", 950)
        self._write_model_with_info(root_a, "aaa_same_len_2.pt", b"nope", 951)

        x = self._write_model_with_info(root_a, "uniqueA.pt", b"copy", 960)
        y = self._write_model_with_info(root_b, "uniqueB.pt", b"copy", 961)
        old_sha = _sha256_file(x)

        term = duplicate_check.make_search_term("lora", str(x), old_sha, model_folder=str(root_a), duplicate_mode=True)
        msg = json.dumps({
            "action": "remove_card",
            "model_type": "lora",
            "search_term": term,
            "model_path": str(x),
            "duplicate_delete": True,
        })

        reads = []
        real_compute = catalog._compute_file_hash

        def spy_compute(path, *args, **kwargs):
            reads.append((Path(path).name, Path(path).stat().st_size))
            return real_compute(path, *args, **kwargs)

        with patch.object(catalog, "_compute_file_hash", side_effect=spy_compute), \
             patch.object(js.os, "remove") as rm, \
             patch.object(js.os, "rename") as mv, \
             patch.object(js.util, "info"), \
             patch.object(js.util, "error"):
            reply = js.remove_model_by_path(msg)

        self.assertEqual(reply, "Done")
        self.assertFalse(mv.called)
        self.assertIn(x, [Path(c.args[0]) for c in rm.call_args_list])
        # ZERO hash reads on differently sized files; duplicate peer y prioritized ahead of same-size unrelated files!
        self.assertEqual([f for f, sz in reads if sz != 4], [])
        self.assertEqual(reads, [("uniqueA.pt", 4), ("uniqueB.pt", 4)])

        # When y changes to a different size, ZERO survivor hash reads occur and deletion cancels
        y.write_bytes(b"different length now")
        reads.clear()
        with patch.object(catalog, "_compute_file_hash", side_effect=spy_compute), \
             patch.object(js.os, "remove") as rm2, \
             patch.object(js.util, "info"), \
             patch.object(js.util, "error"):
            reply_diff_sz = js.remove_model_by_path(msg)
        self.assertIn("Cancelled (no_duplicate_survivor)", reply_diff_sz)
        self.assertEqual(rm2.call_args_list, [])
        self.assertEqual([f for f, sz in reads if sz != 4], [])
        self.assertNotIn("uniqueB.pt", [f for f, _ in reads])

        # When y has the same 4-byte size but different content, full uncached hash still rejects it
        y.write_bytes(b"xxxx")
        reads.clear()
        with patch.object(catalog, "_compute_file_hash", side_effect=spy_compute), \
             patch.object(js.os, "remove") as rm3, \
             patch.object(js.util, "info"), \
             patch.object(js.util, "error"):
            reply_same_sz_diff = js.remove_model_by_path(msg)
        self.assertIn("Cancelled (no_duplicate_survivor)", reply_same_sz_diff)
        self.assertEqual(rm3.call_args_list, [])
        self.assertEqual([f for f, sz in reads if sz != 4], [])
        self.assertIn("uniqueB.pt", [f for f, _ in reads])

    def test_duplicate_survivor_change_after_hash_cancels_before_any_unlink(self):
        from ch_lib import catalog, duplicate_check, model

        root = self.models_dir / "Lora"
        a = self._write_model_with_info(root, "chosen.pt", b"alpha", 850)
        b = self._write_model_with_info(root, "keep.pt", b"alpha", 851)
        term = duplicate_check.make_search_term("lora", str(a), _sha256_file(a), duplicate_mode=True)
        payload = dict(action="remove_card", model_type="lora", search_term=term,
                       model_path=str(a), duplicate_peer_paths=[str(b)], request_id="remove-a")
        original_files = model.get_model_files_from_model_path
        original_check = catalog.verify_entry_identity_live

        for change in ("replaced", "missing", "during_final_target_check", "after_final_peer_check"):
            with self.subTest(change=change):
                b.write_bytes(b"alpha")
                listed = False

                def replace_peer():
                    incoming = root / "incoming.tmp"
                    incoming.write_bytes(b"bravo")
                    incoming.replace(b)

                def list_files(path):
                    nonlocal listed
                    files = original_files(path)
                    listed = True
                    if change == "replaced":
                        replace_peer()
                    elif change == "missing":
                        b.replace(root / "offline.tmp")
                    return files

                def check(entry, *args, **kwargs):
                    result = original_check(entry, *args, **kwargs)
                    if listed and entry.path == str(a) and change == "during_final_target_check":
                        replace_peer()
                    if listed and entry.path == str(b) and change == "after_final_peer_check":
                        replace_peer()
                    return result

                with patch.object(model, "get_model_files_from_model_path", side_effect=list_files), \
                     patch.object(catalog, "verify_entry_identity_live", side_effect=check):
                    reply, calls = self._mock_js_action(payload)
                self.assertTrue(listed)
                self.assertEqual(calls, [])
                self.assertEqual(a.read_bytes(), b"alpha")
                self.assertEqual(json.loads(reply)["request_id"], "remove-a")
                self.assertIn("Cancelled (no_duplicate_survivor)", reply)

    def test_simultaneous_duplicate_deletions_keep_one_copy(self):
        from concurrent.futures import ThreadPoolExecutor
        from ch_lib import duplicate_check, js_action_civitai as js, model

        root = self.models_dir / "Lora"
        pair = [self._write_model_with_info(root, name, b"valid", i)
                for i, name in enumerate(("left.pt", "right.pt"), 860)]
        messages = [json.dumps(dict(
            action="remove_card", model_type="lora", model_path=str(path),
            search_term=duplicate_check.make_search_term("lora", str(path), _sha256_file(path), duplicate_mode=True),
        )) for path in pair]

        # Both requests have already found a verified peer before either may commit.
        listed = threading.Barrier(2, timeout=5)
        original_files = model.get_model_files_from_model_path

        def list_files(path):
            files = original_files(path)
            listed.wait()
            return files

        def move_aside(path):
            path = Path(path)
            self.assertEqual(path.parent, root)
            path.replace(self.tmp / path.name)

        with patch.object(model, "get_model_files_from_model_path", side_effect=list_files), \
             patch.object(js.os, "remove", side_effect=move_aside), \
             patch.object(js.util, "info"), patch.object(js.util, "error"), \
             ThreadPoolExecutor(max_workers=2) as pool:
            replies = list(pool.map(js.remove_model_by_path, messages))

        self.assertEqual(replies.count("Done"), 1, replies)
        self.assertEqual(sum("Cancelled (no_duplicate_survivor)" in r for r in replies), 1, replies)
        self.assertEqual([p.read_bytes() for p in pair if p.exists()], [b"valid"])

    def test_rename_rechecks_all_destinations_after_volume_validation(self):
        from ch_lib import catalog, duplicate_check, model

        root = self.models_dir / "Lora"
        source = self._write_model_with_info(root, "source.pt", b"alpha", 862)
        dest = root / "new.civitai.info"
        original = catalog.verify_entry_identity_live
        term = duplicate_check.make_search_term("lora", str(source), _sha256_file(source))

        def late_target(entry, *args, **kwargs):
            result = original(entry, *args, **kwargs)
            if result[0] and listing.called and not dest.exists():
                dest.write_bytes(b"another request")
            return result

        with patch.object(model, "get_model_files_from_model_path", wraps=model.get_model_files_from_model_path) as listing, \
             patch.object(catalog, "verify_entry_identity_live", side_effect=late_target):
            reply, calls = self._mock_js_action(dict(
                action="rename_card", model_type="lora", search_term=term, new_name="new",
            ))
        self.assertIn("Cancelled (target_exists)", reply)
        self.assertEqual(calls, [])
        self.assertEqual(dest.read_bytes(), b"another request")

    def test_duplicate_card_sends_current_row_only(self):
        subprocess.run(
            ["/usr/bin/node", "--test", str(EXT_ROOT / "tests" / "test_duplicate_peers.js")],
            check=True, timeout=10,
        )

    def test_duplicate_hints_prioritize_peers_without_trusting_paths_or_sidecars(self):
        from ch_lib import catalog, duplicate_check, model

        root = self.models_dir / "Lora"
        for i in range(16):
            self._write_model_with_info(root, f"other/{i:02d}.pt", bytes([i]) * 5, 870 + i)
        a = self._write_model_with_info(root, "selected.pt", b"valid", 890)
        b = self._write_model_with_info(root, "zz_peer.pt", b"valid", 891)
        info = Path(model.get_model_info_paths(str(b))[0])
        data = json.loads(info.read_text(encoding="utf-8"))
        data["files"][0].pop("hashes")
        info.write_text(json.dumps(data), encoding="utf-8")
        records = list(duplicate_check.gather_model_data(["lora"], cached_hash=False))[-1]
        group = duplicate_check.check_for_dups(records)["lora"][_sha256_file(a).upper()]
        selected = next(item for item in group if item["model_path"] == str(a))
        external = self.tmp / "outside.pt"
        external.write_bytes(a.read_bytes())
        payload = dict(action="remove_card", model_type="lora", search_term=selected["search_term"],
                       model_path=str(a), duplicate_delete=True,
                       duplicate_peer_paths=[str(a), str(external), str(b), str(b)])
        with patch.object(catalog, "_compute_file_hash", wraps=catalog._compute_file_hash) as hashes, \
             patch.object(catalog, "_extract_sidecar_recorded_sha256") as metadata:
            reply, calls = self._mock_js_action(payload)
        self.assertEqual(reply, "Done")
        self.assertIn(a, calls)
        self.assertEqual([Path(c.args[0]) for c in hashes.call_args_list], [a, b])
        metadata.assert_not_called()

        # A stale hint must neither authorize the wrong file nor prevent fallback.
        b.write_bytes(b"other")
        reply, calls = self._mock_js_action(payload)
        self.assertIn("Cancelled (no_duplicate_survivor)", reply)
        self.assertEqual(calls, [])
        self._write_model_with_info(root, "another.pt", b"valid", 892)
        reply, calls = self._mock_js_action(payload)
        self.assertEqual(reply, "Done")
        self.assertIn(a, calls)

    def test_r3_js_request_id_correlation_and_backend_roundtrip(self):
        from modules import model_dirs, shared
        from ch_lib import duplicate_check, js_action_civitai as js, msg_handler

        root_a = self.tmp / "driveA" / "loras"
        root_b = self.tmp / "driveB" / "loras"
        root_a.mkdir(parents=True)
        root_b.mkdir(parents=True)
        shared.opts.data["extra_lora_dirs"] = f"{root_a}\n{root_b}"
        model_dirs.invalidate_probe_cache(clear_scan_state=True)

        a = self._write_model_with_info(root_a, "cardA.pt", b"dup-bytes", 1001)
        b = self._write_model_with_info(root_b, "cardB.pt", b"dup-bytes", 1002)
        term_a = duplicate_check.make_search_term("lora", str(a), _sha256_file(a), model_folder=str(root_a), duplicate_mode=True)

        # 1) Backend backwards compatibility (no request_id -> plain string) vs correlated JSON (with request_id)
        with patch.object(js.os, "remove"), patch.object(js.util, "info"), patch.object(js.util, "error"):
            legacy_reply = js.remove_model_by_path(json.dumps({
                "action": "remove_card",
                "model_type": "lora",
                "search_term": term_a,
                "model_path": str(a),
                "duplicate_delete": True,
            }))
            self.assertEqual(legacy_reply, "Done")

            corr_done_reply = js.remove_model_by_path(json.dumps({
                "action": "remove_card",
                "model_type": "lora",
                "search_term": term_a,
                "model_path": str(a),
                "duplicate_delete": True,
                "request_id": "req-py-1",
            }))
            parsed_done = json.loads(corr_done_reply)
            self.assertEqual(parsed_done["request_id"], "req-py-1")
            self.assertEqual(parsed_done["action"], "remove_card")
            self.assertEqual(parsed_done["content"]["status"], "Done")
            self.assertTrue(parsed_done["content"]["ok"])

        # Backend cancellation reply also carries request_id
        shared.opts.data["extra_lora_dirs"] = str(root_a)
        model_dirs.invalidate_probe_cache(clear_scan_state=True)
        with patch.object(js.os, "remove"), patch.object(js.util, "info"), patch.object(js.util, "error"):
            corr_cancel_reply = js.remove_model_by_path(json.dumps({
                "action": "remove_card",
                "model_type": "lora",
                "search_term": term_a,
                "model_path": str(a),
                "duplicate_delete": True,
                "request_id": "req-py-2",
            }))
            parsed_cancel = json.loads(corr_cancel_reply)
            self.assertEqual(parsed_cancel["request_id"], "req-py-2")
            self.assertEqual(parsed_cancel["action"], "remove_card")
            self.assertIn("Cancelled (no_duplicate_survivor)", parsed_cancel["content"]["status"])
            self.assertFalse(parsed_cancel["content"]["ok"])

        # Backend open_model_url and rename_model_by_path also carry request_id
        shared.opts.data["ch_open_url_with_js"] = True
        url_reply = js.open_model_url(json.dumps({
            "action": "open_url",
            "model_type": "lora",
            "search_term": term_a,
            "request_id": "req-url-1",
        }))
        parsed_url = json.loads(url_reply)
        self.assertEqual(parsed_url["request_id"], "req-url-1")
        self.assertIn("/models/1001", parsed_url["content"]["url"])

        with patch.object(js.os, "rename"), patch.object(js.util, "info"), patch.object(js.util, "error"):
            rename_reply = js.rename_model_by_path(json.dumps({
                "action": "rename_card",
                "model_type": "lora",
                "search_term": term_a,
                "new_name": "cardA_renamed",
                "request_id": "req-ren-1",
            }))
            parsed_ren = json.loads(rename_reply)
            self.assertEqual(parsed_ren["request_id"], "req-ren-1")
            self.assertEqual(parsed_ren["action"], "rename_card")
            self.assertEqual(parsed_ren["content"]["status"], "Done")

        # 2) Node VM simulation of real javascript/civitai_helper.js request_id correlation
        js_path = EXT_ROOT / "javascript" / "civitai_helper.js"
        node_script = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const code = fs.readFileSync(process.argv[1], 'utf8');
const first = code.indexOf('function send_ch_py_msg');
const boundary = code.indexOf('function getActiveTabType', first);
const openStart = code.indexOf('window.open_model_url = async');
const openEnd = code.indexOf('window.add_trigger_words =', openStart);
const start = code.indexOf('window.remove_card = async');
const end = code.indexOf('window.replace_preview =', start);
if (!(first >= 0 && boundary > first && openStart > boundary && openEnd > openStart && start > openEnd && end > start)) {
  throw new Error('source layout changed');
}
const timer = new Map(); let serial = 0;
const sent = [], refreshed = [], opened = [];
let signal = { value: '', dispatchEvent() {} }, mounted;
const input = { value: '', dispatchEvent() {} };
const app = {
  querySelector(id) { return id.startsWith('#ch_py_msg') ? signal : input; },
  getElementById() { return { click() { sent.push(JSON.parse(input.value)); } }; }
};
const ctx = {
  window: { open(u) { opened.push(u); } },
  onElementMounted(selector, fn) {
    if (selector.includes("#ch_py_msg_txtbox textarea") && selector.includes("#ch_py_msg_txtbox input")) mounted = fn;
  },
  stopEvent() {},
  gradioApp: () => app,
  confirm: () => true,
  prompt: () => 'renamed_ok',
  console: { log() {} },
  Event: class {},
  refresh_cards_list(type) { refreshed.push(type); },
  setInterval(fn) { timer.set(++serial, fn); return serial; },
  clearInterval(id) { timer.delete(id); }
};
vm.runInNewContext(code.slice(first, boundary) + '\n' + code.slice(openStart, openEnd) + '\n' + code.slice(start, end) + '\nwindow.pendingCount = () => ch_active_requests.size;', ctx);
const tick = () => [...timer.values()].forEach(f => f());

(async function() {
  // Scenario 1: Request A times out; delayed plain 'Done' AND delayed correlated 'Done' for A must NEVER mark B succeeded!
  const pa = ctx.window.remove_card({}, 'lora', 'a', 'A', { duplicate_delete: true });
  const reqA = sent[0].request_id;
  for (let i = 0; i < 6; i++) tick();
  const resA = await pa;

  const pb = ctx.window.remove_card({}, 'lora', 'b', 'B', { duplicate_delete: true });
  const reqB = sent[1].request_id;
  let bSettledEarly = false;
  pb.then(() => { bSettledEarly = true; });

  // Uncorrelated plain 'Done' arrives -> ignored and cleared
  signal.value = 'Done';
  tick();
  await Promise.resolve();
  const afterPlainDone = { bSettledEarly, boxCleared: signal.value === '' };

  // Delayed correlated 'Done' from timed-out Request A arrives -> ignored and cleared
  signal.value = JSON.stringify({ action: 'remove_card', content: { status: 'Done', ok: true }, request_id: reqA });
  tick();
  await Promise.resolve();
  const afterDelayedA = { bSettledEarly, boxCleared: signal.value === '' };

  // Actual cancelled reply for Request B arrives -> B resolves to false, zero refresh
  signal.value = JSON.stringify({ action: 'remove_card', content: { status: 'Cancelled (no_duplicate_survivor)', ok: false }, request_id: reqB });
  tick();
  const resB = await pb;

  // Scenario 2: Request C receives its own correlated 'Done' reply -> resolves to true and refreshes
  const pc = ctx.window.remove_card({}, 'lora', 'c', 'C', { duplicate_delete: true });
  const reqC = sent[2].request_id;
  signal.value = JSON.stringify({ action: 'remove_card', content: { status: 'Done', ok: true }, request_id: reqC });
  tick();
  const resC = await pc;

  // Scenario 3: Out-of-order concurrent requests D and E (E finishes before D)
  const pd = ctx.window.remove_card({}, 'lora', 'd', 'D', { duplicate_delete: true });
  const reqD = sent[3].request_id;
  const pe = ctx.window.remove_card({}, 'ckp', 'e', 'E', { duplicate_delete: true });
  const reqE = sent[4].request_id;
  signal.value = JSON.stringify({ action: 'remove_card', content: { status: 'Done', ok: true }, request_id: reqE });
  tick();
  const resE = await pe;
  signal.value = JSON.stringify({ action: 'remove_card', content: { status: 'Cancelled (identity_changed)', ok: false }, request_id: reqD });
  tick();
  const resD = await pd;

  // Scenario 4: rename_card ignores mismatched request_id and accepts its own correlated reply
  const pr = ctx.window.rename_card({}, 'vae', 'r', 'old', 'R');
  const reqR = sent[5].request_id;
  signal.value = JSON.stringify({ action: 'rename_card', content: { status: 'Done', ok: true }, request_id: 'wrong-id' });
  tick();
  signal.value = JSON.stringify({ action: 'rename_card', content: { status: 'Done', ok: true }, request_id: reqR });
  tick();
  await pr;

  // Scenario 5: open_model_url correlates by request_id
  const pu = ctx.window.open_model_url({}, 'lora', 'u', 'U');
  const reqU = sent[6].request_id;
  signal.value = JSON.stringify({ action: 'open_url', content: { url: 'https://civitai.com/models/9999' }, request_id: 'wrong-url-id' });
  tick();
  signal.value = JSON.stringify({ action: 'open_url', content: { url: 'https://civitai.com/models/1001' }, request_id: reqU });
  tick();
  await pu;

  // Scenario 6: two writes before the next poll, without input events.
  const pf = ctx.window.remove_card({}, 'lora', 'f', 'F', { duplicate_delete: true });
  const pg = ctx.window.remove_card({}, 'ckp', 'g', 'G', { duplicate_delete: true });
  const reply = (req, content) => JSON.stringify({ action: req.action, request_id: req.request_id, content });
  const done = { status: 'Done', ok: true };
  // Gradio replaces the response field with the first reply already set.
  signal = { value: reply(sent[7], done), dispatchEvent() {} };
  mounted(signal);
  signal.value = reply(sent[8], done);
  for (let i = 0; i < 6; i++) tick();
  const burst = await Promise.all([pf, pg]);

  // Scenario 7: Gradio remounts a textarea with a native accessor. Three
  // different actions share it, with a delayed success and a duplicate reply.
  const writes = [];
  class Textarea {
    get value() { return this.current || ''; }
    set value(v) { this.current = v; writes.push(v); }
    dispatchEvent() {}
  }
  signal = new Textarea();
  const cancel = ctx.window.remove_card({}, 'lora', 'x', 'X');
  const rename = ctx.window.rename_card({}, 'emb', 'y', 'old', 'Y');
  const open = ctx.window.open_model_url({}, 'ckp', 'z', 'Z');
  signal.value = reply(sent[11], { url: 'https://civitai.com/models/1002' });
  signal.value = reply(sent[9], { status: 'Cancelled', ok: false });
  signal.value = reply(sent[9], done);
  signal.value = reply(sent[0], done);
  signal.value = reply(sent[10], done);
  const preservedAccessor = signal.value === writes[4] && writes.length === 5;
  for (let i = 0; i < 6; i++) tick();
  const [cancelled] = await Promise.all([cancel, rename, open]);

  // An absent request field must never resubmit a previous command.
  const query = app.querySelector;
  app.querySelector = id => id.startsWith('#ch_js_msg') ? null : query(id);
  const noInput = await ctx.window.remove_card({}, 'ckp', 'missing', 'missing');
  app.querySelector = query;
  // A synchronous click failure must not leave a pending waiter.
  app.getElementById = () => ({ click() { throw new Error('click failed'); } });
  const failed = await ctx.window.remove_card({}, 'ckp', 'bad', 'bad');

  process.stdout.write(JSON.stringify({
    burst, cancelled, preservedAccessor, failed, noInput,
    activeRequestsLeft: ctx.window.pendingCount(),
    uniqueIds: new Set(sent.map(s => s.request_id)).size === sent.length,
    reqCount: sent.length,
    resA,
    afterPlainDone,
    afterDelayedA,
    resB,
    resC,
    resD,
    resE,
    refreshed,
    opened,
    activeTimersLeft: timer.size
  }));
})().catch(e => { console.error(e); process.exitCode = 1; });
"""
        proc = subprocess.run(
            ["/usr/bin/node", "-e", node_script, str(js_path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        sim = json.loads(proc.stdout)
        self.assertTrue(sim["uniqueIds"])
        self.assertEqual(sim["reqCount"], 12)
        self.assertEqual(sim["burst"], [True, True])
        self.assertFalse(sim["cancelled"])
        self.assertTrue(sim["preservedAccessor"])
        self.assertFalse(sim["failed"])
        self.assertFalse(sim["noInput"])
        self.assertEqual(sim["activeRequestsLeft"], 0)
        self.assertFalse(sim["resA"])
        self.assertEqual(sim["afterPlainDone"], {"bSettledEarly": False, "boxCleared": True})
        self.assertEqual(sim["afterDelayedA"], {"bSettledEarly": False, "boxCleared": True})
        self.assertFalse(sim["resB"])
        self.assertTrue(sim["resC"])
        self.assertFalse(sim["resD"])
        self.assertTrue(sim["resE"])
        self.assertEqual(sim["refreshed"], ["lora", "ckp", "vae", "lora", "ckp", "emb"])
        self.assertEqual(sim["opened"], ["https://civitai.com/models/1001", "https://civitai.com/models/1002"])
        self.assertEqual(sim["activeTimersLeft"], 0)
        self.assertIsNotNone(msg_handler.extract_request_id({"request_id": "abc"}))
        self.assertIsNone(msg_handler.extract_request_id({"request_id": "   "}))
        self.assertTrue(b.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
