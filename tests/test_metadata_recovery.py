"""Offline sidecar regression tests for Helper Scan."""
import json
from pathlib import Path
from unittest.mock import patch

if __package__:
    from .test_civitai_helper import CivitaiHelperBaseTest
else:
    from test_civitai_helper import CivitaiHelperBaseTest


class MetadataRecoveryTests(CivitaiHelperBaseTest):
    def setUp(self):
        super().setUp()
        from ch_lib import model, util

        self.model = model
        self.path = self.tmp / "example.safetensors"
        self.info, self.webui = map(Path, model.get_model_info_paths(self.path))
        self.block = {util.SHORT_NAME: {"version": util.VERSION, "skeleton_file": True}}
        self.placeholder = {"id": "", "modelId": "", "skeleton_file": True, "extensions": self.block}
        self.version = {
            "id": 3, "modelId": 7, "description": "version", "model": {"description": "parent"},
            "files": [], "trainedWords": ["trigger"], "baseModel": "SDXL 1.0",
        }

    def needed(self, **kwargs):
        return self.model.metadata_needed(self.info, self.webui, refetch_old=False, **kwargs)

    def test_repair_preserves_edits_and_other_extensions(self):
        self.info.write_text(json.dumps({
            **self.placeholder, "description": "my version", "model": {"description": "my parent"},
            "trainedWords": ["local"], "custom": True,
        }))
        edits = {
            "description": "my description", "activation text": "my keywords", "notes": "my notes",
            "preferred weight": 0.7, "negative text": "ignore me", "custom": {"enabled": True},
        }
        self.webui.write_text(json.dumps({
            **edits, "sd version": "Unknown", "extensions": {**self.block, "other": {"value": 1}},
        }))
        self.assertTrue(self.needed())
        self.model.process_model_info(self.path, self.version, "lora")
        info = json.loads(self.info.read_text())
        webui = json.loads(self.webui.read_text())
        self.assertEqual(info["id"], 3)
        self.assertEqual(info["description"], "my version")
        self.assertEqual(info["model"]["description"], "my parent")
        self.assertEqual(info["trainedWords"], ["local"])
        self.assertTrue(info["custom"])
        self.assertEqual({k: webui[k] for k in edits}, edits)
        self.assertEqual(webui["sd version"], "SDXL")
        self.assertEqual(webui["extensions"]["other"], {"value": 1})
        self.assertFalse(self.needed())

    def test_retry_confirmed_miss_only_on_request(self):
        old = {**self.placeholder, "description": "custom"}
        self.info.write_text(json.dumps(old))
        self.webui.write_text(json.dumps({"notes": "mine", "extensions": self.block}))
        before = self.webui.read_bytes()
        self.assertTrue(self.needed())
        confirmed = {**self.placeholder, "lookup_status": "not_found"}
        self.model.process_model_info(self.path, confirmed)
        self.assertEqual(json.loads(self.info.read_text()), {**old, "lookup_status": "not_found"})
        self.assertEqual(self.webui.read_bytes(), before)
        self.assertFalse(self.needed())
        self.assertTrue(self.needed(retry_not_found=True))
        self.model.process_model_info(self.path, self.version)
        self.assertNotIn("lookup_status", json.loads(self.info.read_text()))
        self.assertEqual(json.loads(self.webui.read_text())["notes"], "mine")
        self.assertFalse(self.needed())

    def test_user_or_invalid_json_is_never_replaced_by_scan(self):
        for raw in (b'{"notes": "custom"}', b'null', b'[]', b'{"bad"', b'\xff'):
            with self.subTest(raw=raw):
                self.info.write_text(json.dumps(self.placeholder))
                self.webui.write_bytes(raw)
                self.model.process_model_info(self.path, self.version)
                self.assertEqual(self.webui.read_bytes(), raw)
                self.assertFalse(self.needed())

    def test_reuse_version_after_interrupted_repair(self):
        self.info.write_text(json.dumps(self.placeholder))
        self.webui.write_text(json.dumps({"extensions": self.block}))
        before = self.webui.read_bytes()
        replace = self.model.os.replace

        def fail_webui(src, dst):
            if Path(dst) == self.webui:
                raise OSError("disk error")
            replace(src, dst)

        with patch.object(self.model.os, "replace", side_effect=fail_webui):
            with self.assertRaises(OSError):
                self.model.process_model_info(self.path, self.version)
        self.assertEqual(self.webui.read_bytes(), before)
        self.assertFalse(list(self.tmp.glob(".ch-*.tmp")))
        self.assertTrue(self.needed())
        before = self.info.read_bytes()
        local = self.model.metadata_to_reuse(self.info, False)
        self.model.process_model_info(self.path, local)
        self.assertEqual(self.info.read_bytes(), before)
        self.assertEqual(json.loads(self.webui.read_text())["activation text"], "trigger")
        self.assertFalse(self.needed())

    def test_explicit_parent_retry_preserves_real_version_and_ignores_mismatches(self):
        version = {**self.version, "model": {"description": ""}, "images": [], "description": "notes"}
        self.info.write_text(json.dumps(version))
        self.webui.write_text('{"notes":"mine"}')
        self.assertFalse(self.needed())
        self.info.write_text(json.dumps({**version, "parent_metadata_missing": True}))
        self.assertTrue(self.needed())
        self.assertIsNone(self.model.metadata_to_reuse(self.info, False))
        before = self.info.read_bytes()
        for invalid in ({"id": 4}, {"modelId": 8}, {"parent_metadata_missing": True}):
            self.model.process_model_info(self.path, {**self.version, **invalid})
            self.assertEqual(self.info.read_bytes(), before)
        self.model.process_model_info(self.path, self.version)
        info = json.loads(self.info.read_text())
        self.assertEqual(info["description"], "notes")
        self.assertEqual(info["model"]["description"], "parent")
        self.assertEqual(self.webui.read_text(), '{"notes":"mine"}')
        self.assertFalse(self.needed())

    def test_explicit_old_format_replacement(self):
        self.info.write_text(json.dumps({**self.version, "description": "old"}))
        self.webui.write_text('{"notes":"old"}')
        self.assertFalse(self.needed())
        self.assertTrue(self.model.metadata_needed(self.info, self.webui, True))
        self.assertIsNone(self.model.metadata_to_reuse(self.info, True))
        self.model.process_model_info(self.path, self.version, refetch_old=True)
        self.assertEqual(json.loads(self.info.read_text())["description"], "old")
        self.assertIn("extensions", json.loads(self.info.read_text()))
        self.assertEqual(json.loads(self.webui.read_text()), {"notes": "old"})
        self.assertFalse(self.model.metadata_needed(self.info, self.webui, True))
