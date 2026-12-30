"""Offline Scan integration from a local SafeTensors file to the two sidecars."""
import hashlib
import io
import json
import os
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import requests

if __package__:
    from .test_civitai_helper import CivitaiHelperBaseTest, _make_safetensors_bytes, _sha256_file
    from .test_scan_outcomes import response
else:
    from test_civitai_helper import CivitaiHelperBaseTest, _make_safetensors_bytes, _sha256_file
    from test_scan_outcomes import response


class AutoV3FallbackTests(CivitaiHelperBaseTest):
    def setUp(self):
        super().setUp()
        from modules import shared
        from ch_lib import civitai, model, util

        self.opts = shared.opts.data
        self.opts.pop("ch_autov3_fallback", None)
        self.key = util.SHORT_NAME
        self.endpoint = civitai.URLS["hash"]
        self.path = self.models_dir / "Lora" / "edited model.safetensors"
        payload = b"unchanged-tensors" * 2 ** 17
        tags = json.dumps({"1_test": {"folder": 1}})
        self.path.write_bytes(_make_safetensors_bytes({"ss_tag_frequency": tags}, payload))
        self.full = _sha256_file(self.path)
        self.auto = hashlib.sha256(payload).hexdigest()[:12]
        self.info, self.editor = map(Path, model.get_model_info_paths(str(self.path)))
        self.preview = self.path.with_suffix(".preview.png")
        self.version = {
            "id": 81, "modelId": 39, "model": {"name": "Example"},
            "files": [{"name": "source.safetensors", "type": "Model",
                       "hashes": {"SHA256": "a" * 64, "AutoV3": self.auto.upper()}}],
            "images": [],
        }

    def scan(self, *replies, retry=False, organize=False):
        from ch_lib import model_action_civitai as actions
        with patch("requests.get", side_effect=replies) as get, patch("ch_lib.downloader.time.sleep"):
            report = list(actions.scan_model(["lora"], False, organize, retry_not_found=retry))[-1]
        urls = [c.args[0] for c in get.call_args_list]
        return report, [url[len(self.endpoint):] for url in urls if url.startswith(self.endpoint)]

    def block(self, path):
        return json.loads(path.read_text(encoding="utf-8"))["extensions"][self.key]

    def test_full_match_first_even_with_legacy_flag_and_missing_parent(self):
        self.opts["ch_autov3"] = True
        report, calls = self.scan(response(data=self.version), response(404))
        self.assertEqual(calls, [self.full])
        self.assertNotIn("Review AutoV3", report)
        for path in (self.info, self.editor):
            self.assertEqual(self.block(path)["lookup_method"], "SHA256")
            self.assertEqual(self.block(path)["lookup_attempts"], ["SHA256"])

    def test_fallback_writes_preview_and_provenance_without_relocating(self):
        buf = io.BytesIO()
        Image.new("RGB", (2, 3)).save(buf, format="PNG")
        self.version["images"] = [{"type": "image", "url": "https://preview.invalid/card", "nsfwLevel": 1}]
        report, calls = self.scan(response(404), response(data=self.version),
                                  response(data={"description": "Found", "tags": ["character"]}),
                                  response(data=buf.getvalue()), organize=True)
        self.assertEqual(calls, [self.full, self.auto])
        self.assertIn("Review AutoV3 matches", report)
        self.assertIn(self.path.name, report)
        self.assertIn("[Check version](https://civitai.com/models/39?modelVersionId=81)", report)
        self.assertEqual(self.preview.read_bytes(), buf.getvalue())
        self.assertEqual(_sha256_file(self.path), self.full)
        for path in (self.info, self.editor):
            block = self.block(path)
            self.assertEqual(block["lookup_method"], "AutoV3")
            self.assertEqual(block["lookup_attempts"], ["SHA256", "AutoV3"])
            self.assertEqual(block["local_sha256"], self.full)
            self.assertEqual(block["local_autov3"], self.auto)
        self.assertEqual(json.loads(self.info.read_text())["files"], self.version["files"])
        self.editor.unlink()
        self.assertEqual(self.scan()[1], [])
        self.assertEqual(self.block(self.editor)["lookup_method"], "AutoV3")

    def test_only_hash_endpoint_404_triggers_autov3(self):
        for fault in (response(401), response(403), response(429, **{"Retry-After": "90"}),
                      requests.Timeout(), requests.ConnectionError(), response(data={}), response(500)):
            with self.subTest(fault=fault):
                report, calls = self.scan(fault, fault)
                self.assertEqual(set(calls), {self.full})
                self.assertIn("1 failed", report)
                self.assertFalse(self.info.exists())
        report, calls = self.scan(response(data=self.version), response(503), response(503))
        self.assertEqual(calls, [self.full])
        self.assertIn("1 partial", report)

    def test_old_sha_only_404_retries_once_and_keeps_edits(self):
        self.info.write_text(json.dumps({
            "id": "", "modelId": "", "skeleton_file": True, "lookup_status": "not_found",
            "files": [{"hashes": {"SHA256": self.full}}], "extensions": {"other": {"id": 5}},
        }))
        self.editor.write_text(json.dumps({"notes": "my notes", "preferred weight": 0.6,
                                           "extensions": {self.key: {"skeleton_file": True}}}))
        self.preview.write_bytes(b"user art")
        report, calls = self.scan(response(404), response(data=self.version), response(data={"description": "New"}))
        self.assertEqual(calls, [self.full, self.auto])
        self.assertIn("1 AutoV3 only", report)
        self.assertIn("1 existing", report)
        self.assertEqual(self.preview.read_bytes(), b"user art")
        webui = json.loads(self.editor.read_text())
        self.assertEqual((webui["description"], webui["notes"], webui["preferred weight"]), ("New", "my notes", 0.6))
        saved = json.loads(self.info.read_text())
        self.assertNotIn("lookup_status", saved)
        self.assertEqual(saved["extensions"]["other"], {"id": 5})
        self.assertEqual(self.scan()[1], [])

    def test_double_404_does_not_read_header_twice_or_loop(self):
        from modules import sd_models
        with patch.object(sd_models, "read_metadata_from_safetensors", side_effect=AssertionError("second read")):
            report, calls = self.scan(response(404), response(404))
        self.assertEqual(calls, [self.full, self.auto])
        self.assertIn("1 not found", report)
        self.assertNotIn("Review AutoV3", report)
        self.assertEqual(self.block(self.info)["lookup_attempts"], ["SHA256", "AutoV3"])
        saved = json.loads(self.info.read_text())
        self.assertEqual(saved["trainedWords"], ["test"])
        self.assertEqual(saved["files"][0]["hashes"]["SHA256"], self.full)
        self.assertEqual(self.scan()[1], [])
        self.assertEqual(self.scan(response(404), response(404), retry=True)[1], calls)

    def test_recovery_after_a_failed_second_lookup_and_confirmed_second_miss(self):
        self.opts["ch_autov3_fallback"] = False
        self.assertEqual(self.scan(response(404))[1], [self.full])
        self.assertEqual(self.scan()[1], [])
        old = self.info.read_bytes()
        self.opts["ch_autov3_fallback"] = True
        report, calls = self.scan(response(404), requests.Timeout())
        self.assertEqual(calls, [self.full, self.auto])
        self.assertIn("Timeout", report)
        self.assertEqual(old, self.info.read_bytes())
        self.assertEqual(self.scan(response(404), response(404))[1], calls)
        self.assertEqual(self.block(self.info)["lookup_attempts"], ["SHA256", "AutoV3"])
        self.assertEqual(self.scan()[1], [])

    def test_legacy_autov3_404_and_bad_header_do_not_retry_on_every_scan(self):
        self.info.write_text(json.dumps({
            "skeleton_file": True, "lookup_status": "not_found",
            "files": [{"hashes": {"AutoV3": self.auto.upper()}}],
        }))
        self.assertEqual(self.scan()[1], [])
        self.info.unlink()
        self.path.write_bytes(b"not a SafeTensors header")
        self.assertEqual(self.scan(response(404))[1], [_sha256_file(self.path)])
        self.assertEqual(self.scan()[1], [])

    def test_same_size_replacement_even_with_original_mtime_invalidates_pair(self):
        from ch_lib import util
        self.assertEqual(list(util.gen_scan_hashes(self.path))[-1]["SHA256"], self.full)
        stat = self.path.stat()
        temp = self.path.with_suffix(".tmp")
        temp.write_bytes(self.path.read_bytes()[:-1] + b"!")
        os.utime(temp, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        temp.replace(self.path)
        current = list(util.gen_scan_hashes(self.path))[-1]
        self.assertEqual(current["SHA256"], _sha256_file(self.path))
        self.assertNotEqual(current["AutoV3"], self.auto)
