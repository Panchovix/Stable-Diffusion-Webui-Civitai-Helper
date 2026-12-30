"""Offline regression tests for the Scan request, retry and reporting paths."""
import io
import json
from pathlib import Path
from unittest.mock import patch

import requests
from PIL import Image

if __package__:
    from .test_civitai_helper import CivitaiHelperBaseTest
else:
    from test_civitai_helper import CivitaiHelperBaseTest


def response(status=200, data=None, **headers):
    r = requests.Response()
    r.status_code = status
    r._content = data if isinstance(data, bytes) else json.dumps(data).encode()
    r._content_consumed = True
    r.headers.update(headers)
    return r


class ScanTests(CivitaiHelperBaseTest):
    def setUp(self):
        super().setUp()
        from ch_lib import model
        from modules import shared

        shared.opts.data["ch_civiai_api_key"] = "fake-local-key"
        self.file = self.models_dir / "Lora" / "external.pt"
        self.file.write_bytes(b"weights")
        self.info, self.editor = map(Path, model.get_model_info_paths(str(self.file)))
        self.preview = self.file.with_suffix(".preview.png")
        self.image = {"type": "image", "url": "https://media.invalid/preview", "nsfwLevel": 1}
        self.version = {"modelId": 8, "id": 10, "model": {"name": "Example"},
                        "files": [{"name": self.file.name, "type": "Model"}], "images": [self.image]}
        buf = io.BytesIO()
        Image.new("RGB", (3, 2)).save(buf, "PNG")
        self.png = buf.getvalue()

    def scan(self, *responses, retry=False):
        from ch_lib import model_action_civitai as actions

        with patch("requests.get", side_effect=responses) as get, patch("ch_lib.downloader.time.sleep"):
            report = list(actions.scan_model("lora", False, retry_not_found=retry))[-1]
        return report, get.call_args_list

    def test_token_scope_and_no_key_on_redirects_or_images(self):
        from ch_lib import downloader

        report, calls = self.scan(response(data=self.version), response(data={"description": "Text"}),
                                  response(data=self.png))
        self.assertIn("1 downloaded", report)
        self.assertEqual(len(calls), 3)
        self.assertEqual(self.preview.read_bytes(), self.png)
        for call in calls:
            self.assertTrue(call.kwargs["verify"])
            self.assertFalse(call.kwargs["allow_redirects"])
            self.assertNotIn("fake-local-key", call.args[0])
        self.assertEqual([call.kwargs["headers"].get("Authorization") for call in calls],
                         ["Bearer fake-local-key", "Bearer fake-local-key", None])

        original = "https://civitai.com/api/v1/models/1"
        for target in ("https://civitai.com.evil.invalid/api/v1/models/1", "http://civitai.com/api/v1/me",
                       "https://civitai.com:8443/api/v1/models/1", "https://civitai.com/images/1",
                       "https://civitai.com@media.invalid/api/v1/me", "https://image.civitai.com/a"):
            with self.subTest(target=target), patch("requests.get", side_effect=[
                response(302, Location=target), response(302, Location=original), response(data={}),
            ]) as get:
                downloader.request_get(original, api=True)
                self.assertEqual(["Authorization" in c.kwargs["headers"] for c in get.call_args_list],
                                 [True, False, False])
            with patch("requests.get", return_value=response()) as get:
                downloader.request_get(target, headers={"Authorization": "Bearer fake-local-key"}, api=True)
                self.assertNotIn("Authorization", get.call_args.kwargs["headers"])

    def test_transient_failures_leave_no_placeholder_and_next_scan_works(self):
        for fault, text in [
            (response(401), "Authentication failed"), (response(403), "Access denied"),
            (requests.Timeout("fake-local-key"), "Timeout"),
            (requests.ConnectionError("fake-local-key"), "Network error"),
            (response(200, b"<html>offline</html>"), "Invalid API response"),
            (response(200, {"message": "not a version"}), "Invalid API response"),
        ]:
            with self.subTest(text=text):
                report, _ = self.scan(fault)
                self.assertIn(text, report)
                self.assertNotIn("fake-local-key", report)
                self.assertIn("1 failed", report)
                self.assertFalse(self.info.exists() or self.editor.exists())
        report, _ = self.scan(response(data=self.version), response(data={"description": "Recovered"}),
                              response(data=self.png))
        self.assertIn("1 updated", report)
        self.assertEqual(json.loads(self.editor.read_text())["description"], "Recovered")

    def test_not_found_is_distinct_from_failure_and_opt_in_retry_preserves_edits(self):
        report, _ = self.scan(response(404))
        self.assertIn("1 not found", report)
        self.assertEqual(json.loads(self.info.read_text())["lookup_status"], "not_found")
        data = json.loads(self.editor.read_text())
        data.update(notes="manual", **{"preferred weight": 0.84})
        self.editor.write_text(json.dumps(data))
        report, calls = self.scan()
        self.assertIn("1 skipped", report)
        self.assertFalse(calls)
        report, _ = self.scan(response(data=self.version), response(data={"description": "Found"}),
                              response(data=self.png), retry=True)
        self.assertIn("1 updated", report)
        new = json.loads(self.editor.read_text())
        self.assertEqual((new["description"], new["notes"], new["preferred weight"]), ("Found", "manual", 0.84))

    def test_rate_limit_is_bounded_and_does_not_mark_unprocessed_files_as_successful(self):
        self.file.with_name("other.pt").write_bytes(b"other")
        report, calls = self.scan(response(429, **{"Retry-After": "90"}))
        self.assertEqual(len(calls), 1)
        self.assertIn("Rate limited (HTTP 429)", report)
        self.assertIn("Processed 1 of 2", report)
        self.assertIn("Remaining models: 1", report)
        self.assertFalse(list(self.file.parent.glob("*.info")))

    def test_parent_failure_keeps_version_and_recovers_without_replacing_preview(self):
        report, _ = self.scan(response(data=self.version), response(503), response(503), response(data=self.png))
        self.assertIn("1 partial", report)
        self.assertIn("HTTP 503", report)
        self.assertTrue(json.loads(self.info.read_text())["parent_metadata_missing"])
        self.assertEqual(self.preview.read_bytes(), self.png)
        stamp = self.preview.stat().st_mtime_ns
        report, calls = self.scan(response(data=self.version), response(data={"description": "Recovered"}))
        self.assertEqual(len(calls), 2)
        self.assertIn("1 updated", report)
        self.assertIn("1 existing", report)
        self.assertNotIn("parent_metadata_missing", json.loads(self.info.read_text()))
        self.assertEqual(json.loads(self.editor.read_text())["description"], "Recovered")
        self.assertEqual(self.preview.stat().st_mtime_ns, stamp)

    def test_previews_are_counted_separately_and_retried_without_metadata_requests(self):
        report, _ = self.scan(response(data=self.version), response(data={"description": "Test"}), response(403))
        self.assertIn("1 updated", report)
        self.assertIn("Preview: Access denied (HTTP 403)", report)
        self.assertFalse(self.preview.exists())
        report, calls = self.scan(response(data=b"not an image"))
        self.assertIn("Invalid image", report)
        self.assertEqual(len(calls), 1)
        self.assertFalse(self.preview.exists())
        report, calls = self.scan(response(data=self.png))
        self.assertIn("1 downloaded", report)
        self.assertEqual([c.args[0] for c in calls], [self.image["url"]])
        report, calls = self.scan()
        self.assertIn("1 existing", report)
        self.assertFalse(calls)

    def test_filtered_preview_is_not_a_network_error(self):
        self.image["nsfwLevel"] = 4
        report, calls = self.scan(response(data=self.version), response(data={"description": "Test"}))
        self.assertEqual(len(calls), 2)
        self.assertIn("1 filtered", report)
        self.assertNotIn("Issues", report)
        self.assertFalse(self.preview.exists())


    def test_legacy_recovery_with_organizer_keeps_files_together_and_user_art(self):
        from ch_lib import model_action_civitai as actions

        self.info.write_text(json.dumps({
            "id": "", "modelId": "", "skeleton_file": True,
            "images": [{"url": "https://old.invalid/art", "local_file": "art.png"}],
        }))
        user = {"description": "Original", "notes": "My notes", "activation text": "trigger"}
        self.editor.write_text(json.dumps(user))
        art = self.file.with_suffix(".jpg")
        art.write_bytes(b"custom cover")
        with patch("requests.get", side_effect=[
            response(data=self.version), response(data={"description": "New", "tags": ["character"]}),
        ]) as get:
            result = list(actions.scan_model("lora", True, organize_models=True))[-1]
        self.assertIn("1 updated", result)
        self.assertIn("1 existing", result)
        self.assertEqual(get.call_count, 2)
        self.assertTrue(self.file.is_file())
        self.assertEqual(json.loads(self.editor.read_text()), user)
        self.assertEqual(json.loads(self.info.read_text())["images"][-1]["local_file"], "art.png")
        self.assertEqual(art.read_bytes(), b"custom cover")
        self.assertFalse(self.preview.exists())

    def test_organizing_fresh_file_uses_new_path_and_announces_catalog_change(self):
        from ch_lib import model_action_civitai as actions

        with patch("requests.get", side_effect=[
            response(data=self.version), response(data={"description": "New", "tags": ["character"]}),
            response(data=self.png),
        ]):
            stream = actions.scan_model("lora", False, organize_models=True)
            self.assertIn("1 downloaded", next(stream))
            with self.assertRaises(StopIteration) as end:
                next(stream)
        self.assertEqual(end.exception.value, {"lora", "moved_loras"})
        self.assertEqual((self.file.parent / "character" / self.preview.name).read_bytes(), self.png)

    def test_existing_preview_and_legacy_autov3_flag_on_non_safetensors(self):
        from modules import shared

        self.preview.write_bytes(b"user file")
        report, _ = self.scan(requests.ConnectionError("offline"))
        self.assertIn("1 existing", report)
        shared.opts.data["ch_autov3"] = True
        report, calls = self.scan(response(404))
        hashes = json.loads(self.info.read_text())["files"][0]["hashes"]
        self.assertEqual(len(calls), 1)
        self.assertNotIn("AutoV3", hashes)
        self.assertEqual(len(hashes["SHA256"]), 64)
        self.assertTrue(calls[0].args[0].endswith(hashes["SHA256"]))
        self.assertEqual(self.preview.read_bytes(), b"user file")
