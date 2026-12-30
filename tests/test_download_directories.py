"""Exercise the download forms and local writes without contacting Civitai."""
import io
import os
from unittest.mock import patch

if __package__:
    from .test_civitai_helper import CivitaiHelperBaseTest, _make_safetensors_bytes
else:
    from test_civitai_helper import CivitaiHelperBaseTest, _make_safetensors_bytes


class DownloadDirectoryTests(CivitaiHelperBaseTest):
    def setUp(self):
        super().setUp()
        from modules import shared
        from ch_lib import civitai, downloader, util

        self.primary = self.models_dir / "Stable-diffusion"
        self.external = self.tmp / "Another disk" / "diffusion_models"
        (self.primary / "Regular").mkdir()
        (self.external / "Anima").mkdir(parents=True)
        self.key = util.make_canonical_id(self.external)
        shared.opts.data.update(dit_checkpoints=True, extra_diffusion_models_dirs=str(self.external))
        self.files = [
            {"type": kind, "name": name, "id": i, "downloadUrl": f"https://example.invalid/{i}"}
            for i, (kind, name) in enumerate([
                ("Model", "example.v1.safetensors"), ("Other", "image_vae.safetensors"),
                ("Other", "encoder.safetensors"),
            ])
        ]
        self.version = {"id": 25, "name": "v1", "baseModel": "Anima", "files": self.files, "images": []}
        self.info = {"id": 777, "name": "Example", "type": "Checkpoint", "modelVersions": [self.version]}
        self.state = {"model_type": "ckp", "model_info": self.info}
        for target, attr, kwargs in [
            (civitai, "get_model_info_by_id", {"return_value": self.info}),
            (civitai, "get_version_info_by_version_id", {"return_value": None}),
            (downloader, "request_get", {"side_effect": self.response}),
        ]:
            mock = patch.object(target, attr, **kwargs)
            self.addCleanup(mock.stop)
            self.request = mock.start()

    @staticmethod
    def response(url, **kwargs):
        import requests
        payload = _make_safetensors_bytes(payload=url[-1].encode() * 16)
        response = requests.Response()
        response.status_code = 200
        response.raw = io.BytesIO(payload)
        response.headers["Content-Length"] = str(len(payload))
        return True, response

    @staticmethod
    def callbacks(batch=False):
        import gradio as gr
        from ch_lib import sections
        with gr.Blocks(analytics_enabled=False) as demo:
            if batch:
                sections.download_multiple_section()
            else:
                sections.download_section()
        return {f.fn.__name__: f.fn for f in demo.fns.values() if hasattr(f.fn, "__name__")}

    def download(self, key, subfolder="/", name="test", all_files=False):
        from ch_lib import model_action_civitai
        return list(model_action_civitai.dl_model_by_input(
            self.state, "ckp", subfolder, "v1_25", name, "safetensors", all_files,
            "Skip", None, True, True, True, directory_id=key
        ))[-1]

    def test_version_link_selects_matching_files_even_when_it_is_not_first(self):
        self.info["modelVersions"].insert(0, dict(self.version, name="other", id=250,
            files=[dict(self.files[0], name="other.safetensors")]))
        ui = self.callbacks()
        url = "https://civitai.com/models/777/demo"
        self.assertEqual(ui["get_model_info_by_url"](url, None, "/")[5]["value"], "other_250")
        link = url + "?foo=1&modelVersionId=25#images"
        state, _, _, _, _, version, _ = ui["get_model_info_by_url"](link, None, "/")
        self.assertEqual(version["value"], "v1_25")
        self.assertEqual(state["filenames"][version["value"]], "example.v1.safetensors")
        list(self.callbacks(batch=True)["download_all_action"](link))
        self.assertTrue((self.primary / "example.v1.safetensors").is_file())
        self.assertFalse((self.primary / "other.safetensors").exists())

    def test_unavailable_version_clears_single_and_skips_batch_instead_of_downloading_latest(self):
        ui, batch = self.callbacks(), self.callbacks(batch=True)
        for version_id in ("404", "25bad", ""):
            with self.subTest(version_id=version_id), patch("gradio.Warning"):
                url = f"https://civitai.com/models/777?modelVersionId={version_id}"
                state, _, _, _, _, version, files = ui["get_model_info_by_url"](url, None, "/")
                self.assertEqual(state, {})
                self.assertIsNone(version["value"])
                self.assertFalse(files["visible"])
                cleared = ui["update_dl_inputs"](state, version["value"], 0)
                self.assertEqual(cleared[1:5], ["", "", [], ""])
                self.assertIn("requested version unavailable", list(batch["download_all_action"](url))[-1])
        self.request.assert_not_called()

    def test_file_checkboxes_have_distinct_names_and_only_model_is_mandatory(self):
        import gradio as gr
        from ch_lib import sections

        with gr.Blocks(analytics_enabled=False) as demo:
            sections.download_section()
        download = next(event for event in demo.fns.values()
                        if getattr(event.fn, "__name__", "") == "download_selected")
        toggles = [c for c in download.inputs if "ch-file-toggle" in (getattr(c, "elem_classes", None) or [])]
        self.assertEqual([c.label for c in toggles], ["Include Model", "Include Config", "Include VAE"])
        self.assertEqual([c.interactive for c in toggles], [False, True, True])
        self.assertTrue(all(c.value for c in toggles))

    def test_single_directory_changes_subfolders_and_writes_only_selected_destination(self):
        ui = self.callbacks()
        state, _, kind, roots, folders, versions, _ = ui["get_model_info_by_url"]("777", None, "/")
        self.assertEqual(kind, "Checkpoint")
        self.assertEqual(dict(roots["choices"])[str(self.primary)], roots["value"])
        self.assertEqual(dict(roots["choices"])[str(self.external)], self.key)
        self.assertEqual(folders["choices"], ["/", os.sep + "Regular"])
        updated = ui["_change_download_directory"](state, self.key)
        self.assertEqual(updated["value"], "/")
        self.assertEqual(updated["choices"], ["/", os.sep + "Anima"])
        result = list(ui["download_selected"](state, self.key, updated["choices"][1], versions["value"],
                                             "renamed.v1", "safetensors", True, "Skip", None, True, True, True))
        dest = self.external / "Anima"
        self.assertIn(str(dest / "renamed.v1.safetensors"), result[-1])
        for i, name in enumerate(["renamed.v1.safetensors", "image_vae.safetensors", "encoder.safetensors"]):
            self.assertTrue((dest / name).read_bytes().endswith(str(i).encode() * 16))
        self.assertFalse(list(self.primary.rglob("*.safetensors")))

    def test_batch_preserves_destination_after_reordering_and_accepts_legacy_entries(self):
        from modules import shared
        ui = self.callbacks(batch=True)
        state, roots, _ = ui["detect_model_type"]("777", None, "/")
        self.assertEqual(dict(roots["choices"])[str(self.external)], self.key)
        self.assertIn(os.sep + "Anima", ui["_change_download_directory"](state, self.key)["choices"])
        entry = ui["add_to_batch"]("777", self.key, os.sep + "Anima", False, False, "").value
        shared.opts.data["extra_diffusion_models_dirs"] = f"{self.tmp}/first\n{self.external}"
        result = list(ui["download_all_action"](entry + "\nhttps://civitai.com/models/777::Subfolder=Regular"))
        for path in [self.external / "Anima", self.primary / "Regular"]:
            self.assertIn(str(path / "example.v1.safetensors"), result[-1])
            self.assertEqual([p.name for p in path.iterdir()], ["example.v1.safetensors"])
        self.assertFalse((self.tmp / "first").exists())

    def test_stale_directory_or_disabled_diffusion_checkpoints_never_fall_back(self):
        from modules import shared
        from ch_lib import download_paths
        shared.opts.data["dit_checkpoints"] = False
        self.assertNotIn(self.key, download_paths.directories("ckp"))
        self.assertIn("no longer configured", self.download(self.key))
        shared.opts.data.update(dit_checkpoints=True, extra_diffusion_models_dirs="")
        self.assertIn("no longer configured", self.download(self.key))
        self.assertIn("no longer configured", self.download(str(self.external)))
        self.request.assert_not_called()
        self.assertFalse(list(self.primary.rglob("*.safetensors")))

    def test_offline_directory_is_not_created_and_recovers_on_retry(self):
        offline = self.external.with_name("offline")
        self.external.rename(offline)
        self.assertIn("unavailable", self.download(self.key, "Anima"))
        self.assertFalse(self.external.exists())
        self.request.assert_not_called()
        offline.rename(self.external)
        self.download(self.key, r"Anima\Examples")
        self.assertTrue((self.external / "Anima/Examples/test.safetensors").is_file())

    def test_cli_and_settings_directories_stay_scoped_by_type(self):
        from modules import shared
        from ch_lib import download_paths, util
        loras = str(self.tmp / "Loras")
        shared.opts.data["extra_lora_dirs"] = loras
        with patch.object(shared.cmd_opts, "ckpt_dir", [str(self.tmp / "custom")]):
            paths = dict(download_paths.directory_choices("ckp"))
            self.assertIn(str(self.tmp / "custom"), paths)
            self.assertNotIn(loras, paths)
            self.assertIn(loras, dict(download_paths.directory_choices("lora")))
            self.assertIn("no longer configured", self.download(util.make_canonical_id(loras)))
        with patch.object(shared.cmd_opts, "hide_ui_dir_config", True):
            self.assertEqual(download_paths.directory_choices("ckp"), [("Default", util.make_canonical_id(self.primary))])
            self.assertIn("no longer configured", self.download(self.key))
        self.request.assert_not_called()

    def test_invalid_paths_cannot_leave_selected_root(self):
        for sub in ("../Other", "/Anima/../bad", r"D:\library", r"\\server\share", "//host/path"):
            with self.subTest(sub=sub):
                self.assertIn("relative subfolder", self.download(self.key, sub))
        for name in ("../bad", r"..\bad", r"D:\bad"):
            with self.subTest(name=name):
                self.assertIn("invalid download filename", self.download(self.key, name=name))
        self.files[-1]["name"] = "../bad.safetensors"
        self.assertIn("invalid download filename", self.download(self.key, all_files=True))
        self.request.assert_not_called()

    def test_link_to_another_library_cannot_redirect_a_download(self):
        (self.external / "link").symlink_to(self.primary, target_is_directory=True)
        self.assertIn("outside", self.download(self.key, "link/new"))
        self.assertFalse((self.primary / "new").exists())
        self.request.assert_not_called()

    def test_companion_cannot_take_the_name_chosen_for_the_model(self):
        result = self.download(self.key, name="image_vae", all_files=True)
        self.assertIn("same destination", result)
        self.request.assert_not_called()

    def test_refresh_for_different_model_type_resets_directory_and_subfolder(self):
        from ch_lib import util
        ui = self.callbacks()
        self.info["type"] = "LORA"
        state, _, kind, roots, folders, _, _ = ui["get_model_info_by_url"]("777", self.key, "/Anima")
        self.assertEqual(kind, "LORA")
        self.assertEqual(roots["value"], util.make_canonical_id(self.models_dir / "Lora"))
        self.assertEqual(folders["value"], "/")
        self.assertIn("no longer configured", list(ui["download_selected"](
            state, self.key, "/", "v1_25", "test", "safetensors", False, "Skip", None, True
        ))[-1])
        self.request.assert_not_called()

    def test_batch_rejects_an_expired_selection_without_falling_back(self):
        from modules import shared
        ui = self.callbacks(batch=True)
        entry = ui["add_to_batch"]("777", self.key, "/Anima", False, False, "").value
        shared.opts.data["extra_diffusion_models_dirs"] = ""
        self.assertIn("no longer configured", list(ui["download_all_action"](entry))[-1])
        self.request.assert_not_called()
        self.assertFalse((self.primary / "Anima").exists())

    def test_live_write_probe_blocks_unavailable_storage(self):
        from modules import model_dirs
        with patch.object(model_dirs, "validate_output_dir", side_effect=OSError("unmounted")) as probe:
            self.assertIn("unmounted", self.download(self.key))
            probe.assert_called_once_with(str(self.external), label="Civitai download")
        self.request.assert_not_called()

    def test_all_files_keeps_multiple_weights_and_honors_explicit_vae(self):
        self.files.insert(0, {"type": "Model", "name": "alt.safetensors", "id": 8,
                              "downloadUrl": "https://example.invalid/8"})
        self.files.append({"type": "VAE", "name": "known.safetensors", "id": 9,
                           "downloadUrl": "https://example.invalid/9"})
        result = self.download(self.key, "/Anima", name="renamed", all_files=True)
        self.assertIn(str(self.external / "Anima/renamed.safetensors"), result)
        self.assertTrue((self.external / "Anima/alt.safetensors").read_bytes().endswith(b"8" * 16))
        self.assertTrue((self.external / "Anima/renamed.safetensors").read_bytes().endswith(b"0" * 16))
        self.assertTrue((self.models_dir / "VAE/known.safetensors").read_bytes().endswith(b"9" * 16))
