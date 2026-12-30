"""Scan wiring contracts, including WebUI hosts without card synchronization."""
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch


class ScanRefreshTest(unittest.TestCase):
    def build_scan(self, host):
        gr = MagicMock()
        actions = MagicMock()

        def scan(*args, **kwargs):
            yield "first"
            yield "done"
            return {"ckp", "lora", "lycoris", "ti", "detection"}

        actions.scan_model.side_effect = scan
        helper = MagicMock(model_action_civitai=actions)
        with patch.dict(sys.modules, {
            "gradio": gr, "modules": MagicMock(), "modules.ui_extra_networks": host,
            "ch_lib": helper,
        }):
            section = runpy.run_path(str(Path(__file__).resolve().parents[1] / "ch_lib/sections.py"),
                                     run_name="ch_lib.sections")
            section["scan_models_section"]()
        click = gr.Button.return_value.click
        progress = object()
        stream = click.call_args.args[0](["ckp"], False, False, True, progress)
        self.assertEqual(next(stream), "first")
        actions.scan_model.assert_called_once_with(["ckp"], False, False, progress=progress, retry_not_found=True)
        return stream, click.return_value

    def test_once_on_completion(self):
        refresh = MagicMock()
        stream, event = self.build_scan(SimpleNamespace(refresh_card_metadata=refresh))
        self.assertEqual(next(stream), "done")
        refresh.assert_not_called()
        self.assertEqual(list(stream), [])
        refresh.assert_called_once_with({"checkpoints", "lora", "textual_inversion"}, moved_loras=False)
        event.then.assert_called_once()
        self.assertIn("extraNetworksSyncCards", event.then.call_args.kwargs["js"])

    def test_legacy_host(self):
        stream, event = self.build_scan(SimpleNamespace())
        self.assertEqual(list(stream), ["done"])
        event.then.assert_not_called()


if __name__ == "__main__":
    unittest.main()
