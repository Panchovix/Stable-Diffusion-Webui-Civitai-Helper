"""Regressions for the Gradio 6 card actions outside the Helper tab."""
import importlib.util
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

if __package__:
    from .test_civitai_helper import CivitaiHelperBaseTest
else:
    from test_civitai_helper import CivitaiHelperBaseTest


ROOT = Path(__file__).resolve().parents[1]


class CardActionTests(CivitaiHelperBaseTest):
    def test_root_bridge_once_per_ui_build(self):
        import gradio as gr
        from modules import script_callbacks, scripts, ui
        from ch_lib import model

        spec = importlib.util.spec_from_file_location("helper_ui_test", ROOT / "scripts/civitai_helper.py")
        helper = importlib.util.module_from_spec(spec)
        with patch.object(scripts, "basedir", return_value=str(ROOT)), \
             patch.object(model, "get_custom_model_folder"), \
             patch.object(script_callbacks, "on_ui_tabs"), \
             patch.object(script_callbacks, "on_ui_settings"), \
             patch.object(script_callbacks, "on_after_component") as register:
            spec.loader.exec_module(helper)
        if not helper._ROOT_BRIDGE:
            self.skipTest("The Gradio 6 root bridge is only required on lazy hosts")
        register.assert_called_once_with(helper.mount_card_bridge)

        expected = {
            "ch_js_msg_txtbox", "ch_py_msg_txtbox", "ch_py_prompt_txtbox",
            "ch_js_open_url_btn", "ch_js_add_trigger_words_btn", "ch_js_use_preview_prompt_btn",
            "ch_js_rename_card_btn", "ch_js_remove_card_btn",
        }
        for _ in range(2):
            with gr.Blocks(analytics_enabled=False) as demo:
                txt = [(gr.Textbox(), "prompt"), (gr.Textbox(), "negative")]
                img = [(gr.Textbox(), "prompt"), (gr.Textbox(), "negative")]
                with patch.object(ui, "txt2img_paste_fields", txt, create=True), patch.object(ui, "img2img_paste_fields", img, create=True):
                    helper.mount_card_bridge(gr.HTML(elem_id="unrelated"))
                    footer = gr.HTML(elem_id="footer")
                    helper.mount_card_bridge(footer)
                    helper.mount_card_bridge(footer)
            controls = [c for c in demo.blocks.values() if getattr(c, "elem_id", "") in expected]
            self.assertCountEqual([c.elem_id for c in controls], expected)
            self.assertTrue(all(c.visible == "hidden" for c in controls))
            calls = [fn for fn in demo.fns.values() if fn.fn is not None]
            self.assertEqual(len(calls), 5)
            self.assertTrue(all(fn.inputs[0].elem_id == "ch_js_msg_txtbox" for fn in calls))

    def test_preview_prompt_skips_missing_metadata(self):
        from ch_lib import civitai, js_action_civitai as actions

        record = {"images": [{"meta": None}, {"meta": {"prompt": "test", "negativePrompt": "bad"}}]}
        with patch.object(civitai, "load_model_info_by_search_term", return_value=record):
            for tab in ("txt2img", "img2img", "video", "audio"):
                message = json.dumps(dict(action="use_preview_prompt", model_type="lora",
                                          search_term="test.safetensors", active_tab=tab))
                result = actions.use_preview_image_prompt(message)
                if tab in ("txt2img", "img2img"):
                    start = 0 if tab == "txt2img" else 2
                    self.assertEqual(result[start:start + 2], ["test", "bad"])
                else:
                    self.assertEqual(json.loads(result[4]), dict(tab=tab, prompt="test", neg_prompt="bad"))

    def test_cards_mounted_after_ui_load(self):
        subprocess.run(["node", str(ROOT / "tests/card_actions.js")], check=True, timeout=10)
