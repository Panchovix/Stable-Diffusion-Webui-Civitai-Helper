""" -*- coding: UTF-8 -*-
This extension can help you manage your models from civitai.
 It can download preview, add trigger words, open model page and use the prompt from preview image
repo: https://github.com/butaixianran/
"""

import os
import gradio as gr
import modules
from modules import scripts
from modules import shared
from modules import script_callbacks
from ch_lib import model
from ch_lib import js_action_civitai
from ch_lib import civitai
from ch_lib import util
from ch_lib import sections
from browser import browser

try:
    from backend.args import dynamic_args
except ModuleNotFoundError:
    dynamic_args = None

# init
# root path
ROOT_PATH = os.getcwd()

# extension path
EXTENSION_PATH = scripts.basedir()

util.script_dir = EXTENSION_PATH

# default hidden values for civitai helper buttons
BUTTONS = {
    "replace_preview_button": False,
    "open_url_button": False,
    "add_trigger_words_button": False,
    "add_preview_prompt_button": False,
    "rename_model_button": False,
    "remove_model_button": False,
}

model.get_custom_model_folder()

def update_proxy():
    """ Set proxy, allow for changes at runtime """
    proxy = util.get_opts("ch_proxy")

    util.printD(f"Set Proxy: {proxy}")
    if proxy:
        util.PROXIES["http"] = proxy
        util.PROXIES["https"] = proxy
        return

    util.PROXIES["http"] = None
    util.PROXIES["https"] = None


# Gradio 6 mounts inactive tabs lazily. The generation cards need these
# controls even if the user never opens (or hides) the Helper tab.
_ROOT_BRIDGE = sections.BRIDGE_VISIBILITY == "hidden" and hasattr(script_callbacks, "on_after_component")


def create_card_bridge():
    # get prompt textarea
    # check modules/ui.py, search for txt2img_paste_fields
    # Negative prompt is the second element
    txt2img_prompt = modules.ui.txt2img_paste_fields[0][0]
    txt2img_neg_prompt = modules.ui.txt2img_paste_fields[1][0]
    img2img_prompt = modules.ui.img2img_paste_fields[0][0]
    img2img_neg_prompt = modules.ui.img2img_paste_fields[1][0]

    # Used by some elements to pass messages to python
    js_msg_txtbox = gr.Textbox(
        label="Request Msg From Js",
        visible=sections.BRIDGE_VISIBILITY,
        lines=1,
        value="",
        elem_id="ch_js_msg_txtbox"
    )

    py_msg_txtbox = gr.Textbox(
        label="Response Msg From Python",
        visible=sections.BRIDGE_VISIBILITY,
        lines=1,
        value="",
        elem_id="ch_py_msg_txtbox"
    )
    py_prompt_txtbox = gr.Textbox(
        label="Prompt Update From Python",
        visible=sections.BRIDGE_VISIBILITY,
        lines=1,
        value="",
        elem_id="ch_py_prompt_txtbox"
    )

    js_open_url_btn = gr.Button(
        value="Open Model Url",
        visible=sections.BRIDGE_VISIBILITY,
        elem_id="ch_js_open_url_btn"
    )
    js_add_trigger_words_btn = gr.Button(
        value="Add Trigger Words",
        visible=sections.BRIDGE_VISIBILITY,
        elem_id="ch_js_add_trigger_words_btn"
    )
    js_use_preview_prompt_btn = gr.Button(
        value="Use Prompt from Preview Image",
        visible=sections.BRIDGE_VISIBILITY,
        elem_id="ch_js_use_preview_prompt_btn"
    )
    js_rename_card_btn = gr.Button(
        value="Rename Card",
        visible=sections.BRIDGE_VISIBILITY,
        elem_id="ch_js_rename_card_btn"
    )
    js_remove_card_btn = gr.Button(
        value="Remove Card",
        visible=sections.BRIDGE_VISIBILITY,
        elem_id="ch_js_remove_card_btn"
    )

    # ====events====
    # Gradio 4+ otherwise drops a second click while the first is pending.
    card_events = {} if gr.__version__.startswith("3.") else {"trigger_mode": "multiple"}
    js_open_url_btn.click(
        js_action_civitai.open_model_url,
        inputs=[js_msg_txtbox],
        outputs=py_msg_txtbox,
        **card_events,
    )
    js_add_trigger_words_btn.click(
        js_action_civitai.add_trigger_words,
        inputs=[js_msg_txtbox],
        outputs=[
            txt2img_prompt, img2img_prompt, py_prompt_txtbox
        ]
    ).then(
        fn=None,
        _js="(payload) => { if (window.ch_apply_prompt_payload) window.ch_apply_prompt_payload(payload); }",
        inputs=[py_prompt_txtbox],
        outputs=[]
    )
    js_use_preview_prompt_btn.click(
        js_action_civitai.use_preview_image_prompt,
        inputs=[js_msg_txtbox],
        outputs=[
            txt2img_prompt, txt2img_neg_prompt,
            img2img_prompt, img2img_neg_prompt,
            py_prompt_txtbox
        ]
    ).then(
        fn=None,
        _js="(payload) => { if (window.ch_apply_prompt_payload) window.ch_apply_prompt_payload(payload); }",
        inputs=[py_prompt_txtbox],
        outputs=[]
    )
    js_rename_card_btn.click(
        js_action_civitai.rename_model_by_path,
        inputs=[js_msg_txtbox],
        outputs=py_msg_txtbox,
        **card_events,
    )
    js_remove_card_btn.click(
        js_action_civitai.remove_model_by_path,
        inputs=[js_msg_txtbox],
        outputs=py_msg_txtbox,
        **card_events,
    )


def mount_card_bridge(component, **kwargs):
    # The WebUI footer is created in the root Blocks after the generation tabs.
    if getattr(component, "elem_id", None) != "footer" or getattr(component, "_ch_has_card_bridge", False):
        return
    # Some hosts notify both Component and BlockContext for the same HTML.
    # Scope the guard to this UI build so Reload UI can create new controls.
    component._ch_has_card_bridge = True
    create_card_bridge()


def on_ui_tabs():
    # ====UI====
    with gr.Blocks(
        analytics_enabled=False
    ) as civitai_helper:
    # with gr.Blocks(css=".block.padded {padding: 10px !important}") as civitai_helper:

        # init
        with gr.Group(elem_classes="ch_box"):
            sections.scan_models_section()

        with gr.Group(elem_classes="ch_box"):
            sections.get_model_info_by_url_section()

        with gr.Group(elem_classes="ch_box"):
            gr.Markdown("### Download Model")
            with gr.Tabs():
                with gr.Tab("Single", elem_id="ch_dl_single_tab"):
                    sections.download_section()
                with gr.Tab("Batch Download"):
                    sections.download_multiple_section()

        with gr.Group(elem_classes="ch_box"):
            sections.scan_for_duplicates_section()

        with gr.Group(elem_classes="ch_box"):
            sections.check_new_versions_section()

        # ====Footer====
        gr.HTML(f"<center>{util.SHORT_NAME} version: {util.VERSION}</center>")

        if not _ROOT_BRIDGE:
            create_card_bridge()

    if util.get_opts("ch_civitai_browser"):
        civitai_helper_browser = browser.civitai_search()

        # the third parameter is the element id on html, with a "tab_" as prefix
        return (
            (civitai_helper, "Civitai Helper", "civitai_helper"),
            (civitai_helper_browser, "Civitai Helper Browser", "civitai_helper_browser")
        )

    return ((civitai_helper, "Civitai Helper", "civitai_helper"),)


def on_ui_settings():
    section = ('civitai_helper', "Civitai Helper")
    shared.opts.add_option(
        "ch_civiai_api_key",
        shared.OptionInfo(
            "",
            (
                "API key for authenticating with Civitai. "
                "This is required to download some models. "
                "See Wiki for more details."
            ),
            gr.Textbox,
            {"interactive": True, "max_lines": 1},
            section=section
        ).link(
            "Wiki",
            "https://github.com/zixaphir/Stable-Diffusion-Webui-Civitai-Helper/wiki/Civitai-API-Key"
        )
    )
    shared.opts.add_option(
        "ch_autov3_fallback",
        shared.OptionInfo(
            True,
            (
                "Try AutoV3 if Civitai finds no SHA256 match for a SafeTensors file. "
                "AutoV3 ignores the header and can match more than one model version."
            ),
            gr.Checkbox,
            {"interactive": True},
            section=section)
    )
    shared.opts.add_option(
        "ch_dl_lyco_to_lora",
        shared.OptionInfo(
            False,
            (
                "Save LyCORIS models to Lora directory. Do not use this if you are on "
                "older versions of webui or you use an extension that handles LyCORIS "
                "models."
            ),
            gr.Checkbox,
            {"interactive": True},
            section=section)
    )
    shared.opts.add_option(
        "ch_open_url_with_js",
        shared.OptionInfo(
            True,
            (
                "Open model Url on the user's client side, rather than server side. "
                "If you are running WebUI locally, disabling this may open URLs in your "
                "default internet browser if it is different than the one you are running "
                "WebUI in"
            ),
            gr.Checkbox,
            {"interactive": True},
            section=section
        )
    )
    shared.opts.add_option(
        "ch_hide_buttons",
        shared.OptionInfo(
           [x for x, y in BUTTONS.items() if y],
           "Hide checked Civitai Helper buttons on model cards",
           gr.CheckboxGroup,
           {"choices": list(BUTTONS)},
           section=section
        )
   )
    shared.opts.add_option(
        "ch_always_display",
        shared.OptionInfo(
            False,
            "Always Display Buttons on model cards",
            gr.Checkbox,
            {"interactive": True},
            section=section
        )
    )
    shared.opts.add_option(
        "ch_max_size_preview",
        shared.OptionInfo(
            True,
            "Download Max Size Preview",
            gr.Checkbox,
            {"interactive": True},
            section=section
        )
    )
    shared.opts.add_option(
        "ch_download_examples",
        shared.OptionInfo(
            False,
            "Download Example Images Locally",
            gr.Checkbox,
            {"interactive": True},
            section=section
        )
    )
    shared.opts.add_option(
        "ch_nsfw_threshold",
        shared.OptionInfo(
            list(civitai.NSFW_LEVELS.keys())[0], # Block NSFW
            util.dedent(
                """
                Blocks images that are more NSFW than the chosen rating.
                "XXX" allows all NSFW images unless Civitai changes their
                rating system.
                """
            ).strip().replace("\n", " "),
            gr.Dropdown,
            {
                "choices": list(civitai.NSFW_LEVELS.keys()),
                "interactive": True
            },
            section=section
        )
    )
    shared.opts.add_option(
        "ch_dl_webui_metadata",
        shared.OptionInfo(
            True,
            "Also add data for WebUI metadata editor",
            gr.Checkbox,
            {"interactive": True},
            section=section)
    )
    shared.opts.add_option(
        "ch_proxy",
        shared.OptionInfo(
            "",
            "Proxy to use for fetching models and model data. Format:  http://127.0.0.1:port",
            gr.Textbox,
            {"interactive": True, "max_lines": 1},
            section=section)
    )
    shared.opts.add_option(
        "ch_clean_html",
        shared.OptionInfo(
            False,
            "Remove HTML from model description",
            gr.Checkbox,
            {"interactive": True},
            section=section)
    )
    shared.opts.add_option(
        "ch_civitai_browser",
        shared.OptionInfo(
            True,
            "Add an interface for browsing Civitai and downloading models within WebUI",
            gr.Checkbox,
            {"interactive": True},
            section=section)
    )
    if dynamic_args:
        shared.opts.add_option(
            "ch_image_metadata",
            shared.OptionInfo(
                False,
                "Automatically add resource metadata to all generated images. Please see Wiki for details.",
                gr.Checkbox,
                {"interactive": True},
                section=section
            ).link(
                "Wiki",
                "https://github.com/zixaphir/Stable-Diffusion-Webui-Civitai-Helper/wiki/Civitai-Resource-Metadata"
            )
        )
    shared.opts.onchange(
        "ch_proxy",
        update_proxy
    )

util.GRADIO_FALLBACK = not util.newer_version(gr.__version__, "3.42.0")

script_callbacks.on_ui_settings(on_ui_settings)
script_callbacks.on_ui_tabs(on_ui_tabs)
if _ROOT_BRIDGE:
    script_callbacks.on_after_component(mount_card_bridge)
