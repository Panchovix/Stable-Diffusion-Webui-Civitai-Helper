""" -*- coding: UTF-8 -*-
browser.py - Civitai Browser for Civitai Helper
"""

import html
import os
from string import Template
import urllib.parse
import gradio as gr
import requests
from ch_lib import util
from ch_lib import civitai
from ch_lib import downloader

from .supported_models import SUPPORTED_MODELS

def civitai_search():
    """
        Gradio UI
    """

    with gr.Blocks(
        analytics_enabled=False
    ) as browser:

        make_ui()

    return browser


def make_ui():
    ch_search_state = gr.State({
        "current_page": 0,
        "pages": []
    })

    def _btn_update(btn, interactive):
        if util.GRADIO_FALLBACK:
            return btn.update(interactive=interactive)
        return gr.Button(interactive=interactive)

    def _normalize_state(raw_state):
        if not isinstance(raw_state, dict):
            return {"current_page": 0, "pages": []}
        pages = raw_state.get("pages")
        if not isinstance(pages, list):
            pages = []
        else:
            pages = list(pages)
        try:
            current_page = int(raw_state.get("current_page", 0) or 0)
        except (TypeError, ValueError):
            current_page = 0
        if current_page < 0:
            current_page = 0
        return {"current_page": current_page, "pages": pages}

    def _run_search(
        action,
        state,
        query,
        tag,
        age,
        sort,
        base_models,
        types,
        allow_nsfw,
    ):
        prev_state = _normalize_state(state)
        is_nav = action in ("prev", "next")

        if is_nav:
            next_state = {
                "current_page": prev_state["current_page"] + (-1 if action == "prev" else 1),
                "pages": list(prev_state["pages"]),
            }
            if (
                next_state["current_page"] < 0
                or next_state["current_page"] >= len(next_state["pages"])
                or not next_state["pages"][next_state["current_page"]]
            ):
                can_prev = prev_state["current_page"] > 0
                can_next = (
                    prev_state["current_page"] + 1 < len(prev_state["pages"])
                    and bool(prev_state["pages"][prev_state["current_page"] + 1])
                )
                return [
                    prev_state,
                    "No additional pages available.",
                    _btn_update(ch_prev_btn, can_prev),
                    _btn_update(ch_next_btn, can_next),
                ]
            url = next_state["pages"][next_state["current_page"]]
            fallback_state = prev_state
        else:
            search = {
                "query": query,
                "tag": tag,
                "period": age,
                "sort": sort,
                "baseModels": base_models,
                "types": types,
                "nsfw": "true" if allow_nsfw else "false",
            }
            params = make_params(search)
            url = f"{civitai.URLS['query']}{params}"
            # Reset page index and cursor history on every new search
            next_state = {
                "current_page": 0,
                "pages": [url],
            }
            fallback_state = {"current_page": 0, "pages": []}

        util.printD(f"Loading data from API request: {url}")

        try:
            with downloader.request_policy(
                max_retries=downloader.BROWSER_MAX_RETRIES,
                max_total_backoff=downloader.BROWSER_MAX_BACKOFF_SECONDS,
                timeout=downloader.BROWSER_REQUEST_TIMEOUT,
            ):
                response_json = civitai.civitai_get(url)
        except (
            TimeoutError,
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
            requests.exceptions.RequestException,
        ) as exc:
            util.printD(f"Browser API request failed for {url}: {exc}")
            can_prev = fallback_state["current_page"] > 0
            can_next = (
                fallback_state["current_page"] + 1 < len(fallback_state["pages"])
                and bool(fallback_state["pages"][fallback_state["current_page"] + 1])
            )
            return [
                fallback_state,
                f"Civitai request failed: {html.escape(str(exc))}",
                _btn_update(ch_prev_btn, can_prev),
                _btn_update(ch_next_btn, can_next),
            ]

        if not response_json or not isinstance(response_json, dict) or "items" not in response_json:
            can_prev = fallback_state["current_page"] > 0
            can_next = (
                fallback_state["current_page"] + 1 < len(fallback_state["pages"])
                and bool(fallback_state["pages"][fallback_state["current_page"] + 1])
            )
            return [
                fallback_state,
                "Civitai did not provide a useable response.",
                _btn_update(ch_prev_btn, can_prev),
                _btn_update(ch_next_btn, can_next),
            ]

        content = parse_civitai_response(response_json)

        meta = content.get("meta", {})
        next_page = meta.get("next_page", None)

        next_idx = next_state["current_page"] + 1
        if next_page:
            if next_idx < len(next_state["pages"]):
                next_state["pages"][next_idx] = next_page
            elif next_page not in next_state["pages"]:
                next_state["pages"].append(next_page)
        else:
            del next_state["pages"][next_idx:]

        cards = make_cards(content["models"])

        container = quick_template_from_file("container.html")

        return [
            next_state,
            container.safe_substitute({"cards": "".join(cards)}),
            _btn_update(ch_prev_btn, next_state["current_page"] > 0),
            _btn_update(ch_next_btn, next_page is not None),
        ]

    def _make_search_handler(action: str):
        def perform_search(
            state,
            query,
            tag,
            age,
            sort,
            base_models,
            types,
            allow_nsfw,
            evt: gr.EventData = None,
        ):
            effective_action = action
            # Only inspect evt.target for synthetic non-EventData direct-call harnesses;
            # under real Gradio SessionState, button updates replace instances so rely
            # strictly on the explicit bound `action` string.
            if evt is not None and not isinstance(evt, gr.EventData):
                target = getattr(evt, "target", None)
                if target is ch_prev_btn:
                    effective_action = "prev"
                elif target is ch_next_btn:
                    effective_action = "next"
                elif target is ch_search_btn:
                    effective_action = "search"
            return _run_search(
                effective_action,
                state,
                query,
                tag,
                age,
                sort,
                base_models,
                types,
                allow_nsfw,
            )

        return perform_search

    with gr.Row():
        gr.Markdown("# Browse and Search Civitai")

    with gr.Row():
        gr.Markdown("Tip: You can save your choices as defaults by selecting the options you'd like and then going to `Settings -> Other -> Defaults` and hitting `Apply`!")

    with gr.Row(equal_height=True):
        ch_query_txt = gr.Textbox(
            label="Query",
            value=""
        )
        ch_tag_txt = gr.Textbox(
            label="Tag",
            value=""
        )
        ch_age_drop = gr.Dropdown(
            label="Model Age",
            value="AllTime",
            choices=[
                "AllTime",
                "Year",
                "Month",
                "Week",
                "Day"
            ]
        )
        ch_sort_drop = gr.Dropdown(
            label="Sort By",
            value="Newest",
            choices=[
                "Highest Rated",
                "Most Downloaded",
                "Newest"
            ]
        )

    with gr.Row(equal_height=True):
        ch_base_model_drop = gr.Dropdown(
            label="Base Model",
            value=None,
            multiselect=True,
            choices=SUPPORTED_MODELS
        )
        ch_type_drop = gr.Dropdown(
            label="Model Type",
            value=None,
            multiselect=True,
            choices=[
                # TODO: Perhaps make this list external so it can be updated independent of CH version.
                "Checkpoint",
                "TextualInversion",
                "Hypernetwork",
                "AestheticGradient",
                "LORA",
                "LoCon",
                "DoRA",
                "Controlnet",
                "Poses",
                "Workflows",
                "MotionModule",
                "Upscaler",
                "Wildcards",
                "VAE"
            ]
        )

        ch_nsfw_ckb = gr.Checkbox(
            label="Allow NSFW Models",
            value=util.get_opts("ch_nsfw_threshold") != "PG",
        )

        ch_search_btn = gr.Button(
            variant="primary",
            value="Search",
        )

    with gr.Row(equal_height=True):
        ch_prev_btn = gr.Button(
            value="Previous Page",
            interactive=False
        )
        ch_next_btn = gr.Button(
            value="Next Page",
            interactive=False
        )

    with gr.Group():
        ch_search_results_html = gr.HTML(
            value="",
            label="Search Results",
            elem_id="ch_model_search_results"
        )

    inputs = [
        ch_search_state,
        ch_query_txt,
        ch_tag_txt,
        ch_age_drop,
        ch_sort_drop,
        ch_base_model_drop,
        ch_type_drop,
        ch_nsfw_ckb
    ]

    outputs = [
        ch_search_state,
        ch_search_results_html,
        ch_prev_btn,
        ch_next_btn
    ]

    ch_search_btn.click(
        _make_search_handler("search"),
        inputs=inputs,
        outputs=outputs
    )

    ch_prev_btn.click(
        _make_search_handler("prev"),
        inputs=inputs,
        outputs=outputs
    )
    ch_next_btn.click(
        _make_search_handler("next"),
        inputs=inputs,
        outputs=outputs
    )

def array_frags(name, vals, frags):
    if not vals:
        return frags

    if isinstance(vals, str):
        vals = [vals]

    for val in vals:
        if val is None or val == "":
            continue
        frags.append((name, str(val)))

    return frags


def make_params(params):
    pairs = []
    for key, val in params.items():
        if val is None or val == "":
            continue

        if key in ["types", "baseModels"] or isinstance(val, (list, tuple, set)):
            pairs = array_frags(key, val, pairs)
            continue

        pairs.append((key, str(val)))

    return urllib.parse.urlencode(pairs)


def parse_model(model):
    name = model["name"]
    description = model["description"]
    url = f"{civitai.URLS['modelPage']}{model['id']}"
    model_type = model["type"]
    base_models = []
    preview = {
        "type": None,
        "url": None
    }
    versions = {
        # ID: base_model,
    }

    download = ""

    files = None
    model_versions = model["modelVersions"]

    if len(model_versions) > 0:
        files = model_versions[0].get("files", [])

    previews = []

    for version in model_versions:
        images = version.get("images", [])
        if len(images) > 0:
            previews = previews + images
        base_model = version.get("baseModel", None)
        if base_model and (base_model not in base_models):
            base_models.append(base_model)

        versions[version["id"]] = base_model

    nsfw_preview_threshold = util.get_opts("ch_nsfw_threshold")

    for file in previews:
        if file["type"] != "image":
            continue

        if civitai.NSFW_LEVELS[nsfw_preview_threshold] < file["nsfwLevel"]:
            continue

        preview["url"] = file["url"]
        preview["type"] = file["type"]

        break

    if files:
        for file in files:
            if file["type"] != "Model":
                continue
            download = file.get("downloadUrl", None)
            break

    return {
        "id": model["id"],
        "name": name,
        "preview": {
            "url": preview["url"],
            "type": preview["type"]
        },
        "url": url,
        "versions": versions,
        "description": description,
        "type": model_type,
        "download": download,
        "base_models": base_models,
    }

def parse_civitai_response(content):
    results = {
        "models": [],
        "meta": {
            "next_page": None
        }
    }

    if content.get("metadata", False):
        results["meta"]["next_page"] = content["metadata"].get("nextPage", None)

    for model in content["items"]:
        try:
            results["models"].append(parse_model(model))

        except Exception as e:
            # TODO: better error handling
            util.printD(e)
            util.printD(model)

    return results


def quick_template_from_file(filename):
    file = os.path.join(util.script_dir, "browser/templates", filename)
    with open(file, "r", encoding="utf-8") as text:
        template = Template(text.read())
    return template


def make_cards(models):
    card_template = quick_template_from_file("model_card.html")
    preview_template = quick_template_from_file("image_preview.html")
    # video_preview_template = quick_template_from_file("video_preview.html")

    cards = []
    for model in models:
        preview = ""
        if model["preview"]["url"]:
            preview = preview_template.safe_substitute({"preview_url": model["preview"]["url"]})

        card = card_template.safe_substitute({
            "name": model["name"],
            "preview": preview,
            "url": model["url"],
            "base_models": " / ".join(model["base_models"]),
            #"versions": model["versions"],
            "description": model["description"],
            "type": model["type"],
            "model_id": model["id"],
        })

        cards.append(card)

    return cards
