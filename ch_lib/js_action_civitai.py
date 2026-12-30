""" -*- coding: UTF-8 -*-
handle msg between js and python side
"""
import json
import os
from pathlib import Path
from threading import Lock
import webbrowser
import gradio as gr
from . import util
from . import model
from . import catalog
from . import civitai
from . import msg_handler
from . import downloader


def open_model_url(msg):
    """
    get civitai's model url and open it in browser
    parameter: model_type, search_term
    output: python msg
        - will be sent to hidden textbox then picked by js side
    """
    util.printD("Start open_model_url")

    output = ""
    result = msg_handler.parse_js_msg(msg)
    if not result:
        util.printD("Parsing js ms failed")
        return None

    request_id = msg_handler.extract_request_id(result)
    model_type = result["model_type"]
    search_term = result["search_term"]
    model_path_hint = result.get("model_path")
    canonical_id_hint = result.get("canonical_id")

    def _empty_reply():
        if request_id:
            return msg_handler.build_py_msg("open_url", {"url": ""}, request_id=request_id) or ""
        return ""

    model_info = civitai.load_model_info_by_search_term(
        model_type,
        search_term,
        model_path_hint=model_path_hint,
        canonical_id_hint=canonical_id_hint,
    )
    if not model_info:
        util.printD(f"Failed to get model info for {model_type} {search_term}")
        return _empty_reply()

    if "modelId" not in model_info.keys():
        util.printD(f"Failed to get model id from info file for {model_type} {search_term}")
        return _empty_reply()

    model_id = model_info["modelId"]
    if not model_id:
        util.printD(f"model id from info file of {model_type} {search_term} is None")
        return _empty_reply()

    url = f'{civitai.URLS["modelPage"]}{model_id}'

    # msg content for js
    content = {
        "url": ""
    }

    if not util.get_opts("ch_open_url_with_js"):
        util.printD(f"Open Url: {url}")
        # open url
        webbrowser.open_new_tab(url)
        output = _empty_reply()
    else:
        util.printD("Send Url to js")
        content["url"] = url
        output = msg_handler.build_py_msg("open_url", content, request_id=request_id)

    util.printD("End open_model_url")
    return output


def add_trigger_words(msg):
    """
    add trigger words to prompt
    parameter: model_type, search_term, prompt, active_tab
    return: [txt2img_prompt, img2img_prompt, py_prompt_payload]
    """
    util.printD("Start add_trigger_words")

    result = msg_handler.parse_js_msg(msg)
    if not result:
        util.printD("Parsing js ms failed")
        return [gr.update(), gr.update(), ""]

    model_type = result["model_type"]
    search_term = result["search_term"]
    model_path_hint = result.get("model_path")
    canonical_id_hint = result.get("canonical_id")
    prompt = result["prompt"]
    active_tab = result.get("active_tab")

    model_info = civitai.load_model_info_by_search_term(
        model_type,
        search_term,
        model_path_hint=model_path_hint,
        canonical_id_hint=canonical_id_hint,
    )
    if not model_info:
        util.printD(f"Failed to get model info for {model_type} {search_term}")
        return [gr.update(), gr.update(), ""]

    if "trainedWords" not in model_info.keys():
        util.printD(f"Failed to get trainedWords from info file for {model_type} {search_term}")
        return [gr.update(), gr.update(), ""]

    trained_words = model_info.get("trainedWords", [])
    if len(trained_words) == 0:
        util.printD(f"trainedWords from info file for {model_type} {search_term} is empty")
        return [gr.update(), gr.update(), ""]

    # guess if trained words are a list of words or list of prompts
    prompt_list = ',' in trained_words[0]

    # if a list of prompts, join with a newline, else a comma and a space
    separator = "\n" if prompt_list else ", "
    trigger_words = separator.join(trained_words)

    new_prompt = f"{prompt} {trigger_words}"

    util.printD(f"trigger_words: {trigger_words}")
    util.printD(f"prompt: {prompt}")
    util.printD(f"new_prompt: {new_prompt}")

    util.printD("End add_trigger_words")

    if active_tab == "txt2img":
        return [new_prompt, gr.update(), ""]
    if active_tab == "img2img":
        return [gr.update(), new_prompt, ""]
    if active_tab:
        return [gr.update(), gr.update(), json.dumps({"tab": active_tab, "prompt": new_prompt})]
    return [new_prompt, new_prompt, ""]


def use_preview_image_prompt(msg):
    """
    use preview image's prompt as prompt
    parameter: model_type, model_name, prompt, neg_prompt, active_tab
    return: [txt2img_prompt, txt2img_neg_prompt, img2img_prompt, img2img_neg_prompt, py_prompt_payload]
    """
    util.printD("Start use_preview_image_prompt")

    result = msg_handler.parse_js_msg(msg)
    if not result:
        util.printD("Parsing js ms failed")
        return [gr.update(), gr.update(), gr.update(), gr.update(), ""]

    model_type = result["model_type"]
    search_term = result["search_term"]
    model_path_hint = result.get("model_path")
    canonical_id_hint = result.get("canonical_id")
    active_tab = result.get("active_tab")

    model_info = civitai.load_model_info_by_search_term(
        model_type,
        search_term,
        model_path_hint=model_path_hint,
        canonical_id_hint=canonical_id_hint,
    )
    if not model_info:
        util.printD(f"Failed to get model info for {model_type} {search_term}")
        return [gr.update(), gr.update(), gr.update(), gr.update(), ""]

    images = model_info.get("images") or []
    if not images:
        util.printD(f"No images from info file for {model_type} {search_term}")
        return [gr.update(), gr.update(), gr.update(), gr.update(), ""]

    # get prompt from preview images' meta data
    preview_prompt = ""
    preview_neg_prompt = ""
    for img in images:
        meta = img.get("meta") if isinstance(img, dict) else None
        if not isinstance(meta, dict):
            continue
        preview_prompt = meta.get("prompt") or ""
        preview_neg_prompt = meta.get("negativePrompt") or ""

        # we only need 1 prompt
        if preview_prompt:
            break

    if not preview_prompt:
        util.printD(f"There is no prompt of {model_type} {search_term} in its preview image")
        return [gr.update(), gr.update(), gr.update(), gr.update(), ""]

    util.printD("End use_preview_image_prompt")

    if active_tab == "txt2img":
        return [preview_prompt, preview_neg_prompt, gr.update(), gr.update(), ""]
    if active_tab == "img2img":
        return [gr.update(), gr.update(), preview_prompt, preview_neg_prompt, ""]
    if active_tab:
        return [
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            json.dumps({
                "tab": active_tab,
                "prompt": preview_prompt,
                "neg_prompt": preview_neg_prompt,
            }),
        ]
    return [preview_prompt, preview_neg_prompt, preview_prompt, preview_neg_prompt, ""]


def dl_model_new_version(msg):
    """
    download model's new verson by model path, version id and download url
    output is a md log

    This method is triggered by a click event on the client/js
    side that sends a signal to download a single new model
    version. The actual check for new models is in
    `model_action_civitai.check_models_new_version_to_md`.
    return: output:str
    """
    util.printD("Start dl_model_new_version")

    output = ""

    max_size_preview = util.get_opts("ch_max_size_preview")
    nsfw_preview_threshold = util.get_opts("ch_nsfw_threshold")

    result = msg_handler.parse_js_msg(msg)
    if not result:
        output = "Parsing js msg failed"
        util.printD(output)
        yield output
        return

    model_path = result["model_path"]
    version_id = result["version_id"]
    download_url = result["download_url"]
    model_type = result["model_type"]

    # check data
    if not (model_path and version_id and download_url):
        output = util.indented_msg(f"""
            Missing parameter:
            {model_path=}
            {version_id=}
            {download_url=}
        """)
        util.printD(output)
        yield output
        return

    util.printD(f"model_path: {model_path}")
    util.printD(f"version_id: {version_id}")
    util.printD(f"download_url: {download_url}")

    if not os.path.isfile(model_path):
        output = f"model_path is not a file: {model_path}"
        util.printD(output)
        yield output
        return

    # get model folder from model path
    model_folder = os.path.dirname(model_path)

    success = False
    # download file + webui visible progress bar
    headers = {
        "content-type": "application/json"
    }
    api_key = util.get_opts("ch_civiai_api_key")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    for result in downloader.dl_file(download_url, folder=model_folder, headers=headers):
        if not isinstance(result, str):
            success, output = result
            break

        yield result

    if not success:
        util.printD(output)
        yield "Model download failed. See console for more details."
        return

    # get version info
    version_info = civitai.get_version_info_by_version_id(version_id)

    # now write version info to files
    model.process_model_info(output, version_info, model_type)

    # then, get preview image
    for result in civitai.get_preview_image_by_model_path(
        output,
        max_size_preview,
        nsfw_preview_threshold
    ):
        yield result

    output = f"Done. Model downloaded to: {output}"
    util.printD(output)
    yield output


def resolve_entry_from_js_msg(result, *, destructive: bool = True):
    """
    Resolve and revalidate a model entry from a JS message through the unified catalog path.
    For destructive operations (`rename_card`, `remove_card`), enforces strict canonical/hash/root
    revalidation and never uses basename fallback.
    """
    if not result:
        output = "Parsing js msg failed"
        util.error(output)
        util.printD(output)
        return None, output

    model_type = result.get("model_type")
    search_term = result.get("search_term", "")
    model_path_hint = result.get("model_path")
    canonical_id_hint = result.get("canonical_id")
    expected_hash = result.get("expected_hash")

    res = model.resolve_model(
        model_type,
        search_term,
        model_path_hint=model_path_hint,
        canonical_id_hint=canonical_id_hint,
        expected_hash=expected_hash,
        allow_filename_match=False,
        strict_hash=destructive,
        revalidate_disk=destructive,
    )
    if not res.entry:
        output = f"Cancelled ({res.status}): {res.reason or f'Could not resolve {model_type} {search_term}'}"
        util.error(output)
        util.printD(output)
        return None, output

    if not os.path.lexists(res.entry.path) or not (os.path.islink(res.entry.path) or os.path.isfile(res.entry.path)):
        output = f"Cancelled (missing): Model {res.entry.path} no longer exists on disk"
        util.error(output)
        util.printD(output)
        return None, output

    return res.entry, ""


def get_model_path_from_js_msg(result, *, destructive: bool = True):
    """
    Gets a strictly validated model path based on the webui js_msg.

    return: model_path or None
    """
    entry, _err = resolve_entry_from_js_msg(result, destructive=destructive)
    return entry.path if entry else None


def make_new_filename(candidate_file, model_name, new_name):
    """
    Substitutes an old model name for a new model name.
    return: new_path:str or None
    """
    path, filename = os.path.split(candidate_file)

    if not filename.startswith(model_name):
        output = util.indented_msg(f"""
            Could not find model_name in candidate file
            {model_name=}
            {candidate_file=}
            {new_name=}
        """)
        util.error(output)
        util.printD(output)
        return None

    # handles [model_name].civitai.info and [model_name].preview.[ext]
    new_filename = filename.replace(model_name, new_name, 1)

    new_path = os.path.join(path, new_filename)

    return new_path


# Sessions sharing this server must not approve opposing deletes or the same
# rename destination. Keep catalog scans, hashes and volume probes outside.
_mutation_lock = Lock()


def rename_model_by_path(msg):
    """
    Rename a model file and all related ch_helper/
    preview image files after strict canonical/root/hash/snapshot revalidation.
    """
    util.printD("Start rename_model_by_path")

    result = msg_handler.parse_js_msg(msg)
    request_id = msg_handler.extract_request_id(result)

    def _reply(status: str) -> str:
        return msg_handler.build_action_reply("rename_card", status, request_id=request_id)

    entry, err = resolve_entry_from_js_msg(result, destructive=True)
    if entry is None:
        return _reply(err or "Could not rename model.")

    model_path = entry.path
    model_name = Path(model_path).stem
    raw_new_name = (result.get("new_name") or "").strip()
    new_name = util.bash_filename(raw_new_name).strip()

    if not new_name or new_name in (".", "..") or "/" in new_name or "\\" in new_name:
        output = f"Cancelled (invalid_name): Invalid new model name '{raw_new_name}'."
        util.error(output)
        util.printD(output)
        return _reply(output)

    if new_name == model_name:
        output = f"Cancelled (unchanged): New name matches current name '{model_name}'."
        util.error(output)
        util.printD(output)
        return _reply(output)

    # Pre-plan and validate every rename target before modifying disk
    model_files = model.get_model_files_from_model_path(model_path)
    planned = []
    for candidate_file in model_files:
        new_path = make_new_filename(candidate_file, model_name, new_name)
        if new_path is None:
            continue
        planned.append((candidate_file, new_path))

    if not planned:
        output = "Cancelled: No valid files to rename."
        util.error(output)
        util.printD(output)
        return _reply(output)

    # Final lexical/symlink/root + physical stat snapshot confirmation immediately prior to disk mutation
    ok, identity_err = catalog.verify_entry_identity_live(entry, result.get("model_type"))
    if not ok:
        output = f"Cancelled (identity_changed): {identity_err}"
        util.error(output)
        util.printD(output)
        return _reply(output)

    with _mutation_lock:
        for _, new_path in planned:
            if os.path.lexists(new_path):
                output = f"Cancelled (target_exists): Destination already exists: {new_path}"
                util.error(output)
                return _reply(output)
        if not catalog.matches_file_snapshot(entry):
            output = f"Cancelled (identity_changed): File changed since verification: {entry.path}"
            util.error(output)
            return _reply(output)
        renamed = []
        for candidate_file, new_path in planned:
            os.rename(candidate_file, new_path)
            util.printD(f"Renamed file {candidate_file} to {new_path}")
            renamed.append(f"* {candidate_file} to {new_path}")

    renamed = "\n".join(renamed)
    status = f"The following files were renamed: \n{renamed}"
    util.info(status)

    util.printD("End rename_model_by_path")
    return _reply("Done")


def remove_model_by_path(msg):
    """
    Remove a model file and all related unshared ch_helper/
    preview image files after strict lexical/root/symlink/hash/snapshot revalidation.
    For duplicate-card removals, confirms at least one other accessible cataloged
    copy with matching valid SHA256 survives before permitting deletion.
    """
    util.printD("Start remove_model_by_path")

    result = msg_handler.parse_js_msg(msg)
    request_id = msg_handler.extract_request_id(result)

    def _reply(status: str) -> str:
        return msg_handler.build_action_reply("remove_card", status, request_id=request_id)

    entry, err = resolve_entry_from_js_msg(result, destructive=True)
    if entry is None:
        return _reply(err or "Could not remove model.")

    model_type = result.get("model_type")
    model_path = entry.path
    parsed = catalog.parse_model_reference(model_type, result.get("search_term", ""), model.EXTS)
    is_duplicate_delete = bool(
        result.get("duplicate_delete") or result.get("require_duplicate_survivor")
    ) or parsed.is_duplicate_ref

    survivor = None
    if is_duplicate_delete:
        effective_hash = (result.get("expected_hash") or "").strip().lower() or parsed.expected_hash
        raw_hints = result.get("duplicate_peer_paths")
        candidate_hints = raw_hints if isinstance(raw_hints, (list, tuple)) else None
        survivor, surv_err = catalog.find_surviving_duplicate_copy(
            entry,
            model_type,
            effective_hash,
            candidate_hints=candidate_hints,
        )
        if survivor is None:
            output = f"Cancelled (no_duplicate_survivor): {surv_err}"
            util.error(output)
            util.printD(output)
            return _reply(output)

    model_files = model.get_model_files_from_model_path(model_path)
    if not model_files or model_files[0] != model_path:
        output = f"Cancelled (identity_changed): Model unavailable: {model_path}"
        util.error(output)
        return _reply(output)

    # Check both configured roots and links after listing sidecars. These
    # checks may probe slow volumes, so do them before acquiring the lock.
    checks = [(entry, "identity_changed")]
    if survivor is not None:
        checks.append((survivor, "no_duplicate_survivor"))
    for item, error_code in checks:
        ok, reason = catalog.verify_entry_identity_live(item, model_type)
        if not ok:
            output = f"Cancelled ({error_code}): {reason}"
            util.error(output)
            return _reply(output)

    with _mutation_lock:
        # A competing request or a sync client may have replaced either path
        # while the other volume was being checked. Never trust the old name.
        for item, error_code in checks:
            if not catalog.matches_file_snapshot(item):
                output = f"Cancelled ({error_code}): File changed since verification: {item.path}"
                util.error(output)
                return _reply(output)

        removed = []
        for candidate_file in model_files:
            os.remove(candidate_file)
            util.printD(f"* Removed file {candidate_file}")
            removed.append(candidate_file)

    removed = "\n".join(removed)
    status = f"The following files were removed: \n{removed}"
    util.info(status)

    util.printD("End remove_model_by_path")
    return _reply("Done")
