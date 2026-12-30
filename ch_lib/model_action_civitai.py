""" -*- coding: UTF-8 -*-
handle msg between js and python side
"""
from collections import Counter
from dataclasses import dataclass
import html
import json
import os
import time
import re
import gradio as gr
from modules import sd_models
from . import util
from . import model
from . import civitai
from . import downloader
from . import templates


def get_metadata_skeleton():
    """
    Used to generate at least something when model is not on civitai.
    """
    metadata = {
        "id": "",
        "modelId": "",
        "name": "",
        "trainedWords": [],
        "baseModel": "Unknown",
        "description": "",
        "model": {
            "name": "",
            "type": "",
            "nsfw": "",
            "poi": ""
        },
        "files": [
            {
                "name": "",
                "sizeKB": 0,
                "type": "Model",
                "hashes": {
                    "AutoV2": "",
                    "SHA256": ""
                }
            }
        ],
        "tags": [],
        "downloadUrl": "",
        "skeleton_file": True
    }

    return metadata


@dataclass
class ScanResult:
    path: str
    metadata: str = "skipped"
    issue: str = ""
    stop: bool = False
    preview: str = "unavailable"
    preview_issue: str = ""
    changed: bool = False
    lookup_method: str = ""
    version_url: str = ""


def _sidecars(filepath):
    """Detect actual writes, including a partial write before an I/O failure."""
    result = []
    for path in model.get_model_info_paths(filepath):
        try:
            st = os.stat(path)
        except FileNotFoundError:
            result.append(None)
        else:
            result.append((st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    return result


def scan_single_model(filepath, model_type, refetch_old, organize_models, delay, *, retry_not_found=False, result=None):
    """Keep the progress generator and final bool for callers outside Scan."""
    if result is None:
        result = ScanResult(filepath)
    info_file, sd15_file = model.get_model_info_paths(filepath)
    allow_autov3 = util.supports_autov3(filepath) and util.get_opts("ch_autov3_fallback") is not False
    if not model.metadata_needed(
        info_file, sd15_file, refetch_old, retry_not_found,
        allow_autov3=allow_autov3 and not util.is_hashing_disabled(),
    ):
        yield True
        return

    # A good local version is enough to rebuild a missing WebUI companion.
    model_info = model.metadata_to_reuse(info_file, refetch_old)
    lookup = None
    if model_info is None:
        yield f"Looking up {os.path.basename(filepath)}"
        header = {}
        hashes = None
        for chunk in util.gen_scan_hashes(filepath, model_type=model_type, metadata_out=header):
            if isinstance(chunk, tuple):
                yield chunk
            else:
                hashes = chunk
        if not hashes:
            result.metadata, result.issue = "failed", "Hash unavailable"
            yield False
            return

        attempts = []
        lookup = {"lookup_attempts": attempts, "local_sha256": hashes["SHA256"]}
        if "AutoV3" in hashes:
            lookup["local_autov3"] = hashes["AutoV3"]
        elif allow_autov3 and not util.is_hashing_disabled():
            lookup["autov3_unavailable"] = True

        for method in ("SHA256", "AutoV3"):
            if method == "AutoV3" and not (allow_autov3 and method in hashes):
                break
            yield f"Requesting model information from Civitai by {method}"
            attempts.append(method)
            try:
                with downloader.request_policy(max_retries=1, max_total_backoff=6, timeout=15):
                    model_info = civitai.get_model_info_by_hash(hashes[method])
            finally:
                time.sleep(delay)
            # Only the version-by-hash endpoint's explicit 404 returns {}.
            # Timeouts, auth errors and rate limits must never trigger a fallback.
            if model_info == {}:
                continue
            if not model_info:
                raise downloader.RequestError("Invalid API response")
            lookup["lookup_method"] = method
            result.lookup_method = method
            if method == "AutoV3":
                model_id, version_id = str(model_info.get("modelId")), str(model_info.get("id"))
                if re.fullmatch(r"[0-9]+", model_id) and re.fullmatch(r"[0-9]+", version_id):
                    result.version_url = f'{civitai.URLS["modelPage"]}{model_id}?modelVersionId={version_id}'
            util.printD(f"{filepath}: matched Civitai version {model_info.get('id')} by {method}")
            break

        if not model_info:
            model_info = dummy_model_info(filepath, hashes["SHA256"], model_type, header=header)
            if "AutoV3" in hashes:
                model_info["files"][0]["hashes"]["AutoV3"] = hashes["AutoV3"]
            model_info["lookup_status"] = "not_found"
            result.metadata = "not found"
        elif model_info.get("parent_metadata_missing"):
            result.metadata = "partial"
            result.issue = model_info.pop("parent_metadata_error", "Missing parent metadata")
            result.stop = model_info.pop("parent_rate_limited", False)

        # Do not relocate a user's file based on an ambiguous tensor-only match.
        if (organize_models and result.lookup_method == "SHA256"
                and model_type in ("lora", "lycoris") and model_info.get("modelId")):
            moved = civitai.move_model_to_subfolder(filepath, model_info, preserve_companions=True)
            if moved and moved != filepath:
                result.path = moved
                result.changed = True

    before = _sidecars(result.path)
    try:
        with downloader.request_policy(max_retries=1, max_total_backoff=6, timeout=15):
            model.process_model_info(result.path, model_info, model_type, refetch_old=refetch_old, lookup=lookup)
    finally:
        result.changed |= before != _sidecars(result.path)
    if result.metadata == "skipped" and result.changed:
        result.metadata = "updated"
    yield True


def _scan_entry(result, model_type, refetch_old, organize_models, retry_not_found, progress, tracker):
    try:
        for part in scan_single_model(
            result.path, model_type, refetch_old, organize_models, 0.2,
            retry_not_found=retry_not_found, result=result,
        ):
            if isinstance(part, str):
                progress(tracker, desc=part, unit="models")
            elif isinstance(part, tuple):
                progress(part[0], desc=part[1])
            elif not part:
                return
    except downloader.RequestError as exc:
        result.metadata, result.issue = "failed", str(exc)
        result.stop = exc.status == 429
        return

    try:
        with downloader.request_policy(max_retries=1, max_total_backoff=6, timeout=15):
            stream = civitai.get_preview_image_by_model_path(
                result.path, util.get_opts("ch_max_size_preview"), util.get_opts("ch_nsfw_threshold"),
                scan=True,
            )
            try:
                while True:
                    next(stream)
            except StopIteration as done:
                result.preview = done.value or "unavailable"
    except downloader.RequestError as exc:
        result.preview = "failed"
        result.preview_issue = f"Preview: {exc}"
        result.stop |= exc.status == 429
    except (OSError, ValueError, TypeError, KeyError):
        result.preview = "failed"
        result.preview_issue = "Preview file error"
    if result.preview == "downloaded":
        result.changed = True


def _summary(total, metadata, previews, issues, folder_errors, matches, review):
    processed = sum(metadata.values())
    lines = [
        f"**Processed {processed} of {total} models.**",
        "Metadata · " + " · ".join(f"{metadata[k]} {k}" for k in ("updated", "skipped", "not found", "partial", "failed")),
        "Previews · " + " · ".join(f"{previews[k]} {k}" for k in ("downloaded", "existing", "filtered", "unavailable", "failed")),
    ]
    if matches:
        lines.append(f"Matches · {matches['SHA256']} SHA256 · {matches['AutoV3']} AutoV3 only")
    if review:
        lines.append("**Review AutoV3 matches.** Different Civitai versions can share the same tensor data.")
        items = []
        for name, url in review:
            label = html.escape(name.replace("`", "'").replace("\n", " ").replace("\r", " "))
            link = f" [Check version]({url})" if url else ""
            items.append(f"* `{label}`{link}")
        if matches["AutoV3"] > len(items):
            items.append(f'* See the console for {matches["AutoV3"] - len(items)} more.')
        lines.append("\n".join(items))
    if folder_errors:
        lines.append(f"Some folders could not be fully scanned ({folder_errors}). Check the console for paths.")
    if issues:
        lines.append("Issues · " + " · ".join(f"{name} ({n})" for name, n in issues.items()))
    if processed < total:
        lines.append(f"Scan paused after a rate limit. Remaining models: {total - processed}.")
    if metadata["not found"]:
        lines.append("No hash match. Enable **Retry models previously not found on Civitai** to check them again.")
    if "Authentication failed (HTTP 401)" in issues:
        lines.append("Check the API key in Settings → Civitai Helper.")
    if metadata["partial"] or metadata["failed"] or previews["failed"]:
        lines.append("Run Scan again to retry incomplete results. Existing previews and user edits are kept.")
    return "\n\n".join(lines)


def scan_model(scan_model_types, refetch_old, organize_models=False, progress=gr.Progress(), *, retry_not_found=False):
    """Report metadata and preview outcomes separately. Return changed page types to the UI."""
    if not scan_model_types:
        yield "Select at least one model type."
        return set()
    selected = [scan_model_types] if isinstance(scan_model_types, str) else scan_model_types
    models = []
    seen = set()
    folder_errors = []
    for model_type in model.folders:
        if model_type not in selected:
            continue
        folders = model.get_configured_model_folders(model_type, include_lycoris=False)
        for folder, files in util.scan_folders_safe(
            folders, scope=f"ch_scan_{model_type}", allowed_extensions=model.EXTS,
            follow_symlinks=True, prune_others=True, on_error=folder_errors.append,
        ):
            util.printD(f"Scanning path: {folder}")
            for filepath in files:
                key = util.lexical_file_path(filepath)
                if key not in seen:
                    seen.add(key)
                    models.append((filepath, model_type))

    changed = set()
    metadata, previews, issues, matches = Counter(), Counter(), Counter(), Counter()
    review = []
    for index, (filepath, model_type) in enumerate(models):
        tracker = (index, len(models))
        progress(tracker, desc="Scanning...", unit="models")
        result = ScanResult(filepath)
        try:
            _scan_entry(result, model_type, refetch_old, organize_models, retry_not_found, progress, tracker)
        except (OSError, ValueError, TypeError, KeyError, model.VersionMismatchException) as exc:
            result.metadata = "failed"
            result.issue = "File error" if isinstance(exc, OSError) else "Invalid metadata"
        if result.preview == "unavailable" and result.metadata == "failed" and civitai.preview_exists(result.path):
            result.preview = "existing"
        if result.path != filepath:
            changed.add("moved_loras")
        if result.changed:
            changed.add(model_type)
        if result.lookup_method:
            matches[result.lookup_method] += 1
            if result.lookup_method == "AutoV3":
                util.printD(f"Warning: AutoV3-only match for {filepath}. Verify the linked version.")
                if len(review) < 5:
                    review.append((os.path.basename(filepath), result.version_url))
        metadata[result.metadata] += 1
        previews[result.preview] += 1
        for issue in (result.issue, result.preview_issue):
            if issue:
                util.printD(f"{filepath}: {issue}")
                issues[issue] += 1
        if result.stop:
            break

    summary = _summary(len(models), metadata, previews, issues, len(set(folder_errors)), matches, review)
    util.printD(summary)
    yield summary
    return changed


def dummy_model_info(path, sha256_hash, model_type, *, header=None):
    """
    Fills model metadata with information we can get locally.
    """
    if not sha256_hash:
        return {}

    model_info = get_metadata_skeleton()

    filename = os.path.basename(path)
    filesize = os.path.getsize(path) // 1024

    model_metadata = model_info["model"]
    file_metadata = model_info["files"][0]

    model_metadata["name"] = filename
    model_metadata["type"] = model_type

    file_metadata["name"] = filename
    file_metadata["sizeKB"] = filesize
    if len(sha256_hash) == 64:
        file_metadata["hashes"] = {"SHA256": sha256_hash, "AutoV2": sha256_hash[:10]}
    else:
        file_metadata["hashes"] = {"AutoV3": sha256_hash}

    # We can't get data on the model from civitai, but some models
    # do store their training data.
    trained_words = model_info["trainedWords"]
    tags = model_info["tags"]

    _, ext = os.path.splitext(path)
    if ext.lower() not in (".safetensors", ".sft"):
        return model_info

    try:
        read_metadata = header if header else sd_models.read_metadata_from_safetensors(path)
    except (AssertionError, ValueError, OSError):
        # model is not a readable safetensors file. This is fine,
        # it just doesn't have metadata we can read
        return model_info

    tag_frequency = read_metadata.get("ss_tag_frequency", {})

    if isinstance(tag_frequency, str) and tag_frequency.startswith("{"):
        try:
            tag_frequency = json.loads(tag_frequency)
        except ValueError:
            pass

    prefix_re = re.compile(r"^\d+_")

    if isinstance(tag_frequency, dict):
        for trained_word in tag_frequency.keys():
            # kohya training scripts use
            # `{iterations}_{trained_word}`
            # for training finetune concepts.
            word = prefix_re.sub("", trained_word)
            trained_words.append(word)

            # "tags" in this case are just words used in image captions
            # when training the finetune model.
            # They may or may not be useful for prompting
            if isinstance(tag_frequency[trained_word], dict):
                for tag in tag_frequency[trained_word].keys():
                    tag = tag.replace(",", "").strip()
                    if tag == "" or tag in tags:
                        continue
                    tags.append(tag)

    elif isinstance(tag_frequency, str):
        word = prefix_re.sub("", tag_frequency)
        if word:
            trained_words.append(word)

    return model_info


def get_model_info_by_input(
    model_type, model_name, model_url_or_id
):
    """
    Get model info by model type, name and url
    output is log info to display on markdown component
    """
    output = ""

    max_size_preview = util.get_opts("ch_max_size_preview")
    nsfw_preview_threshold = util.get_opts("ch_nsfw_threshold")

    # parse model id
    model_id = civitai.get_model_id_from_url(model_url_or_id)
    if not model_id:
        output = f"failed to parse model id from url: {model_url_or_id}"
        util.printD(output)
        yield output
        return

    # get model file path
    # model could be in subfolder
    model_path = model.get_model_path_by_type_and_name(model_type, model_name)

    if model_path is None:
        output = "Could not get Model Path"
        util.printD(output)
        yield output
        return

    # get model info
    #we call it model_info, but in civitai, it is actually version info
    model_info = civitai.get_version_info_by_model_id(model_id)

    model.process_model_info(model_path, model_info, model_type)

    # check preview image + webui-visible progress bar
    yield from civitai.get_preview_image_by_model_path(
        model_path,
        max_size_preview,
        nsfw_preview_threshold
    )

    yield output


def build_article_from_version(version):
    """
    Builds the HTML for displaying new model versions to the user.

    return: html:str
    """
    (
        model_path, model_id, model_name, new_version_id,
        new_version_name, description, download_url,
        img_url, model_type
    ) = version

    thumbnail = ""
    if img_url:
        thumbnail = templates.thumbnail.substitute(
            img_url=img_url,
        )

    if download_url:
        # replace "\" to "/" in model_path for windows
        download_model_path = model_path.replace('\\', '\\\\')

        download_section = templates.download.substitute(
            new_version_id=new_version_id,
            new_version_name=new_version_name,
            model_path=download_model_path,
            model_type=model_type,
            download_url=download_url
        )

    else:
        download_section = templates.no_download.substitute(
            new_version_name=new_version_name,
        )

    description_section = ""
    if description:
        description_section = templates.description.substitute(
            description=util.safe_html(download_section),
        )

    article = templates.article.substitute(
        url=f'{civitai.URLS["modelPage"]}{model_id}',
        thumbnail=thumbnail,
        download=download_section,
        description=description_section,
        model_name=model_name,
        model_path=model_path
    )

    return article


def check_models_new_version_to_md(model_types:list) -> str:
    """
    check models' new version and output to UI as html doc
    return: html:str
    """
    new_versions = civitai.check_models_new_version_by_model_types(model_types, 0.2)

    if not new_versions:
        util.printD("Done: no new versions found.")
        return "No models have new versions"

    articles = []
    count = 0
    for index, new_version in enumerate(new_versions):
        article = build_article_from_version(new_version)
        articles.append(article)

    output = f"Found new versions for following models: <section>{''.join(articles)}</section>"

    count = index + 1

    if count != 1:
        util.printD(f"Done. Found {count} models that have new versions. Check UI for detail")
    else:
        util.printD(f"Done. Found {count} model that has a new version. Check UI for detail.")

    return output


def get_model_info_by_id(model_id:str) -> dict:
    """
    Retrieves model information necessary to populate HTML
    with Model Name, Model Type, valid saving directories,
    and available model versions.

    return: tuple or None
    """
    util.printD(f"Getting model info for: {model_id}")

    try:
        # download model info
        model_info = civitai.get_model_info_by_id(model_id)

        # parse model type, model name, subfolder, version from this model info
        # get model type
        civitai_model_type = model_info["type"]

        if civitai_model_type not in civitai.MODEL_TYPES:
            util.printD(f"This model type is not supported: {civitai_model_type}")
            return None

        model_type = civitai.MODEL_TYPES[civitai_model_type]

        # get model type
        model_name = model_info["name"]

        # get version lists
        model_versions = model_info["modelVersions"]

    except (KeyError, ValueError, TypeError) as e:
        util.printD(f"An error occurred while attempting to process model info: \n\t{e}")
        return None

    filenames = []
    files = []
    version_strs = []
    base_models = []
    previews = {}
    for version in model_versions:
        # version name can not be used as id
        # version id is not readable
        # so , we use name_id as version string
        version_str = f'{version["name"]}_{version["id"]}'

        filename = ""
        try:
            for filedata in version["files"]:
                if filedata["type"] == "Model":
                    filename = filedata["name"]

        except (ValueError, KeyError):
            pass

        files.append(version["files"])
        filenames.append(filename)
        version_strs.append(version_str)
        base_models.append(version.get("baseModel", None))
        previews[version_str]: list = version.get("images", [])

    # get folder by model type
    folder = model.folders[model_type]

    # get subfolders
    subfolders = ["/"] + util.get_subfolders(folder)

    # msg = util.indented_msg(f"""
    #     Got following info for downloading:
    #     {model_name=}
    #     {model_type=}
    #     {version_strs=}
    #     {base_models=}
    #     {subfolders=}
    #     {previews=}
    # """)
    # util.printD(msg)

    return {
        "model_info": model_info,
        "model_name": model_name,
        "model_type": model_type,
        "files": files,
        "filenames": filenames,
        "subfolders": subfolders,
        "version_strs": version_strs,
        "base_models": base_models,
        "previews": previews
    }


def get_ver_info_by_ver_str(version_str:str, model_info:dict) -> dict:
    """
    get version info by version string

    return: version_info:dict
    """

    if not (version_str and model_info):
        output = util.indented_msg(
            f"""
            Missing Parameter:
            {model_info=}
             {version_str=}
            """
            )
        util.printD(output)
        return None

    # get version list
    model_versions = model_info.get("modelVersions", None)
    if model_versions is None:
        util.printD("modelVersions is Empty")
        return None

    # find version by version_str
    version = None
    for ver in model_versions:
        # version name can not be used as id
        # version id is not readable
        # so , we use name_id as version string
        ver_str = f'{ver["name"]}_{ver["id"]}'
        if ver_str == version_str:
            # find version
            version = ver
            break

    if not (version and ("id" in version)):
        util.printD(f"can not find version or id by version string: {version_str}")
        return None

    return version


def get_id_and_dl_url_by_version_str(version_str:str, model_info:dict) -> tuple:
    """
    get download url from model info by version string
    return - (version_id, download_url)
    """
    if not (version_str and model_info):
        output = util.indented_msg(f"""
            Missing Parameter:
            {model_info=}
            {version_str=}
        """)
        util.printD(output)
        return (False, output)

    # get version list
    model_versions = model_info.get("modelVersions", None)
    if model_versions is None:
        util.printD("modelVersions is Empty")
        return (False, output)

    # find version by version_str
    version = None
    for ver in model_versions:
        # version name can not be used as id
        # version id is not readable
        # so , we use name_id as version string
        ver_str = f'{ver["name"]}_{ver["id"]}'
        if ver_str == version_str:
            # find version
            version = ver
            break

    version_id = None
    download_url = None
    if version:
        download_url = version.get("downloadUrl", None)
        version_id = version.get("id", None)

    if None in [version, version_id, download_url]:
        output = util.indented_msg(f"""
            Invalid Version Information:
            {version=}
            {version_id=}
            {download_url=}
        """)
        util.printD(output)
        return (False, output)

    util.printD(f"Get Download Url: {download_url}")

    return (version_id, download_url)

def parse_file_info(file_info, basename):
    """
        returns data required to download a file from civitai
    """

    download_url = file_info.get("downloadUrl", None)
    if download_url is None:
        return None

    filetype = file_info["type"]
    filename = file_info["name"]
    if basename and not filetype == "VAE":
        filename = f"{basename}.{filename.split('.')[-1]}"

    return {
        "url": download_url,
        "filename": filename,
        "type": filetype
    }


def download_files(filename, model_folder, ver_info, headers, filetypes, dl_all, duplicate):
    """
    get download urls from files info
    some model versions have multiple files
    """

    version_id = ver_info["id"]
    model_id = ver_info["model_id"]

    model_ids = {
        "model": model_id,
        "version": version_id
    }

    downloads = []

    # check if this model already exists
    result = civitai.search_local_model_info_by_version_id(model_folder, model_ids)
    if result:
        output = f"This model version already exists at `{result}`"
        util.printD(output)
        yield (False, output)

    for file_info in ver_info.get("files", {}):
        if not dl_all:
            if not file_info["type"] in filetypes:
                continue

        dl_info = parse_file_info(file_info, filename)

        if dl_info:
            downloads.append(dl_info)

    if len(downloads) == 0:
        dl_info = parse_file_info(ver_info, filename)
        if dl_info:
            downloads.append(dl_info)

    # download
    success = False
    output = ""
    filepath = None
    total = len(downloads)
    errors = []
    errors_count = 0
    snippet = None

    for index, dl_info in enumerate(downloads):

        url = dl_info["url"]
        if errors_count > 0:
            snippet = f"{errors_count}/{total} files failed"

        dl_folder = model_folder
        if dl_info["type"] == "VAE":
            dl_folder = model.folders["vae"]

        # webui visible progress bar
        for result in downloader.dl_file(
            url, filename=dl_info["filename"], folder=dl_folder, duplicate=duplicate,
            headers=headers
        ):
            if not isinstance(result, str):
                success, output = result
                break

            output = f"{result} | {index+1}/{total} files"
            if snippet:
                " | ".join([output, snippet])

            yield output

        if not success:
            errors.append(downloader.error(url, output))
            errors_count += 1
            continue

        if dl_info["type"] == "Model":
            filepath = output

    additional = None
    if errors_count > 0:
        additional = "\n\t".join(errors)

        if errors_count == total:
            yield (False, additional)
            return

    yield (True, filepath, additional)


def download_one(filename, model_folder, ver_info, headers, duplicate):
    """
    only download one file
    get download url
    """

    download_url = ver_info["downloadUrl"]

    output = ""
    if not download_url:
        output = "Failed to find a download url"
        util.printD(output)
        yield (False, output)

    # download
    success = False
    for result in downloader.dl_file(
        download_url, filename=filename, folder=model_folder,
        duplicate=duplicate, headers=headers
    ):
        if not isinstance(result, str):
            success, output = result
            break

        yield result

    if not success:
        downloader.error(download_url, output)
        yield (False, output)

    yield (True, output)


def dl_model_by_input(
    ch_state:dict,
    model_type:str,
    subfolder_str:str,
    version_str:str,
    filename:str,
    file_ext:str,
    dl_all:bool,
    duplicate:str,
    preview:str,
    *args
) -> str:
    """ download model from civitai by input
        output to markdown log
    """

    model_info = ch_state["model_info"]
    max_size_preview = util.get_opts("ch_max_size_preview")
    nsfw_preview_threshold = util.get_opts("ch_nsfw_threshold")

    if not (model_info and model_type and subfolder_str and version_str):
        output = util.indented_msg(f"""
            Missing Required Parameter in dl_model_by_input. Parameters given:
            {model_type=}*
            {subfolder_str=}*
            {version_str=}*
            {filename=}
            {file_ext=}
            {duplicate=}
        """)

        # Keep model info away from util.indented_msg
        # which can screw with complex strings
        output = f"{output}\n    {model_info=}*\n    * Required"
        util.printD(output)
        yield output
        return

    # get model root folder
    if model_type not in model.folders:
        output = f"Unsupported model type: {model_type}"
        util.printD(output)
        yield output
        return

    folder = ""
    subfolder = ""
    output = ""
    version_info = None

    filetypes = []
    for filetype, will_dl in zip(civitai.FILE_TYPES, args):
        if will_dl:
            filetypes.append(filetype)

    model_root_folder = model.folders[model_type]

    if not os.path.exists(model_root_folder):
        # Model directories may not exist by default
        os.mkdir(model_root_folder)

    # get subfolder
    if subfolder_str in ["/", "\\"]:
        subfolder = ""
    elif subfolder_str[:1] in ["/", "\\"]:
        subfolder = subfolder_str[1:]
    else:
        subfolder = subfolder_str

    # get model folder for downloading
    folder = os.path.join(model_root_folder, subfolder)
    if not os.path.exists(folder):
        try:
            os.makedirs(folder)
        except OSError:
            output = f"Could not create directory: {subfolder}."
            util.printD(output)

            yield output
            return

    if not os.path.isdir(folder):
        subfolders = []
        for file in os.listdir(model_root_folder):
            if os.path.isdir(os.path.join(model_root_folder, subfolder)):
                subfolders.append(file)
        if len(subfolders) == 0:
            subfolders = ["No subfolders exist."]
        subfolders = "\n\t".join(subfolders)

        output = f"Model folder is not a dir: {subfolder}. Available subfolders: \n\t{subfolders}"
        util.printD(output)

        yield output
        return

    # get version info
    ver_info = get_ver_info_by_ver_str(version_str, model_info)
    ver_info["model_id"] = model_info["id"]
    if not ver_info:
        output = "Failed to get version info, check console log for detail"
        util.printD(output)
        yield output
        return

    headers = {
        "content-type": "application/json"
    }
    api_key = util.get_opts("ch_civiai_api_key")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    additional = None
    for result in download_files(filename, folder, ver_info, headers, filetypes, dl_all, duplicate):
        if not isinstance(result, str):
            if len(result) > 2:
                success, output, additional = result
            else:
                success, output = result

            break

        yield result

    if not success:
        yield output
        return

    # get version info
    version_info = civitai.get_version_info_by_version_id(ver_info["id"])
    model.process_model_info(output, version_info, model_type)

    # then, get preview image + webui-visible progress
    for result in civitai.get_preview_image_by_model_path(
        output,
        max_size_preview,
        nsfw_preview_threshold,
        preferred_preview=preview
    ):
        yield f"Downloading model preview:\n{result}"

    output = f"Done. Downloaded to: {output}"
    if additional:
        output = f"{output}. Additionally, the following failures occurred: \n{additional}"
    util.printD(output)
    yield output
