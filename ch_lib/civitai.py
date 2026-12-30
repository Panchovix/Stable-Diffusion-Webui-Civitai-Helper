""" -*- coding: UTF-8 -*-
handle msg between js and python side
"""

import os
import re
import requests
from . import util
from . import model
from . import downloader

SUFFIX = ".civitai"

URLS = {
    "query": "https://civitai.com/api/v1/models?",
    "modelPage": "https://civitai.com/models/",
    "modelId": "https://civitai.com/api/v1/models/",
    "modelVersionId": "https://civitai.com/api/v1/model-versions/",
    "hash": "https://civitai.com/api/v1/model-versions/by-hash/"
}

MODEL_TYPES = {
    "Checkpoint": "ckp",
    "TextualInversion": "ti",
    "Hypernetwork": "hyper",
    "LORA": "lora",
    "LoCon": "lycoris",
    "DoRA": "lora",
    "VAE": "vae"
}

MODEL_CATEGORIES = {
    "character",
    "style",
    "celebrity",
    "concept",
    "clothing",
    "base model",
    "poses",
    "background",
    "tool",
    "buildings",
    "vehicle",
    "objects",
    "animal",
    "action",
    "assets"
}

FILE_TYPES = [
    "Model", "Config", "VAE" # , "Training Data"
]

# https://github.com/civitai/civitai/blob/a7b9fbfadc0e463b568be015c381e2452e32b210/src/server/common/enums.ts#L196-L203
NSFW_LEVELS = {
    "PG": 1,
    "PG13": 2,
    "R": 4,
    "X": 8,
    "XXX": 16,
    "Blocked": 32, # Probably not actually visible through the API without being logged in on model owner account?
}


def civitai_get(civitai_url: str, *, strict=False):
    """Get JSON. Scans need to distinguish a missing model from a failed request."""
    try:
        _, response = downloader.request_get(civitai_url, api=True, raise_on_error=True)
        try:
            with response:
                content = response.json()
        except requests.exceptions.Timeout:
            raise downloader.RequestError("Timeout") from None
        except ValueError:
            raise downloader.RequestError("Invalid API response") from None
        except requests.exceptions.RequestException:
            raise downloader.RequestError("Network error") from None
        if not isinstance(content, dict) or not content:
            raise downloader.RequestError("Invalid API response")
        return content
    except downloader.RequestError as exc:
        if strict:
            raise
        util.printD(f"Could not fetch Civitai data: {exc}")
        return None


def append_parent_model_metadata(content, parent_model=None):
    """
    Some model metadata is stored in a "parent" context.
    When we're fething a model by its hash, we're getting
    the metadata for that model *file*, not the model entry
    on Civitai, which may contain multiple versions.

    This method gets the parent metadata and appends it to
    our model file metadata.

    return: model metadata with parent description, creator,
    and permissions appended.
    """
    util.printD("Fetching Parent Model Information")
    if parent_model is None:
        parent_model = get_model_info_by_id(content["modelId"])

    if not parent_model:
        # Archived models can give the model version information but 404 on the model metadata itself.
        parent_model = {}

    metadatas = [
        "description", "tags", "allowNoCredit",
        "allowCommercialUse", "allowDerivatives",
        "allowDifferentLicense"
    ]

    content["creator"] = parent_model.get("creator", "{}")

    model_metadata = content["model"]
    for metadata in metadatas:
        model_metadata[metadata] = parent_model.get(metadata, "")

    return content


def get_model_info_by_hash(model_hash: str):
    """Fetch a version by hash. Only a 404 on the version means no match."""
    if not model_hash:
        raise downloader.RequestError("Missing hash")
    try:
        content = civitai_get(f'{URLS["hash"]}{model_hash}', strict=True)
    except downloader.RequestError as exc:
        if exc.status == 404:
            return {}
        raise

    if not (content.get("modelId") and content.get("id") and isinstance(content.get("model"), dict)
            and isinstance(content.get("files"), list)):
        raise downloader.RequestError("Invalid API response")
    try:
        parent = civitai_get(f'{URLS["modelId"]}{content["modelId"]}', strict=True)
    except downloader.RequestError as exc:
        # Archived versions may have a permanently missing parent. Other
        # failures should be recoverable even if a preview is already usable.
        parent = {}
        if exc.status != 404:
            content["parent_metadata_missing"] = True
            content["parent_metadata_error"] = str(exc)
            content["parent_rate_limited"] = exc.status == 429
    return append_parent_model_metadata(content, parent)


def get_model_info_by_id(model_id: str) -> dict:
    """
    Fetches model info by its model id.
    returns: dict:model_info
    """

    util.printD(f"Request model info from civitai: {model_id}")

    if not model_id:
        util.printD("model_id is empty")
        return False

    content = civitai_get(f'{URLS["modelId"]}{model_id}')

    return content


def get_version_info_by_version_id(version_id: str) -> dict:
    """
    Gets model version info from Civitai by version id
    return: dict:model_info
    """
    util.printD("Request version info from civitai")

    if not version_id:
        util.printD("version_id is empty")
        return None

    content = civitai_get(f'{URLS["modelVersionId"]}{version_id}')

    if content:
        content = append_parent_model_metadata(content)

    return content


def get_version_info_by_model_id(model_id: str) -> dict:
    """
    Fetches version info by model id.
    returns: dict:version_info
    """

    model_info = get_model_info_by_id(model_id)
    if not model_info:
        util.printD(f"Failed to get model info by id: {model_id}")
        return None

    # check content to get version id
    versions = model_info.get("modelVersions", [])
    if len(versions) == 0:
        util.printD("Found no model versions")
        return None

    def_version = versions[0]
    if not def_version:
        util.printD("default version is None")
        return None

    version_id = def_version.get("id", "")

    if not version_id:
        util.printD("Could not get valid version id")
        return None

    # get version info
    version_info = get_version_info_by_version_id(f"{version_id}")
    if not version_info:
        util.printD(f"Failed to get version info by version_id: {version_id}")
        return None

    return version_info


def load_model_info_by_search_term(model_type, search_term, *, model_path_hint=None, canonical_id_hint=None):
    """
    Get model info file's content through the unified catalog resolution path.
    parameter: model_type, search_term
    return: model_info
    """
    util.printD(f"Load model info of {search_term} in {model_type}")
    if model.folders.get(model_type, None) is None:
        util.printD(f"unknown model type: {model_type}")
        return None

    res = model.resolve_model(
        model_type,
        search_term or "",
        model_path_hint=model_path_hint,
        canonical_id_hint=canonical_id_hint,
        allow_filename_match=False,
        strict_hash=False,
        revalidate_disk=False,
    )
    if not res.entry:
        util.printD(f"Can not resolve model for info lookup: {res.reason}")
        return None

    model_info_filepath, _ = model.get_model_info_paths(res.entry.path)
    if not os.path.isfile(model_info_filepath):
        util.printD(f"Can not find model info file: {model_info_filepath}")
        return None

    return model.load_model_info(model_info_filepath)


def _filter_catalog_entries(model_type: str, metadata_filter: dict, *, stall_timeout: float | None = None):
    no_info_only = False
    empty_info_only = False
    if metadata_filter:
        no_info_only = bool(metadata_filter.get("no_info_only", False))
        empty_info_only = bool(metadata_filter.get("empty_info_only", False))

    return model.build_catalog(
        model_type,
        stall_timeout=stall_timeout,
        no_info_only=no_info_only,
        empty_info_only=empty_info_only,
    )


def get_model_names_by_type_and_filter(model_type: str, metadata_filter: dict) -> list:
    """
    Get disambiguated model display names by model type using bounded, cycle-safe traversal.
    parameter: model_type - string
    parameter: metadata_filter - dict, which kind of model you need
    return: model name list
    """
    return [entry.display_name for entry in _filter_catalog_entries(model_type, metadata_filter)]


def get_model_selector_choices(model_type: str, empty_info_only: bool) -> list[tuple[str, str]]:
    """Return `(display_name, canonical_id)` pairs for Gradio UI dropdown selectors."""
    entries = _filter_catalog_entries(model_type, {"empty_info_only": empty_info_only})
    return [(entry.display_name, entry.canonical_id) for entry in entries]


def get_initial_model_selector_choices(model_type: str) -> list[tuple[str, str]]:
    """Return initial `(display_name, canonical_id)` pairs from in-memory core catalog with zero disk I/O."""
    entries = model.get_in_memory_core_catalog(model_type)
    return [(entry.display_name, entry.canonical_id) for entry in entries]


def is_valid_file(root, filename, no_info_only, empty_info_only):
    """
    Filters through model files to determine if they are
    valid targets for downloading new metadata.

    return: bool
    """
    item = os.path.join(root, filename)
    # check extension
    base, ext = os.path.splitext(item)
    if ext.lower() not in model.EXTS:
        return False

    if not no_info_only and not empty_info_only:
        return True

    # find a model
    info_file = f"{base}{SUFFIX}{model.CIVITAI_EXT}"

    # check filter
    if os.path.isfile(info_file):
        if no_info_only:
            return False

        if empty_info_only:
            # load model info
            model_info = model.load_model_info(info_file)
            # check content
            if model_info and not model_info.get("id", "") == "":
                # find a non-empty model info file
                return False

    return True


def get_model_names_by_input(model_type, empty_info_only):
    """ return: list of model filenames with empty civitai info files """
    return get_model_names_by_type_and_filter(model_type, {"empty_info_only": empty_info_only})


# get id from url
def get_model_id_from_url(url: str, include_model_ver=False) -> str | tuple[str, str | None] | None:
    """ return: model_id from civitai url """
    util.printD("Run get_model_id_from_url")
    model_id = None
    model_version_id = None

    if not url:
        util.printD("url or model id can not be empty")
        return None

    if url.isnumeric():
        return (url, None) if include_model_ver else url

    model_m = re.search(r"/models/(\d+)", url)
    ver_m = re.search(r"modelVersionId=(\d+)", url)

    try:
        if model_m.group(1):
            model_id = model_m.group(1)
    except AttributeError:
        util.printD("There is no model id in this url")
        return None

    try:
        if ver_m.group(1):
            model_version_id = ver_m.group(1)
    except AttributeError:
        pass

    if not include_model_ver:
        return model_id

    return (model_id, model_version_id)


def preview_exists(model_path):
    """ Search for existing preview image. return True if it exists, else false """

    previews = model.get_potential_model_preview_files(model_path, all_prevs=True)

    for prev in previews:
        if os.path.isfile(prev):
            return True

    return False


def get_image_url(img_dict, max_size_preview):
    """
    Create the image download URL

    return: url:str
    """

    url = img_dict["url"]
    if max_size_preview:
        # use max width
        width = img_dict.get("width", False)
        if width:
            url = re.sub(r'/width=\d+/', '/width=' + str(width) + '/', url)

    return url


def verify_preview(path, img_dict, max_size_preview, nsfw_preview_threshold, *, scan=False):
    """Download only eligible images. A skipped image is not a failed transfer."""
    if not isinstance(img_dict, dict) or not img_dict.get("url") or img_dict.get("type") != "image":
        yield False, None
        return
    rating = img_dict.get("nsfwLevel")
    if not isinstance(rating, (float, int)) or rating > NSFW_LEVELS.get(nsfw_preview_threshold, 1):
        yield False, None
        return
    url = get_image_url(img_dict, max_size_preview)
    if scan:
        downloader.download_preview(url, path)
        yield True, path
    else:
        yield from downloader.dl_file(url, file_path=path)


def get_preview_image_by_model_path(model_path: str, max_size_preview, nsfw_preview_threshold, preferred_preview=None, *, scan=False):
    """Yield download progress and return the final preview outcome to Scan."""
    if not model_path or not os.path.isfile(model_path):
        return "unavailable"
    if preview_exists(model_path):
        yield "Existing model image found. Skipping."
        return "existing"

    base, _ = os.path.splitext(model_path)
    preview_path = f"{base}.preview.png"
    info_file = f"{base}{SUFFIX}{model.CIVITAI_EXT}"
    if not os.path.isfile(info_file):
        return "unavailable"
    info = model.load_model_info(info_file)
    images = info.get("images") if isinstance(info, dict) else None
    if not isinstance(images, list):
        return "unavailable"

    if preferred_preview:
        preferred = next((img for img in images if img.get("url") == preferred_preview), None)
        url = get_image_url(preferred, max_size_preview) if preferred else preferred_preview
        for part in downloader.dl_file(url, file_path=preview_path):
            if isinstance(part, str):
                yield part
            elif part[0]:
                return "downloaded"
            else:
                break

    outcome = "unavailable"
    failure = None
    for image in images:
        if not isinstance(image, dict) or not image.get("url") or image.get("type") != "image":
            continue
        try:
            for part in verify_preview(preview_path, image, max_size_preview, nsfw_preview_threshold, scan=scan):
                if isinstance(part, str):
                    yield part
                    continue
                success, detail = part
                if success:
                    return "downloaded"
                if detail:
                    outcome = "failed"
                elif outcome != "failed":
                    outcome = "filtered"
                break
        except downloader.RequestError as exc:
            if exc.status in (401, 429):
                raise
            failure = exc
    if failure:
        raise failure
    return outcome


# search local model by version id in 1 folder, no subfolder
# return - model_info
def search_local_model_info_by_version_id(folder: str, model_ids: dict) -> dict:
    """ Searches a folder for model_info files,
        returns the model_info from a file if its id matches the model id.
    """
    util.printD("Searching local model by version id")
    util.printD(f"folder: {folder}")
    util.printD(f"model_ids: {model_ids}")

    version_id = model_ids["version"]
    model_id = model_ids["model"]

    if not folder:
        util.printD("folder is none")
        return None

    if not os.path.isdir(folder):
        util.printD("folder is not a dir")
        return None

    if not (version_id and model_id):
        util.printD("missing ID for model/version")
        return None

    # search civitai model info file
    for filename in os.listdir(folder):
        # check ext
        base, ext = os.path.splitext(filename)
        if ext == model.CIVITAI_EXT:
            # find info file
            if not (len(base) > 8 and base[-8:] == SUFFIX):
                # not a civitai info file
                continue

            # find a civitai info file
            path = os.path.join(folder, filename)

            try:
                model_info = model.load_model_info(path)
                existing_version_id = model_info.get("id", None)
                existing_model_id = model_info["modelId"]

            except Exception:
                continue

            # util.printD(f"Compare version id, src: {model_id}, target:{version_id}")
            if f"{existing_version_id}" == f"{version_id}":
                # find the one
                filepath = model.locate_model_from_partial(folder, base[:-8])
                return f"{filepath}"

    return None


def get_model_id_from_model_path(model_path: str):
    """ return model_id using model_path """
    # get model info file name
    base, _ = os.path.splitext(model_path)
    info_file = f"{base}{SUFFIX}{model.CIVITAI_EXT}"

    if not os.path.isfile(info_file):
        return None

    # get model info
    model_info_file = model.load_model_info(info_file)
    local_version_id = model_info_file.get("id", None)
    model_id = model_info_file.get("modelId", None)

    if None in [model_id, local_version_id]:
        return None

    return (model_id, local_version_id)


def check_model_new_version_by_path(model_path: str, delay: float = 0.2) -> tuple:
    """
    check new version for a model by model path
    return (
        model_path, model_id, model_name, new_verion_id,
        new_version_name, description, download_url, img_url
    )
    """

    if not (model_path and os.path.isfile(model_path)):
        util.printD(f"model_path is not a file: {model_path}")
        return None

    result = get_model_id_from_model_path(model_path)
    if not result:
        return None

    model_id, local_version_id = result

    # get model info by id from civitai
    model_info = get_model_info_by_id(model_id)

    util.delay(delay)

    if not model_info:
        return None

    model_versions = model_info.get("modelVersions", [])

    if len(model_versions) == 0:
        return None

    current_version = model_versions[0]
    if not current_version:
        return None

    current_version_id = current_version.get("id", False)

    util.printD(f"Compare version id, local: {local_version_id}, remote: {current_version_id}")

    if not (current_version_id and current_version_id != local_version_id):
        return None

    model_name = model_info.get("name", "")
    new_version_name = current_version.get("name", "")
    description = current_version.get("description", "")
    download_url = current_version.get("downloadUrl", "")

    # get 1 preview image
    try:
        img_url = current_version["images"][0]["url"]
    except (IndexError, KeyError):
        img_url = ""

    return (
        model_path, model_id, model_name, current_version_id,
        new_version_name, description, download_url, img_url
    )


def check_single_model_new_version(root, filename, model_type, delay):
    """
    return: True if a valid model has a new version.
    """
    # check ext
    item = os.path.join(root, filename)
    _, ext = os.path.splitext(item)

    if ext.lower() not in model.EXTS:
        return False

    # find a model
    request = check_model_new_version_by_path(item, delay)

    if not request:
        return False

    request = request + (model_type,)

    # model_path, model_id, model_name, version_id, new_version_name, description, downloadUrl, img_url = request
    model_ids = {
        'model': request[1],
        'version': request[3],
    }

    # check exist
    if not (model_ids['version'] and model_ids['model']):
        return False

    # search this new version id to check if this model is already downloaded
    target_model_info = search_local_model_info_by_version_id(root, model_ids)
    if target_model_info:
        util.printD("New version already exists")
        return False

    return request


def check_models_new_version_by_model_types(model_types: list, delay: float = 0.2) -> list:
    """
    check all models of model_types for new version
    parameter: delay - float, how many seconds to delay between each request to civitai
    return: new_versions
        a list for all new versions, each one is
        (model_path, model_id, model_name, new_verion_id,
        new_version_name, description, download_url, img_url)
    """
    util.printD("Checking models' new version")

    if not model_types:
        return []

    # check model types, which could be a string as 1 type
    mts = []
    if isinstance(model_types, str):
        mts.append(model_types)
    elif isinstance(model_types, list):
        mts = model_types
    else:
        util.printD("Unknown model types:")
        util.printD(model_types)
        return []

    # new version list
    new_versions = []
    new_version_ids = []

    # walk all models
    seen_lexical = set()
    for model_type in model.folders:
        if model_type not in mts:
            continue

        model_folders = model.get_configured_model_folders(model_type, include_lycoris=False)
        for model_folder, files in util.scan_folders_safe(
            model_folders,
            scope=f"ch_newver_{model_type}",
            allowed_extensions=model.EXTS,
            follow_symlinks=True,
            prune_others=True,
        ):
            util.printD(f"Scanning path: {model_folder}")
            for item in files:
                lex = util.lexical_file_path(item)
                if lex in seen_lexical:
                    continue
                seen_lexical.add(lex)

                root = os.path.dirname(item)
                filename = os.path.basename(item)
                version = check_single_model_new_version(root, filename, model_type, delay)

                if not version:
                    continue

                # model_path, model_id, model_name, version_id, new_version_name, description, downloadUrl, img_url = version
                version_id = version[3]

                if version_id in new_version_ids:
                    continue

                # add to list
                new_versions.append(version)
                new_version_ids.append(version_id)

    return new_versions


def _has_companions(path):
    return any(os.path.lexists(p) for p in (
        *model.get_model_info_paths(path),
        *model.get_potential_model_preview_files(path, all_prevs=True),
    ))


def move_model_to_subfolder(filepath, model_info, *, preserve_companions=False):
    model_id = model_info.get("modelId", "") if isinstance(model_info, dict) else ""

    if model_id == "":
        return None

    # A recovery scan must not separate a model from its user metadata.
    if preserve_companions and _has_companions(filepath):
        return filepath
    content = model_info.get("model") or {}
    if "tags" not in content:
        content = civitai_get(f'{URLS["modelId"]}{model_id}')
    if not content or not isinstance(content, dict):
        return filepath

    tags = content.get("tags") or []

    # iterate through tags until we find one that matches MODEL_CATEGORIES

    for tag in tags:
        if tag in MODEL_CATEGORIES:
            model_category = tag

            # create subfolder if it doesn't exist
            # check to make sure the model is not already in the correct subfolder
            if model_category in filepath:
                return filepath

            # get the file path without the filename
            folderpath = os.path.dirname(filepath)

            # create the new folder path
            new_folder_path = os.path.join(folderpath, model_category)

            # create the new folder if it doesn't exist
            if not os.path.isdir(new_folder_path):
                if not os.path.lexists(new_folder_path):
                    os.makedirs(new_folder_path)
                else:
                    util.printD(f"`{new_folder_path}` is not a directory. Skipping. Please delete or move the file `{new_folder_path}`.")
                    break

            # move the file to the new folder without ever overwriting an existing destination
            new_filepath = os.path.join(new_folder_path, os.path.basename(filepath))
            if os.path.lexists(new_filepath) or (preserve_companions and _has_companions(new_filepath)):
                util.printD(f"Destination already exists; skipping move without overwriting: {new_filepath}")
                return filepath

            if not os.path.lexists(filepath):
                util.printD(f"Source file no longer exists; skipping move: {filepath}")
                return filepath

            util.printD(f"Moving model from {filepath} to {new_folder_path}")
            os.rename(filepath, new_filepath)

            return new_filepath

    util.printD("WARNING: Unable to find tag for folder")

    return filepath
