""" -*- coding: UTF-8 -*-
Handle model operations
"""
import glob
import os
import json
import re
import shutil
import urllib.parse
import uuid
from PIL import Image
import piexif
import piexif.helper
from modules import shared
from modules import paths_internal
from . import catalog
from . import civitai
from . import downloader
from . import util


# this is the default root path
ROOT_PATH = paths_internal.data_path
MODELS_PATH = getattr(paths_internal, "models_path", None) or os.path.join(ROOT_PATH, "models")

EXTS = (".bin", ".pt", ".safetensors", ".sft", ".ckpt", ".gguf", ".zip")
CIVITAI_EXT = ".info"
SDWEBUI_EXT = ".json"

_DEFAULT_CONTROLNET_DIR = os.path.join(MODELS_PATH, "ControlNet")
if not os.path.isdir(_DEFAULT_CONTROLNET_DIR) and os.path.isdir(os.path.join(MODELS_PATH, "Controlnet")):
    _DEFAULT_CONTROLNET_DIR = os.path.join(MODELS_PATH, "Controlnet")

"""
If command line arguement is used to change model folder,
then model folder is in absolute path, not based on this root path anymore.
so to make extension work with those absolute model folder paths, model
folder also need to be in absolute path
"""
folders = {
    "ti": os.path.join(ROOT_PATH, "embeddings"),
    "hyper": os.path.join(MODELS_PATH, "hypernetworks"),
    "ckp": os.path.join(MODELS_PATH, "Stable-diffusion"),
    "lora": os.path.join(MODELS_PATH, "Lora"),
    "lycoris": os.path.join(MODELS_PATH, "LyCORIS"),
    "vae": os.path.join(MODELS_PATH, "VAE"),
    # ---
    "controlnet": _DEFAULT_CONTROLNET_DIR,
    "detection": os.path.join(MODELS_PATH, "adetailer"),
    # ---
}


def _iter_raw_dirs(raw):
    if raw is None:
        return
    if isinstance(raw, (list, tuple, set)):
        for item in raw:
            yield from _iter_raw_dirs(item)
        return
    if isinstance(raw, os.PathLike):
        raw = os.fspath(raw)
    if isinstance(raw, str):
        for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
                s = s[1:-1].strip()
            if s:
                yield os.path.expanduser(os.path.expandvars(s))


def _first_existing_dir(raw):
    model_dirs = _get_model_dirs_module()
    for candidate in _iter_raw_dirs(raw):
        if model_dirs is not None and hasattr(model_dirs, "probe_path"):
            try:
                if model_dirs.probe_path(candidate, check_write=False).ok:
                    return candidate
                continue
            except Exception:
                pass
        if os.path.isdir(candidate):
            return candidate
    return None


def _get_model_dirs_module():
    try:
        from modules import model_dirs
        return model_dirs
    except Exception:
        return None


def _extra_setting_dirs(opt_key: str) -> list[str]:
    model_dirs = _get_model_dirs_module()
    if model_dirs is not None and hasattr(model_dirs, "extra_setting_dirs"):
        try:
            return list(model_dirs.extra_setting_dirs(opt_key))
        except Exception:
            pass
    opts = getattr(shared, "opts", None)
    if opts is None:
        return []
    raw = getattr(opts, opt_key, None)
    if not raw and isinstance(getattr(opts, "data", None), dict):
        raw = opts.data.get(opt_key, "")
    return list(_iter_raw_dirs(raw))


def _dedupe_configured_dirs(candidates) -> list[str]:
    """Deduplicate configured candidate directories without blocking I/O or pre-filtering by scan health."""
    raw_list = [c for c in _iter_raw_dirs(candidates) if c]
    if not raw_list:
        return []

    model_dirs = _get_model_dirs_module()
    if model_dirs is not None and hasattr(model_dirs, "dedupe_real"):
        try:
            return list(model_dirs.dedupe_real(raw_list))
        except Exception:
            pass

    out = []
    seen = set()
    for path in raw_list:
        key = util.lexical_file_path(path) or path
        if key not in seen:
            seen.add(key)
            out.append(path)
    return out


def _dedupe_existing_dirs(candidates, role: str | None = None) -> list[str]:
    raw_list = [c for c in _iter_raw_dirs(candidates) if c]
    if not raw_list:
        return []

    model_dirs = _get_model_dirs_module()
    if model_dirs is not None and hasattr(model_dirs, "filter_available_dirs"):
        try:
            return list(model_dirs.filter_available_dirs(raw_list, role=role, warn=False))
        except Exception:
            pass

    out = []
    seen = set()
    for path in raw_list:
        if not os.path.isdir(path):
            continue
        try:
            key = os.path.realpath(path)
        except OSError:
            key = os.path.abspath(path)
        if key not in seen:
            seen.add(key)
            out.append(path)
    return out


def _collect_configured_model_folders(model_type: str, include_lycoris: bool = True) -> tuple[list[str], str | None]:
    """
    Collect all configured directories for `model_type`, combining the default
    folder, CLI flags (including multi-dir flags), and reForge Settings extra
    model directories without performing blocking I/O or health pre-filtering.
    """
    if model_type not in folders:
        return [], None

    cmd_opts = getattr(shared, "cmd_opts", None)
    opts = getattr(shared, "opts", None)
    model_dirs = _get_model_dirs_module()
    candidates = []
    role = None

    primary = folders.get(model_type)
    if primary:
        candidates.append(primary)

    if model_type == "ckp":
        role = "checkpoint"
        candidates.append(os.path.join(MODELS_PATH, "Stable-diffusion"))
        if model_dirs is not None and hasattr(model_dirs, "ckpt_extra_dirs"):
            candidates.extend(model_dirs.ckpt_extra_dirs())
        else:
            if cmd_opts is not None:
                candidates.extend(_iter_raw_dirs(getattr(cmd_opts, "ckpt_dir", None)))
                candidates.extend(_iter_raw_dirs(getattr(cmd_opts, "ckpt_dirs", None)))
            candidates.extend(_extra_setting_dirs("extra_ckpt_dirs"))

        if getattr(opts, "dit_checkpoints", False):
            candidates.append(os.path.join(MODELS_PATH, "diffusion_models"))
            candidates.append(os.path.join(MODELS_PATH, "unet"))
            if model_dirs is not None and hasattr(model_dirs, "diffusion_models_dirs"):
                candidates.extend(model_dirs.diffusion_models_dirs())
            else:
                if cmd_opts is not None:
                    candidates.extend(_iter_raw_dirs(getattr(cmd_opts, "diffusion_models_dir", None)))
                candidates.extend(_extra_setting_dirs("extra_diffusion_models_dirs"))

    elif model_type == "lora":
        role = "lora"
        candidates.append(os.path.join(MODELS_PATH, "Lora"))
        candidates.append(os.path.join(MODELS_PATH, "loras"))
        if model_dirs is not None and hasattr(model_dirs, "lora_dirs"):
            candidates.extend(model_dirs.lora_dirs())
        else:
            if cmd_opts is not None:
                candidates.extend(_iter_raw_dirs(getattr(cmd_opts, "lora_dir", None)))
                candidates.extend(_iter_raw_dirs(getattr(cmd_opts, "lora_dirs", None)))
            candidates.extend(_extra_setting_dirs("extra_lora_dirs"))

        if include_lycoris:
            lyco_candidates, _ = _collect_configured_model_folders("lycoris", include_lycoris=False)
            candidates.extend(lyco_candidates)

    elif model_type == "lycoris":
        role = "lora"
        if util.get_opts("ch_dl_lyco_to_lora"):
            lora_candidates, _ = _collect_configured_model_folders("lora", include_lycoris=False)
            candidates.extend(lora_candidates)
        else:
            candidates.append(os.path.join(MODELS_PATH, "LyCORIS"))
            if cmd_opts is not None:
                candidates.extend(_iter_raw_dirs(getattr(cmd_opts, "lyco_dir", None)))
                candidates.extend(_iter_raw_dirs(getattr(cmd_opts, "lyco_dir_backcompat", None)))

    elif model_type == "vae":
        role = "vae"
        candidates.append(os.path.join(MODELS_PATH, "VAE"))
        candidates.append(os.path.join(MODELS_PATH, "vae"))
        if model_dirs is not None and hasattr(model_dirs, "vae_dirs"):
            candidates.extend(model_dirs.vae_dirs())
        else:
            if cmd_opts is not None:
                candidates.extend(_iter_raw_dirs(getattr(cmd_opts, "vae_dir", None)))
                candidates.extend(_iter_raw_dirs(getattr(cmd_opts, "vae_dirs", None)))
            candidates.extend(_extra_setting_dirs("extra_vae_dirs"))

    elif model_type == "ti":
        candidates.append(os.path.join(ROOT_PATH, "embeddings"))
        if cmd_opts is not None:
            candidates.extend(_iter_raw_dirs(getattr(cmd_opts, "embeddings_dir", None)))
        try:
            import sys
            sd_hijack = sys.modules.get("modules.sd_hijack")
            emb_db = getattr(getattr(sd_hijack, "model_hijack", None), "embedding_db", None)
            emb_dirs = getattr(emb_db, "embedding_dirs", None)
            if isinstance(emb_dirs, dict):
                candidates.extend(emb_dirs.keys())
        except Exception:
            pass

    elif model_type == "controlnet":
        role = "controlnet"
        candidates.append(os.path.join(MODELS_PATH, "ControlNet"))
        candidates.append(os.path.join(MODELS_PATH, "Controlnet"))
        if model_dirs is not None and hasattr(model_dirs, "controlnet_extra_dirs"):
            candidates.extend(model_dirs.controlnet_extra_dirs())
        else:
            if cmd_opts is not None:
                candidates.extend(_iter_raw_dirs(getattr(cmd_opts, "controlnet_dir", None)))
            candidates.extend(_extra_setting_dirs("control_net_models_path"))

    elif model_type == "detection":
        role = "detection"
        candidates.append(os.path.join(MODELS_PATH, "adetailer"))
        candidates.append(os.path.join(MODELS_PATH, "detection"))
        if model_dirs is not None and hasattr(model_dirs, "extra_dirs_for_role"):
            candidates.extend(model_dirs.extra_dirs_for_role("detection"))
        else:
            if cmd_opts is not None:
                candidates.extend(_iter_raw_dirs(getattr(cmd_opts, "detection_dir", None)))
            candidates.extend(_extra_setting_dirs("extra_detection_dirs"))

    elif model_type == "hyper":
        candidates.append(os.path.join(MODELS_PATH, "hypernetworks"))
        if cmd_opts is not None:
            candidates.extend(_iter_raw_dirs(getattr(cmd_opts, "hypernetwork_dir", None)))

    return candidates, role


def get_configured_model_folders(model_type: str, include_lycoris: bool = True) -> list[str]:
    """
    Return all configured directories for `model_type` without pre-filtering out
    previously timed-out/degraded roots, so bounded scan coordinators (catalog_scan)
    can revalidate recovered roots on Refresh while preserving timeout read barriers.
    """
    candidates, _role = _collect_configured_model_folders(model_type, include_lycoris=include_lycoris)
    return _dedupe_configured_dirs(candidates)


def get_model_folders(model_type: str, include_lycoris: bool = True) -> list[str]:
    """
    Return all currently available directories for `model_type`, combining the
    default folder, CLI flags (including multi-dir flags), and reForge Settings
    extra model directories. Evaluated dynamically so Settings edits apply
    without restarting WebUI.
    """
    candidates, role = _collect_configured_model_folders(model_type, include_lycoris=include_lycoris)
    return _dedupe_existing_dirs(candidates, role=role)


class VersionMismatchException(Exception):
    """ Used for version comarison failures """

    def __init__(self, value):
        self.value = value

    def __str__(self):
        return repr(self.value)


def get_model_info_paths(model_path):
    """
    Retrieve model info paths
    return: (info_file:str, sd15_file:str)
    """
    base, _ = os.path.splitext(model_path)
    info_file = f"{base}{civitai.SUFFIX}{CIVITAI_EXT}"
    sd15_file = f"{base}{SDWEBUI_EXT}"
    return (info_file, sd15_file)


def local_image(model_info, img):
    """
    Check if a model_info already has a local download for the given image.
    return: The path to the local image, if it exists, otherwise None.
    """
    if "url" not in img:
        raise ValueError("No URL to fetch the image.")
    if "images" not in model_info:
        return None

    for eimg in model_info["images"]:
        if "url" not in eimg:
            continue
        if img["url"] == eimg["url"]:
            return eimg.get("local_file", None)

    return None


def next_example_image_path(model_path):
    """
    Find the next nonexistent path that can be used to store an example image.
    return: path:str
    """
    base_path, _ = os.path.splitext(model_path)
    i = 0
    while glob.glob(f"{base_path}.example.{i}.*"):
        i += 1
    return f"{base_path}.example.{i}"


# get custom model path
def get_custom_model_folder():
    """
    Update extra network directories with user-specified values.
    """
    util.printD("Get Custom Model Folder")

    cmd_opts = getattr(shared, "cmd_opts", None)
    if cmd_opts is None:
        return

    for key, attr in (
        ("ti", "embeddings_dir"),
        ("hyper", "hypernetwork_dir"),
        ("ckp", "ckpt_dir"),
        ("lora", "lora_dir"),
        ("vae", "vae_dir"),
        ("controlnet", "controlnet_dir"),
        ("detection", "detection_dir"),
    ):
        found = _first_existing_dir(getattr(cmd_opts, attr, None))
        if found:
            folders[key] = found

    if util.get_opts("ch_dl_lyco_to_lora"):
        folders["lycoris"] = folders["lora"]
        return

    lyco = _first_existing_dir(getattr(cmd_opts, "lyco_dir", None))
    if not lyco:
        lyco = _first_existing_dir(getattr(cmd_opts, "lyco_dir_backcompat", None))
    if lyco:
        folders["lycoris"] = lyco


def locate_model_from_partial(root, model_name):
    """
        Tries to locate a model if the extension
        doesn't match the metadata
    """

    util.printD(model_name)

    for ext in EXTS:
        filename = os.path.join(root, f"{model_name}{ext}")
        if os.path.isfile(filename):
            return filename

    try:
        for entry in os.listdir(root):
            base, ext = os.path.splitext(entry)
            if base == model_name and ext.lower() in EXTS:
                candidate = os.path.join(root, entry)
                if os.path.isfile(candidate):
                    return candidate
    except OSError:
        pass

    return None


def _helper_block(data):
    extensions = data.get("extensions") if isinstance(data, dict) else None
    block = extensions.get(util.SHORT_NAME) if isinstance(extensions, dict) else None
    return block if isinstance(block, dict) else {}


def is_metadata_skeleton(data):
    """Recognize explicit Helper placeholders only, never a real version with sparse metadata."""
    return (
        isinstance(data, dict)
        and not data.get("id") and not data.get("modelId")
        and (data.get("skeleton_file") is True or _helper_block(data).get("skeleton_file") is True)
    )


_MISSING = object()


def _read_metadata(path):
    """Distinguish absent files from unreadable, malformed or unrelated non-object JSON."""
    if not os.path.isfile(path):
        return None if os.path.lexists(path) else _MISSING
    data = load_model_info(path)
    return data if isinstance(data, dict) else None


def _outdated(data, compat_version):
    version = _helper_block(data).get("version")
    try:
        return not version or util.newer_version(compat_version, version)
    except (ValueError, TypeError):
        return False


def _checked_autov3(info):
    block = _helper_block(info)
    attempts = block.get("lookup_attempts")
    if isinstance(attempts, list):
        return "AutoV3" in attempts or block.get("autov3_unavailable") is True
    # The previous AutoV3-only setting recorded the hash in the placeholder.
    for item in info.get("files") or ():
        hashes = item.get("hashes") if isinstance(item, dict) else None
        if isinstance(hashes, dict) and re.fullmatch(r"[0-9a-fA-F]{12}", str(hashes.get("AutoV3", ""))):
            return True
    return False


def metadata_needed(info_file, sd15_file, refetch_old, retry_not_found=False, *, allow_autov3=False):
    info = _read_metadata(info_file)
    if info is _MISSING:
        return True
    if info is None:
        raise ValueError("Invalid or unreadable Civitai metadata")
    if is_metadata_skeleton(info):
        # An old SHA-only 404 is incomplete under the new lookup policy.
        return (retry_not_found or info.get("lookup_status") != "not_found"
                or (allow_autov3 and not _checked_autov3(info)))
    if refetch_old and _outdated(info, util.COMPAT_VERSION_CIVITAI):
        return True
    if info.get("parent_metadata_missing") is True:
        return True
    if not util.get_opts("ch_dl_webui_metadata"):
        return False
    webui = _read_metadata(sd15_file)
    return (
        webui is _MISSING or _helper_block(webui).get("skeleton_file") is True
        or (refetch_old and bool(_helper_block(webui)) and _outdated(webui, util.COMPAT_VERSION_SDWEBUI))
    )


def metadata_to_reuse(info_file, refetch_old):
    """When only the WebUI companion needs repair, use the local version instead of the API."""
    info = _read_metadata(info_file)
    if not isinstance(info, dict) or not info.get("id") or not info.get("modelId"):
        return None
    if info.get("parent_metadata_missing") is True or not isinstance(info.get("model"), dict):
        return None
    if refetch_old and _outdated(info, util.COMPAT_VERSION_CIVITAI):
        return None
    return info


def _merge_recovery(old, fresh):
    """Retain user fields and other extensions when replacing a Helper placeholder."""
    merged = {**old, **fresh}
    for key in ("description", "notes", "activation text", "trainedWords", "preferred weight", "vae", "sd version"):
        if old.get(key) not in (None, "", []) and not (key == "sd version" and old[key] == "Unknown"):
            merged[key] = old[key]
    if "model" in fresh:
        parent = old.get("model") or {}
        merged["model"] = {**parent, **fresh["model"]}
        if parent.get("description"):
            merged["model"]["description"] = parent["description"]
    local = {img["url"]: img for img in old.get("images") or []
             if isinstance(img, dict) and img.get("url") and img.get("local_file")}
    if local:
        images = []
        for image in fresh.get("images") or []:
            saved = local.pop(image.get("url"), None)
            images.append({**image, "local_file": saved["local_file"]} if saved else image)
        merged["images"] = [*images, *local.values()]
    merged.pop("skeleton_file", None)
    merged.pop("lookup_status", None)
    merged["extensions"] = {
        **fresh["extensions"], **(old.get("extensions") or {}),
        util.SHORT_NAME: {**_helper_block(old), **_helper_block(fresh)},
    }
    return merged


def verify_overwrite_eligibility(path, new_data):
    """
    Verifies a file is valid to be overwritten
    Throws an error if the model ID does not match the new version's model ID
    return: True if valid, False if not.
    """
    if not os.path.isfile(path):
        return True

    with open(path, "r") as file:
        old_data = json.load(file)

    if str(path).endswith(".civitai.info"):
        new_id = new_data.get("id", "")
        old_id = old_data.get("id", "")
        if old_id and str(new_id) != str(old_id):
            raise VersionMismatchException(
                f"New metadata id ({new_id}) does not match old metadata id ({old_id})"
            )

    new_description = new_data.get("description", "")
    old_description = old_data.get("description", "")
    if new_description == "" and old_description != "":
        util.printD(
            f"New description is blank while old description contains data. Skipping {path}"
        )
        return False

    return True


def write_info(data, path, info_type):
    """ Writes model info to a file """
    util.printD(f"Write model {info_type} info to file: {path}")
    target = os.path.realpath(path)
    temp = os.path.join(os.path.dirname(target), f".ch-{uuid.uuid4().hex}.tmp")
    stream = open(temp, "x", encoding="utf-8")
    try:
        with stream:
            json.dump(data, stream, indent=4)
        if os.path.isfile(target):
            shutil.copymode(target, temp)
        os.replace(temp, target)
    except BaseException:
        os.unlink(temp)
        raise


def process_model_info(model_path, model_info, model_type="ckp", refetch_old=False, *, lookup=None):
    """
    Write model info to file

    SD1.5 Webui added saving model information to JSON files.
    Much of this extension's metadata management is replicated
    by this new functionality, including automatically adding
    activator keywords to the prompt. It also provides a much
    cleaner UI than civitai (not a high bar to clear) to
    simply read a model's description.

    So why not populate it with useful information?

    Returns True if successful, otherwise an error message.
    """

    if model_info is None:
        util.printD("Failed to get model info.")
        return

    info_file, sd15_file = get_model_info_paths(model_path)
    existing_info = _read_metadata(info_file)
    if existing_info is None:
        return
    if existing_info is not _MISSING and is_metadata_skeleton(model_info):
        if is_metadata_skeleton(existing_info) and model_info.get("lookup_status") == "not_found":
            if lookup:
                # Preserve user fields and record both attempts even when neither matched.
                existing_info.setdefault("extensions", {}).setdefault(util.SHORT_NAME, {}).update(lookup)
            write_info({**existing_info, "lookup_status": "not_found"}, info_file, "civitai")
        return
    if existing_info is not _MISSING:
        if not model_info.get("id") or not model_info.get("modelId"):
            return
        for key in ("id", "modelId"):
            if existing_info.get(key) and str(existing_info[key]) != str(model_info.get(key)):
                util.printD(f"Skipping mismatched {key} in {info_file}")
                return

    recover_parent = existing_info is not _MISSING and existing_info.get("parent_metadata_missing") is True
    if recover_parent and model_info.get("parent_metadata_missing") is True:
        return

    clean_html = util.get_opts("ch_clean_html")

    parent = model_info["model"]

    description = parent.get("description", "")
    if description and clean_html:
        description = util.trim_html(description)
    parent["description"] = description

    version_description = model_info.get("description", "")
    if version_description and clean_html:
        version_description = util.trim_html(version_description)
    model_info["description"] = version_description

    # Keep local lookup provenance separate from Civitai's remote file hashes.
    # Rebuilding a missing WebUI sidecar also retains the original match method.
    previous = _helper_block(model_info)
    model_info["extensions"] = util.create_extension_block(
        model_info.get("extensions"), model_info.get("skeleton_file", False)
    )
    if lookup:
        _helper_block(model_info).update(lookup)
    elif "lookup_attempts" in previous:
        for key in ("lookup_method", "lookup_attempts", "local_sha256", "local_autov3", "autov3_unavailable"):
            if key in previous:
                _helper_block(model_info)[key] = previous[key]

    # Download preview images locally, for other extensions to display without
    # depending on civitai being up, or an internet connection at all.
    updated = False
    if util.get_opts("ch_download_examples"):
        images = model_info.get("images", [])

        for img in images:
            url = img.get("url", None)


            nsfw_preview_threshold = util.get_opts("ch_nsfw_threshold")
            rating = img.get("nsfwLevel", 32)
            if rating > 1:
                if civitai.NSFW_LEVELS[nsfw_preview_threshold] < rating:
                    continue

            if url:
                existing_dl = None if existing_info is _MISSING else local_image(existing_info, img)
                if existing_dl:
                    # Ensure it's set in the new model info.
                    img["local_file"] = existing_dl

                else:
                    # Fetch it, save it, set it in the model info.
                    path = urllib.parse.urlparse(url).path
                    _, ext = os.path.splitext(path)
                    outpath = next_example_image_path(model_path) + ext

                    for result in downloader.dl_file(
                            url,
                            folder=os.path.dirname(outpath),
                            filename=os.path.basename(outpath)):
                        if not isinstance(result, str):
                            success, output = result
                            break

                    if not success:
                        downloader.error(url, "Failed to download model image.")
                        continue

                    img["local_file"] = outpath
                    updated = True

    if updated and existing_info is not _MISSING:
        by_url = {img["url"]: img for img in existing_info.get("images", []) if img.get("url")}
        for image in images:
            if image.get("local_file") and image.get("url"):
                if image["url"] in by_url:
                    by_url[image["url"]]["local_file"] = image["local_file"]
                else:
                    existing_info.setdefault("images", []).append(image)

    if existing_info is _MISSING:
        write_info(model_info, info_file, "civitai")
    elif is_metadata_skeleton(existing_info):
        write_info(_merge_recovery(existing_info, model_info), info_file, "civitai")
    elif recover_parent:
        # A parent retry must not replace version data or locally downloaded images.
        recovered = dict(existing_info)
        recovered.pop("parent_metadata_missing", None)
        recovered.pop("parent_metadata_error", None)
        if lookup:
            recovered.setdefault("extensions", {}).setdefault(util.SHORT_NAME, {}).update(lookup)
        if "creator" in model_info and existing_info.get("creator") in (None, "", "{}", {}):
            recovered["creator"] = model_info["creator"]
        recovered["model"] = {**parent, **{k: v for k, v in existing_info["model"].items() if v not in (None, "")}}
        write_info(recovered, info_file, "civitai")
    elif refetch_old and _outdated(existing_info, util.COMPAT_VERSION_CIVITAI):
        if verify_overwrite_eligibility(info_file, model_info):
            write_info(_merge_recovery(existing_info, model_info), info_file, "civitai")
    elif updated:
        write_info(existing_info, info_file, "civitai")

    if not util.get_opts("ch_dl_webui_metadata"):
        return

    webui = _read_metadata(sd15_file)
    if webui is None:
        return
    if webui is not _MISSING and _helper_block(webui).get("skeleton_file") is not True:
        if recover_parent and _helper_block(webui) and not webui.get("description") and description:
            write_info({**webui, "description": description}, sd15_file, "webui")
        elif refetch_old and _helper_block(webui) and _outdated(webui, util.COMPAT_VERSION_SDWEBUI):
            process_sd15_info(sd15_file, model_info, parent, model_type, refetch_old, webui)
        return

    process_sd15_info(sd15_file, model_info, parent, model_type, refetch_old, webui)


def process_sd15_info(sd15_file, model_info, parent, model_type, refetch_old, webui=_MISSING):
    """ Creates/Processes [model_name].json """

    # sd v1.5 model info file
    sd_data = {}

    sd_data["description"] = parent.get("description", "")

    # I suppose notes are more for user notes, but populating it
    # with potentially useful information about this particular
    # version of the model is fine too, right? The user can
    # always replace these if they're unneeded or add to them
    version_info = model_info.get("description", None)
    if version_info is not None:
        sd_data["notes"] = version_info

    # AFAIK civitai model versions are currently:
    # SD 1.4, SD 1.5, SD 2.0, SD 2.0 786, SD 2.1, SD 2.1 786
    # SD 2.1 Unclip, SDXL 0.9, SDXL 1.0, and Other.
    # Conveniently, the 4th character is all we need for webui.
    #
    # INFO: On Civitai, all models list base model/"sd version".
    # The SD WebUI interface only displays them for Lora/Lycoris.
    #
    # I'm populating the field anyways in hopes it eventually gets
    # added.
    base_model = model_info.get("baseModel", None)
    sd_version = 'Unknown'
    if base_model:
        version = None
        try:
            version = base_model[3]
        except IndexError:
            version = 0

        sd_version = {
            "1": 'SD1',
            "2": 'SD2',
            "L": 'SDXL',
        }.get(version, 'Unknown')

    sd_data["sd version"] = sd_version

    for filedata in model_info.get("files") or []:
        if filedata.get("type") == "VAE" and filedata.get("name"):
            sd_data["vae"] = filedata["name"]

    # INFO: On Civitai, all non-checkpoint models can have trained words.
    # The SD WebUI interface only displays them for Lora/Lycoris.
    # I'm populating the field anyways in hopes it eventually gets
    # added.
    #
    # "trained words" usage is inconsistent among model authors.
    # Some use each entry as an individual activator, while others
    # use them as entire prompts
    activator = model_info.get("trainedWords", [])
    if (activator and activator[0]):
        if "," in activator[0]:
            # assume trainedWords is a prompt list

            # webui does not support newlines in activator text
            # so this is the best hinting I can give the user at the
            # moment that these are mutually-exclusive prompts.
            sd_data["activation text"] = " || ".join(activator)
        else:
            # assume trainedWords are single keywords
            sd_data["activation text"] = ", ".join(activator)

    # Sadly, Civitai does not provide default weight information,
    # So 0 disables this functionality on webui's end and uses
    # the user's global setting
    if model_type in ["lora", "lycoris"]:
        sd_data["preferred weight"] = 0

    sd_data["extensions"] = model_info["extensions"]

    if _helper_block(webui):
        if not is_metadata_skeleton(model_info):
            write_info(_merge_recovery(webui, sd_data), sd15_file, "webui")
    elif refetch_old:
        if verify_overwrite_eligibility(sd15_file, sd_data):
            write_info(sd_data, sd15_file, "webui")
    else:
        write_info(sd_data, sd15_file, "webui")


def load_model_info(path):
    """ Opens a JSON file and loads its JSON """
    model_info = None
    with open(os.path.realpath(path), 'r') as json_file:
        try:
            model_info = json.load(json_file)
        except ValueError:
            util.printD(f"Selected file is not json: {path}")
            return None

    return model_info


def get_potential_model_preview_files(model_path, all_prevs=False):
    """
    Find existing preview images, if any.

    Extensions from `find_preview` method in webui `modules/ui_extra_networks.py`
    gif added in webui commit c602471b85d270e8c36707817d9bad92b0ff991e

    return: preview_files
    """
    preview_exts = ["png", "jpg", "jpeg", "webp", "gif"]
    preview_files = []

    base, _ = os.path.splitext(model_path)

    for ext in preview_exts:
        if all_prevs:
            preview_files.append(f"{base}.{ext}")
        preview_files.append(f"{base}.preview.{ext}")

    return preview_files


def has_sibling_model_same_stem(model_path: str) -> bool:
    """Return True if another model file with the same stem exists in the same directory."""
    if not model_path:
        return False
    directory = os.path.dirname(os.path.abspath(model_path))
    filename = os.path.basename(model_path)
    stem, _ = os.path.splitext(filename)
    if not stem or not directory:
        return False

    allowed_exts = {ext.lower() for ext in EXTS}
    case_sensitive = os.name != "nt"
    stem_cmp = stem if case_sensitive else stem.casefold()
    filename_cmp = filename if case_sensitive else filename.casefold()

    try:
        with os.scandir(directory) as it:
            for entry in it:
                name = entry.name
                name_cmp = name if case_sensitive else name.casefold()
                if name_cmp == filename_cmp:
                    continue
                cand_stem, cand_ext = os.path.splitext(name)
                if cand_ext.lower() not in allowed_exts:
                    continue
                cand_stem_cmp = cand_stem if case_sensitive else cand_stem.casefold()
                if cand_stem_cmp != stem_cmp:
                    continue
                cand_path = os.path.join(directory, name)
                if os.path.lexists(cand_path) and (os.path.islink(cand_path) or os.path.isfile(cand_path)):
                    return True
    except OSError:
        # Fail safe: preserve shared sidecars when directory cannot be inspected
        return True

    return False


def get_model_files_from_model_path(model_path):
    """ return: list of paths (preserving shared sidecars when a same-stem sibling model exists) """
    if not model_path:
        return []

    if not os.path.lexists(model_path):
        return []

    if has_sibling_model_same_stem(model_path):
        util.printD(f"Preserving shared sidecar/preview files for {model_path} because a same-stem sibling model exists")
        return [model_path]

    base, _ = os.path.splitext(model_path)

    info_file, sd15_file = get_model_info_paths(model_path)
    user_preview_path = f"{base}.png"

    paths = [model_path, info_file, sd15_file, user_preview_path]
    preview_paths = get_potential_model_preview_files(model_path)

    paths = paths + preview_paths

    out = []
    seen = set()
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        if os.path.lexists(path) and (os.path.islink(path) or os.path.isfile(path)):
            out.append(path)
    return out


build_catalog = catalog.build_catalog
get_in_memory_core_catalog = catalog.get_in_memory_core_catalog
resolve_model = catalog.resolve_model
verify_entry_identity_live = catalog.verify_entry_identity_live
has_surviving_duplicate_copy = catalog.has_surviving_duplicate_copy
make_canonical_id = util.make_canonical_id


def get_model_names_by_type(model_type: str) -> list:
    """
    Get disambiguated model display names by model type using the unified catalog.
    parameter: model_type - string
    return: model name list
    """
    return [entry.display_name for entry in catalog.build_catalog(model_type)]


def get_model_path_by_type_and_name(model_type: str, model_name: str) -> str:
    """ return: model_path:str matching model_name/canonical_id and model_type (None if ambiguous or missing) """
    util.printD("Run get_model_path_by_type_and_name")
    if not model_name:
        util.printD("model name can not be empty")
        return None

    if model_type not in folders:
        util.printD(f"unknown model_type: {model_type}")
        return None

    res = catalog.resolve_model(
        model_type,
        model_name,
        allow_filename_match=True,
        strict_hash=False,
        revalidate_disk=False,
    )
    model_path = res.entry.path if res.entry else None

    msg = util.indented_msg(f"""
        Got following info:
        {model_path=}
        status={res.status}
    """)
    util.printD(msg)
    if res.reason:
        util.printD(res.reason)

    return model_path


def get_model_path_by_search_term(
    model_type,
    search_term,
    *,
    model_path_hint=None,
    canonical_id_hint=None,
    expected_hash=None,
    strict_hash=False,
    revalidate_disk=False,
):
    """
    Resolve a model path through the unified catalog resolution path.
    Never uses basename fallback; cancels on ambiguity, disconnected root, or hash mismatch.
    """
    util.printD(f"Search model of {search_term} in {model_type}")
    if folders.get(model_type, None) is None:
        util.printD("Unknown model type: " + str(model_type))
        return None

    if not search_term and not model_path_hint and not canonical_id_hint:
        return None

    res = catalog.resolve_model(
        model_type,
        search_term or "",
        model_path_hint=model_path_hint,
        canonical_id_hint=canonical_id_hint,
        expected_hash=expected_hash,
        allow_filename_match=False,
        strict_hash=strict_hash,
        revalidate_disk=revalidate_disk,
    )

    model_folder = res.entry.root if res.entry else None
    model_sub_path = res.entry.relpath if res.entry else None
    model_path = res.entry.path if res.entry else None

    msg = util.indented_msg(f"""
        Got following info:
        {model_folder=}
        {model_sub_path=}
        {model_path=}
        status={res.status}
    """)
    util.printD(msg)

    if not model_path or not os.path.isfile(model_path):
        util.printD(f"Can not find model file: {model_path} ({res.reason})")
        return None

    return model_path


# pattern = re.compile(r"\s*([^:,]+):\s*([^,]+)")

# def sd_format(data):
#     """
#     Parse image exif data for image creation parameters.
#
#     return parameters:dict or None
#     """
#
#     if not data:
#         return None
#
#     prompt = ""
#     negative = ""
#     setting = ""
#
#     steps_index = data.find("\nSteps:")
#
#     if steps_index != -1:
#         prompt = data[:steps_index].strip()
#         setting = data[steps_index:].strip()
#
#     if "Negative prompt:" in data:
#         prompt_index = data.find("\nNegative prompt:")
#
#         if steps_index != -1:
#             negative = data[
#                 prompt_index + len("Negative prompt:") + 1 : steps_index
#             ].strip()
#
#         else:
#             negative = data[
#                 prompt_index + len("Negative prompt:") + 1 :
#             ].strip()
#
#         prompt = data[:prompt_index].strip()
#
#     elif steps_index == -1:
#         prompt = data
#
#     setting_dict = dict(re.findall(pattern, setting))
#
#     data = {
#          "prompt": prompt,
#          "negative": negative,
#          "Steps": setting_dict.get("Steps", ""),
#          "Sampler": setting_dict.get("Sampler", ""),
#          "CFG_scale": setting_dict.get("CFG scale", ""),
#          "Seed": setting_dict.get("Seed", ""),
#          "Size": setting_dict.get("Size", ""),
#     }
#
#     return data


# def parse_image(image_file):
#     """
#     Read image exif for userComment entry.
#     return: userComment:str
#     """
#     data = None
#     with Image.open(image_file) as image:
#         if image.format == "PNG":
#             # However, unlike other image formats, EXIF data is not
#             # guaranteed to be present in info until load() has been called.
#             # https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#png
#             image.load()
#             data = image.info.get("parameters")
#
#         elif image.format in ["JPEG", "WEBP"]:
#             try:
#                 usercomment = piexif.ExifIFD.UserComment
#                 exif = image.info.get("exif")
#                 if not exif:
#                     return None
#                 jpegexif = piexif.load(exif) or {}
#                 data = piexif.helper.UserComment.load(
#                     jpegexif.get("Exif", {}).get(usercomment, None)
#                 )
#
#             except (ValueError, TypeError):
#                 util.printD("Failed to parse image exif.")
#                 return None
#
#     return data


# def get_remote_image_info(img_src):
#     """
#     Download a remote image and parse out its creation parameters
#
#     return parameters:dict or None
#     """
#     # anti-DDOS protection
#     util.delay(0.2)
#
#     success, response = downloader.request_get(img_src)
#
#     if not success:
#         return None
#
#     image_file = response.raw
#     try:
#         data = parse_image(image_file)
#
#     except OSError: #, UnidentifiedImageError
#         util.printD("Failed to open image.")
#         return None
#
#     if not data:
#         return None
#
#     sd_data = sd_format(data)
#     return sd_data


# def update_civitai_info_image_meta(filename):
#     """
#     Read model metadata and update missing image creation parameters,
#     if available.
#     """
#     need_update = False
#     data = {}
#
#     if not os.path.isfile(filename):
#         return
#
#     with open(filename, 'r') as model_json:
#         data = json.load(model_json)
#
#     for img in data.get('images', []):
#
#         nsfw_preview_threshold = util.get_opts("ch_nsfw_threshold")
#         rating = img.get("nsfwLevel", 32)
#         if rating > 1:
#             if civitai.NSFW_LEVELS[nsfw_preview_threshold] < rating:
#                 continue
#
#         metadata = img.get('meta', None)
#         if not metadata and metadata != {}:
#             url = img.get("url", "")
#             if not url:
#                 continue
#
#             util.printD(f"{filename} missing generation info for {url}. Processing {url}.")
#
#             img_data = get_remote_image_info(url)
#             if not img_data:
#                 util.printD(f"Failed to find generation info on remote image at {url}.")
#
#                 # "mark" image so additional runs will skip it.
#                 img["meta"] = {}
#                 need_update = True
#                 continue
#
#             util.printD(
#                 "The following information will be added to "
#                 f"{filename} for {url}:\n{img_data}"
#             )
#             metadata = img_data
#             img["meta"] = metadata
#
#             need_update = True
#
#     if need_update:
#         with open(filename, 'w') as info_file:
#             json.dump(data, info_file, indent=4)


def scan_civitai_info_image_meta():
    """ Search for *.civitai.info files """
    util.printD("Start Scan_civitai_info_image_meta")
    output = ""
    count = 0

    all_dirs = []
    for model_type in folders:
        all_dirs.extend(get_configured_model_folders(model_type, include_lycoris=False))
    directories = _dedupe_configured_dirs(all_dirs)
    util.printD(f"{directories=}")
    for _origin, files in util.scan_folders_safe(
        directories,
        scope="ch_civitai_info_meta",
        allowed_extensions=[CIVITAI_EXT],
        follow_symlinks=False,
        prune_others=False,
    ):
        for filepath in files:
            if filepath.endswith('.civitai.info'):
                update_civitai_info_image_meta(filepath)
                count = count + 1

    output = f"Done. Scanned {count} files."
    util.printD(output)
    return output
