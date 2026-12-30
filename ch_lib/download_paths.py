"""Civitai download destinations are selected from reForge's configured model roots."""

import os

from modules import shared
from . import model, util


def directories(model_type):
    """Use stable IDs so reordering or removing directories cannot retarget a download."""
    if getattr(shared.cmd_opts, "hide_ui_dir_config", False):
        roots = [model.folders[model_type]]
    else:
        roots = model.get_configured_model_folders(model_type, include_lycoris=False)
    return {util.make_canonical_id(root): root for root in roots}


def directory_choices(model_type):
    hidden = getattr(shared.cmd_opts, "hide_ui_dir_config", False)
    return [("Default" if hidden else root, key) for key, root in directories(model_type).items()]


def subfolders(model_type, directory_id):
    root = directories(model_type).get(directory_id)
    if not root:
        return ["/"]
    return ["/", *sorted(util.get_subfolders(root))]


def valid_filename(name):
    return (isinstance(name, str) and bool(name) and not name.endswith((" ", "."))
            and not any(c in name for c in "/\\:\x00\r\n"))


def _probe(path):
    """Check the live mount before making a directory, including its resolved parent."""
    dirs = model._get_model_dirs_module()
    if dirs is not None and hasattr(dirs, "validate_output_dir"):
        status = dirs.validate_output_dir(path, label="Civitai download")
        if util.lexical_file_path(status.normalized) != util.lexical_file_path(path):
            raise ValueError("Invalid download directory.")
        return status.code == "ok", status.resolved or os.path.realpath(path)
    return os.path.isdir(path), os.path.realpath(path)


def prepare(model_type, directory_id, subfolder):
    """Resolve the submitted ID again at write time. Only legacy requests omit it."""
    if directory_id is None:
        root = model.folders[model_type]
    else:
        root = directories(model_type).get(directory_id)
        if not root:
            raise ValueError("Download directory is no longer configured for this model type. Refresh model info.")

    # Older selectors prefix relative subfolders with a single slash on either OS.
    if not isinstance(subfolder, str):
        raise ValueError("Invalid subfolder.")
    relative = subfolder.replace("\\", "/").removeprefix("/")
    parts = relative.rstrip("/").split("/") if relative else []
    if any(not valid_filename(part) for part in parts):
        raise ValueError("Choose a relative subfolder inside the download directory.")

    exists, real_root = _probe(root)
    if not exists:
        # reForge can start with empty built-in model folders. Never recreate a
        # missing external library, which might be on a disconnected disk.
        builtin = (
            os.path.dirname(root) == model.MODELS_PATH
            and (root == model.folders[model_type] or os.path.basename(root) in ("diffusion_models", "unet", "loras", "vae"))
        )
        if not builtin and root != os.path.join(model.ROOT_PATH, "embeddings"):
            raise ValueError("Download directory is unavailable. Reconnect the drive and retry.")

    folder = os.path.join(root, *parts)
    if parts:
        exists, real_folder = _probe(folder)
        real_root = os.path.normcase(real_root)
        if os.path.commonpath([real_root, os.path.normcase(real_folder)]) != real_root:
            raise ValueError("Subfolder points outside the selected download directory.")
    if not exists:
        os.makedirs(folder, exist_ok=True)
    return folder
