""" -*- coding: UTF-8 -*-
Check for duplicate models.
"""

import os
import html
import json
import traceback
import gradio as gr
from . import util
from . import model
from . import civitai
from . import templates


def scan_for_dups(scan_model_types, cached_hash, progress=gr.Progress()):
    """ Scans model metadata to detect duplicates
        by using the model hash.
    """

    util.printD("Start scan_for_dups")
    output = ""

    # check model types
    if not scan_model_types:
        output = "Model Types is None. Will not scan."
        util.printD(output)
        return output

    model_types = []

    # check type if it is a string
    if isinstance(scan_model_types, str):
        model_types.append(scan_model_types)
    else:
        model_types = scan_model_types

    result = None
    for result in gather_model_data(model_types, cached_hash):
        if isinstance(result, tuple):
            percent, status = result
            progress(percent, desc=status)
    models = result

    dups = check_for_dups(models)
    unverified_counts = count_unverified_models(models)

    output = create_dups_html(dups, unverified_counts=unverified_counts)

    return f"<section class=extra-network-cards>{output}</section>"


def gather_model_data(model_types, cached_hash):
    """ Collects model metadata files and parses them for metadata """

    models = {}

    for model_type in model.folders:
        if model_type not in model_types:
            continue

        combined = []
        seen_lexical = set()
        configured_folders = model.get_configured_model_folders(model_type, include_lycoris=False)
        for model_folder, files in util.scan_folders_safe(
            configured_folders,
            scope=f"ch_dup_{model_type}",
            allowed_extensions=[model.CIVITAI_EXT],
            follow_symlinks=True,
            prune_others=True,
        ):
            suffix = f"{civitai.SUFFIX}{model.CIVITAI_EXT}"
            util.printD(f"Scanning path: {model_folder}")
            for filepath in files:
                filename = os.path.basename(filepath)
                root = os.path.dirname(filepath)
                try:
                    if filename.endswith(suffix):
                        result = None
                        for result in parse_metadata(model_folder, root, filename, suffix, model_type, cached_hash):
                            yield result
                        data = result
                        if data:
                            lex = util.lexical_file_path(data["model_path"])
                            if not lex or lex in seen_lexical:
                                continue
                            seen_lexical.add(lex)
                            combined.append(data)
                except (IndexError, KeyError, ValueError):
                    util.printD(f"Error occurred on file `{filepath}`")
                    traceback.print_exc()
                    util.printD("You can probably ignore this")
                    continue

        models[model_type] = combined

    yield models

def scan_dir(model_folder, model_type, cached_hash):
    """
        Scans dir for models and their metadata using bounded, cycle-safe traversal.
    """

    suffix = f"{civitai.SUFFIX}{model.CIVITAI_EXT}"

    metadata = []
    util.printD(f"Scanning path: {model_folder}")
    for _origin, files in util.scan_folders_safe(
        [model_folder],
        scope=f"ch_dup_{model_type}",
        allowed_extensions=[model.CIVITAI_EXT],
        follow_symlinks=True,
        prune_others=False,
    ):
        for filepath in files:
            filename = os.path.basename(filepath)
            root = os.path.dirname(filepath)
            try:
                if filename.endswith(suffix):
                    for result in parse_metadata(model_folder, root, filename, suffix, model_type, cached_hash):
                        yield result
                    data = result
                    if data:
                        metadata.append(data)

            except (IndexError, KeyError, ValueError):
                util.printD(f"Error occurred on file `{filepath}`")
                traceback.print_exc()
                util.printD("You can probably ignore this")
                continue

    yield metadata


def _relative_subpath(model_path, folder):
    abs_folder = os.path.normpath(os.path.abspath(folder)) if folder else ""
    abs_model = os.path.normpath(os.path.abspath(model_path))
    if abs_folder:
        try:
            if os.path.commonpath([abs_folder, abs_model]) == abs_folder:
                rel = os.path.relpath(abs_model, abs_folder).replace("\\", "/")
                return f"/{rel.lstrip('/')}"
        except ValueError:
            pass
    return f"/{os.path.basename(model_path)}"


def parse_metadata(model_folder, root, filename, suffix, model_type, cached_hash):
    """ Parses model JSON file for hash / other metadata """

    metadata = {}

    filepath = os.path.join(root, filename)
    model_name = filename[:-len(suffix)]

    util.printD(f"Processing {model_name}")

    with open(filepath) as file:
        try:
            model_info = json.load(file)
        except json.JSONDecodeError:
            yield None
            return

    model_file = model_info["files"][0]
    model_ext = model_file["name"].split(".").pop()

    description = None

    # Backwards compatibility with older model info files
    # from pre civitai helper 1.7
    try:
        description = model_info["model"]["description"]
    except (ValueError, KeyError):
        description = model_info.get("description", None)

    if not description:
        description = ""

    model_path = os.path.join(root, f"{model_name}.{model_ext}")

    if not os.path.isfile(model_path):
        model_path = model.locate_model_from_partial(root, model_name)

        if not (model_path and os.path.isfile(model_path)):
            util.printD(f"No model path found for {filepath}")
            yield None
            return

    # AutoV3 excludes the header. Only a local full-file hash (or its
    # revalidated cache entry) can identify a byte-for-byte duplicate.
    if model._helper_block(model_info).get("lookup_method") == "AutoV3":
        model_file = None
    for result in get_hash(model_path, model_file, model_type, cached_hash):
        yield result
    sha256 = result if util.is_valid_sha256(result) else None

    subpath = _relative_subpath(model_path, model_folder)
    metadata = {
        "model_name": model_name,
        "civitai_name": model_info["model"]["name"],
        "description": description,
        "root": model_folder,
        "model_path": model_path,
        "canonical_id": util.make_canonical_id(model_path),
        "subpath": subpath,
        "model_type": model_type,
        "hash": sha256,
        "hash_verified": sha256 is not None,
        "search_term": make_search_term(model_type, model_path, sha256, model_folder=model_folder)
    }

    yield metadata


def get_hash(model_path, model_file, model_type, cached_hash):
    """
        Get or calculate hash of `model_path/model_file`.
        When `cached_hash` is False, bypasses both metadata and disk hash caches for a true recompute.
        Returns a valid uppercase 64-hex SHA256 string, or None when hashing is unavailable/unverified.
    """

    sha256 = None
    if cached_hash and model_file is not None:
        try:
            raw_cached = model_file["hashes"]["SHA256"]
            if util.is_valid_sha256(raw_cached):
                sha256 = raw_cached.strip().upper()
        except (KeyError, ValueError, TypeError, AttributeError):
            pass

        if sha256:
            yield sha256
            return

        util.printD(f"No valid sha256 hash in metadata for {model_file}. \
                \n\tGenerating one. This will be slower")

    model_hash_type = {
        "ckp": "checkpoint",
        "ti": "textual_inversion",
        "hyper": "hypernet",
        "lora": "lora",
        "lycoris": "lycoris"
    }.get(model_type, model_type)

    result = None
    for result in util.gen_file_sha256(
        model_path,
        model_type=model_hash_type,
        use_addnet_hash=False,
        use_cache=bool(cached_hash),
    ):
        yield result

    sha256 = result.strip().upper() if util.is_valid_sha256(result) else None

    yield sha256


def make_search_term(model_type, model_path, sha256, model_folder=None, *, duplicate_mode=False):
    """ Format canonical search term embedding stable lexical ID while keeping valid sha256 as last token. """

    folder = model_folder or model.folders[model_type]
    subpath = _relative_subpath(model_path, folder)
    canonical_id = util.make_canonical_id(model_path)
    clean_sha = sha256.strip().lower() if util.is_valid_sha256(sha256) else ""

    if model_type == "hyper":
        snippet = subpath.split(".")
        if len(snippet) > 1:
            snippet.pop()
        subpath = ".".join(snippet)
        if duplicate_mode and clean_sha:
            return f"{canonical_id} {subpath} chdup {clean_sha}" if canonical_id else f"{subpath} chdup {clean_sha}"
        return f"{canonical_id} {subpath}" if canonical_id else f"{subpath}"

    # Canonical ID first, subpath middle, optional chdup marker, lowercase sha256 last
    parts = [p for p in (canonical_id, subpath) if p]
    if duplicate_mode and clean_sha:
        parts.append("chdup")
    if clean_sha:
        parts.append(clean_sha)
    return " ".join(parts)


def count_unverified_models(models):
    """Count scanned models per model_type lacking a valid non-empty 64-hex SHA256 hash."""
    unverified = {}
    if not isinstance(models, dict):
        return unverified
    for model_type, models_of_type in models.items():
        unverified[model_type] = sum(
            1
            for entry in (models_of_type or [])
            if not util.is_valid_sha256(entry.get("hash"))
        )
    return unverified


def check_for_dups(models):
    """
        Returns all models that share a valid verified sha256 hash with at least
        one other physically distinct model file. Unhashed/unverified entries are
        strictly excluded from duplicate groups.
    """

    scanned = {}
    dups = {}

    for model_type, models_of_type in models.items():
        scanned[model_type] = {}
        scanned_type = scanned[model_type]
        for model_data in models_of_type:
            raw_hash = model_data.get("hash")
            if not util.is_valid_sha256(raw_hash):
                continue
            sha256 = raw_hash.strip().upper()

            if model_type == "lycoris":
                if is_lycoris_lora(model_data, scanned):
                    continue

            if not scanned_type.get(sha256, None):
                scanned_type[sha256] = [model_data]
                continue

            scanned_type[sha256].append(model_data)

    for model_type, models_of_type in scanned.items():
        dups_of_type = dups[model_type] = {}
        for key, group_entries in models_of_type.items():
            if len(group_entries) < 2:
                continue
            # Require at least 2 distinct physical targets so a symlink to a file
            # is never paired as a duplicate content copy of its own target.
            distinct_targets = {
                util.canonical_file_path(entry["model_path"])
                for entry in group_entries
                if entry.get("model_path")
            }
            if len(distinct_targets) < 2:
                continue
            dups_of_type[key] = [
                {
                    **entry,
                    "hash": key,
                    "search_term": make_search_term(
                        model_type,
                        entry["model_path"],
                        key,
                        model_folder=entry.get("root"),
                        duplicate_mode=True,
                    ),
                }
                for entry in group_entries
            ]

    return dups


def get_preview(model_path):
    """ Finds the appropriate preview image for a model """

    prevs = model.get_potential_model_preview_files(model_path, True)

    bg_image = None
    for prev in prevs:
        if os.path.isfile(prev):
            bg_image = prev
            break

    if not bg_image:
        return ""

    return templates.duplicate_preview.substitute(
        bg_image=bg_image
    )


def _escape_js_attr(value: str) -> str:
    escaped = (
        (value or "")
        .replace("\\", "\\\\")
        .replace("'", "\\'")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
    )
    return html.escape(escaped, quote=True).replace("&#x27;", "'")


def make_model_card(model_data):
    """ Creates the HTML for a single model card including root and full path info """

    card_t = templates.duplicate_card

    model_path = model_data.get("model_path", "")
    root_path = model_data.get("root") or os.path.dirname(model_path)
    bg_image = get_preview(model_path)
    style = "font-size:100%"
    model_name = html.escape(model_data["model_name"])
    subpath = model_data.get("subpath", "")
    hover_text = f"Root: {root_path} | Path: {model_path}"
    description = html.escape(model_data["description"])
    search_term_js = _escape_js_attr(model_data["search_term"])
    model_path_js = _escape_js_attr(model_path)
    root_path_js = _escape_js_attr(root_path)
    hover_path_js = _escape_js_attr(hover_text)
    model_path_html = html.escape(model_path)
    root_path_html = html.escape(root_path)
    model_type = html.escape(model_data["model_type"])

    util.printD(subpath)

    card = card_t.substitute(
        style=style,
        name=model_name,
        path=hover_path_js,
        model_path_js=model_path_js,
        root_path_js=root_path_js,
        model_path_html=model_path_html,
        root_path_html=root_path_html,
        background_image=bg_image,
        description=description,
        search_term=search_term_js,
        model_type=model_type
    )

    return card


def create_dups_html(dups, unverified_counts=None):
    """ creates an HTML snippet containing duplicate models and unverified file counts """

    article_t = templates.duplicate_article
    row_t = templates.duplicate_row
    column_t = templates.duplicate_column
    unverified_map = unverified_counts or {}

    articles = []

    for model_type, models_of_type in dups.items():
        rows = []
        for dup_data in models_of_type.values():
            civitai_name = ""
            sha256 = ""

            columns = []
            for count, model_data in enumerate(dup_data):
                card = make_model_card(model_data)

                column = column_t.substitute(
                    count=count,
                    card=card
                )

                columns.append(column)

                if model_data["civitai_name"] and not civitai_name:
                    civitai_name = model_data["civitai_name"]
                    sha256 = model_data["hash"]

            rows.append(
                row_t.substitute(
                    civitai_name=html.escape(civitai_name),
                    hash=sha256,
                    columns="".join(columns)
                )
            )

        unverified = int(unverified_map.get(model_type, 0) or 0)
        unverified_notice = ""
        if unverified > 0:
            util.printD(
                f"Skipped {unverified} unverified {model_type} model(s) without valid SHA256 hash"
            )
            unverified_notice = (
                f"<p class='ch-unverified-notice'>"
                f"Could not verify {unverified} {html.escape(model_type)} file(s) "
                f"(missing valid SHA256 hash; ensure --no-hashing is not enabled)."
                f"</p>"
            )

        if len(rows) > 0:
            content = unverified_notice + "".join(rows)
        elif unverified > 0:
            content = f"No verified duplicate {html.escape(model_type)}s found!{unverified_notice}"
        else:
            content = f"No duplicate {html.escape(model_type)}s found!"

        articles.append(
            article_t.substitute(
                section_name=html.escape(model_type),
                contents=content
            )
        )

    if len(articles) < 1:
        return "Found no duplicate models!"

    return "".join(articles)


def is_lycoris_lora(lyco, models):
    """
        Compares a lycoris model to scanned loras to ensure that they're not the same file.
    """
    raw_hash = lyco.get("hash")
    if not util.is_valid_sha256(raw_hash):
        return False
    sha256 = raw_hash.strip().upper()
    loras = models.get("lora", {}).get(sha256)
    if not loras:
        return False

    try:
        lyco_path = os.path.realpath(lyco["model_path"], strict=True)

        for lora in loras:
            lora_path = os.path.realpath(lora["model_path"], strict=True)
            if lyco_path == lora_path:
                return True

    except OSError:
        return False

    return False
