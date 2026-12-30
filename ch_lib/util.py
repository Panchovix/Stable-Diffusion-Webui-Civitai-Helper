""" -*- coding: UTF-8 -*-
Utility functions for Stable Diffusion Civitai Helper
"""
from __future__ import annotations
import os
import io
import re
import stat
import hashlib
import json
import textwrap
import time
import gradio as gr
from modules import shared
from modules.shared import opts
from packaging.version import parse as parse_version

try:
    # Automatic1111 SD WebUI
    import modules.cache as sha256_cache
except ModuleNotFoundError:
    # Vladmandic "SD.Next"
    import modules.hashes as sha256_cache

# used to append extension information to JSON/INFO files
SHORT_NAME = "sd_civitai_helper"

# current version of the exension
VERSION = "1.8.13"

# Civitai INFO files below this version will regenerated
COMPAT_VERSION_CIVITAI = "1.7.2"

# SD webui model info JSON below this version will be regenerated
COMPAT_VERSION_SDWEBUI = "1.8.0"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (iPad; CPU OS 12_2 like Mac OS X) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148"
    )
}

PROXIES = {
    "http": None,
    "https": None,
}

REQUEST_TIMEOUT = 300  # 5 minutes
REQUEST_RETRIES = 5

_MINUTE = 60
_HOUR = _MINUTE * 60
_DAY = _HOUR * 24

GRADIO_FALLBACK = False

script_dir = None

# print for debugging
def printD(msg:any) -> str:
    """ Print a message to stderr """
    print(f"CHv{VERSION}: {msg}")


def append_default_headers(headers:dict) -> dict:
    """ Append extension default values to customized headers where missing """

    for key, val in DEFAULT_HEADERS.items():
        if key not in headers:
            headers[key] = val
    return headers


def indented_msg(msg:str) -> str:
    """
    Clean up an indented message in the format of
    [header]
    var1=var1
    var2=var2
    var3=var3

    and print the results in the format of:

    Civitai Helper: [header]
        var1: var1
        var2: var2
        var3: var3

    return: msg:str
    """

    msg_parts = textwrap.dedent(
        msg
    ).strip().split('\n')
    msg = [msg_parts.pop(0)]
    for part in msg_parts:
        part = ": ".join(part.split("="))
        msg.append(f"   {part}")
    msg = "\n".join(msg)

    return msg


def delay(seconds:float) -> None:
    """ delay before next request, mostly to prevent being treated as a DDoS """
    time.sleep(seconds)


def is_stale(timestamp:float) -> bool:
    """ Returns if a timestamp was more than a day ago. """
    cur_time = ch_time()
    elapsed = cur_time - timestamp

    if elapsed > _DAY:
        return True

    return False


def info(msg:str) -> None:
    """ Display an info smessage on the client DOM """
    gr.Info(msg)


def warning(msg:str) -> None:
    """ Display a warning message on the client DOM """
    gr.Warning(msg)


def error(msg:str) -> None:
    """ Display an error message on the client DOM """
    gr.Error(msg)


def ch_time() -> int:
    """ Unix timestamp """
    return int(time.time())


def dedent(text:str) -> str:
    """ alias for textwrap.dedent """
    return textwrap.dedent(text)


_VALID_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def is_valid_sha256(value: str | None) -> bool:
    """Return True only when `value` is a non-empty 64-character hex SHA256 digest."""
    return isinstance(value, str) and bool(_VALID_SHA256_RE.fullmatch(value.strip()))


def is_hashing_disabled() -> bool:
    """Return True when WebUI was launched with `--no-hashing`."""
    return bool(getattr(getattr(shared, "cmd_opts", None), "no_hashing", False))


def lexical_file_path(path: str) -> str:
    """Return a normalized absolute lexical path WITHOUT collapsing symlinks."""
    if not path:
        return ""
    raw = os.fspath(path)
    return os.path.normcase(os.path.normpath(os.path.abspath(raw)))


def canonical_file_path(path: str) -> str:
    """Return a normalized canonical realpath suitable for target/cache keys."""
    if not path:
        return ""
    raw = os.fspath(path)
    try:
        canon = os.path.realpath(raw)
    except OSError:
        canon = os.path.abspath(raw)
    return os.path.normcase(os.path.normpath(canon))


def make_canonical_id(path: str, *, is_canonical: bool = False) -> str:
    """Return a stable lexical per-entry identifier (`chid:<24-hex>`) without collapsing symlinks."""
    lex = path if is_canonical else lexical_file_path(path)
    if not lex:
        return ""
    digest = hashlib.sha256(lex.encode("utf-8", errors="surrogateescape")).hexdigest()[:24]
    return f"chid:{digest}"


def get_name(model_path: str, model_type: str, use_addnet_hash: bool = False) -> str:
    """Return an isolated hash cache key scoped by model_type, hash mode, and canonical file path."""
    canon = canonical_file_path(model_path)
    mode = "addnet" if use_addnet_hash else "sha256"
    return f"ch_v2:{model_type}:{mode}:{canon}"


def get_opts(key):
    """ return: option value """
    return opts.data.get(key, None)


def sha256_from_cache(filename: str, model_type: str = "lora", use_addnet_hash: bool = False) -> str | None:
    """Return cached SHA256 only when canonical path, hash mode, exact size, and exact mtime_ns match."""
    try:
        st = os.stat(filename)
    except OSError:
        return None

    entry = _hash_cache_entry(filename, model_type, use_addnet_hash, st)
    return entry["sha256"] if entry else None


def _hash_cache_entry(filename, model_type, use_addnet_hash, st):
    canon = canonical_file_path(filename)
    mode = "addnet" if use_addnet_hash else "sha256"
    cache_key = get_name(filename, model_type, use_addnet_hash=use_addnet_hash)

    try:
        sha256_hashes = sha256_cache.cache("hashes-addnet" if use_addnet_hash else "hashes")
        cached_entry = sha256_hashes.get(cache_key)
    except Exception:
        return None

    if not isinstance(cached_entry, dict):
        return None

    cached_sha256 = cached_entry.get("sha256")
    cached_size = cached_entry.get("size")
    cached_mtime_ns = cached_entry.get("mtime_ns")
    cached_mode = cached_entry.get("mode")
    cached_path = cached_entry.get("path")

    if (
        isinstance(cached_sha256, str)
        and cached_sha256
        and cached_path == canon
        and cached_mode == mode
        and isinstance(cached_size, int)
        and cached_size == st.st_size
        and isinstance(cached_mtime_ns, int)
        and cached_mtime_ns == st.st_mtime_ns
        and ("file_version" not in cached_entry or cached_entry["file_version"] == list(_file_version(st)))
    ):
        return cached_entry

    return None


def _store_hash(filename, model_type, st, digest, use_addnet_hash, **extra):
    cache_key = get_name(filename, model_type, use_addnet_hash=use_addnet_hash)
    hashes = sha256_cache.cache("hashes-addnet" if use_addnet_hash else "hashes")
    if hashes is not None and hasattr(hashes, "__setitem__"):
        hashes[cache_key] = {
            "path": canonical_file_path(filename),
            "mode": "addnet" if use_addnet_hash else "sha256",
            "size": st.st_size,
            "mtime": st.st_mtime,
            "mtime_ns": st.st_mtime_ns,
            "file_version": list(_file_version(st)),
            "sha256": digest,
            **extra,
        }
        return True
    return False


def gen_file_sha256(filename: str, model_type: str = "lora", use_addnet_hash: bool = False, use_cache: bool = True):
    """Return a sha256 hash for a file, isolating cache entries by canonical path and hash mode."""
    if use_cache:
        sha256_value = sha256_from_cache(filename, model_type=model_type, use_addnet_hash=use_addnet_hash)
        if sha256_value is not None:
            yield sha256_value
            return

    if getattr(getattr(shared, "cmd_opts", None), "no_hashing", False):
        printD("SD WebUI Civitai Helper requires hashing functions for this feature. \
            Please remove the commandline argument `--no-hashing` for this functionality.")
        yield None
        return

    try:
        st_before = os.stat(filename)
    except OSError as exc:
        printD(f"Cannot stat model file for hashing: {filename} ({exc})")
        yield None
        return

    with open(filename, "rb") as model_file:
        result = None
        for result in calculate_sha256(model_file, use_addnet_hash):
            yield result
        sha256_value = result

    printD(f"sha256: {sha256_value}")

    try:
        st_after = os.stat(filename)
        if sha256_value and _file_version(st_after) == _file_version(st_before):
            if _store_hash(filename, model_type, st_after, sha256_value, use_addnet_hash):
                sha256_cache.dump_cache()
    except Exception as exc:
        printD(f"Skipping hash cache write for {filename}: {exc}")

    yield sha256_value


def supports_autov3(filename: str) -> bool:
    return os.path.splitext(filename)[1].lower() in (".safetensors", ".sft")


def _file_version(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _read_scan_header(model_file, size, full):
    """Consume the header once, feeding the full hash even on invalid input."""
    prefix = model_file.read(8)
    full.update(prefix)
    length = int.from_bytes(prefix, "little")
    if len(prefix) != 8 or not (2 <= length <= 100_000_000 and 8 + length < size):
        return None

    header = model_file.read(length)
    full.update(header)
    if len(header) != length or not header.startswith(b"{"):
        return None
    try:
        parsed = json.loads(header)
        return parsed if isinstance(parsed, dict) else None
    except (ValueError, RecursionError):
        return None


def gen_scan_hashes(filename: str, model_type: str = "lora", use_cache: bool = True, *, metadata_out=None):
    """Yield progress, then lookup hashes or None. Only a fresh SafeTensors read populates metadata_out."""
    try:
        before = os.stat(filename)
        version = _file_version(before)
        if not supports_autov3(filename):
            digest = None
            for item in gen_file_sha256(filename, model_type=model_type, use_cache=use_cache):
                if isinstance(item, tuple):
                    yield item
                else:
                    digest = item
            if not is_valid_sha256(digest) or _file_version(os.stat(filename)) != version:
                yield None
            else:
                yield {"SHA256": digest.strip().lower()}
            return

        cached = {}
        if use_cache:
            entry = _hash_cache_entry(filename, model_type, False, before)
            digest = entry["sha256"] if entry else None
            if is_valid_sha256(digest):
                cached["SHA256"] = digest.strip().lower()
                # Older AddNet entries may actually contain the full-file fallback.
                entry = _hash_cache_entry(filename, model_type, True, before)
                if (
                    entry and entry.get("scan_sha256") == cached["SHA256"]
                    and is_valid_sha256(entry["sha256"])
                    and entry["sha256"].strip().lower() != cached["SHA256"]
                ):
                    cached["AutoV3"] = entry["sha256"].strip().lower()[:12]
        if "AutoV3" in cached or is_hashing_disabled():
            yield (cached or None) if _file_version(os.stat(filename)) == version else None
            return

        with open(filename, "rb") as model_file:
            if _file_version(os.fstat(model_file.fileno())) != version:
                yield None
                return
            full = hashlib.sha256()
            header = _read_scan_header(model_file, before.st_size, full)
            payload = hashlib.sha256() if header is not None else None
            metadata = header.get("__metadata__") if header else None
            tags = metadata.get("ss_tag_frequency") if isinstance(metadata, dict) else None
            del header, metadata
            pos = model_file.tell()
            for block in read_chunks(model_file, size=1 << 20):
                full.update(block)
                if payload is not None:
                    payload.update(block)
                pos += len(block)
                yield (min(1.0, pos / max(1, before.st_size)), f"hashing model {filename}")
            after = os.fstat(model_file.fileno())

        if (pos != before.st_size or _file_version(after) != version
                or _file_version(os.stat(filename)) != version):
            printD(f"Model changed while hashing: {filename}")
            yield None
            return
    except OSError as exc:
        printD(f"Cannot hash model {filename}: {exc}")
        yield None
        return

    digest = full.hexdigest()
    addnet = payload.hexdigest() if payload is not None else None
    try:
        _store_hash(filename, model_type, before, digest, False)
        if addnet:
            _store_hash(filename, model_type, before, addnet, True, scan_sha256=digest)
        sha256_cache.dump_cache()
    except Exception as exc:
        printD(f"Skipping hash cache write for {filename}: {exc}")

    if metadata_out is not None:
        metadata_out["ss_tag_frequency"] = tags
    hashes = {"SHA256": digest}
    if addnet:
        hashes["AutoV3"] = addnet[:12]
    yield hashes


def calculate_sha256(model_file, use_addnet_hash=False):
    """ calculate the sha256 hash for a model file """

    blocksize= 1 << 20
    sha256_hash = hashlib.sha256()

    size = os.fstat(model_file.fileno()).st_size

    offset = 0
    if use_addnet_hash:
        model_file.seek(0)
        prefix = model_file.read(9)
        header_len = int.from_bytes(prefix[:8], "little") if len(prefix) >= 8 else 0
        if len(prefix) == 9 and prefix[8:] == b"{" and 2 <= header_len <= 100_000_000 and header_len + 8 < size:
            offset = header_len + 8
            model_file.seek(offset)
        else:
            model_file.seek(0)

    remaining = max(1, size - offset)
    pos = 0
    for block in read_chunks(model_file, size=blocksize):
        pos += len(block)

        percent = min(1.0, pos / remaining)

        yield (percent, f"hashing model {model_file.name}")

        sha256_hash.update(block)

    hash_value =  sha256_hash.hexdigest()
    yield hash_value


def read_chunks(file, size=io.DEFAULT_BUFFER_SIZE) -> bytes:
    """ Yield pieces of data from a file-like object until EOF. """
    while True:
        chunk = file.read(size)
        if not chunk:
            break
        yield chunk


def _get_catalog_scan_module():
    try:
        from modules import catalog_scan
        return catalog_scan
    except Exception:
        return None


def _dir_visit_key(path: str, st: os.stat_result) -> tuple:
    """Return a cycle-safe directory identity key using (st_dev, st_ino) with canonical-path fallback."""
    if st.st_ino != 0:
        return ("ino", st.st_dev, st.st_ino)
    try:
        full_st = os.stat(path)
        if full_st.st_ino != 0:
            return ("ino", full_st.st_dev, full_st.st_ino)
    except OSError:
        pass
    return ("path", canonical_file_path(path))


def walk_dir_safe(
    folder: str,
    *,
    allowed_extensions=None,
    include_dirs: bool = False,
    follow_symlinks: bool = True,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Iterative scandir traversal with (st_dev, st_ino) symlink cycle detection and OSError isolation."""
    ext_set = {e.lower() for e in allowed_extensions} if allowed_extensions is not None else None
    items: list[str] = []
    errors: list[tuple[str, str]] = []
    visited_dirs: set[tuple] = set()

    try:
        root_st = os.stat(folder)
        if not stat.S_ISDIR(root_st.st_mode):
            return [], [(folder, "not a directory")]
        visited_dirs.add(_dir_visit_key(folder, root_st))
    except OSError as exc:
        return [], [(folder, str(exc))]

    stack: list[str] = [folder]
    while stack:
        cur_dir = stack.pop()
        subdirs: list[str] = []
        file_entries: list[str] = []
        try:
            with os.scandir(cur_dir) as it:
                while True:
                    try:
                        entry = next(it)
                    except StopIteration:
                        break
                    except OSError as exc:
                        errors.append((cur_dir, str(exc)))
                        break

                    full_path = os.path.join(cur_dir, entry.name)
                    try:
                        if not follow_symlinks and entry.is_symlink():
                            continue
                        est = entry.stat(follow_symlinks=follow_symlinks)
                    except OSError as exc:
                        errors.append((full_path, str(exc)))
                        continue

                    if stat.S_ISDIR(est.st_mode):
                        dir_key = _dir_visit_key(full_path, est)
                        if dir_key not in visited_dirs:
                            visited_dirs.add(dir_key)
                            subdirs.append(full_path)
                            if include_dirs:
                                file_entries.append(full_path)
                    elif stat.S_ISREG(est.st_mode):
                        if ext_set is not None:
                            _, ext = os.path.splitext(entry.name.lower())
                            if ext not in ext_set:
                                continue
                        file_entries.append(full_path)
        except OSError as exc:
            errors.append((cur_dir, str(exc)))
            continue

        file_entries.sort()
        items.extend(file_entries)
        subdirs.sort(reverse=True)
        stack.extend(subdirs)

    return items, errors


def scan_folders_safe(
    folders: list[str],
    *,
    scope: str = "ch_scan",
    allowed_extensions=None,
    include_dirs: bool = False,
    follow_symlinks: bool = True,
    stall_timeout: float | None = None,
    prune_others: bool = True,
    entry_builder=None,
    task_key_extra=None,
    on_error=None,
) -> list[tuple[str, list]]:
    """Scan model folders using reForge's bounded catalog_scan when available, or cycle-safe scandir fallback."""
    if not folders:
        return []

    catalog_scan = _get_catalog_scan_module()
    if catalog_scan is not None and hasattr(catalog_scan, "scan_file_origins"):
        norm_to_raw: dict[str, str] = {}
        ordered_raw: list[str] = []
        for folder in folders:
            if not folder:
                continue
            norm = catalog_scan.normalize_origin_key(folder)
            if not norm or norm in norm_to_raw:
                continue
            norm_to_raw[norm] = folder
            ordered_raw.append(folder)

        if not ordered_raw:
            return []

        scan_kwargs = {
            "allowed_extensions": allowed_extensions,
            "include_dirs": include_dirs,
            "follow_symlinks": follow_symlinks,
            "stall_timeout": stall_timeout,
            "warn_unavailable": False,
            "prune_others": prune_others,
        }
        if entry_builder is not None:
            scan_kwargs["entry_builder"] = entry_builder
        if task_key_extra is not None:
            scan_kwargs["task_key_extra"] = task_key_extra

        scan_results = catalog_scan.scan_file_origins(
            scope,
            ordered_raw,
            **scan_kwargs,
        )
        out: list[tuple[str, list]] = []
        seen_resolved: set[str] = set()
        for res in scan_results:
            raw_folder = norm_to_raw.get(res.origin, res.origin)
            if res.status in ("ok", "partial_error"):
                if res.resolved_origin:
                    res_key = os.path.normcase(os.path.normpath(res.resolved_origin))
                    if res_key in seen_resolved:
                        continue
                    seen_resolved.add(res_key)
                if res.status == "partial_error":
                    if on_error:
                        on_error(raw_folder)
                    printD(f"Partial scan error on {raw_folder}: {res.detail}")
                out.append((raw_folder, list(res.items)))
            elif not (res.status == "unavailable" and res.code == "missing"):
                if on_error:
                    on_error(raw_folder)
                printD(f"Skipping origin {raw_folder} ({res.status}/{res.code}): {res.detail}")
        return out

    import threading

    out = []
    seen_lex: set[str] = set()
    seen_resolved_fb: set[str] = set()
    for folder in folders:
        if not folder:
            continue
        lex = lexical_file_path(folder)
        if lex in seen_lex:
            continue
        seen_lex.add(lex)

        def _run_fallback(target_folder=folder):
            if not os.path.isdir(target_folder):
                return None, [], ""
            root_real = canonical_file_path(target_folder)
            raw_items, errs = walk_dir_safe(
                target_folder,
                allowed_extensions=allowed_extensions,
                include_dirs=include_dirs,
                follow_symlinks=follow_symlinks,
            )
            if entry_builder is None:
                return raw_items, errs, root_real
            built_items = []
            for raw_item in raw_items:
                try:
                    built = entry_builder(target_folder, raw_item, lambda: None, root_real)
                except OSError as exc:
                    errs.append((str(raw_item), str(exc)))
                    continue
                if built is not None:
                    built_items.append(built)
            return built_items, errs, root_real

        if stall_timeout is not None or entry_builder is not None:
            box: dict = {}

            def _worker():
                try:
                    box["res"] = _run_fallback()
                except Exception as exc:
                    box["err"] = exc

            t = threading.Thread(target=_worker, name=f"ch-fallback-scan-{scope}", daemon=True)
            t.start()
            t.join(timeout=stall_timeout)
            if t.is_alive():
                if on_error:
                    on_error(folder)
                printD(f"Fallback scan timed out after {stall_timeout}s on {folder}")
                continue
            if "err" in box:
                if on_error:
                    on_error(folder)
                printD(f"Fallback scan failed on {folder}: {box['err']}")
                continue
            items, errors, root_real = box.get("res", (None, [], ""))
        else:
            items, errors, root_real = _run_fallback()

        if items is None:
            continue
        if root_real:
            if root_real in seen_resolved_fb:
                continue
            seen_resolved_fb.add(root_real)

        for failed_path, detail in errors:
            if on_error:
                on_error(folder)
            printD(f"Skipping unreadable path {failed_path}: {detail}")
        out.append((folder, items))
    return out


def get_subfolders(folder: str) -> list[str]:
    """Return list of subfolders using bounded, cycle-safe traversal."""
    printD(f"Get subfolder for: {folder}")
    if not folder:
        printD("folder can not be None")
        return []

    if not os.path.isdir(folder):
        printD("path is not a folder")
        return []

    abs_folder = os.path.normpath(os.path.abspath(folder))
    subfolders: list[str] = []
    for _origin, dirs in scan_folders_safe(
        [folder],
        scope="ch_subfolders",
        allowed_extensions=(),
        include_dirs=True,
        follow_symlinks=True,
        prune_others=False,
    ):
        for full_dir in dirs:
            abs_dir = os.path.normpath(os.path.abspath(full_dir))
            if abs_dir == abs_folder:
                continue
            try:
                rel = os.path.relpath(abs_dir, abs_folder)
            except ValueError:
                continue
            if rel and rel != "." and not rel.startswith(".."):
                subfolders.append(os.sep + rel)

    return subfolders


def find_file_in_folders(folders: list, filename: str) -> str | None:
    """
    Searches directories for a filename using bounded, cycle-safe traversal.

    return: filepath:str or None
    """
    if not folders or not filename:
        return None
    for _origin, files in scan_folders_safe(
        list(folders),
        scope="ch_find_file",
        allowed_extensions=None,
        follow_symlinks=True,
        prune_others=False,
    ):
        for filepath in files:
            if os.path.basename(filepath) == filename:
                return filepath

    return None


# get relative path
def get_relative_path(item_path:str, parent_path:str) -> str:
    """
    Gets a relative path from an absolute path and its parent_path
    item path must start with parent_path
    return: relative_path:str
    """

    if not (item_path and parent_path):
        return ""

    if not item_path.startswith(parent_path):
        # return absolute path
        return item_path

    relative = item_path[len(parent_path):]
    if relative[:1] == "/" or relative[:1] == "\\":
        relative = relative[1:]

    # printD(f"relative: {relative}")
    return relative


# Allowed HTML tags
whitelist = re.compile(r"</?(a|img|br|p|b|strong|i|h[0-9]|code)[^>]*>")

# Allowed HTML attributes
attrs = re.compile(r"""(?:href|src|target)=['"]?[^\s'"]*['"]?""")

def safe_html_replace(match) -> str:
    """ Given a block of text, returns that block with most HTML removed
        and unneeded attributes pruned.
    """
    tag = None
    attr = None
    close = False

    match = whitelist.match(match.group(0))
    if match is not None:
        html_elem = match.group(0)
        tag = match.group(1)
        close = html_elem[1] == "/"
        if (tag in ["a", "img"]) and not close:
            sub_match = attrs.findall(html_elem)
            if sub_match is not None:
                attr = " ".join(sub_match)

        if close:
            return f"</{tag}>"

        return f"<{tag} {attr}>" if attr else f"<{tag}>"

    return ""

def safe_html(html:str) -> str:
    """ whitelist only HTML I"m comfortable displaying in webui """

    return re.sub("<[^<]+?>", safe_html_replace, html)


def trim_html(html:str) -> str:
    """ Remove any HTML for a given string and, if needed, replace it with
        a comparable plain-text alternative.
    """

    try:
        from modules.extra_networks_description import description_text
    except ImportError:
        pass  # Older hosts still use the original converter below.
    else:
        return description_text(html)

    def sub_tag(match):
        tag = match.group(1)
        if tag == "/p":
            return "\n\n"
        if tag == "br":
            return "\n"
        if tag == "li":
            return "* "
        if tag in ["code", "/code"]:
            return "`"
        return ''

    def sub_escaped(match):
        escaped = match.group(1)
        unescaped = {
            "gt": ">",
            "lt": "<",
            "quot": '"',
            "amp": "&"
        }
        return unescaped.get(escaped, "")

    # non-breaking space. Useless unstyled content
    html = html.replace("\u00a0", "")

    # remove non-whitelisted HTML tags,
    # replace whitelisted tags with text-equivalents
    html = re.sub(r"<(/?[a-zA-Z]+)(?:[^>]+)?>", sub_tag, html)

    # Replace HTML-escaped characters with displayables.
    html = re.sub(r"\&(gt|lt|quot|amp)\;", sub_escaped, html)

    # https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/13241
    return html.strip()


def newer_version(ver1:str, ver2:str, allow_equal=False) -> bool:
    """ Returns ver1 > ver2
        if allow_equal, returns ver1 >= ver2
    """
    if allow_equal:
        return parse_version(ver1) >= parse_version(ver2)

    return parse_version(ver1) > parse_version(ver2)


def metadata_version(metadata:dict) -> str | bool:
    """ Attempts retrieve the extension version used to create
        to create the object block
    """
    try:
        return metadata["extensions"][SHORT_NAME]["version"]
    except KeyError:
        return False


def create_extension_block(data=None, skeleton=False) -> dict:
    """ Creates or edits an extensions block for usage in JSON files
        created or edited by this extension.

        Adds the current version of this extension to the extensions block
    """

    cur_time = ch_time()

    block = {
        SHORT_NAME: {
            "version": VERSION,
            "last_update": cur_time,
            "skeleton_file": skeleton
        }
    }

    if not data:
        return block

    data[SHORT_NAME] = block[SHORT_NAME]

    return data


filename_re = re.compile(r"[^A-Za-z\d\s\^\-\+_.\(\)\[\]]")
def bash_filename(filename:str) -> str:
    """
    Bashes a filename with a large fish until I'm comfortable using it.

    Keeps a limited set of valid characters, but does not account for
    reserved names like COM.
    """
    return re.sub(filename_re, "", filename)
