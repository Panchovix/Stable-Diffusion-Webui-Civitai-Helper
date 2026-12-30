""" -*- coding: UTF-8 -*-
Unified model catalog, lexical per-entry identifiers, and safe resolution path.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import os
import re
import stat
from . import util


_CANONICAL_ID_PREFIX_RE = re.compile(r"^(chid:[0-9a-fA-F]{16,64})(?:\s+(.*))?$")
_HEX_HASH_RE = re.compile(r"^[0-9a-fA-F]{8,64}$")
_BRACKET_FAMILY_PREFIX_RE = re.compile(r"^\[[^\[\]]+\]\s+(.+)$")
_DUP_MARKER_TOKEN = "chdup"


@dataclass(frozen=True)
class FileIdentitySnapshot:
    st_dev: int
    st_ino: int
    st_size: int
    st_mtime_ns: int
    is_symlink: bool
    symlink_target: str | None = None
    st_ctime_ns: int | None = None
    target_st_dev: int | None = None
    target_st_ino: int | None = None
    target_st_size: int | None = None
    target_st_mtime_ns: int | None = None
    target_st_ctime_ns: int | None = None
    verified_hash: str | None = None


@dataclass(frozen=True)
class CatalogEntry:
    canonical_id: str
    model_type: str
    root: str
    root_lexical: str
    root_realpath: str
    path: str
    lexical_path: str
    canonical_path: str
    is_symlink: bool
    symlink_target: str | None
    relpath: str
    root_relpath: str
    filename: str
    stem: str
    display_name: str
    file_snapshot: FileIdentitySnapshot | None = None


@dataclass(frozen=True)
class ParsedModelRef:
    raw: str
    canonical_id: str | None
    raw_path: str
    rel_path: str
    expected_hash: str | None
    extra_tags: tuple[str, ...]
    is_duplicate_ref: bool = False


@dataclass(frozen=True)
class ResolutionResult:
    entry: CatalogEntry | None
    status: str  # "ok" | "not_found" | "ambiguous" | "hash_mismatch" | "root_unavailable" | "path_mismatch" | "invalid_input" | "unverified_identity" | "hashing_disabled"
    reason: str = ""
    snapshot: FileIdentitySnapshot | None = None


def _to_posix(path: str) -> str:
    return path.replace("\\", "/")


def _normalize_rel(path: str) -> str:
    cleaned = _to_posix(path).strip().lstrip("/")
    cleaned = re.sub(r"/+", "/", cleaned)
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _path_parts(path: str) -> list[str]:
    norm = _to_posix(os.path.normpath(os.path.abspath(path))).strip("/")
    return [part for part in norm.split("/") if part]


def _root_suffix_labels(roots: list[tuple[str, str]]) -> dict[str, str]:
    """Compute minimal human-readable unique labels for each distinct root_lexical."""
    unique_roots: list[tuple[str, str, list[str]]] = []
    seen: set[str] = set()
    for root, root_lex in roots:
        if root_lex in seen:
            continue
        seen.add(root_lex)
        parts = _path_parts(root)
        unique_roots.append((root, root_lex, parts))

    if not unique_roots:
        return {}

    max_depth = max(len(parts) for _, _, parts in unique_roots)
    labels: dict[str, str] = {}
    for depth in range(1, max_depth + 1):
        candidate_labels: dict[str, str] = {}
        seen_fold: dict[str, int] = {}
        for root, root_lex, parts in unique_roots:
            lbl = "/".join(parts[-depth:]) if parts else _to_posix(root)
            candidate_labels[root_lex] = lbl
            fold = lbl.casefold()
            seen_fold[fold] = seen_fold.get(fold, 0) + 1
        if all(cnt == 1 for cnt in seen_fold.values()):
            return candidate_labels
        labels = candidate_labels

    return labels


def _assign_display_names(raw_entries: list[dict]) -> list[CatalogEntry]:
    """Build immutable CatalogEntry list with strictly unique disambiguated display_name values."""
    by_filename: dict[str, list[dict]] = {}
    for item in raw_entries:
        key = item["filename"].casefold()
        by_filename.setdefault(key, []).append(item)

    provisional: list[tuple[dict, str]] = []
    used_display: dict[str, int] = {}

    for item in raw_entries:
        group = by_filename[item["filename"].casefold()]
        if len(group) == 1:
            disp = item["filename"]
        else:
            distinct_roots = {(g["root"], g["root_lexical"]) for g in group}
            if len(distinct_roots) == 1:
                disp = item["relpath"]
            else:
                root_labels = _root_suffix_labels(list(distinct_roots))
                root_lbl = root_labels.get(
                    item["root_lexical"],
                    os.path.basename(os.path.normpath(item["root"])),
                )
                disp = f"{root_lbl}/{item['relpath']}"
        provisional.append((item, disp))
        fold = disp.casefold()
        used_display[fold] = used_display.get(fold, 0) + 1

    entries: list[CatalogEntry] = []
    for item, disp in provisional:
        if used_display.get(disp.casefold(), 0) > 1:
            disp = f"{disp} [{item['canonical_id'][-8:]}]"
        entries.append(
            CatalogEntry(
                canonical_id=item["canonical_id"],
                model_type=item["model_type"],
                root=item["root"],
                root_lexical=item["root_lexical"],
                root_realpath=item["root_realpath"],
                path=item["path"],
                lexical_path=item["lexical_path"],
                canonical_path=item["canonical_path"],
                is_symlink=bool(item.get("is_symlink", False)),
                symlink_target=item.get("symlink_target"),
                relpath=item["relpath"],
                root_relpath=item["root_relpath"],
                filename=item["filename"],
                stem=item["stem"],
                display_name=disp,
            )
        )
    return entries


def _build_ext_regex(exts: tuple[str, ...]) -> re.Pattern:
    ext_pattern = "|".join(re.escape(ext) for ext in sorted(exts, key=len, reverse=True))
    return re.compile(
        rf"^(?P<path>.+(?:{ext_pattern}))(?:\s+(?P<tail>.+))?$",
        re.IGNORECASE,
    )


def parse_model_reference(model_type: str, identifier: str, exts: tuple[str, ...]) -> ParsedModelRef:
    """Parse canonical ID, relative/root-prefixed path, optional hash, duplicate marker, and trailing family tags."""
    raw = (identifier or "").strip()
    if not raw:
        return ParsedModelRef(
            raw="",
            canonical_id=None,
            raw_path="",
            rel_path="",
            expected_hash=None,
            extra_tags=(),
            is_duplicate_ref=False,
        )

    canonical_id = None
    remainder = raw
    cid_match = _CANONICAL_ID_PREFIX_RE.match(raw)
    if cid_match:
        canonical_id = cid_match.group(1).lower()
        remainder = (cid_match.group(2) or "").strip()

    if not remainder:
        return ParsedModelRef(
            raw=raw,
            canonical_id=canonical_id,
            raw_path="",
            rel_path="",
            expected_hash=None,
            extra_tags=(),
            is_duplicate_ref=False,
        )

    raw_path = remainder
    expected_hash = None
    extra_tags: list[str] = []
    is_duplicate_ref = False

    ext_re = _build_ext_regex(exts)
    ext_match = ext_re.match(remainder)
    if ext_match:
        raw_path = ext_match.group("path").strip()
        tail = (ext_match.group("tail") or "").strip()
        if tail:
            for token in tail.split():
                if token.lower() == _DUP_MARKER_TOKEN:
                    is_duplicate_ref = True
                    extra_tags.append(_DUP_MARKER_TOKEN)
                elif expected_hash is None and _HEX_HASH_RE.fullmatch(token):
                    expected_hash = token.lower()
                else:
                    extra_tags.append(token)
    else:
        working = remainder
        while True:
            match_tail = re.match(r"^(?P<head>.+?)\s+(?P<tok>\S+)$", working)
            if not match_tail:
                break
            tok = match_tail.group("tok")
            if expected_hash is None and _HEX_HASH_RE.fullmatch(tok):
                expected_hash = tok.lower()
                working = match_tail.group("head").rstrip()
                continue
            if tok.lower() == _DUP_MARKER_TOKEN:
                is_duplicate_ref = True
                extra_tags.append(_DUP_MARKER_TOKEN)
                working = match_tail.group("head").rstrip()
                continue
            break
        raw_path = working.strip()

    rel_path = _normalize_rel(raw_path)
    return ParsedModelRef(
        raw=raw,
        canonical_id=canonical_id,
        raw_path=raw_path,
        rel_path=rel_path,
        expected_hash=expected_hash,
        extra_tags=tuple(extra_tags),
        is_duplicate_ref=is_duplicate_ref,
    )


def build_catalog(
    model_type: str,
    *,
    stall_timeout: float | None = None,
    no_info_only: bool = False,
    empty_info_only: bool = False,
    include_lycoris: bool = True,
) -> list[CatalogEntry]:
    """Scan active configured roots for `model_type` using bounded, cycle-safe traversal.

    Preserves exact lexical directory entry identity (NEVER collapsing distinct symlinks across
    roots via realpath) and performs per-file lstat/islink/readlink/realpath and optional sidecar
    filtering strictly inside the timeout-bounded worker thread.
    """
    from . import civitai, model

    if model_type not in model.folders:
        return []

    model_folders = model.get_configured_model_folders(model_type, include_lycoris=include_lycoris)
    if not model_folders:
        return []

    need_sidecar_filter = bool(no_info_only or empty_info_only)

    def _build_worker_entry(origin: str, filepath: str, heartbeat, resolved_origin: str | None) -> dict | None:
        heartbeat()
        if need_sidecar_filter:
            if not civitai.is_valid_file(
                os.path.dirname(filepath),
                os.path.basename(filepath),
                bool(no_info_only),
                bool(empty_info_only),
            ):
                return None
            heartbeat()

        is_lnk = os.path.islink(filepath)
        link_target = os.readlink(filepath) if is_lnk else None
        heartbeat()
        canon = util.canonical_file_path(filepath)
        if not canon:
            return None
        root_real = (
            os.path.normcase(os.path.normpath(resolved_origin))
            if resolved_origin
            else util.canonical_file_path(origin)
        )
        return {
            "path": filepath,
            "canonical_path": canon,
            "root_realpath": root_real,
            "is_symlink": is_lnk,
            "symlink_target": link_target,
        }

    scanned = util.scan_folders_safe(
        model_folders,
        scope=f"ch_{model_type}",
        allowed_extensions=model.EXTS,
        follow_symlinks=True,
        stall_timeout=stall_timeout,
        prune_others=True,
        entry_builder=_build_worker_entry,
        task_key_extra=(
            "ch_catalog_v2",
            model_type,
            bool(no_info_only),
            bool(empty_info_only),
            bool(include_lycoris),
        ),
    )

    raw_entries: list[dict] = []
    seen_lexical: set[str] = set()

    for root, built_items in scanned:
        abs_root = os.path.normpath(os.path.abspath(root))
        root_lex = util.lexical_file_path(abs_root)
        root_base = os.path.basename(abs_root)
        for built in built_items:
            if not isinstance(built, dict):
                continue
            filepath = built["path"]
            lex_path = util.lexical_file_path(filepath)
            if not lex_path or lex_path in seen_lexical:
                continue
            seen_lexical.add(lex_path)

            abs_file = os.path.normpath(os.path.abspath(filepath))
            try:
                rel = os.path.relpath(abs_file, abs_root)
            except ValueError:
                rel = os.path.basename(abs_file)
            rel_posix = _normalize_rel(rel)
            filename = os.path.basename(filepath)
            stem, _ = os.path.splitext(filename)
            root_rel = f"{root_base}/{rel_posix}" if root_base else rel_posix
            cid = util.make_canonical_id(lex_path, is_canonical=True)

            raw_entries.append(
                {
                    "canonical_id": cid,
                    "model_type": model_type,
                    "root": root,
                    "root_lexical": root_lex,
                    "root_realpath": built["root_realpath"],
                    "path": filepath,
                    "lexical_path": lex_path,
                    "canonical_path": built["canonical_path"],
                    "is_symlink": bool(built.get("is_symlink", False)),
                    "symlink_target": built.get("symlink_target"),
                    "relpath": rel_posix,
                    "root_relpath": root_rel,
                    "filename": filename,
                    "stem": stem,
                }
            )

    return _assign_display_names(raw_entries)


def get_in_memory_core_catalog(model_type: str) -> list[CatalogEntry]:
    """Build catalog entries purely from already-populated in-memory core structures with ZERO disk I/O."""
    from . import model

    if model_type != "ckp":
        return []

    try:
        from modules import sd_models
    except Exception:
        return []

    ckpts = getattr(sd_models, "checkpoints_list", None)
    if not isinstance(ckpts, dict) or not ckpts:
        return []

    raw_entries: list[dict] = []
    seen_lexical: set[str] = set()
    allowed_exts = {e.lower() for e in model.EXTS}

    for ckpt in list(ckpts.values()):
        filepath = getattr(ckpt, "filename", None)
        cached_real = getattr(ckpt, "_realpath", None)
        if not filepath:
            continue
        _, ext = os.path.splitext(filepath)
        if ext.lower() not in allowed_exts:
            continue

        abs_file = os.path.normpath(os.path.abspath(filepath))
        lex_path = util.lexical_file_path(abs_file)
        if not lex_path or lex_path in seen_lexical:
            continue
        seen_lexical.add(lex_path)

        canon = os.path.normcase(os.path.normpath(cached_real)) if cached_real else lex_path
        parent = os.path.dirname(abs_file)
        root_lex = util.lexical_file_path(parent)
        root_real = (
            os.path.normcase(os.path.normpath(os.path.dirname(cached_real)))
            if cached_real
            else root_lex
        )
        filename = os.path.basename(abs_file)
        stem, _ = os.path.splitext(filename)
        root_base = os.path.basename(parent)
        root_rel = f"{root_base}/{filename}" if root_base else filename

        raw_entries.append(
            {
                "canonical_id": util.make_canonical_id(lex_path, is_canonical=True),
                "model_type": model_type,
                "root": parent,
                "root_lexical": root_lex,
                "root_realpath": root_real,
                "path": filepath,
                "lexical_path": lex_path,
                "canonical_path": canon,
                "is_symlink": False,
                "symlink_target": None,
                "relpath": filename,
                "root_relpath": root_rel,
                "filename": filename,
                "stem": stem,
            }
        )

    return _assign_display_names(raw_entries)


def _match_str(a: str, b: str, *, case_sensitive: bool) -> bool:
    return a == b if case_sensitive else a.casefold() == b.casefold()


def _matches_root_prefixed_path(entry: CatalogEntry, norm_path: str, *, case_sensitive: bool) -> bool:
    """Return True if `norm_path` equals `<last k components of entry.root>/<entry.relpath>` for k >= 1."""
    rel = entry.relpath
    suffix = f"/{rel}"
    if case_sensitive:
        if not norm_path.endswith(suffix):
            return False
    else:
        if not norm_path.casefold().endswith(suffix.casefold()):
            return False

    prefix = norm_path[: -len(suffix)]
    if not prefix:
        return False

    prefix_parts = [p for p in prefix.split("/") if p]
    root_parts = _path_parts(entry.root)
    if not prefix_parts or len(prefix_parts) > len(root_parts):
        return False

    tail_root = root_parts[-len(prefix_parts):]
    if case_sensitive:
        return prefix_parts == tail_root
    return [p.casefold() for p in prefix_parts] == [p.casefold() for p in tail_root]


def _entry_matches_rel_or_root(entry: CatalogEntry, norm_path: str, model_type: str) -> bool:
    """Check whether `norm_path` is consistent with `entry` (exact relpath or root-prefixed path).

    Does NOT allow a bare filename `display_name` to match a file nested inside a subdirectory.
    """
    if not norm_path:
        return True
    case_sensitive = os.name != "nt"

    if _match_str(entry.relpath, norm_path, case_sensitive=case_sensitive):
        return True
    if _matches_root_prefixed_path(entry, norm_path, case_sensitive=case_sensitive):
        return True
    if "/" in entry.display_name and _match_str(entry.display_name, norm_path, case_sensitive=case_sensitive):
        return True
    if model_type == "hyper":
        rel_no_ext = _to_posix(os.path.splitext(entry.relpath)[0])
        if _match_str(rel_no_ext, norm_path, case_sensitive=case_sensitive) or _match_str(
            entry.relpath, f"{norm_path}.pt", case_sensitive=case_sensitive
        ):
            return True
    return False


def _stat_tuple(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _capture_file_identity_snapshot(
    filepath: str,
    *,
    verified_hash: str | None = None,
) -> FileIdentitySnapshot | None:
    """Capture an exact physical file identity snapshot (lstat + symlink target + resolved stat)."""
    try:
        lst = os.lstat(filepath)
        is_lnk = stat.S_ISLNK(lst.st_mode)
        link_target = os.readlink(filepath) if is_lnk else None
        if is_lnk:
            tst = os.stat(filepath)
        else:
            if not stat.S_ISREG(lst.st_mode):
                return None
            tst = lst
    except OSError:
        return None

    return FileIdentitySnapshot(
        st_dev=lst.st_dev,
        st_ino=lst.st_ino,
        st_size=lst.st_size,
        st_mtime_ns=lst.st_mtime_ns,
        is_symlink=is_lnk,
        symlink_target=link_target,
        st_ctime_ns=lst.st_ctime_ns,
        target_st_dev=tst.st_dev,
        target_st_ino=tst.st_ino,
        target_st_size=tst.st_size,
        target_st_mtime_ns=tst.st_mtime_ns,
        target_st_ctime_ns=tst.st_ctime_ns,
        verified_hash=verified_hash,
    )


def matches_file_snapshot(entry: CatalogEntry) -> bool:
    """Check the path and target against the hashed descriptor without re-reading the file."""
    snap = entry.file_snapshot
    return snap is not None and _capture_file_identity_snapshot(entry.path) == replace(snap, verified_hash=None)


def _compute_file_hash(
    filepath: str,
    model_type: str,
    *,
    use_addnet_hash: bool,
    use_cache: bool,
    snapshot_out: list[FileIdentitySnapshot] | None = None,
) -> str | None:
    if util.is_hashing_disabled():
        return None

    if not use_cache:
        # Direct on-disk read for strict revalidation (bypass cache completely).
        # Capture lstat + fstat before and after reading the open FD so the recorded
        # FileIdentitySnapshot corresponds to the exact bytes hashed.
        try:
            lst_before = os.lstat(filepath)
            is_lnk = stat.S_ISLNK(lst_before.st_mode)
            link_target = os.readlink(filepath) if is_lnk else None
            with open(filepath, "rb") as fh:
                fst_before = os.fstat(fh.fileno())
                if not stat.S_ISREG(fst_before.st_mode):
                    return None
                if not is_lnk and _stat_tuple(fst_before) != _stat_tuple(lst_before):
                    return None
                result = None
                for result in util.calculate_sha256(fh, use_addnet_hash=use_addnet_hash):
                    pass
                fst_after = os.fstat(fh.fileno())
            lst_after = os.lstat(filepath)
            if _stat_tuple(fst_before) != _stat_tuple(fst_after):
                return None
            if _stat_tuple(lst_before) != _stat_tuple(lst_after):
                return None
            if is_lnk:
                if os.readlink(filepath) != link_target:
                    return None
                st_after = os.stat(filepath)
                if _stat_tuple(st_after) != _stat_tuple(fst_after):
                    return None
            elif _stat_tuple(lst_after) != _stat_tuple(fst_after):
                return None
        except OSError:
            return None

        digest = result.lower() if isinstance(result, str) and result else None
        if digest and snapshot_out is not None:
            snapshot_out.append(
                FileIdentitySnapshot(
                    st_dev=lst_after.st_dev,
                    st_ino=lst_after.st_ino,
                    st_size=lst_after.st_size,
                    st_mtime_ns=lst_after.st_mtime_ns,
                    is_symlink=is_lnk,
                    symlink_target=link_target,
                    st_ctime_ns=lst_after.st_ctime_ns,
                    target_st_dev=fst_after.st_dev,
                    target_st_ino=fst_after.st_ino,
                    target_st_size=fst_after.st_size,
                    target_st_mtime_ns=fst_after.st_mtime_ns,
                    target_st_ctime_ns=fst_after.st_ctime_ns,
                    verified_hash=digest,
                )
            )
        return digest

    result = None
    for result in util.gen_file_sha256(
        filepath,
        model_type=model_type,
        use_addnet_hash=use_addnet_hash,
        use_cache=True,
    ):
        pass
    return result.lower() if isinstance(result, str) and result else None


def _entry_matches_hash(
    entry: CatalogEntry,
    expected_hash: str,
    *,
    use_cache: bool,
    full_sha256_only: bool = False,
    snapshot_out: list[FileIdentitySnapshot] | None = None,
) -> bool:
    """Verify whether `entry` matches `expected_hash` (full SHA256, AutoV2 prefix, or AutoV3/addnet hash)."""
    target = expected_hash.strip().lower()
    if not target or (full_sha256_only and not util.is_valid_sha256(target)):
        return False

    full_snaps: list[FileIdentitySnapshot] = []
    full_kwargs = {"use_addnet_hash": False, "use_cache": use_cache}
    if snapshot_out is not None:
        full_kwargs["snapshot_out"] = full_snaps
    full_sha = _compute_file_hash(entry.path, entry.model_type, **full_kwargs)
    if full_sha:
        if len(target) == 64:
            if full_sha == target:
                if snapshot_out is not None and full_snaps:
                    snapshot_out.append(full_snaps[-1])
                return True
        elif full_sha.startswith(target):
            if snapshot_out is not None and full_snaps:
                snapshot_out.append(full_snaps[-1])
            return True

    if full_sha256_only:
        return False

    _, ext = os.path.splitext(entry.path)
    if ext.lower() in (".safetensors", ".sft"):
        addnet_snaps: list[FileIdentitySnapshot] = []
        addnet_kwargs = {"use_addnet_hash": True, "use_cache": use_cache}
        if snapshot_out is not None:
            addnet_kwargs["snapshot_out"] = addnet_snaps
        addnet_sha = _compute_file_hash(entry.path, entry.model_type, **addnet_kwargs)
        if addnet_sha:
            if len(target) == 64:
                if addnet_sha == target:
                    if snapshot_out is not None and addnet_snaps:
                        snapshot_out.append(addnet_snaps[-1])
                    return True
            elif addnet_sha.startswith(target):
                if snapshot_out is not None and addnet_snaps:
                    snapshot_out.append(addnet_snaps[-1])
                return True

    return False


def _extract_sidecar_recorded_sha256(entry: CatalogEntry) -> str | None:
    """Return recorded SHA256 from entry's `.civitai.info` sidecar if present and valid."""
    from . import model

    info_path, _ = model.get_model_info_paths(entry.path)
    if not os.path.isfile(info_path):
        return None
    try:
        info = model.load_model_info(info_path)
    except Exception:
        return None
    if not isinstance(info, dict) or model._helper_block(info).get("lookup_method") == "AutoV3":
        return None
    files = info.get("files")
    if not isinstance(files, list):
        return None

    case_sensitive = os.name != "nt"
    fallback_hash: str | None = None
    for fobj in files:
        if not isinstance(fobj, dict):
            continue
        hashes = fobj.get("hashes")
        if not isinstance(hashes, dict):
            continue
        raw_sha = hashes.get("SHA256") or hashes.get("sha256")
        if not util.is_valid_sha256(raw_sha):
            continue
        sha_clean = raw_sha.strip().lower()
        fname = fobj.get("name")
        if isinstance(fname, str) and _match_str(os.path.basename(fname), entry.filename, case_sensitive=case_sensitive):
            return sha_clean
        if fallback_hash is None:
            fallback_hash = sha_clean
    return fallback_hash


def _find_candidates_for_path(
    entries: list[CatalogEntry],
    model_type: str,
    raw_path: str,
    norm_path: str,
    *,
    allow_filename_match: bool,
) -> list[CatalogEntry]:
    """Match catalog entries by exact lexical path, root-prefixed path, relpath, or (optionally) display_name/filename."""
    case_sensitive = os.name != "nt"

    # Tier C1: Exact lexical absolute path match against active catalog entries (never realpath collapse)
    if raw_path and os.path.isabs(raw_path):
        raw_lex = util.lexical_file_path(raw_path)
        abs_hits = [e for e in entries if e.lexical_path == raw_lex]
        if abs_hits:
            return abs_hits

    # Tier C2: Disambiguated display_name match ONLY when allow_filename_match=True
    # (Prevents legacy bare names like `/legacy.pt` from resolving to `sub/legacy.pt` via unique display_name.)
    if allow_filename_match:
        disp_hits = [e for e in entries if _match_str(e.display_name, norm_path, case_sensitive=case_sensitive)]
        if disp_hits:
            return disp_hits

    # Tier D: Root-prefixed path match (e.g. `LoRA/style/foo.safetensors` from search_terms_from_path)
    root_hits = [e for e in entries if _matches_root_prefixed_path(e, norm_path, case_sensitive=case_sensitive)]
    if root_hits:
        return root_hits

    # Tier E: Exact relpath inside any active root
    rel_hits = [e for e in entries if _match_str(e.relpath, norm_path, case_sensitive=case_sensitive)]
    if not rel_hits and model_type == "hyper":
        rel_hits = [
            e
            for e in entries
            if _match_str(_to_posix(os.path.splitext(e.relpath)[0]), norm_path, case_sensitive=case_sensitive)
            or _match_str(e.relpath, f"{norm_path}.pt", case_sensitive=case_sensitive)
        ]
    if rel_hits:
        return rel_hits

    # Tier F: Filename-only match ONLY when explicitly allowed (UI selector / type+name lookup; NEVER destructive ops)
    if allow_filename_match and "/" not in norm_path:
        fn_hits = [e for e in entries if _match_str(e.filename, norm_path, case_sensitive=case_sensitive)]
        if fn_hits:
            return fn_hits

    return []


def verify_entry_identity_live(
    entry: CatalogEntry,
    model_type: str,
    *,
    snapshot: FileIdentitySnapshot | None = None,
) -> tuple[bool, str]:
    """Revalidate exact active root, lexical containment, existence, symlink status/target, and physical file snapshot on disk."""
    from . import model

    model_dirs = model._get_model_dirs_module()
    if model_dirs is not None and hasattr(model_dirs, "is_path_volume_available"):
        try:
            if not model_dirs.is_path_volume_available(entry.path, fresh=True):
                return False, f"Volume/root unavailable for {entry.path}"
        except Exception as exc:
            return False, f"Volume check failed for {entry.path}: {exc}"

    catalog_scan = util._get_catalog_scan_module()
    if catalog_scan is not None and hasattr(catalog_scan, "find_blocked_origin_for_path"):
        try:
            blocked = catalog_scan.find_blocked_origin_for_path(entry.path)
            if blocked is not None:
                return False, f"Origin blocked/unhealthy for {entry.path}: {blocked[2]}"
        except Exception:
            pass

    active_folders = model.get_configured_model_folders(model_type)
    active_root_lexicals = {util.lexical_file_path(f) for f in active_folders}
    if entry.root_lexical not in active_root_lexicals:
        return False, f"Model root is no longer active in configuration: {entry.root}"

    try:
        if os.path.commonpath([entry.root_lexical, entry.lexical_path]) != entry.root_lexical:
            return False, f"Model path escapes configured root: {entry.path}"
    except ValueError as exc:
        return False, f"Path root mismatch: {exc}"

    if not os.path.lexists(entry.path):
        return False, f"Model entry no longer exists on disk: {entry.path}"

    live_is_link = os.path.islink(entry.path)
    if live_is_link != entry.is_symlink:
        return False, f"Symlink status changed on disk for {entry.path}"

    if entry.is_symlink:
        try:
            live_target = os.readlink(entry.path)
        except OSError as exc:
            return False, f"Could not read symlink target for {entry.path}: {exc}"
        if live_target != entry.symlink_target:
            return False, f"Symlink target changed on disk for {entry.path}"
    else:
        if not os.path.isfile(entry.path):
            return False, f"Model file no longer exists as regular file on disk: {entry.path}"

    live_lex = util.lexical_file_path(entry.path)
    live_id = util.make_canonical_id(live_lex, is_canonical=True)
    if live_lex != entry.lexical_path or live_id != entry.canonical_id:
        return False, f"Lexical identity changed on disk for {entry.path}"

    live_canon = util.canonical_file_path(entry.path)
    if live_canon != entry.canonical_path:
        return False, f"Resolved target identity changed on disk for {entry.path}"

    snap = snapshot if snapshot is not None else entry.file_snapshot
    if snap is not None:
        try:
            live_lstat = os.lstat(entry.path)
        except OSError as exc:
            return False, f"Could not stat model entry on disk for {entry.path}: {exc}"

        if stat.S_ISLNK(live_lstat.st_mode) != snap.is_symlink:
            return (
                False,
                f"File symlink type changed since verification for {entry.path}; please refresh the model list and try again",
            )

        if (
            live_lstat.st_dev != snap.st_dev
            or live_lstat.st_ino != snap.st_ino
            or live_lstat.st_size != snap.st_size
            or live_lstat.st_mtime_ns != snap.st_mtime_ns
            or (snap.st_ctime_ns is not None and live_lstat.st_ctime_ns != snap.st_ctime_ns)
        ):
            return (
                False,
                f"File identity changed on disk since verification for {entry.path} "
                f"(dev/ino/size/mtime mismatch); please refresh the model list and try again",
            )

        if snap.is_symlink:
            try:
                live_link_target = os.readlink(entry.path)
                live_target_stat = os.stat(entry.path)
            except OSError as exc:
                return False, f"Could not stat symlink target for {entry.path}: {exc}"
            if live_link_target != snap.symlink_target:
                return False, f"Symlink target changed on disk for {entry.path}"
            if snap.target_st_ino is not None and (
                live_target_stat.st_dev != snap.target_st_dev
                or live_target_stat.st_ino != snap.target_st_ino
                or live_target_stat.st_size != snap.target_st_size
                or live_target_stat.st_mtime_ns != snap.target_st_mtime_ns
                or (snap.target_st_ctime_ns is not None and live_target_stat.st_ctime_ns != snap.target_st_ctime_ns)
            ):
                return (
                    False,
                    f"Symlink target file changed on disk since verification for {entry.path} "
                    f"(dev/ino/size/mtime mismatch); please refresh the model list and try again",
                )
        else:
            if not stat.S_ISREG(live_lstat.st_mode):
                return False, f"Model file is no longer a regular file on disk: {entry.path}"
            if snap.target_st_ino is not None and (
                live_lstat.st_dev != snap.target_st_dev
                or live_lstat.st_ino != snap.target_st_ino
                or live_lstat.st_size != snap.target_st_size
                or live_lstat.st_mtime_ns != snap.target_st_mtime_ns
                or (snap.target_st_ctime_ns is not None and live_lstat.st_ctime_ns != snap.target_st_ctime_ns)
            ):
                return (
                    False,
                    f"File identity changed on disk since verification for {entry.path} "
                    f"(dev/ino/size/mtime mismatch); please refresh the model list and try again",
                )

    return True, ""


_revalidate_entry_on_disk = verify_entry_identity_live


def _resolved_direct_link_target(link_path: str) -> str:
    try:
        raw_target = os.readlink(link_path)
    except OSError:
        return ""
    if os.path.isabs(raw_target):
        return util.lexical_file_path(raw_target)
    return util.lexical_file_path(os.path.join(os.path.dirname(os.path.abspath(link_path)), raw_target))


def find_surviving_duplicate_copy(
    entry: CatalogEntry,
    model_type: str,
    expected_hash: str | None,
    *,
    stall_timeout: float | None = None,
    candidate_hints: list[str] | tuple[str, ...] | None = None,
) -> tuple[CatalogEntry | None, str]:
    """Return a verified peer with the identity of the file descriptor we hashed.

    Pre-filters candidates by exact byte size (`st_size == target_size`) BEFORE computing any
    hashes and prioritizes hinted/same-duplicate-group candidates first so unrelated files of
    different sizes trigger zero hash reads.
    """
    if util.is_hashing_disabled():
        return None, "Cannot verify duplicate survivor while --no-hashing is enabled"

    if not util.is_valid_sha256(expected_hash):
        return None, "Duplicate deletion requires a valid full SHA256 hash"

    target_hash = expected_hash.strip().lower()

    target_size: int | None = None
    if entry.file_snapshot is not None:
        if entry.file_snapshot.target_st_size is not None:
            target_size = entry.file_snapshot.target_st_size
        elif not entry.file_snapshot.is_symlink:
            target_size = entry.file_snapshot.st_size
    if target_size is None:
        try:
            target_size = os.stat(entry.path).st_size
        except OSError as exc:
            return None, f"Cannot stat selected file {entry.path}: {exc}"

    entries = build_catalog(model_type, stall_timeout=stall_timeout, include_lycoris=False)
    hint_lexicals = {
        util.lexical_file_path(h)
        for h in (candidate_hints or ())
        if isinstance(h, str) and h.strip()
    }

    hinted: list[CatalogEntry] = []
    size_matched: list[CatalogEntry] = []
    for other in entries:
        if other.lexical_path == entry.lexical_path:
            continue

        # Ensure deleting `entry` cannot destroy or break `other`
        if not entry.is_symlink:
            if other.canonical_path == entry.canonical_path:
                continue
        else:
            if other.is_symlink and _resolved_direct_link_target(other.path) == entry.lexical_path:
                continue

        # Pre-filter by exact target file size before doing any disk hash read
        try:
            other_st = os.stat(other.path)
        except OSError:
            continue
        if not stat.S_ISREG(other_st.st_mode) or other_st.st_size != target_size:
            continue

        if other.lexical_path in hint_lexicals:
            hinted.append(other)
        else:
            size_matched.append(other)

    entry_filename_fold = entry.filename.casefold()

    def _candidate_priority(cand: CatalogEntry) -> tuple[int, str]:
        sidecar_sha = _extract_sidecar_recorded_sha256(cand)
        if sidecar_sha == target_hash:
            return (1, cand.lexical_path)
        if cand.filename.casefold() == entry_filename_fold:
            return (2, cand.lexical_path)
        return (3, cand.lexical_path)

    def _candidates():
        # Only consult unrelated sidecars if the live duplicate row did not
        # provide a usable peer. A hint never bypasses catalog or hash checks.
        yield from hinted
        if len(size_matched) > 1:
            size_matched.sort(key=_candidate_priority)
        yield from size_matched

    for other in _candidates():
        ok, _err = verify_entry_identity_live(other, model_type)
        if not ok:
            continue

        snapshots: list[FileIdentitySnapshot] = []
        other_sha = _compute_file_hash(
            other.path, model_type, use_addnet_hash=False, use_cache=False, snapshot_out=snapshots,
        )
        if other_sha == target_hash and snapshots:
            return replace(other, file_snapshot=snapshots[-1]), ""

    return None, f"No other accessible cataloged copy with matching SHA256 survives for {entry.path}"


def has_surviving_duplicate_copy(
    entry: CatalogEntry,
    model_type: str,
    expected_hash: str | None,
    *,
    stall_timeout: float | None = None,
    candidate_hints: list[str] | tuple[str, ...] | None = None,
) -> tuple[bool, str]:
    """Keep the boolean API for callers that only need an existence check."""
    survivor, error = find_surviving_duplicate_copy(
        entry, model_type, expected_hash, stall_timeout=stall_timeout, candidate_hints=candidate_hints,
    )
    return survivor is not None, error


def resolve_model(
    model_type: str,
    identifier: str,
    *,
    model_path_hint: str | None = None,
    canonical_id_hint: str | None = None,
    expected_hash: str | None = None,
    allow_filename_match: bool = False,
    strict_hash: bool = False,
    revalidate_disk: bool = False,
    stall_timeout: float | None = None,
) -> ResolutionResult:
    """
    Unified model resolution path for UI selectors, metadata lookups, JS card actions, and disk operations.

    Guarantees:
    - Resolves strictly against currently active, healthy roots for `model_type`.
    - Preserves exact lexical directory entry identity without collapsing symlinks via realpath.
    - Supports stable lexical `chid:` IDs, exact card path hints, disambiguated display names,
      root-prefixed paths, relative paths, and trailing/bracketed family tags.
    - Never uses bare filename/display_name fallback when `allow_filename_match=False`.
    - Cancels on ambiguity, disconnected/removed root, symlink drift, missing hash on destructive ops,
      or content hash mismatch.
    """
    from . import model

    if not model_type or model_type not in model.folders:
        return ResolutionResult(None, "invalid_input", f"Unknown model type: {model_type}")

    parsed = parse_model_reference(model_type, identifier or "", model.EXTS)
    cid_hint = (canonical_id_hint or "").strip().lower() or None
    path_hint = (model_path_hint or "").strip() or None

    if cid_hint and parsed.canonical_id and cid_hint != parsed.canonical_id:
        return ResolutionResult(
            None,
            "path_mismatch",
            f"Canonical ID mismatch: {cid_hint} != {parsed.canonical_id}",
        )

    effective_cid = cid_hint or parsed.canonical_id
    effective_hash = (expected_hash or "").strip().lower() or parsed.expected_hash

    if not effective_cid and not path_hint and not parsed.rel_path:
        return ResolutionResult(None, "invalid_input", "Empty model identifier")

    entries = build_catalog(model_type, stall_timeout=stall_timeout)
    if not entries:
        return ResolutionResult(None, "not_found", f"No active models found for {model_type}")

    candidates: list[CatalogEntry] = []

    # Tier A: Explicit lexical canonical_id (`chid:...`) — never fall back or collapse symlinks
    if effective_cid:
        matches = [e for e in entries if e.canonical_id == effective_cid]
        if not matches:
            return ResolutionResult(
                None,
                "not_found",
                f"Canonical ID {effective_cid} is not present in active {model_type} roots",
            )
        matched = matches[0]
        if parsed.rel_path and not _entry_matches_rel_or_root(matched, parsed.rel_path, model_type):
            return ResolutionResult(
                None,
                "path_mismatch",
                f"Canonical ID {effective_cid} does not match path '{parsed.rel_path}'",
            )
        if path_hint:
            hint_lex = util.lexical_file_path(path_hint)
            if hint_lex != matched.lexical_path:
                return ResolutionResult(
                    None,
                    "path_mismatch",
                    f"Canonical ID {effective_cid} does not match lexical path hint '{path_hint}'",
                )
        candidates = [matched]

    # Tier B: Explicit card lexical path hint — never fall back or collapse symlinks via realpath
    elif path_hint:
        model_dirs = model._get_model_dirs_module()
        if model_dirs is not None and hasattr(model_dirs, "is_path_volume_available"):
            try:
                if not model_dirs.is_path_volume_available(path_hint, fresh=revalidate_disk):
                    return ResolutionResult(
                        None,
                        "root_unavailable",
                        f"Configured root/volume is unavailable for '{path_hint}'",
                    )
            except Exception as exc:
                return ResolutionResult(None, "root_unavailable", str(exc))

        hint_lex = util.lexical_file_path(path_hint)
        matches = [e for e in entries if e.lexical_path == hint_lex]
        if not matches:
            return ResolutionResult(
                None,
                "not_found",
                f"Path hint '{path_hint}' is not in any active {model_type} root",
            )
        matched = matches[0]
        if parsed.rel_path and not _entry_matches_rel_or_root(matched, parsed.rel_path, model_type):
            return ResolutionResult(
                None,
                "path_mismatch",
                f"Path hint '{path_hint}' does not match search term '{parsed.rel_path}'",
            )
        candidates = [matched]

    # Tiers C-F: Lexical path / root-prefixed / relpath / (optional display_name & unique filename)
    else:
        candidates = _find_candidates_for_path(
            entries,
            model_type,
            parsed.raw_path,
            parsed.rel_path,
            allow_filename_match=allow_filename_match,
        )
        # Handle optional bracketed family prefix `[Family] ...` only if exact matching found nothing
        if not candidates:
            fam_match = _BRACKET_FAMILY_PREFIX_RE.match(parsed.rel_path)
            if fam_match:
                stripped_rel = _normalize_rel(fam_match.group(1))
                candidates = _find_candidates_for_path(
                    entries,
                    model_type,
                    stripped_rel,
                    stripped_rel,
                    allow_filename_match=allow_filename_match,
                )

    if not candidates:
        return ResolutionResult(
            None,
            "not_found",
            f"Could not locate {model_type} model matching '{identifier}' in active roots",
        )

    # Step 3: Strict identity/hash verification and disambiguation
    if strict_hash:
        if util.is_hashing_disabled():
            return ResolutionResult(
                None,
                "hashing_disabled",
                f"Cannot verify content hash for '{identifier}' while --no-hashing is enabled",
            )
        if not effective_hash:
            if len(candidates) == 1:
                sidecar_sha = _extract_sidecar_recorded_sha256(candidates[0])
                if sidecar_sha and not _entry_matches_hash(candidates[0], sidecar_sha, use_cache=False):
                    return ResolutionResult(
                        None,
                        "hash_mismatch",
                        f"File contents at '{candidates[0].path}' no longer match recorded metadata hash",
                    )
            return ResolutionResult(
                None,
                "unverified_identity",
                f"Cannot confirm file identity for '{identifier}' without a content hash",
            )

    must_verify_hash = bool(effective_hash) and (
        strict_hash
        or len(candidates) > 1
        or len(effective_hash) in (10, 12, 64)
    )
    cand_snapshots: dict[str, FileIdentitySnapshot] = {}
    if must_verify_hash and effective_hash:
        if util.is_hashing_disabled():
            return ResolutionResult(
                None,
                "hashing_disabled",
                f"Cannot verify content hash for '{identifier}' while --no-hashing is enabled",
            )
        verified: list[CatalogEntry] = []
        for cand in candidates:
            snaps: list[FileIdentitySnapshot] = []
            if _entry_matches_hash(
                cand,
                effective_hash,
                use_cache=not revalidate_disk,
                full_sha256_only=parsed.is_duplicate_ref,
                snapshot_out=snaps if revalidate_disk else None,
            ):
                verified.append(cand)
                if snaps:
                    cand_snapshots[cand.lexical_path] = snaps[-1]
        if not verified:
            return ResolutionResult(
                None,
                "hash_mismatch",
                f"Hash mismatch for '{identifier}' (expected {effective_hash})",
            )
        candidates = verified

    if len(candidates) > 1:
        paths_preview = ", ".join(c.path for c in candidates[:4])
        return ResolutionResult(
            None,
            "ambiguous",
            f"Ambiguous {model_type} reference '{identifier}' matches {len(candidates)} files: {paths_preview}",
        )

    winner = candidates[0]
    verified_snap = cand_snapshots.get(winner.lexical_path)

    # Step 4: Final live disk, symlink, physical snapshot & active-root revalidation for destructive operations
    if revalidate_disk:
        if verified_snap is None:
            verified_snap = _capture_file_identity_snapshot(winner.path, verified_hash=effective_hash)
        if verified_snap is None:
            return ResolutionResult(
                None,
                "root_unavailable",
                f"Could not capture physical file identity snapshot for '{winner.path}'",
            )
        winner = replace(winner, file_snapshot=verified_snap)
        ok, err_reason = verify_entry_identity_live(winner, model_type)
        if not ok:
            return ResolutionResult(None, "root_unavailable", err_reason)

    return ResolutionResult(winner, "ok", "", snapshot=verified_snap)
