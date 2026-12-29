""" -*- coding: UTF-8 -*-
Unified model catalog, canonical per-file identifiers, and safe resolution path.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import re
from . import util


_CANONICAL_ID_PREFIX_RE = re.compile(r"^(chid:[0-9a-fA-F]{16,64})(?:\s+(.*))?$")
_HEX_HASH_RE = re.compile(r"^[0-9a-fA-F]{8,64}$")
_BRACKET_FAMILY_PREFIX_RE = re.compile(r"^\[[^\[\]]+\]\s+(.+)$")


@dataclass(frozen=True)
class CatalogEntry:
    canonical_id: str
    model_type: str
    root: str
    root_realpath: str
    path: str
    canonical_path: str
    relpath: str
    root_relpath: str
    filename: str
    stem: str
    display_name: str


@dataclass(frozen=True)
class ParsedModelRef:
    raw: str
    canonical_id: str | None
    raw_path: str
    rel_path: str
    expected_hash: str | None
    extra_tags: tuple[str, ...]


@dataclass(frozen=True)
class ResolutionResult:
    entry: CatalogEntry | None
    status: str  # "ok" | "not_found" | "ambiguous" | "hash_mismatch" | "root_unavailable" | "path_mismatch" | "invalid_input"
    reason: str = ""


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
    """Compute minimal human-readable unique labels for each distinct root_realpath."""
    unique_roots: list[tuple[str, str, list[str]]] = []
    seen: set[str] = set()
    for root, root_real in roots:
        if root_real in seen:
            continue
        seen.add(root_real)
        parts = _path_parts(root)
        unique_roots.append((root, root_real, parts))

    if not unique_roots:
        return {}

    max_depth = max(len(parts) for _, _, parts in unique_roots)
    labels: dict[str, str] = {}
    for depth in range(1, max_depth + 1):
        candidate_labels: dict[str, str] = {}
        seen_fold: dict[str, int] = {}
        for root, root_real, parts in unique_roots:
            lbl = "/".join(parts[-depth:]) if parts else _to_posix(root)
            candidate_labels[root_real] = lbl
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
            distinct_roots = {(g["root"], g["root_realpath"]) for g in group}
            if len(distinct_roots) == 1:
                disp = item["relpath"]
            else:
                root_labels = _root_suffix_labels(list(distinct_roots))
                root_lbl = root_labels.get(item["root_realpath"], os.path.basename(os.path.normpath(item["root"])))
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
                root_realpath=item["root_realpath"],
                path=item["path"],
                canonical_path=item["canonical_path"],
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
    """Parse canonical ID, relative/root-prefixed path, optional hash, and trailing family tags."""
    raw = (identifier or "").strip()
    if not raw:
        return ParsedModelRef(raw="", canonical_id=None, raw_path="", rel_path="", expected_hash=None, extra_tags=())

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
        )

    raw_path = remainder
    expected_hash = None
    extra_tags: list[str] = []

    ext_re = _build_ext_regex(exts)
    ext_match = ext_re.match(remainder)
    if ext_match:
        raw_path = ext_match.group("path").strip()
        tail = (ext_match.group("tail") or "").strip()
        if tail:
            for token in tail.split():
                if expected_hash is None and _HEX_HASH_RE.fullmatch(token):
                    expected_hash = token.lower()
                else:
                    extra_tags.append(token)
    else:
        parts = remainder.split()
        if len(parts) > 1 and _HEX_HASH_RE.fullmatch(parts[-1]):
            expected_hash = parts[-1].lower()
            raw_path = remainder[: -(len(parts[-1]) + 1)].strip()

    rel_path = _normalize_rel(raw_path)
    return ParsedModelRef(
        raw=raw,
        canonical_id=canonical_id,
        raw_path=raw_path,
        rel_path=rel_path,
        expected_hash=expected_hash,
        extra_tags=tuple(extra_tags),
    )


def build_catalog(model_type: str, *, stall_timeout: float | None = None) -> list[CatalogEntry]:
    """Scan active configured roots for `model_type` using bounded, cycle-safe traversal."""
    from . import model

    if model_type not in model.folders:
        return []

    model_folders = model.get_model_folders(model_type)
    if not model_folders:
        return []

    scanned = util.scan_folders_safe(
        model_folders,
        scope=f"ch_{model_type}",
        allowed_extensions=model.EXTS,
        follow_symlinks=True,
        stall_timeout=stall_timeout,
        prune_others=True,
    )

    raw_entries: list[dict] = []
    seen_canonical: set[str] = set()

    for root, files in scanned:
        abs_root = os.path.normpath(os.path.abspath(root))
        root_real = util.canonical_file_path(root)
        root_base = os.path.basename(abs_root)
        for filepath in files:
            canon = util.canonical_file_path(filepath)
            if not canon or canon in seen_canonical:
                continue
            seen_canonical.add(canon)

            abs_file = os.path.normpath(os.path.abspath(filepath))
            try:
                rel = os.path.relpath(abs_file, abs_root)
            except ValueError:
                rel = os.path.basename(abs_file)
            rel_posix = _normalize_rel(rel)
            filename = os.path.basename(filepath)
            stem, _ = os.path.splitext(filename)
            root_rel = f"{root_base}/{rel_posix}" if root_base else rel_posix
            cid = util.make_canonical_id(canon, is_canonical=True)

            raw_entries.append(
                {
                    "canonical_id": cid,
                    "model_type": model_type,
                    "root": root,
                    "root_realpath": root_real,
                    "path": filepath,
                    "canonical_path": canon,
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
    seen_canonical: set[str] = set()
    allowed_exts = {e.lower() for e in model.EXTS}

    for ckpt in list(ckpts.values()):
        filepath = getattr(ckpt, "filename", None)
        cached_real = getattr(ckpt, "_realpath", None)
        if not filepath or not cached_real:
            continue
        _, ext = os.path.splitext(filepath)
        if ext.lower() not in allowed_exts:
            continue

        canon = os.path.normcase(os.path.normpath(cached_real))
        if canon in seen_canonical:
            continue
        seen_canonical.add(canon)

        abs_file = os.path.normpath(os.path.abspath(filepath))
        parent = os.path.dirname(abs_file)
        root_real = os.path.normcase(os.path.normpath(os.path.dirname(cached_real)))
        filename = os.path.basename(abs_file)
        stem, _ = os.path.splitext(filename)
        root_base = os.path.basename(parent)
        root_rel = f"{root_base}/{filename}" if root_base else filename

        raw_entries.append(
            {
                "canonical_id": util.make_canonical_id(canon, is_canonical=True),
                "model_type": model_type,
                "root": parent,
                "root_realpath": root_real,
                "path": filepath,
                "canonical_path": canon,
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
    """Check whether `norm_path` is consistent with `entry` (exact relpath, root-prefixed path, or display_name)."""
    if not norm_path:
        return True
    case_sensitive = os.name != "nt"

    if _match_str(entry.display_name, norm_path, case_sensitive=case_sensitive):
        return True
    if _match_str(entry.relpath, norm_path, case_sensitive=case_sensitive):
        return True
    if _matches_root_prefixed_path(entry, norm_path, case_sensitive=case_sensitive):
        return True
    if model_type == "hyper":
        rel_no_ext = _to_posix(os.path.splitext(entry.relpath)[0])
        if _match_str(rel_no_ext, norm_path, case_sensitive=case_sensitive) or _match_str(
            entry.relpath, f"{norm_path}.pt", case_sensitive=case_sensitive
        ):
            return True
    return False


def _compute_file_hash(filepath: str, model_type: str, *, use_addnet_hash: bool, use_cache: bool) -> str | None:
    if not use_cache:
        # Direct on-disk read for strict revalidation (even if --no-hashing is not set, bypass cache completely)
        try:
            with open(filepath, "rb") as fh:
                result = None
                for result in util.calculate_sha256(fh, use_addnet_hash=use_addnet_hash):
                    pass
                return result.lower() if isinstance(result, str) and result else None
        except OSError:
            return None

    result = None
    for result in util.gen_file_sha256(
        filepath,
        model_type=model_type,
        use_addnet_hash=use_addnet_hash,
        use_cache=True,
    ):
        pass
    return result.lower() if isinstance(result, str) and result else None


def _entry_matches_hash(entry: CatalogEntry, expected_hash: str, *, use_cache: bool) -> bool:
    """Verify whether `entry` matches `expected_hash` (full SHA256, AutoV2 prefix, or AutoV3/addnet hash)."""
    target = expected_hash.strip().lower()
    if not target:
        return True

    full_sha = _compute_file_hash(entry.path, entry.model_type, use_addnet_hash=False, use_cache=use_cache)
    if full_sha:
        if len(target) == 64:
            if full_sha == target:
                return True
        elif full_sha.startswith(target):
            return True

    _, ext = os.path.splitext(entry.path)
    if ext.lower() in (".safetensors", ".sft"):
        addnet_sha = _compute_file_hash(entry.path, entry.model_type, use_addnet_hash=True, use_cache=use_cache)
        if addnet_sha:
            if len(target) == 64:
                if addnet_sha == target:
                    return True
            elif addnet_sha.startswith(target):
                return True

    return False


def _find_candidates_for_path(
    entries: list[CatalogEntry],
    model_type: str,
    raw_path: str,
    norm_path: str,
    *,
    allow_filename_match: bool,
) -> list[CatalogEntry]:
    """Match catalog entries by exact path, display_name, root-prefixed path, relpath, or (optionally) unique filename."""
    case_sensitive = os.name != "nt"

    # Tier C1: Exact absolute path match against active catalog entries
    if raw_path and os.path.isabs(raw_path):
        raw_abs = os.path.normcase(os.path.normpath(os.path.abspath(raw_path)))
        raw_canon = util.canonical_file_path(raw_path) if os.path.exists(raw_path) else ""
        abs_hits = [
            e
            for e in entries
            if (raw_canon and e.canonical_path == raw_canon)
            or os.path.normcase(os.path.normpath(os.path.abspath(e.path))) == raw_abs
        ]
        if abs_hits:
            return abs_hits

    # Tier C2: Exact disambiguated display_name match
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


def _revalidate_entry_on_disk(entry: CatalogEntry, model_type: str) -> tuple[bool, str]:
    """Revalidate active root availability, containment, file existence, and canonical ID right before disk writes."""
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

    active_folders = model.get_model_folders(model_type)
    active_root_reals = {util.canonical_file_path(f) for f in active_folders}
    if entry.root_realpath not in active_root_reals:
        return False, f"Model root is no longer active in configuration: {entry.root}"

    try:
        abs_root = os.path.normpath(os.path.abspath(entry.root))
        abs_path = os.path.normpath(os.path.abspath(entry.path))
        if os.path.commonpath([abs_root, abs_path]) != abs_root:
            return False, f"Model path escapes configured root: {entry.path}"
    except ValueError as exc:
        return False, f"Path root mismatch: {exc}"

    if not os.path.isfile(entry.path):
        return False, f"Model file no longer exists on disk: {entry.path}"

    live_canon = util.canonical_file_path(entry.path)
    live_id = util.make_canonical_id(live_canon, is_canonical=True)
    if live_canon != entry.canonical_path or live_id != entry.canonical_id:
        return False, f"Canonical identity changed on disk for {entry.path}"

    return True, ""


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
    - Supports stable `chid:` canonical IDs, exact card path hints, disambiguated display names,
      root-prefixed paths, relative paths, and trailing/bracketed family tags.
    - Never uses basename fallback when `allow_filename_match=False` (all search_term & disk ops).
    - Cancels on ambiguity, disconnected/removed root, or identity/hash mismatch.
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

    # Tier A: Explicit canonical_id (`chid:...`) — never fall back if absent from active catalog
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
            hint_canon = util.canonical_file_path(path_hint)
            if hint_canon != matched.canonical_path:
                return ResolutionResult(
                    None,
                    "path_mismatch",
                    f"Canonical ID {effective_cid} does not match path hint '{path_hint}'",
                )
        candidates = [matched]

    # Tier B: Explicit card path hint (e.g. from DOM copy-path button) — never fall back if absent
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

        hint_abs = os.path.normcase(os.path.normpath(os.path.abspath(path_hint)))
        hint_canon = util.canonical_file_path(path_hint)
        matches = [
            e
            for e in entries
            if e.canonical_path == hint_canon
            or os.path.normcase(os.path.normpath(os.path.abspath(e.path))) == hint_abs
        ]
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

    # Tiers C-F: Path / display_name / root-prefixed / relpath / (optional unique filename)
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

    # Step 3: Hash verification and disambiguation
    must_verify_hash = bool(effective_hash) and (
        strict_hash
        or len(candidates) > 1
        or len(effective_hash) in (10, 12, 64)
    )
    if must_verify_hash and effective_hash:
        verified = [
            cand
            for cand in candidates
            if _entry_matches_hash(cand, effective_hash, use_cache=not revalidate_disk)
        ]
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

    # Step 4: Final live disk & active-root revalidation for destructive operations
    if revalidate_disk:
        ok, err_reason = _revalidate_entry_on_disk(winner, model_type)
        if not ok:
            return ResolutionResult(None, "root_unavailable", err_reason)

    return ResolutionResult(winner, "ok", "")
