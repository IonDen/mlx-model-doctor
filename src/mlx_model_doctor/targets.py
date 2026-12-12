"""Model target abstractions."""

import posixpath
import re
import struct
import sys
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG
from typing import Literal, Protocol, cast, runtime_checkable
from urllib.parse import urlparse

from mlx_model_doctor.errors import TargetError
from mlx_model_doctor.redaction import describe_local_path, redact_local_paths
from mlx_model_doctor.safetensors_header import (
    _MAX_HEADER_BYTES,
    FileHeader,
    HfFileMetadata,
    HfSafetensorsRepoMetadata,
    SafetensorsHeader,
    SafetensorsHeaderError,
    build_local_header,
    map_hf_repo_metadata,
    parse_file_header,
)
from mlx_model_doctor.shard_layout import (
    ShardLayout,
    ShardLayoutKind,
    classify_shard_layout,
    parse_index_weight_map,
    resolve_shard_path,
    root_index_path,
)

# Same bound as context._MAX_METADATA_BYTES (context imports this module, so the value
# is repeated rather than imported): an index larger than this is not read.
_MAX_INDEX_BYTES = 16 * 1024 * 1024

# A Hugging Face cache snapshot folder is named by the 40-hex commit hash; its files are
# links into the repo's ``blobs/``, named by the git-sha1 (40-hex) or sha256 (64-hex).
_HF_SNAPSHOT_NAME = re.compile(r"[0-9a-f]{40}")
_HF_BLOB_NAME = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def _hf_cache_blobs_dir(root: Path) -> Path | None:
    """Return the real ``blobs/`` beside a resolved ``models--*/snapshots/<commit>`` root.

    Returns None unless ``root`` has the Hugging Face cache snapshot shape and ``blobs``
    is a real directory (not a symlink, nothing on its path resolving elsewhere).
    """
    if not _HF_SNAPSHOT_NAME.fullmatch(root.name):
        return None
    if root.parent.name != "snapshots" or not root.parent.parent.name.startswith("models--"):
        return None
    blobs = root.parent.parent / "blobs"
    try:
        if not blobs.is_dir() or blobs.is_symlink() or blobs.resolve(strict=True) != blobs:
            return None
    except OSError:
        return None
    return blobs


# huggingface_hub 1.32 and later (layout checked against 2.0) add a second hop for Xet
# files: the repo's ``blobs/<etag>`` is a relative link into the cache-wide store
# ``<hub>/blobs/<xet[:2]>/<xet>``, whose entries are regular files named by a 64-hex Xet
# hash and which holds the marker file ``.huggingface-shared-blobs`` with content
# ``"1\n"``. Reimplemented from huggingface_hub 2.0 ``utils/_shared_blobs.py``
# (``_XET_HASH_REGEX`` line 43, the marker constants lines 46-48, ``is_shared_blobs_dir``
# line 114, ``_shared_blob_target`` line 264); the module is byte-identical in 1.32.0,
# 1.33.0, 2.0.0 and 2.4.0, and absent from 1.31.0.
_HF_XET_HASH_NAME = re.compile(r"[0-9a-f]{64}")
_HF_SHARED_BLOBS_MARKER = ".huggingface-shared-blobs"
_HF_SHARED_BLOBS_LAYOUT = b"1\n"


def _hf_shared_blobs_store(snapshot: Path) -> Path | None:
    r"""Return the marked shared blob store of a resolved cache snapshot's own cache root.

    ``snapshot`` must already be a cache snapshot (``_hf_cache_blobs_dir`` accepted it).
    Returns None unless ``<hub>/blobs`` is a real directory (not a symlink, nothing on its
    path resolving elsewhere) holding a regular marker file whose content is exactly
    ``"1\n"``.
    """
    store = snapshot.parent.parent.parent / "blobs"
    marker = store / _HF_SHARED_BLOBS_MARKER
    try:
        if not store.is_dir() or store.is_symlink() or store.resolve(strict=True) != store:
            return None
        if not S_ISREG(marker.lstat().st_mode):
            return None
        with marker.open("rb") as file:
            content = file.read(len(_HF_SHARED_BLOBS_LAYOUT) + 1)
    except OSError:
        return None
    return store if content == _HF_SHARED_BLOBS_LAYOUT else None


def _has_hf_shared_blob_shape(store: Path | None, candidate: Path) -> bool:
    """Whether a fully resolved path names an entry directly in ``store`` (``<xx>/<hash>``)."""
    return (
        store is not None
        and candidate.parent.parent == store
        and candidate.parent.name == candidate.name[:2]
        and _HF_XET_HASH_NAME.fullmatch(candidate.name) is not None
    )


def _is_hf_shared_blob(store: Path | None, candidate: Path) -> bool:
    """Whether a fully resolved path is a regular-file entry directly in ``store``."""
    if not _has_hf_shared_blob_shape(store, candidate):
        return False
    try:
        return S_ISREG(candidate.lstat().st_mode)
    except OSError:
        return False


def _is_missing_hf_shared_blob(store: Path | None, candidate: Path) -> bool:
    """Whether a fully resolved path names an entry of ``store`` that does not exist."""
    if not _has_hf_shared_blob_shape(store, candidate):
        return False
    try:
        candidate.lstat()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return False


def _canonical_shard_paths(
    files: "Sequence[str]", weight_map: "Mapping[str, str] | None"
) -> list[str]:
    """Select the canonical safetensors shards, matching the HF metadata set.

    Prefer the shards named by a safetensors index ``weight_map``; otherwise fall back to
    top-level ``*.safetensors`` files, excluding nested component weights (e.g.
    ``vae/*.safetensors``) that ``get_safetensors_metadata`` does not aggregate.
    """
    all_shards = [path for path in files if path.endswith(".safetensors")]
    if weight_map:
        named = set(weight_map.values())
        selected = [path for path in all_shards if path in named]
        if selected:
            return sorted(selected)
    return sorted(path for path in all_shards if "/" not in path)


@dataclass(slots=True, kw_only=True)
class _ShippedShardsMetadata:
    """Repo metadata assembled from per-file headers, shaped like huggingface_hub's."""

    weight_map: Mapping[str, str]
    sharded: bool
    files_metadata: Mapping[str, HfFileMetadata]


class ModelTarget(Protocol):
    """Readable model repository target."""

    @property
    def name(self) -> str:
        """Return a human-readable target name."""

    @property
    def source(self) -> Literal["local", "hf"]:
        """Return the target source kind."""

    def exists(self, path: str) -> bool:
        """Return whether a file exists at a target-relative path."""

    def list_files(self) -> Sequence[str]:
        """Return target-relative POSIX file paths."""

    def size(self, path: str) -> int | None:
        """Return file size in bytes, or None when the file is absent."""

    def read_bytes(self, path: str, *, max_bytes: int | None = None) -> bytes:
        """Read file bytes from a target-relative path."""

    def read_text(self, path: str, *, max_bytes: int | None = None) -> str:
        """Read UTF-8 text from a target-relative path."""

    def safetensors_header(self) -> SafetensorsHeader | None:
        """Return the aggregated safetensors header, or None when unavailable."""


@runtime_checkable
class MlxListingMetadata(Protocol):
    """Optional Hub listing metadata used for MLX-compatibility signals."""

    @property
    def tags(self) -> frozenset[str]:
        """Return repository tags."""

    @property
    def library_name(self) -> str | None:
        """Return the declared library name, if any."""


class HfSiblingProtocol(Protocol):
    """Hugging Face repository sibling metadata."""

    rfilename: str
    size: int | None


class HfModelInfoProtocol(Protocol):
    """Hugging Face model info metadata used by the target."""

    siblings: Sequence[HfSiblingProtocol]
    tags: Sequence[str] | None
    library_name: str | None


class HfHubProtocol(Protocol):
    """Small Hugging Face Hub adapter boundary."""

    def model_info(self, repo_id: str, *, files_metadata: bool) -> HfModelInfoProtocol:
        """Return model repository metadata."""

    def download_bytes(self, repo_id: str, filename: str) -> bytes:
        """Download a single repository file as bytes."""

    def safetensors_metadata(self, repo_id: str) -> HfSafetensorsRepoMetadata | None:
        """Return safetensors header metadata via Range requests, or None when absent."""

    def safetensors_file_metadata(self, repo_id: str, filename: str) -> HfFileMetadata:
        """Return one safetensors file's header metadata via a Range request."""

    def snapshot_download(self, repo_id: str, *, allow_patterns: Sequence[str]) -> str:
        """Download the matching repository files and return the local snapshot folder."""


@dataclass(frozen=True, slots=True, kw_only=True)
class HfSnapshot:
    """A repository snapshot on local disk, and the commit it was resolved to."""

    path: Path
    revision: str | None


@contextmanager
def _hub_progress_bars_disabled() -> Iterator[None]:
    """Silence huggingface_hub progress bars for the block, then restore the prior state.

    ``get_safetensors_metadata`` draws a "Parse safetensors files" bar on stderr
    (huggingface_hub 1.19.0 ``hf_api.py:6688``). Helpers verified in
    ``huggingface_hub/utils/tqdm.py``: ``progress_bar_states`` (:105, the per-group
    mapping that both helpers clear), ``disable_progress_bars`` (:108),
    ``enable_progress_bars`` (:158), ``are_progress_bars_disabled`` (:190). The mapping is
    snapshotted and restored, so a caller's per-group settings survive.
    """
    from huggingface_hub.utils.tqdm import (
        are_progress_bars_disabled,
        disable_progress_bars,
        enable_progress_bars,
    )

    # The module itself: ``huggingface_hub.utils.tqdm`` as an attribute is the tqdm class.
    states = cast(
        "dict[str, bool]", sys.modules[disable_progress_bars.__module__].progress_bar_states
    )
    snapshot = dict(states)
    was_disabled = are_progress_bars_disabled()
    if not was_disabled:
        with warnings.catch_warnings():
            # HF_HUB_DISABLE_PROGRESS_BARS=0 has priority and makes this a warning no-op.
            warnings.simplefilter("ignore")
            disable_progress_bars()
    try:
        yield
    finally:
        if not was_disabled:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                enable_progress_bars()
            states.clear()
            states.update(snapshot)


def _missing_safetensors_entry(exc: BaseException) -> str | None:
    """Return the missing ``.safetensors`` filename when ``exc`` is the Hub's entry 404.

    Only ``RemoteEntryNotFoundError`` (huggingface_hub 1.19.0 ``errors.py:367``, raised by
    ``hf_raise_for_status`` for ``X-Error-Code: EntryNotFound``) on a ``.safetensors``
    URL qualifies. ``LocalEntryNotFoundError`` (``errors.py:394``) is a connection
    problem and every other error stays a tool error.
    """
    from huggingface_hub.errors import RemoteEntryNotFoundError

    if not isinstance(exc, RemoteEntryNotFoundError):
        return None
    response = getattr(exc, "response", None)
    if response is None:
        return None
    try:
        url = response.url
    except RuntimeError:  # httpx and httpx2: a response with no request has no URL
        return None
    path = urlparse(str(url)).path
    if not path.endswith(".safetensors"):
        return None
    return path.rsplit("/", 1)[-1]


class DefaultHfHub:
    """Hugging Face Hub adapter using targeted metadata and file reads."""

    def model_info(self, repo_id: str, *, files_metadata: bool) -> HfModelInfoProtocol:
        """Return model repository metadata from huggingface_hub."""
        from huggingface_hub import model_info

        return cast(
            "HfModelInfoProtocol",
            model_info(repo_id=repo_id, files_metadata=files_metadata),
        )

    def download_bytes(self, repo_id: str, filename: str) -> bytes:
        """Download a single file from huggingface_hub and read it as bytes."""
        from huggingface_hub import hf_hub_download

        downloaded_path = hf_hub_download(repo_id=repo_id, filename=filename)
        return Path(downloaded_path).read_bytes()

    def snapshot_download(self, repo_id: str, *, allow_patterns: Sequence[str]) -> str:
        """Download the matching files into the Hub cache and return the snapshot folder."""
        from huggingface_hub import snapshot_download

        # huggingface_hub 1.19.0 _snapshot_download.py:371: the returned folder is
        # <cache>/models--<org>--<name>/snapshots/<commit sha>.
        return snapshot_download(repo_id=repo_id, allow_patterns=list(allow_patterns))

    def safetensors_metadata(self, repo_id: str) -> HfSafetensorsRepoMetadata | None:
        """Read safetensors header metadata from huggingface_hub (Range, no download)."""
        from huggingface_hub import HfApi
        from huggingface_hub.errors import NotASafetensorsRepoError, SafetensorsParsingError

        try:
            with _hub_progress_bars_disabled():
                return cast("HfSafetensorsRepoMetadata", HfApi().get_safetensors_metadata(repo_id))
        except (NotASafetensorsRepoError, SafetensorsParsingError):
            return None
        except Exception as exc:
            missing = _missing_safetensors_entry(exc)
            if missing is not None:
                raise SafetensorsHeaderError(
                    f"safetensors shard {missing} is absent from the repository"
                ) from exc
            raise TargetError(
                f"Could not read safetensors metadata for {repo_id}: "
                f"{redact_local_paths(str(exc))}",
                target=repo_id,
                source="hf",
            ) from exc

    def safetensors_file_metadata(self, repo_id: str, filename: str) -> HfFileMetadata:
        """Read one file's safetensors header from huggingface_hub (Range, no download)."""
        from huggingface_hub import HfApi
        from huggingface_hub.errors import SafetensorsParsingError

        try:
            with _hub_progress_bars_disabled():
                # huggingface_hub 1.19.0 hf_api.py:6704 parse_safetensors_file_metadata.
                return cast(
                    "HfFileMetadata", HfApi().parse_safetensors_file_metadata(repo_id, filename)
                )
        except SafetensorsParsingError as exc:
            raise SafetensorsHeaderError(f"{filename}: {exc}") from exc
        except Exception as exc:
            if _missing_safetensors_entry(exc) is not None:
                # Only listed shards are read one by one, so this is a Hub inconsistency.
                raise SafetensorsHeaderError(
                    f"safetensors shard {filename} returned 404 although the repository "
                    "listing includes it"
                ) from exc
            raise TargetError(
                f"Could not read safetensors metadata for {repo_id}:{filename}: "
                f"{redact_local_paths(str(exc))}",
                target=f"{repo_id}:{filename}",
                source="hf",
            ) from exc


def _not_a_local_directory(requested_root: Path) -> TargetError:
    """Return the error for a missing local folder: the message names it, ``target`` keeps it."""
    identity = describe_local_path(requested_root)
    if identity.kind == "cache snapshot" and identity.revision is not None:
        message = (
            "Local target must be an existing directory: "
            f"{identity.label} (cache snapshot {identity.revision[:7]})"
        )
    else:
        message = redact_local_paths(
            f"Local target must be an existing directory: {requested_root}",
            model_dirs=(requested_root,),
        )
    return TargetError(message, target=str(requested_root), source="local")


class LocalTarget:
    """Readable target backed by a local model directory.

    Reads stay inside the directory: a symlink resolving outside it is rejected. The one
    exception is a Hugging Face cache snapshot (``models--*/snapshots/<commit>``), whose
    files are links into the repo's own ``blobs/``. Such a link is followed when it sits
    directly in the snapshot tree and ends at a hash-named regular file directly in a
    real ``blobs/`` directory.

    huggingface_hub 1.32 and later store large (Xet) files once per cache, in the shared
    blob store ``<cache>/blobs/<xx>/<hash>``, and link the repo's blob there. A link that
    ends in that store is followed too, when the store is a real directory carrying the
    ``.huggingface-shared-blobs`` marker of layout version 1 and the link ends at a
    hash-named regular file in its two-character prefix directory. Store entries are
    named by their content and shared by every repo in the cache, so any such entry in
    the same cache is accepted, not only one this repo's blobs point to.

    These allowances are fixed when the target is built, and files are then opened by
    path. A cache that another process changes after that is outside what this check
    promises.
    """

    __slots__ = ("_hf_blobs", "_hf_shared_store", "_root")

    def __init__(self, root: str | Path) -> None:
        """Initialize a local target rooted at an existing directory."""
        try:
            requested_root = Path(root).expanduser()
        except RuntimeError as exc:
            # "~user" for a user with no home: name the path as typed, with no traceback.
            raise TargetError(
                f"Local target must be an existing directory: {root}",
                target=str(root),
                source="local",
            ) from exc
        try:
            resolved_root = requested_root.resolve(strict=True)
        except OSError as exc:
            raise _not_a_local_directory(requested_root) from exc
        if not resolved_root.is_dir():
            raise _not_a_local_directory(requested_root)
        self._root = resolved_root
        self._hf_blobs: Path | None = _hf_cache_blobs_dir(resolved_root)
        self._hf_shared_store: Path | None = (
            _hf_shared_blobs_store(resolved_root) if self._hf_blobs is not None else None
        )

    @property
    def name(self) -> str:
        """Return the resolved local model directory path."""
        return str(self._root)

    @property
    def source(self) -> Literal["local"]:
        """Return the local source kind."""
        return "local"

    def exists(self, path: str) -> bool:
        """Return whether a file exists at a model-relative path.

        A name the filesystem cannot stat (too long, no permission) is absent: on Python
        3.11-3.13 ``Path.is_file`` raises ``OSError`` for it instead of returning False.
        In a Hugging Face cache snapshot a file's blob link is followed, and a link whose
        blob is missing (an incomplete download) is absent. A blob that links onward
        into the cache's shared blob store is followed to its store entry. If that entry
        is missing, this raises a target error saying so; the file is not reported as
        absent.
        """
        file_path = self._path(path)
        try:
            return file_path.is_file()
        except OSError:
            return False

    def list_files(self) -> Sequence[str]:
        """Return sorted relative POSIX paths for files under the model root."""
        files: list[str] = []
        for path in self._root.rglob("*"):
            if not path.is_file():
                continue
            relative_path = path.relative_to(self._root).as_posix()
            try:
                self._path(relative_path)
            except TargetError:
                continue
            files.append(relative_path)
        return tuple(sorted(files))

    def size(self, path: str) -> int | None:
        """Return file size in bytes without reading file contents."""
        file_path = self._path(path)
        try:
            file_stat = file_path.stat()
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise self._target_error(f"Could not stat local target file: {path}", path) from exc
        if not S_ISREG(file_stat.st_mode):
            return None
        return file_stat.st_size

    def read_bytes(
        self,
        path: str,
        *,
        max_bytes: int | None = None,
        offset: int = 0,
        length: int | None = None,
    ) -> bytes:
        """Read bytes from a model-relative path.

        With ``length`` given, this is a bounded ranged read: seek to
        ``offset`` and read at most ``length`` bytes (fewer at EOF). This is
        the primitive the parity delta map uses to byte-compare large tensor
        payloads in bounded chunks, without ever materializing a whole
        tensor's bytes in memory at once. With ``length`` omitted (the
        default), behavior is unchanged from before ``offset``/``length``
        existed: the whole file is read, or a leading ``max_bytes`` prefix
        when given; ``offset`` is not consulted in that case.
        """
        file_path = self._path(path)
        try:
            if length is not None:
                if offset < 0 or length < 0:
                    msg = f"offset and length must be non-negative, got {offset=}, {length=}"
                    raise ValueError(msg)
                with file_path.open("rb") as file:
                    file.seek(offset)
                    return file.read(length)
            if max_bytes is None:
                return file_path.read_bytes()
            with file_path.open("rb") as file:
                return file.read(max_bytes)
        except OSError as exc:
            raise self._target_error(f"Could not read local target file: {path}", path) from exc

    def read_text(self, path: str, *, max_bytes: int | None = None) -> str:
        """Read UTF-8 text from a model-relative path."""
        return self.read_bytes(path, max_bytes=max_bytes).decode("utf-8")

    def safetensors_header(self) -> SafetensorsHeader | None:
        """Read and aggregate safetensors headers from disk without reading weights.

        Only the root index's weight map is used, as on the Hugging Face path, so a
        nested component index never feeds tensors into the root header. A stale root
        index is ignored (the shipped top-level shards are read and their weight map
        synthesized); a root index with missing shards raises ``SafetensorsHeaderError``.
        """
        files = self.list_files()
        index_path = root_index_path(files)
        weight_map = self._index_weight_map(index_path) if index_path is not None else None
        layout = classify_shard_layout(
            files, weight_map, index_path=index_path, present=self._shard_present
        )
        if layout.kind.missing_weights:
            raise SafetensorsHeaderError(layout.absent_message())
        if layout.kind is ShardLayoutKind.CONSISTENT and weight_map and index_path:
            # The shards the index names, at the paths the presence check resolved.
            weight_map = {
                key: resolve_shard_path(index_path, value) for key, value in weight_map.items()
            }
            shard_paths = list(layout.named)
        elif layout.kind is ShardLayoutKind.STALE_ALL_ABSENT_WITH_SHIPPED:
            limit = layout.shipped_limit_message()
            if limit is not None:
                raise SafetensorsHeaderError(limit)
            # Same shard set the HF path reads: only the loader-eligible shipped shards.
            weight_map = None
            shard_paths = list(layout.shipped)
        else:
            weight_map = None
            shard_paths = _canonical_shard_paths(files, weight_map)
        if not shard_paths:
            return None
        file_headers = [self._read_local_file_header(path) for path in shard_paths]
        return build_local_header(file_headers, weight_map=weight_map)

    def _read_local_file_header(self, path: str) -> FileHeader:
        prefix = self.read_bytes(path, max_bytes=8)
        if len(prefix) < 8:
            raise SafetensorsHeaderError(f"{path}: truncated safetensors header prefix")
        header_length = int(struct.unpack("<Q", prefix)[0])
        if header_length > _MAX_HEADER_BYTES:
            raise SafetensorsHeaderError(f"{path}: safetensors header too large")
        raw = self.read_bytes(path, max_bytes=8 + header_length)
        return parse_file_header(path, raw, file_size=self.size(path))

    def _shard_present(self, path: str) -> bool:
        """Presence as ``text/safetensors.index`` sees it; an escaping path is absent."""
        try:
            return self.exists(path)
        except (TargetError, UnicodeError):
            return False

    def _index_weight_map(self, index_path: str) -> dict[str, str] | None:
        try:
            size = self.size(index_path)
            if size is None or size > _MAX_INDEX_BYTES:
                return None
            return parse_index_weight_map(self.read_text(index_path))
        except (UnicodeError, TargetError):
            return None

    def _path(self, path: str) -> Path:
        # RuntimeError: Python 3.11 and 3.12 raise it from resolve() for a symlink loop.
        try:
            candidate = (self._root / path).resolve(strict=False)
        except (OSError, ValueError, RuntimeError) as exc:
            raise self._target_error(f"Invalid local target path: {path}", path) from exc
        try:
            candidate.relative_to(self._root)
        except ValueError as exc:
            # A Hugging Face cache snapshot's leaf link to a hash-named regular file
            # directly in its own real blobs/ (a missing one is absent), or onward into
            # its cache root's marked shared blob store; the requested path's lexical
            # parent must stay in root.
            if self._hf_blobs is not None:
                accepted = self._hf_one_hop_blob(candidate) is not False or _is_hf_shared_blob(
                    self._hf_shared_store, candidate
                )
                missing = not accepted and _is_missing_hf_shared_blob(
                    self._hf_shared_store, candidate
                )
                if (accepted or missing) and self._lexical_parent_in_root(path):
                    if accepted:
                        return candidate
                    raise self._target_error(
                        f"{path} is missing from the Hugging Face cache store: "
                        "its link points to a stored copy that does not exist",
                        path,
                    ) from exc
            raise self._target_error(
                f"Local target path is outside the model root: {path}",
                path,
            ) from exc
        return candidate

    def _hf_one_hop_blob(self, candidate: Path) -> bool | None:
        """Whether a resolved path is a one-hop blob: True, False, or None when missing.

        The blob must be a hash-named regular file directly in the snapshot's own
        ``blobs/``. A missing blob (an incomplete download) is None, so it reads as
        absent; any other failure to inspect it refuses the path.
        """
        if candidate.parent != self._hf_blobs or not _HF_BLOB_NAME.fullmatch(candidate.name):
            return False
        try:
            return S_ISREG(candidate.lstat().st_mode)
        except FileNotFoundError:
            return None
        except OSError:
            return False

    def _lexical_parent_in_root(self, path: str) -> bool:
        try:
            parent = (self._root / path).parent.resolve(strict=False)
        except (OSError, ValueError, RuntimeError) as exc:
            raise self._target_error(f"Invalid local target path: {path}", path) from exc
        return parent.is_relative_to(self._root)

    def _target_error(self, message: str, path: str | Path) -> TargetError:
        return TargetError(message, target=str(path), source=self.source)


class HfTarget:
    """Readable target backed by Hugging Face Hub model metadata."""

    __slots__ = ("_hub", "_library_name", "_metadata", "_repo_id", "_tags")

    def __init__(self, repo_id: str, *, hub: HfHubProtocol | None = None) -> None:
        """Initialize a Hugging Face target from model repository metadata."""
        self._repo_id = repo_id
        self._hub = hub if hub is not None else DefaultHfHub()
        try:
            info = self._hub.model_info(repo_id, files_metadata=True)
        except TargetError:
            raise
        except Exception as exc:
            raise TargetError(
                f"Could not inspect Hugging Face model {repo_id}: {redact_local_paths(str(exc))}",
                target=repo_id,
                source="hf",
            ) from exc
        self._metadata = {sibling.rfilename: sibling.size for sibling in info.siblings}
        self._tags = frozenset(info.tags or ())
        self._library_name = info.library_name

    @property
    def name(self) -> str:
        """Return the Hugging Face repository ID."""
        return self._repo_id

    @property
    def source(self) -> Literal["hf"]:
        """Return the Hugging Face source kind."""
        return "hf"

    @property
    def tags(self) -> frozenset[str]:
        """Return repository tags from listing metadata."""
        return self._tags

    @property
    def library_name(self) -> str | None:
        """Return the declared library name, if any."""
        return self._library_name

    def exists(self, path: str) -> bool:
        """Return whether a file exists in repository metadata."""
        return path in self._metadata

    def list_files(self) -> Sequence[str]:
        """Return sorted repository file paths from metadata."""
        return tuple(sorted(self._metadata))

    def size(self, path: str) -> int | None:
        """Return file size from repository metadata."""
        return self._metadata.get(path)

    def read_bytes(self, path: str, *, max_bytes: int | None = None) -> bytes:
        """Download and read bytes for one metadata-listed repository file.

        ``max_bytes`` truncates the returned bytes *after* the whole file is
        downloaded; on this Hugging Face path it is not a bandwidth bound (unlike
        ``LocalTarget``, which streams only ``max_bytes`` from disk). To avoid
        fetching a large file, pre-check :meth:`size` or read the safetensors header
        via :meth:`safetensors_header`, which uses HTTP Range requests.
        """
        if path not in self._metadata:
            raise self._target_error(
                f"Hugging Face target path is not listed in repo metadata: {path}",
                path,
            )
        try:
            data = self._hub.download_bytes(self._repo_id, path)
        except TargetError:
            raise
        except Exception as exc:
            raise self._target_error(
                f"Could not read Hugging Face model file {path}: {redact_local_paths(str(exc))}",
                path,
            ) from exc
        return data if max_bytes is None else data[:max_bytes]

    def read_text(self, path: str, *, max_bytes: int | None = None) -> str:
        """Read UTF-8 text from one repository file."""
        return self.read_bytes(path, max_bytes=max_bytes).decode("utf-8")

    def snapshot(self, *, allow_patterns: Sequence[str]) -> HfSnapshot:
        """Download the matching repository files and return the local snapshot.

        The revision is the commit the snapshot folder is named after, when the folder
        sits in a Hub cache ``snapshots/`` directory; otherwise it is None.
        """
        try:
            folder = Path(self._hub.snapshot_download(self._repo_id, allow_patterns=allow_patterns))
        except TargetError:
            raise
        except Exception as exc:
            raise TargetError(
                f"Could not download a snapshot of Hugging Face model {self._repo_id}: "
                f"{redact_local_paths(str(exc))}",
                target=self._repo_id,
                source="hf",
            ) from exc
        revision = folder.name if folder.parent.name == "snapshots" else None
        return HfSnapshot(path=folder, revision=revision)

    def safetensors_header(self) -> SafetensorsHeader | None:
        """Map the Hugging Face safetensors header metadata, no weight download.

        A stale root index (every named shard absent, other top-level shards shipped)
        reads each shipped shard's own header; a root index with missing shards raises
        ``SafetensorsHeaderError`` naming them, without asking the Hub to walk the index.
        """
        layout = self._root_shard_layout()
        if layout.kind.missing_weights:
            raise SafetensorsHeaderError(layout.absent_message())
        if layout.kind is ShardLayoutKind.STALE_ALL_ABSENT_WITH_SHIPPED:
            limit = layout.shipped_limit_message()
            if limit is not None:
                raise SafetensorsHeaderError(limit)
            return self._shipped_shards_header(layout.shipped)
        repo_meta = self._hub.safetensors_metadata(self._repo_id)
        if repo_meta is None:
            return None
        # Root index values, normalized as the local target resolves them ("./x" is "x"),
        # so the file names and listing sizes match the local header.
        normalized = _ShippedShardsMetadata(
            weight_map={key: posixpath.normpath(v) for key, v in repo_meta.weight_map.items()},
            sharded=repo_meta.sharded,
            files_metadata={
                posixpath.normpath(name): meta for name, meta in repo_meta.files_metadata.items()
            },
        )
        file_sizes = {name: self._metadata.get(name) for name in normalized.files_metadata}
        return map_hf_repo_metadata(normalized, file_sizes=file_sizes)

    def _root_shard_layout(self) -> ShardLayout:
        files = self.list_files()
        index_path = root_index_path(files)
        weight_map: dict[str, str] | None = None
        if index_path is not None:
            size = self.size(index_path)
            if size is not None and size <= _MAX_INDEX_BYTES:
                try:
                    weight_map = parse_index_weight_map(self.read_text(index_path))
                except UnicodeError:
                    weight_map = None
        return classify_shard_layout(files, weight_map, index_path=index_path)

    def _shipped_shards_header(self, shipped: Sequence[str]) -> SafetensorsHeader:
        files_metadata = {
            name: self._hub.safetensors_file_metadata(self._repo_id, name) for name in shipped
        }
        weight_map: dict[str, str] = {}
        for name in shipped:
            for tensor in files_metadata[name].tensors:
                weight_map[tensor] = name
        repo_meta = _ShippedShardsMetadata(
            weight_map=weight_map, sharded=len(shipped) > 1, files_metadata=files_metadata
        )
        file_sizes = {name: self._metadata.get(name) for name in shipped}
        return map_hf_repo_metadata(repo_meta, file_sizes=file_sizes)

    def _target_error(self, message: str, path: str) -> TargetError:
        return TargetError(message, target=f"{self._repo_id}:{path}", source=self.source)
