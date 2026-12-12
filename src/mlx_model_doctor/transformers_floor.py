"""The oldest transformers release a model or tokenizer is loaded through.

``mlx-lm`` and ``mlx-vlm`` load through ``transformers``, and their own requirements
admit releases without the three security fixes that set the minimum below. The optional
extras declare the same minimum, but an environment can still hold an older release, so
every load checks first.
"""

import os
import sys
from importlib import metadata, util
from pathlib import Path

from packaging.version import Version

from mlx_model_doctor.environment import format_upgrade_commands, has_uv_context
from mlx_model_doctor.errors import DependencyError

# The first release that contains the fixes for these three advisories: GHSA-fgcw-684q-jj6r,
# GHSA-xrqw-3rrv-vx5w and GHSA-x9r9-c232-4q39. Both extras in pyproject.toml declare the
# same minimum.
# 5.10.1 is the first release you can install outside the stated range of all three (5.10.0 is
# yanked), and it still lacks one of the fixes: GHSA-x9r9-c232-4q39 lists releases up to 5.8.1
# and names no fixed release, and its fix (transformers PR 48620) first ships in 5.17.0.
# GHSA-p9cj-vqc4-6qf6 and GHSA-fv5v-hfxp-5379 are first fixed in 5.25.0, which needs
# huggingface_hub 2.4 or newer. The minimum stays below 5.25.0 so that environments with
# huggingface_hub 1.x can still install the extras.
MINIMUM_TRANSFORMERS = "5.17.0"


def require_safe_transformers(*, extra_name: str) -> None:
    """Refuse to go on when the installed transformers is older than the minimum.

    Reads the version from package metadata and never imports transformers. Returns
    when transformers is not installed, so the import that follows reports it missing.

    Args:
        extra_name: The optional extra that the upgrade commands name.

    Raises:
        DependencyError: transformers is older than the minimum, or its version
            could not be read.
    """
    if not _is_importable():
        return
    installed = _installed_version()
    if installed is not None and installed >= Version(MINIMUM_TRANSFORMERS):
        return
    raise DependencyError(
        missing_package="transformers",
        extra_name=extra_name,
        executable=sys.executable,
        message=_refusal_message(installed, extra_name=extra_name),
    )


def _is_importable() -> bool:
    try:
        spec = util.find_spec("transformers")
    except ValueError:
        # An already loaded module with no spec.
        return True
    if spec is None:
        return False
    # A plain folder of that name is found as a namespace package: search locations, no origin.
    return spec.origin is not None or spec.submodule_search_locations is None


def _installed_version() -> Version | None:
    """Return the installed version, or ``None`` when it cannot be read or parsed."""
    try:
        return Version(metadata.version("transformers"))
    except Exception:
        # Missing, damaged or versionless metadata fails in ways that differ between
        # Python releases. Any of them means the version is unknown, so the load is refused.
        return None


def _refusal_message(installed: Version | None, *, extra_name: str) -> str:
    if installed is None:
        problem = (
            f"The installed transformers version could not be read for {sys.executable}; "
            f"loading a model needs {MINIMUM_TRANSFORMERS} or newer."
        )
    else:
        problem = (
            f"transformers {installed} is installed for {sys.executable}; "
            f"loading a model needs {MINIMUM_TRANSFORMERS} or newer."
        )
    first, second = format_upgrade_commands(
        requirement=f"transformers>={MINIMUM_TRANSFORMERS}",
        extra_name=extra_name,
        has_uv_context=has_uv_context(cwd_files=_cwd_file_names(), environ=os.environ),
    )
    return (
        f"{problem} {MINIMUM_TRANSFORMERS} is the first release that contains the fixes for "
        "these three advisories: GHSA-fgcw-684q-jj6r, GHSA-xrqw-3rrv-vx5w and GHSA-x9r9-c232-4q39. "
        "Nothing was loaded. "
        f"Upgrade with: {first} (or: {second})"
    )


def _cwd_file_names() -> set[str]:
    try:
        return {path.name for path in Path.cwd().iterdir()}
    except OSError:
        return set()
