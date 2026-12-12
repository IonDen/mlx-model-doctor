"""Package-rooted errors."""


class ModelDoctorError(Exception):
    """Base error for tool-level model doctor failures."""


class MemorySafetyError(ModelDoctorError):
    """A requested runtime operation could not be bounded by memory caps."""


class WorkerArtifactError(ModelDoctorError):
    """A parity worker's JSON result artifact failed validation before it was trusted."""


class TargetError(ModelDoctorError, ValueError):
    """A target could not be resolved or read."""

    def __init__(self, message: str, *, target: str, source: str) -> None:
        """Initialize a target resolution error."""
        super().__init__(message)
        self.target = target
        self.source = source


def raise_for_hf_target_error(exc: TargetError) -> None:
    """Propagate Hugging Face target errors as tool-level failures."""
    if exc.source == "hf":
        raise exc


class DependencyError(ModelDoctorError, ImportError):
    """An explicitly requested optional dependency is missing or too old to use.

    A dependency whose version cannot be read counts as too old. ``missing_package`` names
    the package to install or upgrade.
    """

    def __init__(
        self,
        *,
        missing_package: str,
        extra_name: str,
        executable: str,
        message: str | None = None,
    ) -> None:
        """Initialize an optional dependency error; the default message says it is missing."""
        self.missing_package = missing_package
        self.extra_name = extra_name
        self.executable = executable
        super().__init__(
            message
            if message is not None
            else f"{missing_package} is not installed in this Python environment: {executable}"
        )
