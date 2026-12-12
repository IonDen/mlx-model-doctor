"""The oldest transformers this tool loads a model through, and the refusal below it.

Each test puts a stand-in ``transformers`` distribution first on ``sys.path`` (a package
that fails when it is imported, plus its metadata), so the real version lookup runs and
no result depends on the transformers installed here.
"""

import importlib
import json
import sys
import tomllib
import types
from collections.abc import Callable
from importlib import metadata, util
from importlib.machinery import ModuleSpec, PathFinder
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from mlx_model_doctor import api, cli
from mlx_model_doctor.checks.smoke import MlxLmBackend, MlxVlmBackend
from mlx_model_doctor.context import CheckContext
from mlx_model_doctor.errors import DependencyError, ModelDoctorError
from mlx_model_doctor.parity import prompts as prompts_module
from mlx_model_doctor.parity import worker as worker_module
from mlx_model_doctor.parity.orchestrator import SubprocessLauncher
from tests.fakes import FakeTarget, check_options, use_fake_home
from tests.parity_fakes import write_parity_model_repo

REPO_ROOT = Path(__file__).resolve().parents[1]
LOADER_PACKAGES = ("mlx_lm", "mlx_vlm", "transformers")

InstallTransformers = Callable[[str | None], None]


class _ReachedError(Exception):
    """A stand-in for work that must not start on an old transformers."""


@pytest.fixture
def install_transformers(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> InstallTransformers:
    """Return a function that makes a stand-in transformers the one Python finds.

    ``None`` writes metadata that has no version.
    """

    def install(version: str | None) -> None:
        site = tmp_path_factory.mktemp("site")
        package = site / "transformers"
        package.mkdir()
        (package / "__init__.py").write_text(
            "raise AssertionError('transformers was imported')\n", encoding="utf-8"
        )
        dist_info = site / f"transformers-{version or '0'}.dist-info"
        dist_info.mkdir()
        header = "Metadata-Version: 2.1\nName: transformers\n"
        if version is not None:
            header += f"Version: {version}\n"
        (dist_info / "METADATA").write_text(header, encoding="utf-8")
        monkeypatch.delitem(sys.modules, "transformers", raising=False)
        monkeypatch.syspath_prepend(str(site))

    return install


@pytest.fixture
def loader_imports(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every import of a loader package, and stop it before it runs."""
    real_import_module = importlib.import_module
    reached: list[str] = []

    def import_module(name: str, package: str | None = None) -> types.ModuleType:
        if name in LOADER_PACKAGES:
            reached.append(name)
            raise _ReachedError(name)
        if name == "mlx.core":
            return types.ModuleType("mlx.core")
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", import_module)
    return reached


@pytest.fixture
def without_mlx(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``import mlx.core`` fail as it does where mlx is not installed."""
    monkeypatch.setitem(sys.modules, "mlx.core", None)


@pytest.fixture
def transformers_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``transformers`` a folder with no ``__init__.py`` that no package installed.

    A regular package wins over such a folder anywhere on ``sys.path``, so the namespace
    package Python makes of the folder is put in ``sys.modules``.
    """
    (tmp_path / "site" / "transformers").mkdir(parents=True)
    spec = PathFinder.find_spec("transformers", [str(tmp_path / "site")])
    assert spec is not None
    monkeypatch.setitem(sys.modules, "transformers", util.module_from_spec(spec))
    real_version = metadata.version

    def version(name: str) -> str:
        if name == "transformers":
            raise metadata.PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(metadata, "version", version)


def _require(extra_name: str = "mlx-lm") -> None:
    from mlx_model_doctor.transformers_floor import require_safe_transformers

    require_safe_transformers(extra_name=extra_name)


# --- the check ------------------------------------------------------------------------


@pytest.mark.parametrize("version", ["5.16.1", "5.9.0", "5.17.0rc1", "5.17.0.dev0"])
def test_a_version_below_the_floor_is_refused(
    install_transformers: InstallTransformers, version: str
) -> None:
    # Bug: versions compared as text (5.9.0 passes), or a pre-release of the floor passes.
    install_transformers(version)

    with pytest.raises(DependencyError) as exc_info:
        _require()

    assert f"transformers {version} " in str(exc_info.value)


@pytest.mark.parametrize("version", ["5.17.0", "5.17.0.post1", "5.27.1"])
def test_the_floor_and_newer_versions_pass(
    install_transformers: InstallTransformers, version: str
) -> None:
    # Bug: `<=` instead of `<` refuses the first fixed release itself.
    install_transformers(version)

    _require()


def test_an_absent_transformers_is_left_to_the_missing_package_hint(
    install_transformers: InstallTransformers, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug: the check judges metadata left behind by an uninstall, so a user with no
    # transformers is told to upgrade it instead of getting the install hint.
    install_transformers("5.16.1")
    real_find_spec = util.find_spec
    monkeypatch.setattr(
        util, "find_spec", lambda name: None if name == "transformers" else real_find_spec(name)
    )

    _require()


def test_a_transformers_whose_loader_names_no_file_is_still_checked(
    install_transformers: InstallTransformers, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug: "no origin" alone counts as a plain folder, so a package from an unusual loader
    # is taken for a missing one and loads unchecked.
    install_transformers("5.16.1")
    module = types.ModuleType("transformers")
    module.__spec__ = ModuleSpec("transformers", None)
    monkeypatch.setitem(sys.modules, "transformers", module)

    with pytest.raises(DependencyError, match=r"transformers 5\.16\.1 "):
        _require()


@pytest.mark.usefixtures("transformers_folder")
def test_a_plain_folder_named_transformers_counts_as_not_installed() -> None:
    # Bug: a folder of that name is taken for an install with an unreadable version, so
    # the user is told to upgrade a package that is not there.
    _require()


@pytest.mark.usefixtures("transformers_folder")
def test_the_tokenizer_loader_gives_the_install_hint_for_a_plain_folder() -> None:
    # Bug: the folder imports as an empty package and the loader fails with a raw
    # AttributeError instead of the missing-package hint.
    with pytest.raises(DependencyError, match="Install it with") as exc_info:
        prompts_module._default_tokenizer_loader("/some/path")

    assert exc_info.value.missing_package == "transformers"


@pytest.mark.parametrize("version", ["not-a-version", None])
def test_an_unreadable_version_is_refused(
    install_transformers: InstallTransformers, version: str | None
) -> None:
    # Bug: a version that does not parse, or is not there, counts as new enough or
    # escapes as a raw InvalidVersion / KeyError / TypeError.
    install_transformers(version)

    with pytest.raises(DependencyError, match="version could not be read") as exc_info:
        _require()

    assert "5.17.0" in str(exc_info.value)


def test_an_importable_transformers_without_metadata_is_refused(
    install_transformers: InstallTransformers, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug: PackageNotFoundError is read as "not installed", so a source checkout on
    # sys.path loads unchecked.
    install_transformers("5.27.1")
    real_version = metadata.version

    def version(name: str) -> str:
        if name == "transformers":
            raise metadata.PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(metadata, "version", version)

    with pytest.raises(DependencyError, match="version could not be read"):
        _require()


def test_a_loaded_transformers_without_a_spec_is_still_checked(
    install_transformers: InstallTransformers, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug: find_spec raises ValueError for a loaded module with no spec, and that
    # escapes as a crash or is read as "not installed".
    install_transformers("5.16.1")
    monkeypatch.setitem(sys.modules, "transformers", types.ModuleType("transformers"))

    with pytest.raises(DependencyError, match=r"transformers 5\.16\.1 "):
        _require()


@pytest.mark.parametrize("extra_name", ["mlx-lm", "mlx-vlm"])
@pytest.mark.parametrize(
    ("version", "problem"),
    [
        ("5.16.1", "transformers 5.16.1 is installed for /opt/env/bin/python; "),
        (None, "The installed transformers version could not be read for /opt/env/bin/python; "),
    ],
)
def test_the_refusal_says_what_was_found_why_and_how_to_upgrade(
    install_transformers: InstallTransformers,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    extra_name: str,
    version: str | None,
    problem: str,
) -> None:
    # Bug: the message claims more than the advisories state, leaves out the interpreter,
    # names the other extra, or gives a pip command that leaves transformers as it is.
    install_transformers(version)
    monkeypatch.setattr(sys, "executable", "/opt/env/bin/python")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(DependencyError) as exc_info:
        _require(extra_name)

    assert str(exc_info.value) == (
        f"{problem}loading a model needs 5.17.0 or newer. "
        "5.17.0 is the first release that contains the fixes for these three advisories: "
        "GHSA-fgcw-684q-jj6r, GHSA-xrqw-3rrv-vx5w and GHSA-x9r9-c232-4q39. Nothing was loaded. "
        'Upgrade with: python -m pip install --upgrade "transformers>=5.17.0" '
        f'"mlx-model-doctor[{extra_name}]" '
        f'(or: uv add "transformers>=5.17.0" "mlx-model-doctor[{extra_name}]")'
    )


def test_every_version_in_the_refusal_follows_the_checked_minimum(
    install_transformers: InstallTransformers, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug: the minimum moves and one sentence of the refusal still names the old one.
    from mlx_model_doctor import transformers_floor

    install_transformers("5.27.1")
    monkeypatch.setattr(transformers_floor, "MINIMUM_TRANSFORMERS", "6.1.0")

    with pytest.raises(DependencyError) as exc_info:
        _require()

    message = str(exc_info.value)
    assert "needs 6.1.0 or newer. 6.1.0 is the first release" in message
    assert "5.17.0" not in message


def test_the_refusal_keeps_the_dependency_error_attributes(
    install_transformers: InstallTransformers,
) -> None:
    # Bug: code that catches DependencyError and reads its attributes breaks.
    install_transformers("5.16.1")

    with pytest.raises(ModelDoctorError) as exc_info:
        _require("mlx-vlm")

    error = exc_info.value
    # The public class itself: a private subclass would be a name nobody can look up.
    assert type(error) is DependencyError
    assert error.missing_package == "transformers"
    assert error.extra_name == "mlx-vlm"
    assert error.executable == sys.executable


@pytest.mark.parametrize(
    ("in_uv_project", "first", "second"),
    [(True, "uv add", "python -m pip"), (False, "python -m pip", "uv add")],
)
def test_the_upgrade_command_of_the_active_tool_comes_first(
    install_transformers: InstallTransformers,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    in_uv_project: bool,
    first: str,
    second: str,
) -> None:
    # Bug: a uv project is told to use pip first, unlike the install hint.
    install_transformers("5.16.1")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path / ".venv"))
    if in_uv_project:
        (tmp_path / "uv.lock").touch()

    with pytest.raises(DependencyError) as exc_info:
        _require()

    message = str(exc_info.value)
    assert 0 < message.index(first) < message.index(second)


# --- every path that loads a model or a tokenizer ---------------------------------------


def test_text_smoke_stops_before_mlx_lm_is_imported(
    install_transformers: InstallTransformers, loader_imports: list[str]
) -> None:
    # Bug: the text smoke load has no version check.
    install_transformers("5.16.1")

    with pytest.raises(DependencyError) as exc_info:
        MlxLmBackend().generate(CheckContext(target=FakeTarget(files={}), options=check_options()))

    assert exc_info.value.extra_name == "mlx-lm"
    assert loader_imports == []


def test_vlm_smoke_stops_before_mlx_vlm_is_imported(
    install_transformers: InstallTransformers, loader_imports: list[str]
) -> None:
    # Bug: the VLM smoke load has no version check, or names the mlx-lm extra.
    install_transformers("5.16.1")

    with pytest.raises(DependencyError) as exc_info:
        MlxVlmBackend().generate(CheckContext(target=FakeTarget(files={}), options=check_options()))

    assert exc_info.value.extra_name == "mlx-vlm"
    assert loader_imports == []


def _smoke_load(_tmp_path: Path) -> None:
    MlxLmBackend().generate(CheckContext(target=FakeTarget(files={}), options=check_options()))


def _worker_load(tmp_path: Path) -> None:
    model = write_parity_model_repo(tmp_path / "model")
    worker_module.MlxLmWorkerBackend().load_argmax(
        worker_module.WorkerSpec(
            model_path=str(model),
            adapter_path=None,
            token_ids=((1,),),
            fixture_id="fx-1",
            role="base",
        )
    )


def _worker_process(tmp_path: Path) -> None:
    model = write_parity_model_repo(tmp_path / "model")
    out = str(tmp_path / "out" / "result.json")
    worker_module.main(
        [
            f"--model-path={model}",
            "--token-ids=1",
            "--fixture-id=fx-1",
            "--role=base",
            f"--out={out}",
        ]
    )


MLX_LM_LOADS = pytest.mark.parametrize("load", [_smoke_load, _worker_load, _worker_process])


@pytest.mark.usefixtures("without_mlx")
@MLX_LM_LOADS
def test_an_old_transformers_is_named_before_a_missing_mlx(
    install_transformers: InstallTransformers, tmp_path: Path, load: Callable[[Path], None]
) -> None:
    # Bug: mlx is imported before the version check, so the user installs mlx first and
    # only then learns that transformers is too old.
    install_transformers("5.16.1")

    with pytest.raises(DependencyError) as exc_info:
        load(tmp_path)

    assert exc_info.value.missing_package == "transformers"


@pytest.mark.usefixtures("without_mlx")
@pytest.mark.parametrize("transformers_version", ["5.17.0", "absent"])
@MLX_LM_LOADS
def test_a_missing_mlx_still_gets_the_install_hint(
    install_transformers: InstallTransformers,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    load: Callable[[Path], None],
    transformers_version: str,
) -> None:
    # Bug: the check swallows the mlx hint, or blames transformers when it is absent.
    if transformers_version == "absent":
        monkeypatch.setitem(sys.modules, "transformers", None)
    else:
        install_transformers(transformers_version)

    with pytest.raises(DependencyError, match="Install it with") as exc_info:
        load(tmp_path)

    assert exc_info.value.missing_package == "mlx"


def test_an_injected_vlm_module_is_not_checked(install_transformers: InstallTransformers) -> None:
    # Bug: the check moves out of the import and refuses a caller's own module.
    install_transformers("5.16.1")

    class ReachedMx:
        def device_info(self) -> dict[str, object]:
            raise _ReachedError

    with pytest.raises(ModelDoctorError, match="memory caps"):
        MlxVlmBackend(vlm_module=object(), mx_module=ReachedMx()).generate(  # type: ignore[arg-type]
            CheckContext(target=FakeTarget(files={}), options=check_options())
        )


@pytest.mark.parametrize("launcher", [None, SubprocessLauncher(vocab_size=16)])
def test_parity_stops_before_the_sources_are_resolved(
    install_transformers: InstallTransformers,
    monkeypatch: pytest.MonkeyPatch,
    launcher: SubprocessLauncher | None,
) -> None:
    # Bug: parity downloads three repositories first, and only the workers refuse. A
    # caller who builds the real launcher, to set a timeout, gets the same workers.
    install_transformers("5.16.1")
    resolved: list[object] = []

    def resolve_sources(*args: object, **_kwargs: object) -> object:
        resolved.append(args)
        raise _ReachedError

    monkeypatch.setattr(api, "resolve_sources", resolve_sources)

    with pytest.raises(DependencyError) as exc_info:
        api.check_adapter_parity(
            base="org/base",
            adapter="org/adapter",
            fused="org/fused",
            options=api.ParityOptions(launcher=launcher),
        )

    assert exc_info.value.extra_name == "mlx-lm"
    assert resolved == []


def test_parity_with_an_injected_launcher_is_not_checked(
    install_transformers: InstallTransformers, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug: a caller who brings a launcher, so nothing loads here, is refused.
    install_transformers("5.16.1")

    def resolve_sources(*_args: object, **_kwargs: object) -> object:
        raise _ReachedError

    monkeypatch.setattr(api, "resolve_sources", resolve_sources)
    options = api.ParityOptions(launcher=object())  # type: ignore[arg-type]

    with pytest.raises(_ReachedError):
        api.check_adapter_parity(base="b", adapter="a", fused="f", options=options)


def _write_prompts(folder: Path) -> str:
    path = folder / "prompts.json"
    path.write_text(json.dumps([{"prompt": "hi", "completion": "there"}]), encoding="utf-8")
    return str(path)


def test_the_prompts_fixture_stops_before_the_base_is_resolved(
    install_transformers: InstallTransformers, tmp_path: Path
) -> None:
    # Bug: the base is downloaded before the tokenizer loader refuses.
    install_transformers("5.16.1")
    resolved: list[object] = []

    def resolver(*args: object, **_kwargs: object) -> object:
        resolved.append(args)
        raise _ReachedError

    with pytest.raises(DependencyError):
        prompts_module.build_prompts_fixture(
            "org/base",
            _write_prompts(tmp_path),
            resolver=resolver,  # type: ignore[arg-type]
        )

    assert resolved == []


def test_the_prompts_fixture_with_an_injected_loader_is_not_checked(
    install_transformers: InstallTransformers, tmp_path: Path
) -> None:
    # Bug: a caller who brings a tokenizer loader is refused over an unused package.
    install_transformers("5.16.1")

    def resolver(*_args: object, **_kwargs: object) -> object:
        raise _ReachedError

    with pytest.raises(_ReachedError):
        prompts_module.build_prompts_fixture(
            "org/base",
            _write_prompts(tmp_path),
            tokenizer_loader=lambda _path: object(),  # type: ignore[arg-type,return-value]
            resolver=resolver,  # type: ignore[arg-type]
        )


def test_the_tokenizer_loader_stops_before_transformers_is_imported(
    install_transformers: InstallTransformers, loader_imports: list[str]
) -> None:
    # Bug: the loader, called on its own, imports an old transformers.
    install_transformers("5.16.1")

    with pytest.raises(DependencyError):
        prompts_module._default_tokenizer_loader("/some/path")

    assert loader_imports == []


def test_a_parity_worker_stops_before_mlx_lm_is_imported(
    install_transformers: InstallTransformers, loader_imports: list[str]
) -> None:
    # Bug: a worker started on its own loads a model through an old transformers.
    install_transformers("5.16.1")

    with pytest.raises(DependencyError):
        worker_module._import_mlx_lm()

    assert loader_imports == []


# --- the command line -------------------------------------------------------------------

PARITY_COMMAND = ["parity", "mlx", "--base", "MODEL", "--adapter", "MODEL", "--fused", "MODEL"]


def test_the_manual_lists_a_too_old_dependency_under_exit_code_two(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Bug: the manual says only a missing dependency exits 2.
    assert cli.main(["man"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert "  2: tool error, bad target, missing or too old dependency, or zero checks" in lines


@pytest.mark.parametrize(
    ("command", "extra_name"),
    [
        (["check", "local", "MODEL", "--smoke"], "mlx-lm"),
        (["check", "local", "MODEL", "--smoke", "--plugin", "vlm"], "mlx-vlm"),
        (PARITY_COMMAND, "mlx-lm"),
        ([*PARITY_COMMAND, "--prompts", "PROMPTS"], "mlx-lm"),
    ],
    # Not "smoke": an id that equals a marker name is skipped like a marked test.
    ids=["text", "vlm", "parity", "parity-prompts"],
)
def test_cli_on_an_old_transformers_exits_two_with_one_error_line(
    install_transformers: InstallTransformers,
    loader_imports: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: list[str],
    extra_name: str,
) -> None:
    # Bug: the refusal becomes a failed check in a report (exit 1) instead of a tool error,
    # or the upgrade command names the other extra.
    def resolve_sources(*_args: object, **_kwargs: object) -> object:
        raise _ReachedError

    install_transformers("5.16.1")
    monkeypatch.setattr(api, "resolve_sources", resolve_sources)
    paths = {
        "MODEL": str(write_parity_model_repo(tmp_path / "model")),
        "PROMPTS": _write_prompts(tmp_path),
    }

    code = cli.main([paths.get(word, word) for word in command])

    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    (line,) = captured.err.splitlines()
    assert line.startswith("Error: ")
    assert "5.16.1" in line
    assert "5.17.0" in line
    assert (
        f'python -m pip install --upgrade "transformers>=5.17.0" "mlx-model-doctor[{extra_name}]"'
        in line
    )
    assert loader_imports == []


@pytest.mark.parametrize(
    ("version", "problem"),
    [
        ("5.16.1", "transformers 5.16.1 is installed for "),
        (None, "The installed transformers version could not be read for "),
    ],
)
def test_cli_names_the_interpreter_without_the_home_folder(
    install_transformers: InstallTransformers,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    version: str | None,
    problem: str,
) -> None:
    # Bug: the printed interpreter shows the home folder, or is cut to a bare "python"
    # that does not say which environment to upgrade.
    install_transformers(version)
    model = write_parity_model_repo(tmp_path / "model")
    use_fake_home(monkeypatch, home="/Users/someone")
    monkeypatch.setattr(sys, "executable", "/Users/someone/proj/.venv/bin/python")
    monkeypatch.chdir(tmp_path)

    code = cli.main(["check", "local", str(model), "--smoke"])

    captured = capsys.readouterr()
    assert code == 2
    assert captured.err == (
        f"Error: {problem}~/proj/.venv/bin/python; loading a model needs 5.17.0 or newer. "
        "5.17.0 is the first release that contains the fixes for these three advisories: "
        "GHSA-fgcw-684q-jj6r, GHSA-xrqw-3rrv-vx5w and GHSA-x9r9-c232-4q39. Nothing was loaded. "
        'Upgrade with: python -m pip install --upgrade "transformers>=5.17.0" '
        '"mlx-model-doctor[mlx-lm]" '
        '(or: uv add "transformers>=5.17.0" "mlx-model-doctor[mlx-lm]")\n'
    )


def test_cli_static_check_ignores_an_old_transformers(
    install_transformers: InstallTransformers,
    loader_imports: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Bug: a static check, which loads nothing, is refused over a package it never uses.
    install_transformers("5.16.1")
    model = write_parity_model_repo(tmp_path / "model")

    code = cli.main(["check", "local", str(model)])

    captured = capsys.readouterr()
    assert code == 0
    assert captured.err == ""
    assert captured.out != ""
    assert loader_imports == []


# --- the declared requirement -------------------------------------------------------------


@pytest.mark.parametrize("extra", ["mlx-lm", "mlx-vlm"])
def test_the_checked_floor_is_the_one_each_extra_declares(extra: str) -> None:
    # Bug: the floor moves in pyproject.toml or in the code, not both, or gets a cap.
    from mlx_model_doctor.transformers_floor import MINIMUM_TRANSFORMERS

    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    entries = data["project"]["optional-dependencies"][extra]
    specifiers = [
        str(requirement.specifier)
        for requirement in map(Requirement, entries)
        if requirement.name == "transformers"
    ]

    assert specifiers == [f">={MINIMUM_TRANSFORMERS}"]
