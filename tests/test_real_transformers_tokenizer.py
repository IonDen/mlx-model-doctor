"""A real ``transformers`` tokenizer turns a prompts file into token ids.

The other prompts tests use fake tokenizers, so they cannot see a ``transformers`` release
that changes how a local tokenizer loads or what ``apply_chat_template`` returns. This test
builds a six-word tokenizer on disk and runs ``build_prompts_fixture`` on it with the
default loader. Nothing is downloaded and no model is loaded.

The load runs in a separate process: importing ``transformers`` can import sentencepiece,
whose import-time warnings, turned into errors by this suite, crash the interpreter at exit.
"""

import json
import subprocess
import sys
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parents[1]

VOCAB = {"<unk>": 0, "<user>": 1, "<assistant>": 2, "<end>": 3, "hello": 4, "world": 5}
CHAT_TEMPLATE = (
    "{% for message in messages %}<{{ message.role }}> {{ message.content }} <end> {% endfor %}"
    "{% if add_generation_prompt %}<assistant> {% endif %}"
)

PROBE = """
import json, sys
from mlx_model_doctor.parity.prompts import build_prompts_fixture
fixture, sequences = build_prompts_fixture(sys.argv[1], sys.argv[2])
print(json.dumps({"sequences": sequences, "scored_positions": fixture.scored_positions}))
"""
# The one warning family ignored here; every other warning is an error in the probe too.
SWIG_IGNORE = "ignore:builtin type swig:DeprecationWarning"


def _transformers_floor() -> Version:
    """Return the lowest transformers release the ``mlx-lm`` extra admits."""
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    entries = map(Requirement, data["project"]["optional-dependencies"]["mlx-lm"])
    floors = [
        Version(spec.version)
        for entry in entries
        if entry.name == "transformers"
        for spec in entry.specifier
        if spec.operator == ">="
    ]
    assert len(floors) == 1, f"the mlx-lm extra has no single transformers floor: {floors}"
    return floors[0]


def _skip_unless_supported_transformers() -> None:
    floor = _transformers_floor()
    try:
        installed = Version(version("transformers"))
    except PackageNotFoundError:
        pytest.skip("transformers is not installed; install the [mlx-lm] extra to run this test")
    if installed < floor:
        pytest.skip(f"transformers {installed} is older than {floor}, the lowest supported release")


def _write_tokenizer(folder: Path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

    tokenizer = Tokenizer(WordLevel(VOCAB, unk_token="<unk>"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    folder.mkdir()
    tokenizer.save(str(folder / "tokenizer.json"))
    config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "unk_token": "<unk>",
        "chat_template": CHAT_TEMPLATE,
    }
    (folder / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")


def test_a_real_tokenizer_renders_a_prompts_file_to_token_ids(tmp_path: Path) -> None:
    # Bug caught: the default loader or the chat-template call stops fitting transformers,
    # for example ``return_dict=False`` is dropped and the ids become a dictionary.
    _skip_unless_supported_transformers()
    base = tmp_path / "base"
    _write_tokenizer(base)
    prompts = tmp_path / "prompts.json"
    prompts.write_text('[{"prompt": "hello", "completion": "world"}]', encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-W", "error", "-W", SWIG_IGNORE, "-c", PROBE, str(base), str(prompts)],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert proc.returncode == 0, proc.stderr[-4000:]
    assert json.loads(proc.stdout) == {
        # <user> hello <end> <assistant> world <end>
        "sequences": [[1, 4, 3, 2, 5, 3]],
        # The positions that predict "world" and the closing <end>.
        "scored_positions": [3, 4],
    }
