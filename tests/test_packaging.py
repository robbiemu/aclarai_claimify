"""Resource and capability checks shared by source and wheel runs."""

import subprocess
import sys
from importlib.resources import files

import pytest

from aclarai_claimify.config import (
    load_claimify_config,
    load_optimization_config,
    load_prompt_template,
)
from aclarai_claimify.optimization.cli import create_parser, handle_init_command
from aclarai_claimify.prompts import completion_prompt


def test_resource_lookup_and_inert_template_data():
    for stage in ("selection", "disambiguation", "decomposition"):
        template = load_prompt_template(stage)
        assert "{json_schema}" in template["prompt_template"]
        example = "Data {context_text} {target_sentence} {disambiguated_text}\n\nΩ"
        prompt = completion_prompt(
            stage,
            context_text="Injected context",
            target_sentence=example,
            disambiguated_text=example,
        )
        assert example in prompt
        assert "{json_schema}" not in prompt
    assert load_claimify_config().max_tokens == 16000
    assert load_optimization_config().optimizer_name != "unknown"


def test_basic_use_does_not_require_optional_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
blocked = {"dspy", "litellm", "json_repair", "faiss", "torch", "sentence_transformers",
           "aclarai_shared", "aclarai_contracts", "neo4j"}
class Block:
    def find_spec(self, name, *args):
        if name in blocked:
            raise AssertionError(name)
sys.meta_path.insert(0, Block())
from aclarai_claimify import ClaimifyState
from aclarai_claimify.pipeline import ClaimifyPipeline
from aclarai_claimify.optimization.cli import create_parser
from aclarai_claimify.integration import ClaimifyGraphIntegration
assert ClaimifyPipeline().process_sentences([]) == []
assert create_parser().prog == "optimizer"
assert ClaimifyGraphIntegration().persist_claimify_results([])[2]
""",
        ],
        check=True,
    )


def test_optimizer_init_preserves_unrelated_files(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    parser = create_parser()
    handle_init_command(parser.parse_args(["init"]))
    settings = tmp_path / "settings"
    for name in ("config.yaml", "optimization.yaml"):
        expected = files("aclarai_claimify.settings").joinpath(name).read_bytes()
        assert (settings / name).read_bytes() == expected
    user_config = settings / "unrelated"
    user_config.write_bytes(b"keep")
    with pytest.raises(SystemExit):
        handle_init_command(parser.parse_args(["init"]))
    handle_init_command(parser.parse_args(["init", "--overwrite"]))
    assert user_config.read_bytes() == b"keep"
