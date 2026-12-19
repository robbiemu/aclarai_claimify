"""The original import paths remain aliases of the same classes and functions."""

from importlib import import_module

import pytest

import aclarai_claimify

pytest.importorskip("dspy")


@pytest.mark.parametrize(
    "module, name",
    [
        ("state", "ClaimifyState"),
        ("selection", "SelectionComponent"),
        ("disambiguation", "DisambiguationComponent"),
        ("decomposition", "DecompositionComponent"),
        ("example", "process_sentence_with_components"),
        ("example", "process_sentences_with_components"),
    ],
)
def test_component_imports(module, name):
    implementation = import_module(f"aclarai_claimify.components.{module}")
    assert getattr(aclarai_claimify, name) is getattr(implementation, name)
