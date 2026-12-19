import pytest

pytest.importorskip("aclarai_contracts")

from aclarai_contracts import Document, Passage, Ref, Scope, Status

from aclarai_claimify.adapter import candidates, chunks, extract
from aclarai_claimify.components.state import ClaimifyState
from aclarai_claimify.data_models import (
    ClaimCandidate,
    ClaimifyContext,
    DecompositionResult,
    SelectionResult,
)


def test_candidate_and_context():
    p = Passage("doc", "rev", "A claim.", 0, 8)
    doc = Document(Ref(Scope("neo4j", "lab"), "doc", "raw", "rev"), "paper", (p,))
    (chunk,) = chunks(doc)
    state = ClaimifyState(context=ClaimifyContext(current_sentence=chunk))
    assert candidates(doc, [state]).status == Status.FAILED
    state.selection_result = SelectionResult(sentence_chunk=chunk, is_selected=False)
    assert candidates(doc, [state]).items[0].kind == "sentence"
    state.selection_result.is_selected = True
    state.decomposition_result = DecompositionResult(
        original_text=p.text,
        claim_candidates=[
            ClaimCandidate(
                text=p.text, is_atomic=True, is_self_contained=True, is_verifiable=True
            )
        ],
    )
    (item,) = candidates(doc, [state]).items
    assert item.kind == "candidate" and item.ref.end == p.end
    assert "confidence" not in item.metadata["claimify"]
    state.errors.append("stage error")
    assert candidates(doc, [state]).status == Status.FAILED
    assert (
        extract(
            Document(Ref(Scope("hindsight", "x"), "doc", "raw", "rev"), "paper", (p,))
        ).status
        == Status.UNSUPPORTED
    )


def _document(provider="neo4j", revision="a"):
    scope = Scope(provider, "lab", ("test",))
    return Document(
        Ref(scope, "input", "raw", "a"),
        "paper",
        (Passage("input", revision, "It failed.", 6, 16, role="speaker"),),
    )


def _run(model, document=None):
    return extract(
        document or _document(),
        engine="completion",
        selection_llm=model,
        disambiguation_llm=model,
        decomposition_llm=model,
    )


def test_injected_completions_preserve_original_and_scoped_span():
    from unittest.mock import Mock

    model = Mock()
    model.complete.side_effect = [
        '{"selected":true, "confidence":0.9}',
        '{"disambiguated_text":"The sensor failed.", "changes_made":["pronoun"]}',
        '{"claim_candidates":[{"text":"The sensor failed.", "is_atomic":true, "is_self_contained":true, "is_verifiable":true, "confidence":0.7}]}',
    ]
    answer = _run(model)
    assert answer.status == Status.COMPLETE
    (item,) = answer.items
    assert item.ref == Ref(_document().ref.scope, "input", "raw/0/0", "a", 6, 16)
    assert item.kind == "candidate"
    assert item.text == "The sensor failed."
    assert item.metadata["claimify"] == {
        "confidence": 0.7,
        "speaker": "speaker",
        "original": "It failed.",
    }
    assert "The sensor failed." in model.complete.call_args.args[0]


@pytest.mark.parametrize("failure_stage", [0, 1, 2])
def test_stage_failures_do_not_look_like_valid_rejections(failure_stage, caplog):
    from unittest.mock import Mock

    model = Mock()
    prior = ['{"selected":true}', '{"disambiguated_text":"The sensor failed."}']
    model.complete.side_effect = [
        *prior[:failure_stage],
        ValueError("synthetic-sensitive-detail"),
    ]
    answer = _run(model)
    assert answer.status == Status.FAILED and not answer.items
    assert "synthetic-sensitive-detail" not in answer.reason + caplog.text
    assert model.complete.call_count == failure_stage + 1


def test_bypass_or_reject_before_any_extraction():
    from unittest.mock import Mock

    model = Mock()
    assert _run(model, _document("hindsight")).status == Status.UNSUPPORTED
    assert _run(model, _document(revision="stale")).status == Status.STALE
    assert (
        extract(_document(), engine="unknown", selection_llm=model).status
        == Status.UNSUPPORTED
    )
    model.complete.assert_not_called()
    model.complete.return_value = '{"selected":false}'
    answer = _run(model)
    assert answer.status == Status.COMPLETE
    (sentence,) = answer.items
    assert sentence.kind == "sentence" and sentence.text == "It failed."
    assert model.complete.call_count == 1


def test_filter_estimate_does_not_become_model_confidence():
    from unittest.mock import Mock

    model = Mock()
    model.complete.side_effect = [
        '{"selected":true}',
        '{"disambiguated_text":"The sensor failed."}',
        '{"claim_candidates":[{"text":"The sensor failed.","is_atomic":true,'
        '"is_self_contained":true,"is_verifiable":true}]}',
    ]
    (item,) = _run(model).items
    assert item.kind == "candidate"
    assert "confidence" not in item.metadata["claimify"]


def test_mismatched_stage_origin_cannot_be_relabelled():
    doc = _document()
    (chunk,) = chunks(doc)
    state = ClaimifyState(context=ClaimifyContext(current_sentence=chunk))
    state.selection_result = SelectionResult(
        sentence_chunk=chunk.model_copy(update={"source_id": "different"}),
        is_selected=False,
    )
    assert candidates(doc, [state]).status == Status.STALE
