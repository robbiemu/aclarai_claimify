from dataclasses import replace
from unittest.mock import Mock

import pytest

pytest.importorskip("aclarai_contracts")

from aclarai_contracts import Document, Passage, Ref, Scope, Status

from aclarai_claimify.adapter import candidates, chunks, extract
from aclarai_claimify.components.state import ClaimifyState
from aclarai_claimify.data_models import (
    ClaimCandidate,
    ClaimifyContext,
    ClaimifyResult,
    DecompositionResult,
    DisambiguationResult,
    SelectionResult,
)
from aclarai_claimify.pipeline import ClaimifyPipeline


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


def _state(chunk, selected=False):
    return ClaimifyState(
        context=ClaimifyContext(current_sentence=chunk),
        selection_result=SelectionResult(sentence_chunk=chunk, is_selected=selected),
    )


@pytest.mark.parametrize(
    "part",
    [
        Passage("input", "old", "Last", 17, 21),
        Passage("input", "a", "Last", 17, 20),
        Passage("input", "a", "Last", 17, 22),
        Passage("input", "a", "Last", 1, 5),
        Passage("input", "a", "Last", 20, 24),
        Passage("input", "a", "Last", -1, 3),
        Passage("input", "a", "Last", 17.0, 21.0),
        Passage("input", "a", "", 17, 17),
        Passage("input", "a", " ", 17, 18),
    ],
)
def test_invalid_last_passage_prevents_all_calls_and_partial_results(part):
    doc = _document()
    doc = replace(
        doc,
        ref=replace(doc.ref, start=4, end=22),
        passages=(*doc.passages, Passage("input", "a", "Last", 17, 21)),
    )
    model = Mock()
    model.complete.return_value = '{"selected":false}'
    states = [_state(chunk) for chunk in chunks(doc)]
    doc = replace(doc, passages=(doc.passages[0], part))
    with pytest.raises(ValueError, match="passage"):
        chunks(doc)
    for answer in (_run(model, doc), extract(doc), candidates(doc, states)):
        assert answer.status == Status.STALE and not answer.items
    model.complete.assert_not_called()


def test_character_offsets_allow_gaps_and_a_distinct_path():
    doc = _document()
    doc = replace(
        doc,
        ref=replace(doc.ref, start=4, end=21),
        passages=(*doc.passages, Passage("chapter.md", "a", "éΩ.", 18, 21)),
    )
    model = Mock()
    model.complete.return_value = '{"selected":false}'
    answer = _run(model, doc)
    assert answer.status == Status.COMPLETE and model.complete.call_count == 2
    first, last = answer.items
    assert (first.ref.start, first.ref.end) == (6, 16)
    assert (last.ref.source_id, last.ref.start, last.ref.end) == ("input", 18, 21)


def test_completed_state_cannot_migrate_to_another_occurrence():
    doc = _document()
    (part,) = doc.passages
    (chunk,) = chunks(doc)
    state = _state(chunk)
    for changed in (
        replace(
            doc,
            ref=replace(doc.ref, revision="b"),
            passages=(replace(part, revision="b"),),
        ),
        replace(doc, passages=(replace(part, start=7, end=17),)),
        replace(doc, passages=(replace(part, role="another speaker"),)),
        replace(doc, ref=replace(doc.ref, scope=Scope("neo4j", "elsewhere"))),
    ):
        assert candidates(changed, [state]).status == Status.STALE
    wrong = ClaimifyResult(
        original_chunk=chunk.model_copy(update={"source_id": "another"}),
        context=state.context,
        selection_result=state.selection_result,
    )
    assert candidates(doc, [wrong]).status == Status.STALE


@pytest.mark.parametrize("rewrite", [None, "The sensor failed."])
def test_decomposition_must_match_the_actual_input(rewrite):
    doc = _document()
    (chunk,) = chunks(doc)
    state = _state(chunk, selected=True)
    if rewrite:
        state.disambiguation_result = DisambiguationResult(
            original_sentence=chunk, disambiguated_text=rewrite
        )
    state.decomposition_result = DecompositionResult(
        original_text=chunk.text if rewrite else "A different input.",
        claim_candidates=[],
    )
    answer = candidates(doc, [state])
    assert answer.status == Status.STALE and not answer.items
    state.decomposition_result.original_text = rewrite or chunk.text
    assert candidates(doc, [state]).status == Status.COMPLETE


@pytest.mark.parametrize(
    "stage,reply",
    [
        (0, '{"error":"synthetic-sensitive-detail","selected":false}'),
        (0, '{"selected":true,"selected":false}'),
        (1, '{"disambiguated_text":" "}'),
        (1, '{"disambiguated_text":"Fine.","status":"failed"}'),
        (1, '{"disambiguated_text":"Fine.","changes_made":{"error":true}}'),
        (2, "{}"),
        (2, '{"disambiguated_text":"Wrong stage."}'),
        (2, '{"error":"synthetic-sensitive-detail","claims":[]}'),
        (2, '{"claim_candidates":[]} trailing'),
        (2, '{"claim_candidates":[],"claims":[]}'),
        (2, '{"claim_candidates":[{"text":"Missing evaluation."}]}'),
        (
            2,
            '{"claims":[{"text":" ","atomic":true,"verifiable":true,"self_contained":true}]}',
        ),
        (
            2,
            '{"claims":[{"text":"A","atomic":true,"verifiable":true,"self_contained":true,"passes":false}]}',
        ),
        (
            2,
            '{"claims":[{"text":"A","atomic":false,"verifiable":true,"self_contained":true,"node_type":"Claim"}]}',
        ),
    ],
)
def test_malformed_reply_is_a_failure_at_its_stage(stage, reply, caplog):
    model = Mock()
    model.complete.side_effect = [
        *['{"selected":true}', '{"disambiguated_text":"The sensor failed."}'][:stage],
        reply,
        '{"claim_candidates":[]}',
    ]
    answer = _run(model)
    assert answer.status == Status.FAILED and not answer.items
    assert model.complete.call_count == stage + 1
    assert "synthetic-sensitive-detail" not in answer.reason + caplog.text


@pytest.mark.parametrize("field", ["claim_candidates", "claims", "candidates", "items"])
def test_explicit_abstention_is_a_complete_sentence(field):
    model = Mock()
    model.complete.side_effect = [
        '{"decision":"yes"}',
        '{"rewritten_text":"The sensor failed."}',
        f'{{"{field}":[]}}',
    ]
    answer = _run(model)
    assert answer.status == Status.COMPLETE
    (item,) = answer.items
    assert (item.kind, item.text) == ("sentence", "It failed.")


def test_consistent_failed_criteria_are_a_sentence():
    model = Mock()
    model.complete.side_effect = [
        '{"selected":true}',
        '{"disambiguated_text":"The sensor failed."}',
        (
            '{"claims":[{"claim":"It failed.","atomic":true,"verifiable":true,'
            '"self_contained":false,"passes":false,"node_type":"Sentence"}]}'
        ),
    ]
    answer = _run(model)
    assert answer.status == Status.COMPLETE
    (item,) = answer.items
    assert item.kind == "sentence"


@pytest.mark.parametrize("failure", ["{}", RuntimeError("synthetic-stage-failure")])
def test_direct_pipeline_with_bound_chunks_also_reports_failure(failure):
    doc = _document()
    model = Mock()
    model.complete.side_effect = [
        '{"selected":true}',
        '{"disambiguated_text":"It failed."}',
        failure,
    ]
    pipeline = ClaimifyPipeline(
        selection_llm=model, disambiguation_llm=model, decomposition_llm=model
    )
    states = pipeline.process_sentences(chunks(doc))
    assert states[0].errors
    assert candidates(doc, states).status == Status.FAILED
