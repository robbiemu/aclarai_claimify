from aclarai_contracts import Document, Passage, Ref, Scope, Status
from aclarai_claimify.adapter import candidates, chunks, extract
from aclarai_claimify.components.state import ClaimifyState
from aclarai_claimify.data_models import (
    ClaimifyContext,
    SelectionResult,
    ClaimCandidate,
    DecompositionResult,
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
