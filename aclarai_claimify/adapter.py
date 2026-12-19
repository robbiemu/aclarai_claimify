"""Optional contract boundary around the internal component pipeline."""

from __future__ import annotations

from aclarai_contracts import Answer, Document, Evidence, Ref, Status

from .components.example import process_sentences_with_components
from .data_models import SentenceChunk

API_VERSION = 1


def chunks(document):
    return [
        SentenceChunk(
            text=p.text,
            source_id=document.ref.source_id,
            chunk_id=f"{document.ref.unit_id}/{i}",
            sentence_index=i,
        )
        for i, p in enumerate(document.passages)
    ]


def candidates(document: Document, states) -> Answer[Evidence]:
    if document.ref.scope.provider == "hindsight":
        return Answer(
            Status.UNSUPPORTED, reason="existing knowledge bypasses extraction"
        )
    if len(states) != len(document.passages):
        return Answer(Status.INCOMPLETE, reason="incomplete pipeline")
    rows = []
    for part, chunk, state in zip(document.passages, chunks(document), states):
        if state.current_sentence != chunk or part.revision != document.ref.revision:
            return Answer(Status.STALE, reason="source or sentence changed")
        if (
            state.errors
            or state.selection_result is None
            or (state.was_selected and state.decomposition_result is None)
        ):
            return Answer(
                Status.FAILED,
                reason=f"pipeline failed at passage {chunk.sentence_index}",
            )
        values = (
            [
                (
                    item.text,
                    item.confidence,
                    "candidate" if item.passes_criteria else "sentence",
                )
                for item in state.decomposition_result.claim_candidates
            ]
            if state.was_selected
            else []
        )
        for i, (text, score, kind) in enumerate(
            values or [(part.text, None, "sentence")]
        ):
            ref = Ref(
                document.ref.scope,
                chunk.source_id,
                f"{chunk.chunk_id}/{i}",
                part.revision,
                part.start,
                part.end,
            )
            meta = {"speaker": part.role, "original": part.text}
            if score is not None:
                meta["confidence"] = score
            rows.append(
                Evidence(
                    ref,
                    text,
                    tags=ref.scope.tags,
                    kind=kind,
                    metadata={"claimify": meta},
                )
            )
    return Answer(Status.COMPLETE, tuple(rows))


def extract(document: Document, **components) -> Answer[Evidence]:
    if document.ref.scope.provider == "hindsight":
        return Answer(
            Status.UNSUPPORTED, reason="existing knowledge bypasses extraction"
        )
    try:
        return candidates(
            document, process_sentences_with_components(chunks(document), **components)
        )
    except Exception:
        return Answer(Status.FAILED, reason="extraction failed")
