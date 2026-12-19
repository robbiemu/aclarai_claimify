"""Optional contract boundary around the internal component pipeline."""

from __future__ import annotations

from aclarai_contracts import Answer, Document, Evidence, Ref, Status

from .data_models import SentenceChunk, SourceChunk
from .pipeline import ClaimifyPipeline

API_VERSION = 1


def chunks(document: Document) -> list[SentenceChunk]:
    """Validate and pin the input occurrence without changing the stable unit ID."""
    issue = _check_source(document)
    if issue is not None:
        raise ValueError(issue.reason)
    return _chunks(document)


def _chunks(document: Document) -> list[SentenceChunk]:
    return [
        SourceChunk(
            origin=(document.ref, p),
            text=p.text,
            source_id=document.ref.source_id,
            chunk_id=f"{document.ref.unit_id}/{i}",
            sentence_index=i,
        )
        for i, p in enumerate(document.passages)
    ]


def _check_source(document: Document) -> Answer[Evidence] | None:
    """Check all passages before even the first context window reaches a model."""
    ref = document.ref
    if ref.scope.provider == "hindsight":
        return Answer(
            Status.UNSUPPORTED, reason="existing knowledge bypasses extraction"
        )
    if ref.start is not None and (
        type(ref.start) is not int or type(ref.end) is not int
    ):
        return Answer(Status.STALE, reason="invalid document span")
    for part in document.passages:
        if (
            part.revision != ref.revision
            or type(part.start) is not int
            or type(part.end) is not int
            or not isinstance(part.text, str)
            or not part.text.strip()
            or part.start < 0
            or part.end - part.start != len(part.text)
            or (ref.start is not None and part.start < ref.start)
            or (ref.end is not None and part.end > ref.end)
        ):
            return Answer(Status.STALE, reason="passage revision or span mismatch")
    return None


def candidates(document: Document, states) -> Answer[Evidence]:
    issue = _check_source(document)
    if issue is not None:
        return issue
    if len(states) != len(document.passages):
        return Answer(Status.INCOMPLETE, reason="incomplete pipeline")
    rows = []
    for part, chunk, state in zip(document.passages, _chunks(document), states):
        rewrite = state.disambiguation_result
        decomposition = state.decomposition_result
        expected_text = rewrite.disambiguated_text if rewrite else chunk.text
        if (
            state.current_sentence != chunk
            or getattr(state, "original_chunk", chunk) != chunk
            or (
                state.selection_result
                and state.selection_result.sentence_chunk != chunk
            )
            or (rewrite and rewrite.original_sentence != chunk)
            or (decomposition and decomposition.original_text != expected_text)
        ):
            return Answer(Status.STALE, reason="source or sentence changed")
        if (
            state.errors
            or state.selection_result is None
            or (state.was_selected and decomposition is None)
            or not expected_text.strip()
            or (
                decomposition
                and any(not row.text.strip() for row in decomposition.claim_candidates)
            )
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
                for item in decomposition.claim_candidates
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


def extract(
    document: Document, *, engine: str = "dspy", **components
) -> Answer[Evidence]:
    """Extract raw material using injected model objects. Never create a provider."""

    issue = _check_source(document)
    if issue is not None:
        return issue
    try:
        if engine == "completion":
            pipeline = ClaimifyPipeline(**components)
            states = pipeline.process_sentences(_chunks(document))
        elif engine == "dspy":
            try:
                from .components.example import process_sentences_with_components
            except ModuleNotFoundError as exc:
                if exc.name not in {"dspy", "json_repair"}:
                    raise
                return Answer(
                    Status.UNSUPPORTED,
                    reason="install aclarai-claimify[dspy] or use engine='completion'",
                )
            states = process_sentences_with_components(_chunks(document), **components)
        else:
            return Answer(Status.UNSUPPORTED, reason="unsupported extraction engine")
        return candidates(document, states)
    except Exception:
        return Answer(Status.FAILED, reason="extraction failed")
