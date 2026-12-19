"""Common result construction for the injected completion and DSPy front ends.

The service compatibility layer supplies dataclasses in place of Pydantic models.
Keep the decision rules independent of the transport and the result constructors.
"""

from . import data_models


def build_context_window(current, sentences, index, config, models=data_models):
    return models.ClaimifyContext(
        current_sentence=current,
        preceding_sentences=sentences[max(0, index - config.context_window_p) : index],
        following_sentences=sentences[index + 1 : index + 1 + config.context_window_f],
    )


def context_text(context):
    parts = [
        f"[{i}] {sentence.text}"
        for i, sentence in enumerate(
            context.preceding_sentences, -len(context.preceding_sentences)
        )
    ]
    parts.append(f"[0] {context.current_sentence.text} ← TARGET")
    parts.extend(
        f"[{i}] {sentence.text}"
        for i, sentence in enumerate(context.following_sentences, 1)
    )
    return "\n".join(parts)


def selection(sentence, response, threshold, models=data_models):
    selected = response.selected
    reasoning = response.reasoning
    if selected and response.confidence < threshold:
        selected = False
        reasoning = f"LLM selected but confidence {response.confidence:.2f} below threshold {threshold:.2f}"
    return models.SelectionResult(
        sentence_chunk=sentence,
        is_selected=selected,
        reasoning=reasoning,
        confidence=response.confidence,
        rewritten_text=sentence.text if selected else None,
    )


def disambiguation(sentence, response, threshold, models=data_models):
    text = response.disambiguated_text
    changes = response.changes_made
    if response.confidence < threshold:
        text = sentence.text
        changes = [
            f"LLM confidence {response.confidence:.2f} below threshold {threshold:.2f}, using original text"
        ]
    return models.DisambiguationResult(
        original_sentence=sentence,
        disambiguated_text=text,
        changes_made=changes,
        confidence=response.confidence,
    )


def decomposition(
    text, response, threshold, models=data_models, *, report_estimate=True
):
    candidates = []
    for row in response.claim_candidates:
        claim_text = row.text.strip()
        if not claim_text:
            continue
        confidence = row.confidence
        if confidence is None:
            flags = (row.is_atomic, row.is_self_contained, row.is_verifiable)
            if row.passes_criteria and all(flags):
                confidence = 0.9
            else:
                confidence = 0.6 if sum(flags) >= 2 else 0.3
        if confidence >= threshold:
            candidates.append(
                models.ClaimCandidate(
                    text=claim_text,
                    is_atomic=row.is_atomic,
                    is_self_contained=row.is_self_contained,
                    is_verifiable=row.is_verifiable,
                    # The DSPy and contracts APIs use estimates only for filtering.
                    confidence=confidence if report_estimate else row.confidence,
                    reasoning=row.reasoning,
                )
            )
    return models.DecompositionResult(original_text=text, claim_candidates=candidates)
