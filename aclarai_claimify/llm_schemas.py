import json
from typing import List, Optional

from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator


class SelectionResponse(BaseModel):
    """Schema for Selection agent LLM response."""

    selected: bool = Field(
        ...,
        validation_alias=AliasChoices(
            "decision",
            "selection_decision",
            "selection",
            "selected",
            "select",
            "should_select",
            "is_selected",
            "is_selectable",
        ),
        description="Whether the sentence should be selected for processing",
    )
    confidence: Optional[float] = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Confidence score for the selection decision",
    )
    reasoning: Optional[str] = Field(
        default=None, description="Explanation of the selection decision"
    )

    @field_validator("selected", mode="before")
    @classmethod
    def coerce_to_bool(cls, v):
        if isinstance(v, str):
            if v.lower() in ["yes", "true", "include", "selected", "select"]:
                return True
            elif v.lower() in ["no", "false", "exclude", "not_selected"]:
                return False
        return v


class DisambiguationResponse(BaseModel):
    """Schema for Disambiguation agent LLM response."""

    disambiguated_text: str = Field(
        ...,
        validation_alias=AliasChoices("disambiguated_text", "rewritten_text"),
        description="The disambiguated sentence text",
    )
    changes_made: List[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("changes_made", "changes"),
        description="List of specific changes made during disambiguation",
    )
    confidence: Optional[float] = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Confidence score for the disambiguation",
    )

    @field_validator("changes_made", mode="before")
    @classmethod
    def coerce_changes(cls, v):
        if isinstance(v, list):
            changed = []
            for item in v:
                if isinstance(item, dict):
                    changed.append(item.get("rationale", str(item)))
                else:
                    changed.append(str(item))
            return changed
        return [str(v)] if v else []


class ClaimCandidateResponse(BaseModel):
    """Schema for individual claim candidate in Decomposition response."""

    text: str = Field(
        ...,
        validation_alias=AliasChoices("claim_text", "claim", "value", "text"),
        description="The claim candidate text",
    )
    is_atomic: bool = Field(
        default=False,
        validation_alias=AliasChoices("is_atomic", "atomic"),
        description="Whether the candidate is atomic (single fact)",
    )
    is_self_contained: bool = Field(
        default=False,
        validation_alias=AliasChoices("is_self_contained", "self_contained"),
        description="Whether the candidate is self-contained (no ambiguous references)",
    )
    is_verifiable: bool = Field(
        default=False,
        validation_alias=AliasChoices("is_verifiable", "verifiable"),
        description="Whether the candidate is verifiable (factually checkable)",
    )
    passes_criteria: bool = Field(
        default=False,
        validation_alias=AliasChoices("passes_criteria", "passes"),
        description="Whether the candidate passes all Claimify criteria",
    )
    confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence score for the candidate quality",
    )
    reasoning: str = Field(
        default="", description="Explanation of the quality evaluation"
    )
    node_type: str = Field(
        default="Sentence",
        description="Whether this should be a Claim or Sentence node",
    )


_CANDIDATE_KEYS = AliasChoices("claim_candidates", "claims", "candidates", "items")


class DecompositionResponse(BaseModel):
    """Schema for Decomposition agent LLM response."""

    claim_candidates: List[ClaimCandidateResponse] = Field(
        default_factory=list,
        validation_alias=_CANDIDATE_KEYS,
        description="List of claim candidates extracted from the sentence",
    )


# The contracts path needs an explicit decision from each stage. Keep the
# historical defaults and permissive parsing for plain sentence chunks.
class _CheckedSelection(SelectionResponse, extra="forbid"):
    pass


class _CheckedDisambiguation(DisambiguationResponse, extra="forbid"):
    @field_validator("changes_made", mode="before")
    @classmethod
    def coerce_changes(cls, v):
        # Let the typed list reject malformed changes instead of stringifying them.
        return v

    @field_validator("disambiguated_text")
    @classmethod
    def nonempty_text(cls, text):
        if not text.strip():
            raise ValueError("missing disambiguated text")
        return text


class _CheckedCandidate(ClaimCandidateResponse, extra="forbid"):
    @model_validator(mode="after")
    def consistent_decision(self):
        fields = self.model_fields_set
        if (
            not self.text.strip()
            or not {"is_atomic", "is_self_contained", "is_verifiable"} <= fields
        ):
            raise ValueError("incomplete candidate evaluation")
        passes = self.is_atomic and self.is_self_contained and self.is_verifiable
        if "passes_criteria" in fields and self.passes_criteria != passes:
            raise ValueError("contradictory candidate evaluation")
        if "node_type" in fields and self.node_type.lower() != (
            "claim" if passes else "sentence"
        ):
            raise ValueError("contradictory candidate type")
        return self


class _CheckedDecomposition(BaseModel, extra="forbid"):
    claim_candidates: list[_CheckedCandidate] = Field(validation_alias=_CANDIDATE_KEYS)


_CHECKED = {
    SelectionResponse: _CheckedSelection,
    DisambiguationResponse: _CheckedDisambiguation,
    DecompositionResponse: _CheckedDecomposition,
}


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate reply field")
    return obj


def parse_reply(schema, response: str, *, strict: bool):
    """Reject ambiguous, partial or error-bearing replies at the typed boundary."""
    if not strict:
        return schema.model_validate_json(response)
    payload = json.loads(response, object_pairs_hook=_unique_object)
    return _CHECKED[schema].model_validate(payload, strict=True)
