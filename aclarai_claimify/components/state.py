"""State model for the Claimify pipeline components.

This module defines the ClaimifyState Pydantic model that serves as the data
contract between stateless components in the refactored pipeline.
"""

from typing import List, Optional

from pydantic import BaseModel, Field

from ..data_models import (
    ClaimifyContext,
    DecompositionResult,
    DisambiguationResult,
    ResultView,
    SelectionResult,
)


class ClaimifyState(ResultView, BaseModel):
    """State model that carries data between components in the Claimify pipeline.

    This model serves as the central data contract for the stateless component architecture,
    replacing the monolithic pipeline approach with a series of independent transformations.
    """

    # Input data
    context: ClaimifyContext = Field(
        ..., description="Context window for Claimify processing"
    )

    # Stage results (populated as pipeline progresses)
    selection_result: Optional[SelectionResult] = Field(
        None, description="Result of the Selection stage"
    )
    disambiguation_result: Optional[DisambiguationResult] = Field(
        None, description="Result of the Disambiguation stage"
    )
    decomposition_result: Optional[DecompositionResult] = Field(
        None, description="Result of the Decomposition stage"
    )

    # Error tracking
    errors: List[str] = Field(
        default_factory=list, description="List of errors encountered during processing"
    )
