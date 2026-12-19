"""Decomposition component for the Claimify pipeline.

This module contains the DecompositionComponent class that implements the third stage
of the Claimify pipeline as a stateless component.
"""

import time
from typing import Optional

import dspy
from json_repair import repair_json
from pydantic import ValidationError

from .. import stages
from ..agents import LLMInterface
from ..components.state import ClaimifyState
from ..data_models import ClaimifyConfig, DecompositionResult, SourceChunk
from ..llm_schemas import DecompositionResponse, parse_reply
from ..signatures import DecompositionSignature


class DecompositionComponent:
    """Component responsible for breaking disambiguated sentences into atomic, self-contained claims.

    This is the third and final stage of the Claimify pipeline implemented as a stateless component.
    It accepts a ClaimifyState object and returns a modified ClaimifyState object.
    """

    def __init__(
        self,
        llm: Optional[LLMInterface] = None,
        config: Optional[ClaimifyConfig] = None,
        compiled_prompt_path: Optional[str] = None,
    ):
        self.llm = llm
        self.config = config or ClaimifyConfig()
        # Initialize DSPy module
        self.dspy_module = dspy.Predict(DecompositionSignature)
        if compiled_prompt_path:
            self.dspy_module.load(compiled_prompt_path)

    def __call__(self, state: ClaimifyState) -> ClaimifyState:
        """Process a disambiguated sentence to extract atomic claims.

        Args:
            state: ClaimifyState containing the context to process

        Returns:
            Modified ClaimifyState with decomposition result
        """
        # Verify that the sentence was selected and disambiguated for processing
        strict = isinstance(state.current_sentence, SourceChunk)
        if (
            not state.was_selected
            or state.disambiguation_result is None
            or (strict and state.errors)
        ):
            # If not selected or disambiguated, don't process and return state unchanged
            return state

        start_time = time.time()
        disambiguated_text = state.disambiguation_result.disambiguated_text

        try:
            # LLM is required for decomposition processing
            if self.llm is None:
                raise ValueError(
                    "LLM is required for Decomposition component processing"
                )

            result = self._llm_decomposition(disambiguated_text, strict=strict)
            processing_time = time.time() - start_time
            result.processing_time = processing_time

            # Update state with result
            new_state = state.model_copy()
            new_state.decomposition_result = result
            return new_state

        except Exception as e:
            processing_time = time.time() - start_time
            error_msg = f"Error in decomposition processing: {e}"
            new_state = state.model_copy()
            new_state.errors = [*state.errors, error_msg]

            # Create a default decomposition result for error handling
            default_result = DecompositionResult(
                original_text=disambiguated_text,
                claim_candidates=[],
                processing_time=processing_time,
            )
            new_state.decomposition_result = default_result
            return new_state

    def _llm_decomposition(self, text: str, *, strict=False) -> DecompositionResult:
        """LLM-based decomposition following the Claimify approach.

        This implements Stage 3: Decomposition from the Claimify pipeline, which:
        1. Breaks the sentence into atomic, self-contained claims
        2. Uses JSON output format as specified in claimify_decomposition.yaml prompt
        3. Gets quality criteria evaluation from the LLM rather than hardcoding
        """
        assert self.llm is not None, "LLM must be initialized for this method"

        try:
            # Call the DSPy module with the correct LLM
            with dspy.settings.context(lm=self.llm):
                response = self.dspy_module(
                    disambiguated_text=text,
                )
            response_text = response.decomposition_response_json.strip()
            if not strict:
                response_text = repair_json(response_text)

            # Parse JSON response using Pydantic model with proper error handling
            try:
                data = parse_reply(DecompositionResponse, response_text, strict=strict)
                return stages.decomposition(
                    text,
                    data,
                    self.config.decomposition_confidence_threshold,
                    report_estimate=False,
                )
            except ValidationError as e:
                # Log detailed validation error for debugging
                error_details = "\n".join([f"- {error}" for error in e.errors()])
                raise ValueError(
                    f"Invalid JSON response from LLM does not match expected schema:\n{error_details}"
                ) from e
            except Exception as e:
                raise ValueError(f"Invalid JSON response from LLM: {e}") from e
        except Exception as e:
            # If LLM fails, we cannot perform decomposition without heuristics
            raise ValueError(
                f"LLM decomposition failed and no fallback available: {e}"
            ) from e
