"""Selection component for the Claimify pipeline.

This module contains the SelectionComponent class that implements the first stage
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
from ..data_models import ClaimifyConfig, SelectionResult, SourceChunk
from ..llm_schemas import SelectionResponse, parse_reply
from ..signatures import SelectionSignature


class SelectionComponent:
    """Component responsible for identifying sentence chunks that contain verifiable information.

    This is the first stage of the Claimify pipeline implemented as a stateless component.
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
        self.dspy_module = dspy.Predict(SelectionSignature)
        if compiled_prompt_path:
            self.dspy_module.load(compiled_prompt_path)

    def __call__(self, state: ClaimifyState) -> ClaimifyState:
        """Process a sentence to determine if it should be selected for further processing.

        Args:
            state: ClaimifyState containing the context to process

        Returns:
            Modified ClaimifyState with selection result
        """
        start_time = time.time()
        sentence = state.context.current_sentence

        try:
            # LLM is required for selection processing
            if self.llm is None:
                raise ValueError("LLM is required for Selection component processing")

            result = self._llm_selection(state.context)
            processing_time = time.time() - start_time

            # Update state with result
            new_state = state.model_copy()
            new_state.selection_result = result
            new_state.selection_result.processing_time = processing_time
            return new_state

        except Exception as e:
            processing_time = time.time() - start_time
            error_msg = f"Error in selection processing: {e}"
            new_state = state.model_copy()
            new_state.errors = [*state.errors, error_msg]

            # Create a default selection result for error handling
            default_result = SelectionResult(
                sentence_chunk=sentence,
                is_selected=False,
                reasoning=f"Error during processing: {e}",
                processing_time=processing_time,
            )
            new_state.selection_result = default_result
            return new_state

    def _llm_selection(self, context) -> SelectionResult:
        """LLM-based selection following the Claimify approach.

        This implements Stage 1: Selection from the Claimify pipeline, which:
        1. Identifies if the sentence contains verifiable factual information
        2. Uses JSON output format as specified in claimify_selection.yaml prompt
        """
        assert self.llm is not None, "LLM must be initialized for this method"

        sentence = context.current_sentence
        context_text = self._build_context_text(context)

        try:
            # Call the DSPy module with the correct LLM
            with dspy.settings.context(lm=self.llm):
                response = self.dspy_module(
                    context_text=context_text,
                    target_sentence=sentence.text,
                )
            response_text = response.selection_response_json.strip()
            strict = isinstance(sentence, SourceChunk)
            if not strict:
                response_text = repair_json(response_text)

            # Parse JSON response using Pydantic model with proper error handling
            try:
                data = parse_reply(SelectionResponse, response_text, strict=strict)
                if not strict:
                    data.confidence = data.confidence or 0.5  # Historical DSPy default
                return stages.selection(
                    sentence, data, self.config.selection_confidence_threshold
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
            # If LLM fails, we cannot perform selection without heuristics
            raise ValueError(
                f"LLM selection failed and no fallback available: {e}"
            ) from e

    _build_context_text = staticmethod(stages.context_text)
