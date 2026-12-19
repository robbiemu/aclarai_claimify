"""
Base agent classes and implementations for the Claimify pipeline.
This module contains the three core agents:
- SelectionAgent: Identifies relevant sentence chunks
- DisambiguationAgent: Rewrites sentences to remove ambiguities
- DecompositionAgent: Breaks sentences into atomic claims
Each agent is designed to accept different LLM instances for future configurability.
"""

import logging
import time
from typing import Optional, Protocol

from . import data_models, stages
from .data_models import (
    ClaimifyConfig,
    ClaimifyContext,
    DecompositionResult,
    DisambiguationResult,
    SelectionResult,
    SentenceChunk,
)
from .llm_schemas import (
    DecompositionResponse,
    DisambiguationResponse,
    SelectionResponse,
    parse_reply,
)
from .prompts import completion_prompt

logger = logging.getLogger(__name__)


class LLMInterface(Protocol):
    """Protocol defining the interface for LLM interactions."""

    def complete(self, prompt: str, **kwargs) -> str:
        """Generate a completion for the given prompt."""
        ...


class BaseClaimifyAgent:
    """Base class for all Claimify pipeline agents."""

    models = data_models
    raise_on_error = False
    _build_context_text = staticmethod(stages.context_text)

    def _strict(self, sentence: SentenceChunk) -> bool:
        return self.raise_on_error or isinstance(sentence, data_models.SourceChunk)

    def __init__(
        self,
        llm: Optional[LLMInterface] = None,
        config: Optional[ClaimifyConfig] = None,
    ):
        self.llm = llm
        self.config = config or self.models.ClaimifyConfig()
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

    def _log_decision(self, stage: str, decision: str, reasoning: str = ""):
        """Log agent decisions if configured."""
        if self.config.log_decisions:
            self.logger.info(
                f"[agents.{self.__class__.__name__}._log_decision] Claimify.{stage} decision: {decision}",
                extra={
                    "service": "aclarai-core",
                    "stage": stage,
                    "decision": decision,
                    "reasoning": reasoning,
                },
            )

    def _log_transformation(
        self, stage: str, original: str, transformed: str, changes: list
    ):
        """Log transformations if configured."""
        if self.config.log_transformations:
            self.logger.info(
                f"[agents.{self.__class__.__name__}._log_transformation] Claimify.{stage} transformation: {len(changes)} changes made",
                extra={
                    "service": "aclarai-core",
                    "stage": stage,
                    "original_length": len(original),
                    "transformed_length": len(transformed),
                    "changes": changes,
                },
            )

    def _log_timing(self, stage: str, processing_time: float):
        """Log processing time if configured."""
        if self.config.log_timing:
            self.logger.debug(
                f"[agents.{self.__class__.__name__}._log_timing] Claimify.{stage} processing time: {processing_time:.3f}s",
                extra={
                    "service": "aclarai-core",
                    "stage": stage,
                    "processing_time": processing_time,
                },
            )


class SelectionAgent(BaseClaimifyAgent):
    """
    Agent responsible for identifying sentence chunks that contain verifiable information
    relevant for claim extraction.
    This is the first stage of the Claimify pipeline.
    """

    def process(self, context: ClaimifyContext) -> SelectionResult:
        """
        Process a sentence chunk to determine if it should be selected for further processing.
        Args:
            context: ClaimifyContext containing the sentence and surrounding context
        Returns:
            SelectionResult with decision and reasoning
        """
        start_time = time.time()
        sentence = context.current_sentence
        try:
            # LLM is required for selection processing
            if self.llm is None:
                raise ValueError("LLM is required for Selection agent processing")
            result = self._llm_selection(context)
            processing_time = time.time() - start_time
            result.processing_time = processing_time
            self._log_decision(
                "selection",
                "selected" if result.is_selected else "rejected",
                result.reasoning or "",
            )
            self._log_timing("selection", processing_time)
            return result
        except Exception as e:
            if self._strict(sentence):
                raise RuntimeError("Claimify stage failed") from e
            processing_time = time.time() - start_time
            self.logger.error(
                f"[agents.{self.__class__.__name__}.process] Error in selection processing: {e}",
                extra={
                    "service": "aclarai-core",
                    "stage": "selection",
                    "error": str(e),
                },
            )
            return self.models.SelectionResult(
                sentence_chunk=sentence,
                is_selected=False,
                reasoning=f"Error during processing: {e}",
                processing_time=processing_time,
            )

    @staticmethod
    def _parse_selection(response, sentence):
        return parse_reply(
            SelectionResponse,
            response,
            strict=isinstance(sentence, data_models.SourceChunk),
        )

    def _llm_selection(self, context: ClaimifyContext) -> SelectionResult:
        """
        LLM-based selection following the Claimify approach.
        This implements Stage 1: Selection from the Claimify pipeline, which:
        1. Identifies if the sentence contains verifiable factual information
        2. Uses JSON output format as specified in claimify_selection.yaml prompt
        """
        assert self.llm is not None, "LLM must be initialized for this method"

        sentence = context.current_sentence
        context_text = self._build_context_text(context)
        prompt = completion_prompt(
            "selection", context_text=context_text, target_sentence=sentence.text
        )
        try:
            # Call the LLM with the prompt
            response = self.llm.complete(
                prompt,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens or 500,
            ).strip()
            # Parse JSON response using Pydantic model
            try:
                data = self._parse_selection(response, sentence)
                return stages.selection(
                    sentence,
                    data,
                    self.config.selection_confidence_threshold,
                    self.models,
                )
            except Exception as e:
                raise ValueError(f"Invalid JSON response from LLM: {e}") from e
        except Exception as e:
            # If LLM fails, we cannot perform selection without heuristics
            raise ValueError(
                f"LLM selection failed and no fallback available: {e}"
            ) from e


class DisambiguationAgent(BaseClaimifyAgent):
    """
    Agent responsible for rewriting sentences to remove ambiguities and add context.
    This is the second stage of the Claimify pipeline.
    """

    def process(
        self, sentence: SentenceChunk, context: ClaimifyContext
    ) -> DisambiguationResult:
        """
        Process a selected sentence to remove ambiguities and add inferred subjects.
        Args:
            sentence: The sentence chunk to disambiguate
            context: Surrounding context for disambiguation
        Returns:
            DisambiguationResult with rewritten text and changes
        """
        start_time = time.time()
        try:
            # LLM is required for disambiguation processing
            if self.llm is None:
                raise ValueError("LLM is required for Disambiguation agent processing")
            result = self._llm_disambiguation(sentence, context)
            processing_time = time.time() - start_time
            result.processing_time = processing_time
            self._log_transformation(
                "disambiguation",
                sentence.text,
                result.disambiguated_text,
                result.changes_made,
            )
            self._log_timing("disambiguation", processing_time)
            return result
        except Exception as e:
            if self._strict(sentence):
                raise RuntimeError("Claimify stage failed") from e
            processing_time = time.time() - start_time
            self.logger.error(
                f"[agents.{self.__class__.__name__}.process] Error in disambiguation processing: {e}",
                extra={
                    "service": "aclarai-core",
                    "stage": "disambiguation",
                    "error": str(e),
                },
            )
            return self.models.DisambiguationResult(
                original_sentence=sentence,
                disambiguated_text=sentence.text,  # Return original on error
                changes_made=[f"Error during processing: {e}"],
                processing_time=processing_time,
            )

    @staticmethod
    def _parse_disambiguation(response, sentence):
        return parse_reply(
            DisambiguationResponse,
            response,
            strict=isinstance(sentence, data_models.SourceChunk),
        )

    def _llm_disambiguation(
        self, sentence: SentenceChunk, context: ClaimifyContext
    ) -> DisambiguationResult:
        """
        LLM-based disambiguation following the Claimify approach.
        This implements Stage 2: Disambiguation from the Claimify pipeline, which:
        1. Identifies ambiguities (pronouns, time references, structural ambiguities)
        2. Uses context to resolve ambiguities confidently
        3. Uses JSON output format as specified in claimify_disambiguation.yaml prompt
        """
        assert self.llm is not None, "LLM must be initialized for this method"

        context_text = self._build_context_text(context)
        prompt = completion_prompt(
            "disambiguation", context_text=context_text, target_sentence=sentence.text
        )
        try:
            # Call the LLM with the prompt
            response = self.llm.complete(
                prompt,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens or 500,
            ).strip()
            # Parse JSON response using Pydantic model
            try:
                data = self._parse_disambiguation(response, sentence)
                return stages.disambiguation(
                    sentence,
                    data,
                    self.config.disambiguation_confidence_threshold,
                    self.models,
                )
            except Exception as e:
                raise ValueError(f"Invalid JSON response from LLM: {e}") from e
        except Exception as e:
            # If LLM fails, we cannot perform disambiguation without heuristics
            raise ValueError(
                f"LLM disambiguation failed and no fallback available: {e}"
            ) from e


class DecompositionAgent(BaseClaimifyAgent):
    """
    Agent responsible for breaking disambiguated sentences into atomic, self-contained claims.
    This is the third and final stage of the Claimify pipeline.
    """

    report_estimate = True

    def process(
        self, disambiguated_text: str, _original_sentence: SentenceChunk
    ) -> DecompositionResult:
        """
        Process a disambiguated sentence to extract atomic claims.
        Args:
            disambiguated_text: The disambiguated sentence text
            original_sentence: The original sentence chunk for reference
        Returns:
            DecompositionResult with claim candidates
        """
        start_time = time.time()
        try:
            # LLM is required for decomposition processing
            if self.llm is None:
                raise ValueError("LLM is required for Decomposition agent processing")
            result = self._llm_decomposition(
                disambiguated_text,
                strict=isinstance(_original_sentence, data_models.SourceChunk),
            )
            processing_time = time.time() - start_time
            result.processing_time = processing_time
            # Log results
            valid_claims = result.valid_claims
            sentence_nodes = result.sentence_nodes
            self.logger.info(
                f"[agents.{self.__class__.__name__}.process] Claimify.decomposition completed: {len(valid_claims)} claims, {len(sentence_nodes)} sentences",
                extra={
                    "service": "aclarai-core",
                    "stage": "decomposition",
                    "claims_count": len(valid_claims),
                    "sentences_count": len(sentence_nodes),
                    "total_candidates": len(result.claim_candidates),
                },
            )
            self._log_timing("decomposition", processing_time)
            return result
        except Exception as e:
            if self._strict(_original_sentence):
                raise RuntimeError("Claimify stage failed") from e
            processing_time = time.time() - start_time
            self.logger.error(
                f"[agents.{self.__class__.__name__}.process] Error in decomposition processing: {e}",
                extra={
                    "service": "aclarai-core",
                    "stage": "decomposition",
                    "error": str(e),
                },
            )
            return self.models.DecompositionResult(
                original_text=disambiguated_text,
                claim_candidates=[],
                processing_time=processing_time,
            )

    @staticmethod
    def _parse_decomposition(response, _target):
        return DecompositionResponse.model_validate_json(response)

    def _llm_decomposition(self, text: str, *, strict=False) -> DecompositionResult:
        """
        LLM-based decomposition following the Claimify approach.
        This implements Stage 3: Decomposition from the Claimify pipeline, which:
        1. Breaks the sentence into atomic, self-contained claims
        2. Uses JSON output format as specified in claimify_decomposition.yaml prompt
        3. Gets quality criteria evaluation from the LLM rather than hardcoding
        """
        assert self.llm is not None, "LLM must be initialized for this method"

        prompt = completion_prompt("decomposition", disambiguated_text=text)
        try:
            # Call the LLM with the prompt
            response = self.llm.complete(
                prompt,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens or 1000,
            ).strip()
            # Parse JSON response using Pydantic model
            try:
                data = (
                    parse_reply(DecompositionResponse, response, strict=True)
                    if strict
                    else self._parse_decomposition(response, text)
                )
                return stages.decomposition(
                    text,
                    data,
                    self.config.decomposition_confidence_threshold,
                    self.models,
                    # A filtering heuristic is not model-supplied confidence.
                    report_estimate=self.report_estimate and not strict,
                )
            except Exception as e:
                raise ValueError(f"Invalid JSON response from LLM: {e}") from e
        except Exception as e:
            # If LLM fails, we cannot perform decomposition without heuristics
            raise ValueError(
                f"LLM decomposition failed and no fallback available: {e}"
            ) from e
