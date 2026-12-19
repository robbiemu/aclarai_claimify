"""
Claimify to Neo4j integration utilities.
Provides functionality to convert Claimify pipeline results into Neo4j input data
and persist them to the knowledge graph.
"""

import logging
from typing import Callable, List, Optional, Protocol, Sequence, Tuple

from .data_models import ClaimCandidate
from .outputs import ClaimInput, SentenceInput

logger = logging.getLogger(__name__)


class SourceSentence(Protocol):
    @property
    def text(self) -> str: ...

    @property
    def source_id(self) -> str: ...

    @property
    def chunk_id(self) -> str: ...


class ExtractionResult(Protocol):
    """Structural view shared by native results and legacy dataclass results."""

    @property
    def original_chunk(self) -> SourceSentence: ...

    @property
    def decomposition_result(self) -> object: ...

    @property
    def was_processed(self) -> bool: ...

    @property
    def final_claims(self) -> Sequence[ClaimCandidate]: ...

    @property
    def final_sentences(self) -> Sequence[ClaimCandidate]: ...


class GraphInput(Protocol):
    @property
    def block_id(self) -> str: ...

    @property
    def text(self) -> str: ...


class ClaimifyGraphIntegration:
    """
    Integrates Claimify pipeline results with Neo4j graph storage.
    Handles the conversion of Claimify output (ClaimCandidate objects) into
    Neo4j input data (ClaimInput, SentenceInput) and manages persistence
    to the knowledge graph.

    Note: Neo4jGraphManager dependency is now optional and passed as an argument
    to methods that require it, rather than being a hard dependency in __init__.
    """

    # The original service uses graph-specific constructors with different IDs.
    claim_type: Callable[..., GraphInput] = ClaimInput
    sentence_type: Callable[..., GraphInput] = SentenceInput

    def persist_claimify_results(
        self, results: Sequence[ExtractionResult], graph_manager=None
    ) -> Tuple[int, int, List[str]]:
        """
        Persist Claimify pipeline results to Neo4j.
        Args:
            results: List of ClaimifyResult objects from pipeline processing
            graph_manager: Neo4jGraphManager instance for database operations (optional)
        Returns:
            Tuple of (claims_created, sentences_created, errors)
        """
        if graph_manager is None:
            logger.warning(
                "[integration.ClaimifyGraphIntegration.persist_claimify_results] No graph manager provided, skipping persistence"
            )
            return 0, 0, ["No graph manager provided"]

        claim_inputs = []
        sentence_inputs = []
        errors = []
        # Convert results to Neo4j input data
        for result in results:
            try:
                claims, sentences = self._convert_result_to_inputs(result)
                claim_inputs.extend(claims)
                sentence_inputs.extend(sentences)
            except Exception as e:
                error_msg = f"Failed to convert result for chunk {result.original_chunk.chunk_id}: {e}"
                errors.append(error_msg)
                logger.error(
                    f"[integration.ClaimifyGraphIntegration.persist_claimify_results] {error_msg}"
                )
        # Persist to Neo4j
        claims_created = 0
        sentences_created = 0
        if claim_inputs:
            try:
                created_claims = graph_manager.create_claims(claim_inputs)
                claims_created = len(created_claims)
                logger.info(
                    f"[integration.ClaimifyGraphIntegration.persist_claimify_results] Persisted {claims_created} claims"
                )
            except Exception as e:
                error_msg = f"Failed to persist claims to Neo4j: {e}"
                errors.append(error_msg)
                logger.error(
                    f"[integration.ClaimifyGraphIntegration.persist_claimify_results] {error_msg}"
                )
        if sentence_inputs:
            try:
                created_sentences = graph_manager.create_sentences(sentence_inputs)
                sentences_created = len(created_sentences)
                logger.info(
                    f"[integration.ClaimifyGraphIntegration.persist_claimify_results] Persisted {sentences_created} sentences"
                )
            except Exception as e:
                error_msg = f"Failed to persist sentences to Neo4j: {e}"
                errors.append(error_msg)
                logger.error(
                    f"[integration.ClaimifyGraphIntegration.persist_claimify_results] {error_msg}"
                )
        return claims_created, sentences_created, errors

    def _convert_result_to_inputs(
        self, result: ExtractionResult
    ) -> Tuple[List[GraphInput], List[GraphInput]]:
        """
        Convert a single ClaimifyResult to Neo4j input objects.
        Args:
            result: ClaimifyResult from pipeline processing
        Returns:
            Tuple of (claim_inputs, sentence_inputs)
        """
        claim_inputs = []
        sentence_inputs = []
        # Handle successful processing with claims/sentences
        if result.was_processed and result.decomposition_result:
            # Convert valid claims to ClaimInput objects
            for claim_candidate in result.final_claims:
                claim_input = self._create_claim_input(
                    claim_candidate, result.original_chunk
                )
                claim_inputs.append(claim_input)
            # Convert rejected candidates to SentenceInput objects
            for sentence_candidate in result.final_sentences:
                sentence_input = self._create_sentence_input(
                    sentence_candidate,
                    result.original_chunk,
                    rejection_reason="Failed decomposition criteria",
                )
                sentence_inputs.append(sentence_input)
        # Handle sentences that were not selected for processing
        elif not result.was_processed:
            # Create a SentenceInput for the original chunk
            sentence_input = self._create_sentence_input_from_chunk(
                result.original_chunk,
                rejection_reason="Not selected by Selection agent",
            )
            sentence_inputs.append(sentence_input)
        return claim_inputs, sentence_inputs

    def _create_claim_input(
        self, claim_candidate: ClaimCandidate, source_chunk: SourceSentence
    ) -> GraphInput:
        """
        Create a ClaimInput from a ClaimCandidate.
        Args:
            claim_candidate: Valid claim from decomposition
            source_chunk: Original sentence chunk
        Returns:
            ClaimInput object for Neo4j persistence
        """
        return self.claim_type(
            text=claim_candidate.text,
            block_id=source_chunk.source_id,
            entailed_score=None,  # Will be set by evaluation agents in Sprint 7
            coverage_score=None,
            decontextualization_score=None,
            verifiable=claim_candidate.is_verifiable,
            self_contained=claim_candidate.is_self_contained,
            context_complete=claim_candidate.is_self_contained,  # Use self_contained for context_complete (decontextualization)
            # claim_id will be auto-generated by model
        )

    def _create_sentence_input(
        self,
        sentence_candidate: ClaimCandidate,
        source_chunk: SourceSentence,
        rejection_reason: Optional[str] = None,
    ) -> GraphInput:
        """
        Create a SentenceInput from a rejected ClaimCandidate.
        Args:
            sentence_candidate: Claim candidate that failed criteria
            source_chunk: Original sentence chunk
            rejection_reason: Why this became a sentence instead of claim
        Returns:
            SentenceInput object for Neo4j persistence
        """
        return self.sentence_type(
            text=sentence_candidate.text,
            block_id=source_chunk.source_id,
            ambiguous=not sentence_candidate.is_self_contained,
            verifiable=sentence_candidate.is_verifiable,
            failed_decomposition=not sentence_candidate.is_atomic,
            rejection_reason=rejection_reason,
            # sentence_id will be auto-generated by model
        )

    def _create_sentence_input_from_chunk(
        self, source_chunk: SourceSentence, rejection_reason: Optional[str] = None
    ) -> GraphInput:
        """
        Create a SentenceInput directly from a sentence chunk.
        Args:
            source_chunk: Original sentence chunk that wasn't processed
            rejection_reason: Why this wasn't processed
        Returns:
            SentenceInput object for Neo4j persistence
        """
        return self.sentence_type(
            text=source_chunk.text,
            block_id=source_chunk.source_id,
            ambiguous=True,  # Assume ambiguous since it wasn't selected
            verifiable=False,  # Assume not verifiable since it wasn't selected
            failed_decomposition=False,  # Wasn't decomposed, so no failure
            rejection_reason=rejection_reason,
            # sentence_id will be auto-generated by model
        )


def create_graph_manager_from_config(_config: dict):
    """Compatibility stub. Supply an explicit graph manager to persist results."""
    return None
