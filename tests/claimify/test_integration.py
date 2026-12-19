"""
Tests for Claimify to Neo4j integration.
Tests the integration between the Claimify pipeline and Neo4j graph persistence,
including conversion of pipeline results to graph inputs and end-to-end workflows.
"""

from unittest.mock import Mock

import pytest

from aclarai_claimify.data_models import (
    ClaimCandidate,
    ClaimifyContext,
    ClaimifyResult,
    DecompositionResult,
    DisambiguationResult,
    SelectionResult,
    SentenceChunk,
)
from aclarai_claimify.integration import (
    ClaimifyGraphIntegration,
)
from aclarai_claimify.outputs import ClaimInput, SentenceInput


class TestClaimifyGraphIntegration:
    """The live Neo4j tests belong to the service's integration suite."""

    @pytest.fixture
    def integration(self):
        return ClaimifyGraphIntegration()

    @pytest.fixture
    def test_chunk(self):
        """Create test sentence chunk."""
        return SentenceChunk(
            text="The system failed at startup.",
            source_id="blk_001",
            chunk_id="chunk_001",
            sentence_index=0,
        )

    def test_convert_successful_claim_result(self, integration, test_chunk):
        """Test conversion of successful claim result."""
        # Mock test - verify conversion logic
        # Create a valid claim candidate
        valid_claim = ClaimCandidate(
            text="The system failed at startup.",
            is_atomic=True,
            is_self_contained=True,
            is_verifiable=True,
            confidence=0.95,
        )
        # Create decomposition result with valid claim
        decomposition_result = DecompositionResult(
            original_text="The system failed at startup.",
            claim_candidates=[valid_claim],
        )
        # Create a successful claimify result
        result = ClaimifyResult(
            original_chunk=test_chunk,
            context=ClaimifyContext(current_sentence=test_chunk),
            selection_result=SelectionResult(
                sentence_chunk=test_chunk, is_selected=True
            ),
            decomposition_result=decomposition_result,
        )
        # Convert to inputs
        claim_inputs, sentence_inputs = integration._convert_result_to_inputs(result)
        # Check claim properties
        assert len(claim_inputs) == 1
        claim = claim_inputs[0]
        assert isinstance(claim, ClaimInput)
        assert claim.text == "The system failed at startup."
        assert claim.block_id == "blk_001"
        assert claim.verifiable
        assert claim.self_contained
        assert claim.context_complete

    def test_convert_failed_claim_result(self, integration, test_chunk):
        """Test conversion of result with claims that failed criteria."""
        # Mock test - verify conversion logic
        # Create a claim candidate that fails some criteria
        failed_candidate = ClaimCandidate(
            text="It failed again.",
            is_atomic=True,
            is_self_contained=False,  # Fails self-containment
            is_verifiable=True,
            confidence=0.3,
        )
        decomposition_result = DecompositionResult(
            original_text="It failed again.", claim_candidates=[failed_candidate]
        )
        result = ClaimifyResult(
            original_chunk=test_chunk,
            context=ClaimifyContext(current_sentence=test_chunk),
            selection_result=SelectionResult(
                sentence_chunk=test_chunk, is_selected=True
            ),
            decomposition_result=decomposition_result,
        )
        # Convert to graph inputs
        claim_inputs, sentence_inputs = integration._convert_result_to_inputs(result)
        # Should have no claims, one sentence
        assert len(claim_inputs) == 0
        assert len(sentence_inputs) == 1
        # Check sentence properties
        sentence = sentence_inputs[0]
        assert isinstance(sentence, SentenceInput)
        assert sentence.text == "It failed again."
        assert sentence.block_id == "blk_001"
        assert sentence.ambiguous  # Because not self-contained
        assert sentence.verifiable
        assert not sentence.failed_decomposition  # Was atomic

    def test_convert_unprocessed_result(self, integration, test_chunk):
        """Test conversion of result that wasn't selected for processing."""
        # Mock test - verify conversion logic
        # Create result where selection failed
        result = ClaimifyResult(
            original_chunk=test_chunk,
            context=ClaimifyContext(current_sentence=test_chunk),
            selection_result=SelectionResult(
                sentence_chunk=test_chunk, is_selected=False
            ),
            # No decomposition result since it wasn't selected
        )
        # Convert to graph inputs
        claim_inputs, sentence_inputs = integration._convert_result_to_inputs(result)
        # Should have no claims, one sentence
        assert len(claim_inputs) == 0
        assert len(sentence_inputs) == 1
        # Check sentence properties
        sentence = sentence_inputs[0]
        assert isinstance(sentence, SentenceInput)
        assert sentence.text == "The system failed at startup."
        assert sentence.block_id == "blk_001"
        assert sentence.ambiguous  # Because not selected
        assert not sentence.verifiable  # Because not selected
        assert not sentence.failed_decomposition  # Wasn't decomposed
        assert sentence.rejection_reason == "Not selected by Selection agent"

    def test_create_claim_input(self, integration, test_chunk):
        """Test creation of ClaimInput from ClaimCandidate."""
        # Mock test - verify claim input creation
        claim_candidate = ClaimCandidate(
            text="The error occurred at 10:30 AM.",
            is_atomic=True,
            is_self_contained=True,
            is_verifiable=True,
            confidence=0.95,
        )
        claim_input = integration._create_claim_input(claim_candidate, test_chunk)
        assert isinstance(claim_input, ClaimInput)
        assert claim_input.text == "The error occurred at 10:30 AM."
        assert claim_input.block_id == "blk_001"
        assert claim_input.verifiable
        assert claim_input.self_contained
        assert claim_input.context_complete
        assert claim_input.entailed_score is None  # Not set by pipeline
        assert claim_input.coverage_score is None
        assert claim_input.decontextualization_score is None
        assert claim_input.id.startswith("claim_")

    def test_create_sentence_input(self, integration, test_chunk):
        """Test creation of SentenceInput from ClaimCandidate."""
        # Mock test - verify sentence input creation
        sentence_candidate = ClaimCandidate(
            text="It was problematic.",
            is_atomic=True,
            is_self_contained=False,  # Ambiguous
            is_verifiable=True,
        )
        sentence_input = integration._create_sentence_input(
            sentence_candidate, test_chunk, rejection_reason="Ambiguous pronoun"
        )
        assert isinstance(sentence_input, SentenceInput)
        assert sentence_input.text == "It was problematic."
        assert sentence_input.block_id == "blk_001"
        assert sentence_input.ambiguous  # Because not self-contained
        assert sentence_input.verifiable
        assert not sentence_input.failed_decomposition  # Was atomic
        assert sentence_input.rejection_reason == "Ambiguous pronoun"
        assert sentence_input.id.startswith("sentence_")

    def test_create_sentence_input_from_chunk(self, integration, test_chunk):
        """Test creation of SentenceInput directly from chunk."""
        # Mock test - verify sentence input creation from chunk
        sentence_input = integration._create_sentence_input_from_chunk(
            test_chunk, rejection_reason="Failed selection"
        )
        assert isinstance(sentence_input, SentenceInput)
        assert sentence_input.text == "The system failed at startup."
        assert sentence_input.block_id == "blk_001"
        assert sentence_input.ambiguous
        assert not sentence_input.verifiable
        assert not sentence_input.failed_decomposition
        assert sentence_input.rejection_reason == "Failed selection"


class TestCreateGraphManagerFromConfigStructure:
    """Test graph manager creation from configuration."""

    @pytest.fixture
    def mock_graph_manager(self):
        """Create a mock graph manager for testing."""
        manager = Mock()
        manager.create_claims = Mock(return_value=["claim_001"])
        manager.create_sentences = Mock(return_value=["sentence_001"])
        manager.setup_schema = Mock()
        return manager

    @pytest.fixture
    def integration(self):
        """Create integration instance without graph manager dependency."""
        return ClaimifyGraphIntegration()

    @pytest.fixture
    def test_chunk(self):
        """Create test sentence chunk."""
        return SentenceChunk(
            text="The system failed at startup.",
            source_id="blk_001",
            chunk_id="chunk_001",
            sentence_index=0,
        )

    @pytest.fixture
    def test_context(self, test_chunk):
        """Create test context."""
        return ClaimifyContext(current_sentence=test_chunk)

    def test_create_manager_from_config(self):
        """Standalone extraction never opens a database."""
        from aclarai_claimify.integration import create_graph_manager_from_config
        assert create_graph_manager_from_config({"uri": "unconfigured"}) is None

    def test_create_manager_empty_config(self):
        from aclarai_claimify.integration import create_graph_manager_from_config
        assert create_graph_manager_from_config({}) is None

    def test_integration_initialization(self):
        """Test integration initialization."""
        integration = ClaimifyGraphIntegration()
        assert isinstance(integration, ClaimifyGraphIntegration)

    def test_convert_successful_claim_result(
        self, integration, test_chunk, test_context
    ):
        """Test conversion of result with valid claims."""
        # Create a successful processing result with valid claims
        claim_candidate = ClaimCandidate(
            text="The system failed at startup.",
            is_atomic=True,
            is_self_contained=True,
            is_verifiable=True,
            confidence=0.9,
        )
        decomposition_result = DecompositionResult(
            original_text="The system failed at startup.",
            claim_candidates=[claim_candidate],
        )
        result = ClaimifyResult(
            original_chunk=test_chunk,
            context=test_context,
            selection_result=SelectionResult(sentence_chunk=test_chunk, is_selected=True),
            disambiguation_result=DisambiguationResult(
                original_sentence=test_chunk, disambiguated_text="The system failed at startup."
            ),
            decomposition_result=decomposition_result,
        )
        # Convert to graph inputs
        claim_inputs, sentence_inputs = integration._convert_result_to_inputs(result)
        # Should have one claim, no sentences
        assert len(claim_inputs) == 1
        assert len(sentence_inputs) == 0
        # Check claim properties
        claim = claim_inputs[0]
        assert isinstance(claim, ClaimInput)
        assert claim.text == "The system failed at startup."
        assert claim.block_id == "blk_001"
        assert claim.verifiable
        assert claim.self_contained
        assert claim.context_complete

    def test_convert_failed_claim_result(self, integration, test_chunk, test_context):
        """Test conversion of result with claims that failed criteria."""
        # Create a claim candidate that fails some criteria
        failed_candidate = ClaimCandidate(
            text="It failed again.",
            is_atomic=True,
            is_self_contained=False,  # Fails self-containment
            is_verifiable=True,
            confidence=0.3,
        )
        decomposition_result = DecompositionResult(
            original_text="It failed again.", claim_candidates=[failed_candidate]
        )
        result = ClaimifyResult(
            original_chunk=test_chunk,
            context=test_context,
            selection_result=SelectionResult(sentence_chunk=test_chunk, is_selected=True),
            disambiguation_result=DisambiguationResult(
                original_sentence=test_chunk, disambiguated_text="It failed again."
            ),
            decomposition_result=decomposition_result,
        )
        # Convert to graph inputs
        claim_inputs, sentence_inputs = integration._convert_result_to_inputs(result)
        # Should have no claims, one sentence
        assert len(claim_inputs) == 0
        assert len(sentence_inputs) == 1
        # Check sentence properties
        sentence = sentence_inputs[0]
        assert isinstance(sentence, SentenceInput)
        assert sentence.text == "It failed again."
        assert sentence.block_id == "blk_001"
        assert sentence.ambiguous  # Because not self-contained
        assert sentence.verifiable
        assert not sentence.failed_decomposition  # Was atomic

    def test_convert_mixed_decomposition_result(
        self, integration, test_chunk, test_context
    ):
        """Test conversion of result with both valid and invalid claims."""
        # Create mix of valid and invalid claim candidates
        valid_claim = ClaimCandidate(
            text="The database connection failed.",
            is_atomic=True,
            is_self_contained=True,
            is_verifiable=True,
        )
        invalid_claim = ClaimCandidate(
            text="This is ambiguous.",
            is_atomic=False,
            is_self_contained=False,
            is_verifiable=False,
        )
        decomposition_result = DecompositionResult(
            original_text="Complex sentence with multiple parts.",
            claim_candidates=[valid_claim, invalid_claim],
        )
        result = ClaimifyResult(
            original_chunk=test_chunk,
            context=test_context,
            selection_result=SelectionResult(sentence_chunk=test_chunk, is_selected=True),
            disambiguation_result=DisambiguationResult(
                original_sentence=test_chunk, disambiguated_text="Complex sentence with multiple parts."
            ),
            decomposition_result=decomposition_result,
        )
        # Convert to graph inputs
        claim_inputs, sentence_inputs = integration._convert_result_to_inputs(result)
        # Should have one claim, one sentence
        assert len(claim_inputs) == 1
        assert len(sentence_inputs) == 1
        # Check that valid claim became ClaimInput
        claim = claim_inputs[0]
        assert claim.text == "The database connection failed."
        # Check that invalid claim became SentenceInput
        sentence = sentence_inputs[0]
        assert sentence.text == "This is ambiguous."

        # The legacy graph manager's from_input factories read the named IDs.
        class Manager:
            def create_claims(self, inputs):
                return [row.claim_id for row in inputs if row.claim_id == row.id]

            def create_sentences(self, inputs):
                return [row.sentence_id for row in inputs if row.sentence_id == row.id]

        assert integration.persist_claimify_results([result], Manager()) == (1, 1, [])
        assert "claim_id" not in claim.model_dump()
        assert "sentence_id" not in sentence.model_dump()

    def test_convert_unprocessed_result(self, integration, test_chunk, test_context):
        """Test conversion of result that was not processed."""
        # Create a result where selection rejected the sentence
        result = ClaimifyResult(
            original_chunk=test_chunk,
            context=test_context,
            selection_result=SelectionResult(sentence_chunk=test_chunk, is_selected=False),
        )
        # Convert to graph inputs
        claim_inputs, sentence_inputs = integration._convert_result_to_inputs(result)
        # Should have no claims, one sentence from original chunk
        assert len(claim_inputs) == 0
        assert len(sentence_inputs) == 1
        # Check sentence properties
        sentence = sentence_inputs[0]
        assert sentence.text == "The system failed at startup."
        assert sentence.block_id == "blk_001"
        assert sentence.ambiguous  # Assumed ambiguous since not selected
        assert not sentence.verifiable  # Assumed not verifiable since not selected
        assert sentence.rejection_reason == "Not selected by Selection agent"

    def test_persist_claimify_results_empty(self, integration, mock_graph_manager):
        """Test persisting empty results list."""
        claims_created, sentences_created, errors = (
            integration.persist_claimify_results([], mock_graph_manager)
        )
        assert claims_created == 0
        assert sentences_created == 0
        assert len(errors) == 0

    def test_persist_claimify_results_with_claims(
        self, integration, mock_graph_manager, test_chunk, test_context
    ):
        """Test persisting results with valid claims."""
        # Create test results with claims
        claim_candidate = ClaimCandidate(
            text="Server responded with 500 error.",
            is_atomic=True,
            is_self_contained=True,
            is_verifiable=True,
        )
        decomposition_result = DecompositionResult(
            original_text="Server responded with 500 error.",
            claim_candidates=[claim_candidate],
        )
        result = ClaimifyResult(
            original_chunk=test_chunk,
            context=test_context,
            selection_result=SelectionResult(sentence_chunk=test_chunk, is_selected=True),
            decomposition_result=decomposition_result,
        )
        # Persist results
        claims_created, sentences_created, errors = (
            integration.persist_claimify_results([result], mock_graph_manager)
        )
        assert claims_created == 1
        assert sentences_created == 0
        assert len(errors) == 0

    def test_persist_claimify_results_with_sentences(
        self, integration, mock_graph_manager, test_chunk, test_context
    ):
        """Test persisting results with sentence nodes."""
        # Create test results with rejected sentences
        result = ClaimifyResult(
            original_chunk=test_chunk,
            context=test_context,
            selection_result=SelectionResult(sentence_chunk=test_chunk, is_selected=False),
        )
        # Persist results
        claims_created, sentences_created, errors = (
            integration.persist_claimify_results([result], mock_graph_manager)
        )
        assert claims_created == 0
        assert sentences_created == 1
        assert len(errors) == 0

    def test_create_claim_input(self, integration, test_chunk):
        """Test creation of ClaimInput from ClaimCandidate."""
        claim_candidate = ClaimCandidate(
            text="The error occurred at 10:30 AM.",
            is_atomic=True,
            is_self_contained=True,
            is_verifiable=True,
            confidence=0.95,
        )
        claim_input = integration._create_claim_input(claim_candidate, test_chunk)
        assert isinstance(claim_input, ClaimInput)
        assert claim_input.text == "The error occurred at 10:30 AM."
        assert claim_input.block_id == "blk_001"
        assert claim_input.verifiable
        assert claim_input.self_contained
        assert claim_input.context_complete
        assert claim_input.entailed_score is None  # Not set by pipeline
        assert claim_input.coverage_score is None
        assert claim_input.decontextualization_score is None
        assert claim_input.id.startswith("claim_")

    def test_create_sentence_input(self, integration, test_chunk):
        """Test creation of SentenceInput from ClaimCandidate."""
        sentence_candidate = ClaimCandidate(
            text="It was problematic.",
            is_atomic=True,
            is_self_contained=False,
            is_verifiable=True,
        )
        sentence_input = integration._create_sentence_input(
            sentence_candidate, test_chunk, rejection_reason="Ambiguous pronoun"
        )
        assert isinstance(sentence_input, SentenceInput)
        assert sentence_input.text == "It was problematic."
        assert sentence_input.block_id == "blk_001"
        assert sentence_input.ambiguous  # Because not self-contained
        assert sentence_input.verifiable
        assert not sentence_input.failed_decomposition  # Was atomic
        assert sentence_input.rejection_reason == "Ambiguous pronoun"
        assert sentence_input.id.startswith("sentence_")

    def test_create_sentence_input_from_chunk(self, integration, test_chunk):
        """Test creation of SentenceInput directly from chunk."""
        sentence_input = integration._create_sentence_input_from_chunk(
            test_chunk, rejection_reason="Failed selection"
        )
        assert isinstance(sentence_input, SentenceInput)
        assert sentence_input.text == "The system failed at startup."
        assert sentence_input.block_id == "blk_001"
        assert sentence_input.ambiguous
        assert not sentence_input.verifiable
        assert not sentence_input.failed_decomposition
        assert sentence_input.rejection_reason == "Failed selection"
