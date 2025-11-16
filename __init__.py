"""
Assignment 3: Grammar Correction & Legal Case Similarity Retrieval
Natural Language Processing Course

This package implements:
1. Grammar correction for legal case summaries
2. Document embedding generation
3. Similarity-based case retrieval system
"""

__version__ = "1.0.0"
__author__ = "NLP Student"
__assignment__ = "Assignment 3"

# Import main classes for easy access
from assignment3.utils import (
    setup_logger,
    load_json,
    save_json,
    cosine_similarity
)

from assignment3.grammar_correction import (
    GrammarCorrector,
    SummaryGrammarCorrector
)

from assignment3.embedding_generator import (
    DocumentEmbeddingGenerator,
    BatchEmbeddingGenerator,
    EmbeddingLoader
)

from assignment3.similarity_retrieval import (
    SimilarityRetrievalSystem,
    BatchSimilarityRetrieval
)

__all__ = [
    # Utils
    'setup_logger',
    'load_json',
    'save_json',
    'cosine_similarity',
    
    # Grammar Correction
    'GrammarCorrector',
    'SummaryGrammarCorrector',
    
    # Embedding Generation
    'DocumentEmbeddingGenerator',
    'BatchEmbeddingGenerator',
    'EmbeddingLoader',
    
    # Similarity Retrieval
    'SimilarityRetrievalSystem',
    'BatchSimilarityRetrieval',
]

