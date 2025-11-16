"""
Assignment 3 - Document Embedding Generator
Generates document-level embeddings by averaging sentence embeddings from Assignment 2
"""

import os
import sys
import json
import logging
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from assignment3.utils import (
    setup_logger, load_embeddings, load_json, save_json,
    preprocess_text, validate_embeddings_shape, create_timestamp
)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)


# ==================== DATA CLASSES ====================

@dataclass
class DocumentEmbedding:
    """Data class for document embedding"""
    case_id: str
    embedding: np.ndarray
    num_sentences: int
    num_words: int
    text_preview: str
    
    def to_dict(self) -> Dict:
        """Convert to dictionary (for JSON serialization)"""
        return {
            'case_id': self.case_id,
            'embedding': self.embedding.tolist(),
            'num_sentences': self.num_sentences,
            'num_words': self.num_words,
            'text_preview': self.text_preview
        }


# ==================== EMBEDDING GENERATOR ====================

class DocumentEmbeddingGenerator:
    """
    Generate document embeddings by averaging sentence embeddings
    
    Approach:
    1. Split document into sentences
    2. For each sentence, compute sentence embedding by averaging word embeddings
    3. Average all sentence embeddings to get document embedding
    """
    
    def __init__(self, model_dir: str):
        """
        Initialize embedding generator
        
        Args:
            model_dir: Directory containing trained model from Assignment 2
        """
        self.logger = logging.getLogger(__name__)
        
        # Load embeddings
        self.W1, self.W2, self.vocab, self.idx_to_word, self.metadata = load_embeddings(model_dir)
        self.embedding_dim = self.metadata['embedding_dim']
        
        # Use W1 (context embeddings) for better representation
        self.word_embeddings = self.W1
        
        self.logger.info(f"Embedding generator ready (dim={self.embedding_dim})")
    
    def tokenize_text(self, text: str) -> List[List[str]]:
        """
        Tokenize text into sentences and words
        
        Args:
            text: Input text
        
        Returns:
            List of sentences, where each sentence is a list of words
        """
        # Split into sentences
        sentences = sent_tokenize(text)
        
        # Tokenize each sentence
        tokenized_sentences = []
        for sentence in sentences:
            words = word_tokenize(sentence.lower())
            # Filter out non-alphanumeric tokens
            words = [w for w in words if w.isalnum()]
            if words:  # Only add non-empty sentences
                tokenized_sentences.append(words)
        
        return tokenized_sentences
    
    def get_word_embedding(self, word: str) -> Optional[np.ndarray]:
        """
        Get embedding for a single word
        
        Args:
            word: Word to get embedding for
        
        Returns:
            Embedding vector or None if word not in vocabulary
        """
        if word in self.vocab:
            idx = self.vocab[word]
            return self.word_embeddings[idx]
        return None
    
    def compute_sentence_embedding(self, words: List[str]) -> Optional[np.ndarray]:
        """
        Compute sentence embedding by averaging word embeddings
        
        Args:
            words: List of words in sentence
        
        Returns:
            Sentence embedding or None if no words have embeddings
        """
        embeddings = []
        
        for word in words:
            emb = self.get_word_embedding(word)
            if emb is not None:
                embeddings.append(emb)
        
        if not embeddings:
            return None
        
        # Average word embeddings
        sentence_embedding = np.mean(embeddings, axis=0)
        
        return sentence_embedding
    
    def compute_document_embedding(
        self, 
        text: str, 
        case_id: str = "unknown"
    ) -> Optional[DocumentEmbedding]:
        """
        Compute document embedding by averaging sentence embeddings
        
        Args:
            text: Document text
            case_id: Case identifier
        
        Returns:
            DocumentEmbedding object or None if no valid embeddings
        """
        # Preprocess text
        text = preprocess_text(text)
        
        if not text:
            self.logger.warning(f"Empty text for case {case_id}")
            return None
        
        # Tokenize
        tokenized_sentences = self.tokenize_text(text)
        
        if not tokenized_sentences:
            self.logger.warning(f"No valid sentences for case {case_id}")
            return None
        
        # Compute sentence embeddings
        sentence_embeddings = []
        total_words = 0
        
        for words in tokenized_sentences:
            sent_emb = self.compute_sentence_embedding(words)
            if sent_emb is not None:
                sentence_embeddings.append(sent_emb)
                total_words += len(words)
        
        if not sentence_embeddings:
            self.logger.warning(f"No valid sentence embeddings for case {case_id}")
            return None
        
        # Average sentence embeddings to get document embedding
        document_embedding = np.mean(sentence_embeddings, axis=0)
        
        # Create text preview (first 100 chars)
        text_preview = text[:100] + "..." if len(text) > 100 else text
        
        return DocumentEmbedding(
            case_id=case_id,
            embedding=document_embedding,
            num_sentences=len(sentence_embeddings),
            num_words=total_words,
            text_preview=text_preview
        )


# ==================== BATCH PROCESSING ====================

class BatchEmbeddingGenerator:
    """Generate embeddings for all documents in dataset"""
    
    def __init__(
        self, 
        ocr_data_file: str, 
        model_dir: str,
        output_dir: str
    ):
        """
        Initialize batch embedding generator
        
        Args:
            ocr_data_file: Path to combined OCR data JSON
            model_dir: Directory containing trained model
            output_dir: Output directory for embeddings
        """
        self.logger = setup_logger(__name__)
        self.ocr_data_file = ocr_data_file
        self.model_dir = model_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Initialize generator
        self.generator = DocumentEmbeddingGenerator(model_dir)
    
    def generate_all_embeddings(self, limit: Optional[int] = None) -> Tuple[np.ndarray, List[str], List[Dict]]:
        """
        Generate embeddings for all documents
        
        Args:
            limit: Optional limit on number of documents to process
        
        Returns:
            Tuple of (embedding_matrix, case_ids, metadata_list)
        """
        self.logger.info("=" * 80)
        self.logger.info("GENERATING DOCUMENT EMBEDDINGS")
        self.logger.info("=" * 80)
        
        # Load OCR data
        self.logger.info(f"\nLoading OCR data from {self.ocr_data_file}...")
        ocr_data = load_json(self.ocr_data_file)
        
        if limit:
            ocr_data = ocr_data[:limit]
        
        self.logger.info(f"Loaded {len(ocr_data)} documents\n")
        
        # Generate embeddings
        embeddings_list = []
        case_ids = []
        metadata_list = []
        
        for i, doc in enumerate(ocr_data, 1):
            case_id = doc.get('case_id', f'unknown_{i}')
            # Fix: Use 'ocr_text' field from combined_dataset.json
            text = doc.get('ocr_text', doc.get('text', ''))
            
            if i % 10 == 0:
                self.logger.info(f"Processing {i}/{len(ocr_data)}: {case_id}")
            
            # Generate embedding
            doc_embedding = self.generator.compute_document_embedding(text, case_id)
            
            if doc_embedding:
                embeddings_list.append(doc_embedding.embedding)
                case_ids.append(case_id)
                metadata_list.append({
                    'case_id': case_id,
                    'num_sentences': doc_embedding.num_sentences,
                    'num_words': doc_embedding.num_words,
                    'text_preview': doc_embedding.text_preview
                })
            else:
                self.logger.warning(f"Failed to generate embedding for {case_id}")
        
        # Convert to numpy array
        embedding_matrix = np.array(embeddings_list)
        
        self.logger.info(f"\nGenerated {len(embeddings_list)} embeddings")
        self.logger.info(f"   Embedding shape: {embedding_matrix.shape}")
        
        # Save embeddings
        self._save_embeddings(embedding_matrix, case_ids, metadata_list)
        
        return embedding_matrix, case_ids, metadata_list
    
    def _save_embeddings(
        self, 
        embedding_matrix: np.ndarray, 
        case_ids: List[str],
        metadata_list: List[Dict]
    ) -> None:
        """
        Save embeddings to files
        
        Args:
            embedding_matrix: Matrix of embeddings
            case_ids: List of case IDs
            metadata_list: List of metadata dictionaries
        """
        self.logger.info("\nSaving embeddings...")
        
        # Save embedding matrix as numpy file
        embeddings_path = os.path.join(self.output_dir, 'document_embeddings.npy')
        np.save(embeddings_path, embedding_matrix)
        self.logger.info(f"Saved embeddings: {embeddings_path}")
        
        # Save case IDs
        case_ids_path = os.path.join(self.output_dir, 'case_ids.json')
        save_json(case_ids, case_ids_path)
        self.logger.info(f"Saved case IDs: {case_ids_path}")
        
        # Get embedding dimension
        embedding_dim = embedding_matrix.shape[1] if embedding_matrix.ndim == 2 and embedding_matrix.shape[0] > 0 else 0
        
        # Save metadata
        metadata_path = os.path.join(self.output_dir, 'embeddings_metadata.json')
        save_json({
            'timestamp': create_timestamp(),
            'num_documents': len(case_ids),
            'embedding_dim': embedding_dim,
            'documents': metadata_list
        }, metadata_path)
        self.logger.info(f"Saved metadata: {metadata_path}")


# ==================== EMBEDDING LOADER ====================

class EmbeddingLoader:
    """Load pre-computed document embeddings"""
    
    @staticmethod
    def load_embeddings(output_dir: str) -> Tuple[np.ndarray, List[str], Dict]:
        """
        Load embeddings from files
        
        Args:
            output_dir: Directory containing embedding files
        
        Returns:
            Tuple of (embedding_matrix, case_ids, metadata)
        """
        logger = logging.getLogger(__name__)
        logger.info(f"Loading embeddings from {output_dir}...")
        
        # Load embedding matrix
        embeddings_path = os.path.join(output_dir, 'document_embeddings.npy')
        if not os.path.exists(embeddings_path):
            raise FileNotFoundError(f"Embeddings not found: {embeddings_path}")
        
        embedding_matrix = np.load(embeddings_path)
        
        # Load case IDs
        case_ids_path = os.path.join(output_dir, 'case_ids.json')
        case_ids = load_json(case_ids_path)
        
        # Load metadata
        metadata_path = os.path.join(output_dir, 'embeddings_metadata.json')
        metadata = load_json(metadata_path)
        
        logger.info(f"Loaded {len(case_ids)} embeddings (dim={embedding_matrix.shape[1]})")
        
        return embedding_matrix, case_ids, metadata


# ==================== MAIN ====================

def main():
    """Main function for standalone execution"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate Document Embeddings')
    parser.add_argument('--data', type=str,
                       default=r'G:\nlpassign2\ocr_output\combined_dataset.json',
                       help='Path to OCR data JSON file')
    parser.add_argument('--model', type=str,
                       default=r'G:\nlpassign2\models',
                       help='Path to model directory')
    parser.add_argument('--output', type=str,
                       default=r'G:\nlpassign2\assignment3\embeddings',
                       help='Output directory')
    parser.add_argument('--limit', type=int, default=None,
                       help='Limit number of documents to process')
    
    args = parser.parse_args()
    
    # Generate embeddings
    generator = BatchEmbeddingGenerator(args.data, args.model, args.output)
    embedding_matrix, case_ids, metadata = generator.generate_all_embeddings(limit=args.limit)
    
    print(f"\nDocument embeddings generated! Saved to {args.output}")
    print(f"   Total documents: {len(case_ids)}")
    print(f"   Embedding dimension: {embedding_matrix.shape[1]}")


if __name__ == "__main__":
    main()

