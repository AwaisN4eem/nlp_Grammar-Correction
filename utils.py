"""
Assignment 3 - Utility Functions
Provides common helper functions for grammar correction and similarity retrieval
"""

import os
import json
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
import logging

# ==================== LOGGING CONFIGURATION ====================

def setup_logger(name: str, log_file: Optional[str] = None, level=logging.INFO) -> logging.Logger:
    """
    Set up a logger with console and optional file output
    
    Args:
        name: Logger name
        log_file: Optional log file path
        level: Logging level
    
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Clear existing handlers
    logger.handlers = []
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


# ==================== FILE I/O ====================

def load_json(file_path: str) -> Any:
    """
    Load JSON file with error handling
    
    Args:
        file_path: Path to JSON file
    
    Returns:
        Parsed JSON data
    
    Raises:
        FileNotFoundError: If file doesn't exist
        json.JSONDecodeError: If JSON is malformed
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data: Any, file_path: str, indent: int = 2) -> None:
    """
    Save data to JSON file with error handling
    
    Args:
        data: Data to save
        file_path: Output file path
        indent: JSON indentation
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def save_csv(data: List[Dict], file_path: str, fieldnames: Optional[List[str]] = None) -> None:
    """
    Save data to CSV file
    
    Args:
        data: List of dictionaries to save
        file_path: Output file path
        fieldnames: Optional list of field names (keys) to include
    """
    import csv
    
    if not data:
        raise ValueError("No data to save")
    
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    if fieldnames is None:
        fieldnames = list(data[0].keys())
    
    with open(file_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)


# ==================== MODEL LOADING ====================

def load_embeddings(model_dir: str) -> Tuple[np.ndarray, np.ndarray, Dict, Dict, Dict]:
    """
    Load trained word embeddings and vocabulary from Assignment 2
    
    Args:
        model_dir: Directory containing model files
    
    Returns:
        Tuple of (W1, W2, vocab, idx_to_word, metadata)
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Loading model from {model_dir}...")
    
    # Load embeddings
    W1_path = os.path.join(model_dir, 'word_embeddings_W1.npy')
    W2_path = os.path.join(model_dir, 'word_embeddings_W2.npy')
    
    if not os.path.exists(W1_path) or not os.path.exists(W2_path):
        raise FileNotFoundError(f"Embedding files not found in {model_dir}")
    
    W1 = np.load(W1_path)
    W2 = np.load(W2_path)
    
    # Load vocabulary
    vocab = load_json(os.path.join(model_dir, 'vocab.json'))
    idx_to_word = load_json(os.path.join(model_dir, 'idx_to_word.json'))
    metadata = load_json(os.path.join(model_dir, 'model_metadata.json'))
    
    logger.info(f"Loaded embeddings: vocab_size={metadata['vocab_size']}, "
                f"embedding_dim={metadata['embedding_dim']}")
    
    return W1, W2, vocab, idx_to_word, metadata


def load_summaries(summaries_file: str) -> List[Dict]:
    """
    Load summaries from Assignment 2
    
    Args:
        summaries_file: Path to summaries JSON file
    
    Returns:
        List of summary dictionaries
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Loading summaries from {summaries_file}...")
    
    summaries = load_json(summaries_file)
    
    logger.info(f"Loaded {len(summaries)} summaries")
    
    return summaries


# ==================== TEXT PROCESSING ====================

def preprocess_text(text: str) -> str:
    """
    Basic text preprocessing
    
    Args:
        text: Input text
    
    Returns:
        Preprocessed text
    """
    if not text or not isinstance(text, str):
        return ""
    
    # Remove excessive whitespace
    text = ' '.join(text.split())
    
    return text.strip()


def truncate_text(text: str, max_length: int = 100) -> str:
    """
    Truncate text to maximum length with ellipsis
    
    Args:
        text: Input text
        max_length: Maximum length
    
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    
    return text[:max_length-3] + "..."


# ==================== STATISTICS ====================

def compute_text_stats(text: str) -> Dict[str, int]:
    """
    Compute basic statistics for text
    
    Args:
        text: Input text
    
    Returns:
        Dictionary with statistics
    """
    words = text.split()
    
    return {
        'char_count': len(text),
        'word_count': len(words),
        'avg_word_length': round(sum(len(w) for w in words) / len(words), 2) if words else 0
    }


# ==================== EVALUATION METRICS ====================

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors
    
    Args:
        vec1: First vector
        vec2: Second vector
    
    Returns:
        Cosine similarity score (0-1)
    """
    # Handle zero vectors
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return float(np.dot(vec1, vec2) / (norm1 * norm2))


def compute_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """
    Compute pairwise cosine similarity matrix for all embeddings
    
    Args:
        embeddings: Array of shape (n_docs, embedding_dim)
    
    Returns:
        Similarity matrix of shape (n_docs, n_docs)
    """
    # Normalize embeddings
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)  # Avoid division by zero
    normalized = embeddings / norms
    
    # Compute cosine similarity matrix
    similarity_matrix = np.dot(normalized, normalized.T)
    
    return similarity_matrix


# ==================== OUTPUT FORMATTING ====================

def format_comparison_table(data: List[Dict], columns: List[str]) -> str:
    """
    Format data as a text table for display
    
    Args:
        data: List of dictionaries
        columns: Column names to display
    
    Returns:
        Formatted table string
    """
    if not data:
        return "No data to display"
    
    # Calculate column widths
    col_widths = {}
    for col in columns:
        max_width = len(col)
        for row in data:
            value = str(row.get(col, ''))
            max_width = max(max_width, len(value))
        col_widths[col] = min(max_width, 50)  # Cap at 50 chars
    
    # Create header
    header = " | ".join(col.ljust(col_widths[col]) for col in columns)
    separator = "-+-".join("-" * col_widths[col] for col in columns)
    
    # Create rows
    rows = []
    for row in data:
        row_str = " | ".join(
            truncate_text(str(row.get(col, '')), col_widths[col]).ljust(col_widths[col])
            for col in columns
        )
        rows.append(row_str)
    
    return "\n".join([header, separator] + rows)


def create_timestamp() -> str:
    """
    Create a formatted timestamp string
    
    Returns:
        Timestamp string
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ==================== VALIDATION ====================

def validate_file_exists(file_path: str, file_description: str = "File") -> None:
    """
    Validate that a file exists, raise informative error if not
    
    Args:
        file_path: Path to file
        file_description: Description for error message
    
    Raises:
        FileNotFoundError: If file doesn't exist
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"{file_description} not found: {file_path}")


def validate_embeddings_shape(embeddings: np.ndarray, expected_dim: Optional[int] = None) -> None:
    """
    Validate embeddings array shape
    
    Args:
        embeddings: Embeddings array
        expected_dim: Expected embedding dimension
    
    Raises:
        ValueError: If shape is invalid
    """
    if embeddings.ndim != 2:
        raise ValueError(f"Embeddings must be 2D array, got shape {embeddings.shape}")
    
    if expected_dim is not None and embeddings.shape[1] != expected_dim:
        raise ValueError(f"Expected embedding dimension {expected_dim}, got {embeddings.shape[1]}")


# ==================== MAIN ====================

if __name__ == "__main__":
    # Test utilities
    logger = setup_logger(__name__)
    logger.info("Testing utility functions...")
    
    # Test text processing
    text = "   This  is   a   test   "
    processed = preprocess_text(text)
    logger.info(f"Preprocessed: '{processed}'")
    
    # Test truncation
    long_text = "This is a very long text that needs to be truncated"
    truncated = truncate_text(long_text, max_length=20)
    logger.info(f"Truncated: '{truncated}'")
    
    # Test cosine similarity
    vec1 = np.array([1, 0, 0])
    vec2 = np.array([1, 1, 0])
    sim = cosine_similarity(vec1, vec2)
    logger.info(f"Cosine similarity: {sim:.4f}")
    
    logger.info("All utility tests passed")

