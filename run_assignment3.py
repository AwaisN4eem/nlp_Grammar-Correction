"""
Assignment 3 - Main Runner Script
Orchestrates both parts: Grammar Correction and Similarity Retrieval
"""

import os
import sys
import argparse
import logging
from typing import Optional

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from assignment3.utils import setup_logger
from assignment3.grammar_correction import SummaryGrammarCorrector
from assignment3.embedding_generator import BatchEmbeddingGenerator
from assignment3.similarity_retrieval import BatchSimilarityRetrieval


# ==================== CONFIGURATION ====================

class Assignment3Config:
    """Configuration for Assignment 3"""
    
    # Default paths (adjust as needed)
    BASE_DIR = r'G:\nlpassign2'
    
    # Input files from Assignment 2
    SUMMARIES_FILE = os.path.join(BASE_DIR, 'summaries', 'all_summaries.json')
    OCR_DATA_FILE = os.path.join(BASE_DIR, 'ocr_output', 'combined_dataset.json')
    MODEL_DIR = os.path.join(BASE_DIR, 'models')
    
    # Output directories
    ASSIGNMENT3_DIR = os.path.join(BASE_DIR, 'assignment3')
    OUTPUT_DIR = os.path.join(ASSIGNMENT3_DIR, 'output')
    EMBEDDINGS_DIR = os.path.join(ASSIGNMENT3_DIR, 'embeddings')
    
    # Processing parameters
    TOP_K_SIMILAR = 5
    NUM_SAMPLE_QUERIES = 10
    PROCESSING_LIMIT = None  # Set to limit number of documents (None = all)


# ==================== MAIN RUNNER ====================

class Assignment3Runner:
    """Main runner for Assignment 3"""
    
    def __init__(self, config: Assignment3Config):
        """
        Initialize runner
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.logger = setup_logger(
            __name__, 
            log_file=os.path.join(config.OUTPUT_DIR, 'assignment3.log')
        )
        
        # Create output directories
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        os.makedirs(config.EMBEDDINGS_DIR, exist_ok=True)
    
    def run_all(
        self, 
        skip_grammar: bool = False,
        skip_embeddings: bool = False,
        skip_retrieval: bool = False
    ) -> None:
        """
        Run all parts of Assignment 3
        
        Args:
            skip_grammar: Skip grammar correction (Part 1)
            skip_embeddings: Skip embedding generation
            skip_retrieval: Skip similarity retrieval (Part 2)
        """
        self.logger.info("=" * 80)
        self.logger.info("ASSIGNMENT 3: GRAMMAR CORRECTION & SIMILARITY RETRIEVAL")
        self.logger.info("=" * 80)
        self.logger.info("")
        
        try:
            # Part 1: Grammar Correction
            if not skip_grammar:
                self.run_grammar_correction()
            else:
                self.logger.info("Skipping grammar correction\n")
            
            # Part 2: Similarity Retrieval
            # Step 2a: Generate embeddings (if needed)
            if not skip_embeddings:
                self.run_embedding_generation()
            else:
                self.logger.info("Skipping embedding generation\n")
            
            # Step 2b: Run retrieval
            if not skip_retrieval:
                self.run_similarity_retrieval()
            else:
                self.logger.info("Skipping similarity retrieval\n")
            
            # Final summary
            self._print_final_summary()
        
        except Exception as e:
            self.logger.error(f"ERROR during execution: {e}", exc_info=True)
            raise
    
    def run_grammar_correction(self) -> None:
        """Run Part 1: Grammar Correction"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("PART 1: GRAMMAR CORRECTION & SUMMARY REFINEMENT")
        self.logger.info("=" * 80 + "\n")
        
        corrector = SummaryGrammarCorrector(
            summaries_file=self.config.SUMMARIES_FILE,
            output_dir=self.config.OUTPUT_DIR
        )
        
        try:
            results = corrector.process_all_summaries(limit=self.config.PROCESSING_LIMIT)
            self.logger.info(f"\nPart 1 complete! Processed {len(results)} summaries\n")
        finally:
            corrector.close()
    
    def run_embedding_generation(self) -> None:
        """Generate document embeddings for similarity retrieval"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("GENERATING DOCUMENT EMBEDDINGS")
        self.logger.info("=" * 80 + "\n")
        
        # Check if embeddings already exist
        embeddings_file = os.path.join(self.config.EMBEDDINGS_DIR, 'document_embeddings.npy')
        
        if os.path.exists(embeddings_file):
            self.logger.info(f"INFO: Embeddings already exist at {embeddings_file}")
            response = input("Do you want to regenerate embeddings? (y/N): ").strip().lower()
            
            if response != 'y':
                self.logger.info("Using existing embeddings\n")
                return
        
        # Generate embeddings
        generator = BatchEmbeddingGenerator(
            ocr_data_file=self.config.OCR_DATA_FILE,
            model_dir=self.config.MODEL_DIR,
            output_dir=self.config.EMBEDDINGS_DIR
        )
        
        embedding_matrix, case_ids, metadata = generator.generate_all_embeddings(
            limit=self.config.PROCESSING_LIMIT
        )
        
        self.logger.info(f"\nEmbeddings generated! Shape: {embedding_matrix.shape}\n")
    
    def run_similarity_retrieval(self) -> None:
        """Run Part 2: Similarity Retrieval"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("PART 2: LEGAL CASE SIMILARITY RETRIEVAL")
        self.logger.info("=" * 80 + "\n")
        
        # Check if embeddings exist
        embeddings_file = os.path.join(self.config.EMBEDDINGS_DIR, 'document_embeddings.npy')
        
        if not os.path.exists(embeddings_file):
            self.logger.error(f"ERROR: Embeddings not found at {embeddings_file}")
            self.logger.error("Please run embedding generation first!")
            return
        
        # Run retrieval
        retrieval = BatchSimilarityRetrieval(
            embeddings_dir=self.config.EMBEDDINGS_DIR,
            ocr_data_file=self.config.OCR_DATA_FILE,
            output_dir=self.config.OUTPUT_DIR
        )
        
        results = retrieval.run_retrieval_analysis(
            top_k=self.config.TOP_K_SIMILAR,
            num_sample_queries=self.config.NUM_SAMPLE_QUERIES
        )
        
        self.logger.info(f"\nPart 2 complete! Processed {len(results)} queries\n")
    
    def _print_final_summary(self) -> None:
        """Print final summary of all results"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("ASSIGNMENT 3 COMPLETE!")
        self.logger.info("=" * 80)
        self.logger.info("\nOutput Files:")
        self.logger.info(f"   Output directory: {self.config.OUTPUT_DIR}")
        self.logger.info(f"   Embeddings directory: {self.config.EMBEDDINGS_DIR}")
        self.logger.info("\nKey Results:")
        self.logger.info("   Part 1 - Grammar Correction:")
        self.logger.info("      • grammar_corrections_comparison.csv")
        self.logger.info("      • grammar_corrections_full.json")
        self.logger.info("      • grammar_analysis.json")
        self.logger.info("\n   Part 2 - Similarity Retrieval:")
        self.logger.info("      • similarity_retrieval_results.csv")
        self.logger.info("      • similarity_retrieval_full.json")
        self.logger.info("      • similarity_analysis.json")
        self.logger.info("\n" + "=" * 80 + "\n")


# ==================== CLI ====================

def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description='Assignment 3: Grammar Correction & Similarity Retrieval',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all parts
  python run_assignment3.py
  
  # Run only grammar correction
  python run_assignment3.py --skip-retrieval --skip-embeddings
  
  # Run only similarity retrieval (assuming embeddings exist)
  python run_assignment3.py --skip-grammar --skip-embeddings
  
  # Use custom paths
  python run_assignment3.py --summaries path/to/summaries.json --output path/to/output
  
  # Limit processing to first 50 documents
  python run_assignment3.py --limit 50
        """
    )
    
    # Input files
    parser.add_argument('--summaries', type=str, default=None,
                       help='Path to summaries JSON file from Assignment 2')
    parser.add_argument('--data', type=str, default=None,
                       help='Path to OCR data JSON file')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to model directory')
    
    # Output directories
    parser.add_argument('--output', type=str, default=None,
                       help='Output directory for results')
    parser.add_argument('--embeddings', type=str, default=None,
                       help='Directory for embeddings')
    
    # Processing options
    parser.add_argument('--skip-grammar', action='store_true',
                       help='Skip grammar correction (Part 1)')
    parser.add_argument('--skip-embeddings', action='store_true',
                       help='Skip embedding generation')
    parser.add_argument('--skip-retrieval', action='store_true',
                       help='Skip similarity retrieval (Part 2)')
    
    # Parameters
    parser.add_argument('--top-k', type=int, default=5,
                       help='Number of similar cases to retrieve (default: 5)')
    parser.add_argument('--num-queries', type=int, default=10,
                       help='Number of sample queries (default: 10)')
    parser.add_argument('--limit', type=int, default=None,
                       help='Limit number of documents to process (default: all)')
    
    args = parser.parse_args()
    
    # Create config
    config = Assignment3Config()
    
    # Override with command-line arguments
    if args.summaries:
        config.SUMMARIES_FILE = args.summaries
    if args.data:
        config.OCR_DATA_FILE = args.data
    if args.model:
        config.MODEL_DIR = args.model
    if args.output:
        config.OUTPUT_DIR = args.output
    if args.embeddings:
        config.EMBEDDINGS_DIR = args.embeddings
    if args.top_k:
        config.TOP_K_SIMILAR = args.top_k
    if args.num_queries:
        config.NUM_SAMPLE_QUERIES = args.num_queries
    if args.limit:
        config.PROCESSING_LIMIT = args.limit
    
    # Validate input files
    if not args.skip_grammar and not os.path.exists(config.SUMMARIES_FILE):
        print(f"❌ Error: Summaries file not found: {config.SUMMARIES_FILE}")
        print("Please check the path or run with --skip-grammar")
        return
    
    if not (args.skip_embeddings and args.skip_retrieval):
        if not os.path.exists(config.OCR_DATA_FILE):
            print(f"❌ Error: OCR data file not found: {config.OCR_DATA_FILE}")
            print("Please check the path")
            return
        
        if not os.path.exists(config.MODEL_DIR):
            print(f"❌ Error: Model directory not found: {config.MODEL_DIR}")
            print("Please check the path")
            return
    
    # Run assignment
    runner = Assignment3Runner(config)
    runner.run_all(
        skip_grammar=args.skip_grammar,
        skip_embeddings=args.skip_embeddings,
        skip_retrieval=args.skip_retrieval
    )


if __name__ == "__main__":
    main()

