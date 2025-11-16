# Assignment 3: Grammar Correction & Similarity Retrieval

## Quick Start

```bash
cd assignment3
python run_assignment3.py
```

## What It Does

**Part 1: Grammar Correction**
- Fixes errors in abstractive summaries from Assignment 2
- Corrects patterns like "establishedded" → "established"
- Outputs: `output/grammar_corrections_comparison.csv`

**Part 2: Similarity Retrieval**
- Generates document embeddings from Assignment 2 word embeddings
- Finds Top-K similar cases using cosine similarity
- Outputs: `output/similarity_retrieval_results.csv`

## Dependencies

```bash
pip install numpy nltk spacy
python -m spacy download en_core_web_sm
```

Optional: `pip install language-tool-python` (requires Java)

## Usage

```bash
# Run everything
python run_assignment3.py

# Run only Part 1
python run_assignment3.py --skip-retrieval --skip-embeddings

# Run only Part 2  
python run_assignment3.py --skip-grammar --skip-embeddings

# Custom parameters
python run_assignment3.py --top-k 10 --num-queries 20
```

## Output Files

All results saved to `output/` directory:
- `grammar_corrections_comparison.csv` - Before/after grammar corrections
- `grammar_corrections_full.json` - Detailed correction info
- `grammar_analysis.json` - Statistics and analysis
- `similarity_retrieval_results.csv` - Similar cases table
- `similarity_retrieval_full.json` - Full retrieval results
- `similarity_analysis.json` - Similarity statistics

Embeddings saved to `embeddings/` directory.

## Implementation Details

### Grammar Correction
- Rule-based pattern matching for common errors
- Fixes: repeated suffixes, capitalization, spacing, punctuation
- Optional LanguageTool integration (requires Java)

### Similarity Retrieval
- Hierarchical embeddings: Word → Sentence → Document
- Cosine similarity for semantic comparison
- Efficient Top-K retrieval

## Results

Based on recent run:
- **Grammar**: 98 corrections on 165 summaries (0.59 avg)
- **Embeddings**: 165 documents, 50-dimensional vectors
- **Similarity**: Average similarity score 0.93 (high quality matches)

## Troubleshooting

**No embeddings generated**: Check that `ocr_output/combined_dataset.json` has `ocr_text` field

**Unicode errors**: Already fixed - no emojis in logs

**LanguageTool warning**: Optional - install Java or works with rules only

