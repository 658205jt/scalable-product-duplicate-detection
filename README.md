# Scalable Product Duplicate Detection Using Character N-Gram TF-IDF and SimHash LSH

Implementation of a scalable two-stage product duplicate detection pipeline evaluated against an MSMP+ benchmark across 5 out-of-sample bootstraps on the `TVs-all-merged` dataset.

## Method Overview
1. **Product Representation (`src/preprocess.py`):** Text normalization (unit standardization for inches/Hz/dimensions and hyphen/slash collapsing inside model codes) over $3\times$-weighted product titles and core attributes, vectorized using sublinear word-boundary character $n$-grams ($n \in [3, 4]$).
2. **Stage 1 — Custom SimHash LSH (`src/simhash.py`):** From-scratch 256-bit Random Hyperplane Locality-Sensitive Hashing partitioned into $b = \lfloor 256/r \rfloor$ bands of $r$ rows ($r \in \{1, \dots, 41\}$) to filter candidate pairs across distinct web shops.
3. **Stage 2 — Hybrid Pairwise Clustering (`src/evaluate.py`):** Hybrid similarity combining alphanumeric model-token Jaccard and character $n$-gram cosine similarity ($\alpha = 0.65$, with screen-size and refresh-rate mismatch filtering) followed by connected-components clustering with bootstrap-tuned similarity thresholds.
4. **Benchmark & Visualization (`src/msmp_plus.py`, `src/plot_results.py`, `replot.py`):** Re-implementation of MSMP+ evaluated on identical bootstrap splits, outputting summary metrics, a LaTeX results table, and comparison curves in `results/`.

## Setup & Reproduction
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py