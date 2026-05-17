# Learning-to-Rank (LTR) Search Ranking Engine

A production-grade, two-stage information retrieval and ranking pipeline built from scratch using the LambdaMART algorithm. This system optimizes search relevance by evaluating multi-feature query-document pairs and listwise loss objectives, significantly outperforming traditional keyword-matching baselines.

## 📊 Performance Summary

The model was trained on **Fold 1** of the Microsoft **MSLR-WEB10K** dataset (723,412 training samples across 6,000 unique queries) and evaluated on an independent test set of 2,000 unique queries.

| Evaluation Metric | BM25 Baseline | LambdaMART Model (Our Engine) | Relative Improvement |
| :--- | :---: | :---: | :---: |
| **Mean NDCG@10** | 0.2781 | **0.5393** | **+93.92%** |

### Key Takeaway
While the standard BM25 baseline relies strictly on lexical exact-matching frequency, the LambdaMART model evaluates **136 distinct features simultaneously** (including structural text match, web page quality metrics like PageRank, and URL depth), allowing it to optimize for true positional utility.

---

## 🏗️ System Architecture

The search engine is built using a modern **Two-Stage Retrieval Architecture** to balance computational efficiency with ranking precision:

1. **Candidate Generation (Retrieval Stage):** High-speed filtering using lightweight lexical algorithms (simulated via BM25) to narrow down billions of web documents to the top $N$ candidates per query.
2. **Re-Ranking (LTR Stage):** A high-compute Gradient Boosted Decision Tree (GBDT) framework implementing **LambdaMART** via LightGBM. It takes the candidate subset and optimizes the ranking listwise using Normalized Discounted Cumulative Gain (NDCG) gradients.

---

## 📁 Project Structure

The repository maintains a strict separation of concerns to ensure modularity and pipeline reproducibility:

```text
ltr_search_project/
├── data/
│   └── raw/           # Immutable MSLR-WEB10K dataset files (train, vali, test)
├── src/               # Core Engine Source Code
│   ├── __init__.py
│   ├── data_loader.py # Efficient SVMLight/LibSVM parser with sparse matrix handling
│   ├── train.py       # LambdaMART GBDT ranker pipeline using group-wise sizing
│   └── evaluate.py    # Metric calculation engine (NDCG@10 calculation & baseline comparison)
├── models/            # Serialized Booster models (ranker_model.txt)
├── venv/              # Isolated virtual environment
└── requirements.txt   # Manifest of pinned dependencies (lightgbm, scikit-learn, numpy)
```


## 🚀 Getting Started
1. Environment Setup
Clone the repository and initialize the isolated virtual environment:
python -m venv venv
source venv/Scripts/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

2. Execution Pipeline
To load data, run training iterations, and compute evaluation metrics, execute the modular scripts using the Python module flag:

Train the LambdaMART Model:
python -m src.train

Run Evaluation Metrics:
python -m src.evaluate


## 🛠️ Technical Implementation Details
1. Listwise Loss Optimization: Unlike pointwise regression or pairwise classification, this implementation leverages listwise optimization. The model computes "lambdas" (gradients) that measure the impact of swapping any two documents within a specific query list on the overall NDCG score.

2. Sparse Matrix Ingestion: Utilizes scikit-learn's load_svmlight_file parser to ingest compressed data formats, preventing high-memory overhead during data manipulation of 136 feature columns.

3. Robust Edge-Case Handling: The evaluation matrix dynamically filters out long-tail queries containing fewer than two document candidates to protect the statistical validity of the computed Mean NDCG.