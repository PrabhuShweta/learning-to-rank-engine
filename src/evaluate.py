import lightgbm as lgb
import numpy as np
from sklearn.metrics import ndcg_score
from src.data_loader import load_ltr_data
import os

def evaluate_model():
    # Load test data
    base_path = "data/raw/MSLR-WEB10K/Fold1"
    X_test, y_test, qid_test = load_ltr_data(os.path.join(base_path, "test.txt"))
    
    # Load your saved model
    ranker = lgb.Booster(model_file="models/ranker_model.txt")
    
    # Predict
    preds = ranker.predict(X_test)
    
    # Calculate NDCG@10
    total_ndcg = 0
    valid_queries = 0
    unique_qids = np.unique(qid_test)
    for qid in unique_qids:
        indices = np.where(qid_test == qid)[0]
        
        if len(indices) < 2:
            continue
            
        y_true = y_test[indices].reshape(1, -1)
        y_pred = preds[indices].reshape(1, -1)
        
        total_ndcg += ndcg_score(y_true, y_pred, k=10)
        valid_queries += 1 

    print(f"Mean NDCG@10: {total_ndcg / valid_queries:.4f}")


def evaluate_baseline():
    """Calculates the baseline NDCG@10 using the BM25 feature directly"""
    base_path = "data/raw/MSLR-WEB10K/Fold1"
    X_test, y_test, qid_test = load_ltr_data(os.path.join(base_path, "test.txt"))
    
    # Feature index 0 corresponds to the BM25 score feature in MSLR datasets
    bm25_scores = X_test[:, 0].toarray() 
    
    total_ndcg = 0
    valid_queries = 0
    unique_qids = np.unique(qid_test)
    
    for qid in unique_qids:
        indices = np.where(qid_test == qid)[0]
        if len(indices) < 2: 
            continue
        
        y_true = y_test[indices].reshape(1, -1)
        y_pred = bm25_scores[indices].reshape(1, -1)
        
        total_ndcg += ndcg_score(y_true, y_pred, k=10)
        valid_queries += 1
        
    print(f"BM25 Baseline NDCG@10: {total_ndcg / valid_queries:.4f}")


if __name__ == "__main__":
    print("--- Evaluating LambdaMART Model ---")
    evaluate_model()
    
    print("\n--- Evaluating BM25 Baseline ---")
    evaluate_baseline()