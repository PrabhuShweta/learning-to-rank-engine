import lightgbm as lgb
import numpy as np
import os
from src.data_loader import load_ltr_data

def get_group_counts(qid):
    """
    Converts an array of qids into an array of group counts.
    e.g., [1, 1, 1, 2, 2] -> [3, 2]
    """
    _, counts = np.unique(qid, return_counts=True)
    return counts

def train_model():
    base_path = "data/raw/MSLR-WEB10K/Fold1"
    
    print("Loading datasets...")
    X_train, y_train, qid_train = load_ltr_data(os.path.join(base_path, "train.txt"))
    X_val, y_val, qid_val = load_ltr_data(os.path.join(base_path, "vali.txt"))
    
    # NEW: Convert qid arrays to group count arrays
    train_groups = get_group_counts(qid_train)
    val_groups = get_group_counts(qid_val)
    
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=100,
        learning_rate=0.1,
        max_depth=8,
        random_state=42
    )
    
    print("Training model...")
    ranker.fit(
        X_train, y_train,
        group=train_groups,  # Pass the counts here
        eval_set=[(X_val, y_val)],
        eval_group=[val_groups], # Pass the counts here
        eval_metric="ndcg"
    )
    
    # Save the model
    if not os.path.exists("models"):
        os.makedirs("models")
    ranker.booster_.save_model("models/ranker_model.txt")
    print("Model saved to models/ranker_model.txt")

if __name__ == "__main__":
    train_model()