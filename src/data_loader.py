from sklearn.datasets import load_svmlight_file
import numpy as np
import os

import requests
import zipfile
import os

def download_and_extract_data(url, extract_to="data/raw"):
    zip_path = "data/raw/dataset.zip"
    if not os.path.exists(extract_to):
        os.makedirs(extract_to)
    
    # Download if not already present
    if not os.path.exists(zip_path):
        print("Downloading dataset (this may take a few minutes)...")
        response = requests.get(url)
        with open(zip_path, 'wb') as f:
            f.write(response.content)
            
    # Extract
    print("Extracting files...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print("Download and extraction complete.")

def load_ltr_data(file_path):
    """
    Loads data from a libsvm/svmlight file for Learning to Rank.
    Returns features (X), relevance labels (y), and query IDs (qid).
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found at: {file_path}")
    
    print(f"Loading data from: {file_path}...")
    
    # query_id=True is the key parameter here for ranking tasks
    X, y, qid = load_svmlight_file(file_path, query_id=True)
    
    print(f"Data loaded successfully.")
    print(f"Matrix shape: {X.shape} (Samples x Features)")
    print(f"Unique queries found: {len(np.unique(qid))}")
    
    return X, y, qid

if __name__ == "__main__":
    # Example usage for your project
    # Replace with the path to your actual downloaded Fold1 train.txt
    sample_path = "data/raw/MSLR-WEB10K/Fold1/train.txt" 
    try:
        X, y, qid = load_ltr_data(sample_path)
    except Exception as e:
        print(f"Error: {e}")