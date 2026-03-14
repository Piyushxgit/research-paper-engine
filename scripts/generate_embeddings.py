import pandas as pd
import json
import os
import sys
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SAMPLED_CSV_FILE, EMBEDDINGS_JSON_FILE, EMBEDDING_MODEL_NAME, EMBEDDING_BATCH_SIZE
from logger import get_logger

logger = get_logger(__name__)

def generate_embeddings():
    """
    Optimized embedding generation utilizing batching and extensive error catching.
    """
    logger.info(f"Loading preprocessed data from {SAMPLED_CSV_FILE}...")
    if not os.path.exists(SAMPLED_CSV_FILE):
        logger.error("Input CSV not found. Ensure pipeline sequence: run preprocess.py first.")
        return
        
    try:
        df = pd.read_csv(SAMPLED_CSV_FILE)
    except Exception as e:
        logger.error(f"Failed to read CSV input file: {e}")
        return
    
    logger.info(f"Initializing SentenceTransformer model '{EMBEDDING_MODEL_NAME}'...")
    try:
        model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    except Exception as e:
        logger.critical(f"Failed to initiate HuggingFace SentenceTransformer Model: {e}")
        return
    
    # Process text for vectorization
    texts = (df['title'].fillna('') + " " + df['abstract'].fillna('')).tolist()
    
    logger.info(f"Generating embeddings efficiently using batch size: {EMBEDDING_BATCH_SIZE}...")
    try:
        # Optimized batch insertion
        embeddings = model.encode(texts, batch_size=EMBEDDING_BATCH_SIZE, show_progress_bar=True)
    except Exception as e:
        logger.critical(f"Failed while computing vectors mappings: {e}")
        return
    
    logger.info("Formatting arrays mapping semantic models to JSON structural definitions...")
    dataset = []
    try:
        for i, row in tqdm(df.iterrows(), total=len(df), desc="Constructing DB Payloads"):
            dataset.append({
                'title': row['title'],
                'abstract': row['abstract'],
                'category': row['category'],
                'embedding': embeddings[i].tolist()
            })
            
        logger.info(f"Writing complete dataset mappings into {EMBEDDINGS_JSON_FILE}...")
        with open(EMBEDDINGS_JSON_FILE, 'w') as f:
            json.dump(dataset, f)
            
        logger.info("Embeddings generation pipeline gracefully finished.")
    except Exception as e:
        logger.error(f"Error formulating dataset payload schemas or writing system OS files: {e}")

if __name__ == "__main__":
    generate_embeddings()
