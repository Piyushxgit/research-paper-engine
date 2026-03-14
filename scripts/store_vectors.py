import json
import os
import sys
import endee

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EMBEDDINGS_JSON_FILE, COLLECTION_NAME
from logger import get_logger

logger = get_logger(__name__)

def store_vectors():
    """
    Robust process connecting to vector engine, establishing HNSW or relevant optimized vector indices.
    """
    logger.info(f"Loading vector maps from local cache {EMBEDDINGS_JSON_FILE}...")
    if not os.path.exists(EMBEDDINGS_JSON_FILE):
        logger.error("Embeddings file absent. Halt index mappings. Complete 'generate_embeddings.py' step.")
        return
        
    try:
        with open(EMBEDDINGS_JSON_FILE, 'r') as f:
            dataset = json.load(f)
    except Exception as e:
        logger.error(f"Failed parsing dataset vectors JSON map: {e}")
        return
        
    logger.info("Instantiating remote memory maps to Endee DB Client...")
    try:
        client = endee.Endee()
        
        logger.info(f"Establishing indexed DB cluster collection `{COLLECTION_NAME}`...")
        try:
            client.delete_index(name=COLLECTION_NAME)
        except Exception:
            pass
            
        try:
            client.create_index(
                name=COLLECTION_NAME,
                dimension=384,
                space_type="cosine"
            )
            index = client.get_index(name=COLLECTION_NAME)
        except Exception as e:
            logger.warning(f"Collection `{COLLECTION_NAME}` allocation constraint flagged: {e}. Attempting operation fallback.")
            index = client.get_index(name=COLLECTION_NAME)
        
        logger.info(f"Seeding DB mappings payload representing {len(dataset)} papers...")
        
        success_count = 0
        batch = []
        MAX_BATCH = 500
        for i, item in enumerate(dataset):
            batch.append({
                "id": str(i),
                "vector": item['embedding'],
                "meta": {
                    'title': item['title'],
                    'abstract': item['abstract'],
                    'category': item['category']
                }
            })
            
            if len(batch) >= MAX_BATCH or i == len(dataset) - 1:
                try:
                    index.upsert(batch)
                    success_count += len(batch)
                except Exception as e:
                    logger.error(f"Failed inserting batch payload vectors ending at index {i}: {e}")
                batch = []
                
        logger.info(f"Index complete: Store task reported {success_count}/{len(dataset)} DB operation successes.")
        
    except Exception as e:
        logger.critical(f"Global unhandled error connecting Endee client mapping operations: {e}")

if __name__ == "__main__":
    store_vectors()
