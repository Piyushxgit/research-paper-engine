import sys
import os
from sentence_transformers import SentenceTransformer
import endee

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EMBEDDING_MODEL_NAME, COLLECTION_NAME, TOP_K_RESULTS
from logger import get_logger

logger = get_logger(__name__)

# Initialize dependencies robustly within module scopes
client = None
index = None
model = None

def get_dependencies():
    global client, index, model
    
    if not client:
        try:
            logger.info("Pre-booting Endee DB Client globally.")
            client = endee.Endee()
            index = client.get_index(name=COLLECTION_NAME)
        except Exception as e:
            logger.error(f"Critical failure initializing search engine Endee contexts: {e}")
            client = None
            index = None
            
    if not model:
        try:
            logger.info(f"Pre-booting Neural Engine Models ('{EMBEDDING_MODEL_NAME}').")
            model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        except Exception as e:
            logger.error(f"Critical failure initializing embedding model: {e}")
            model = None
            
    return index, model

def search_papers(query, top_k=TOP_K_RESULTS):
    current_index, current_model = get_dependencies()
    if not current_index or not current_model:
        logger.error("Engines unavailable. Disregarding inference command.")
        raise RuntimeError("Core search dependencies not initialized. Ensure Endee DB is running on port 8080.")
        
    try:
        logger.info(f"Transforming query string into vectorized payload context: '{query}'")
        query_embedding = current_model.encode(query).tolist()
        
        logger.info(f"Executing cosine similarities vector cluster querying returning Top K: {top_k}.")
        results = current_index.query(
            vector=query_embedding,
            top_k=top_k,
            include_vectors=True
        )
        return results
    except Exception as e:
        logger.error(f"Semantic model context evaluation search failed gracefully: {e}")
        raise

def recommend_papers(embedding, top_k=TOP_K_RESULTS):
    current_index, _ = get_dependencies()
    if not current_index:
        logger.error("Endee dependency disconnected. Aborting recommendations.")
        raise RuntimeError("Vector Database is unavailable. Ensure Endee DB is running on port 8080.")
        
    try:
        logger.info(f"Inferring top {top_k} nearest semantic cluster neighbors iteratively...")
        results = current_index.query(
            vector=embedding,
            top_k=top_k,
            include_vectors=True
        )
        return results
    except Exception as e:
        logger.error(f"Endee Vector neighbor recommendations fetch mechanism failed context check: {e}")
        raise
