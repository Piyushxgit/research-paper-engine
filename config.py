import os
import logging

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

# Data File Paths
INPUT_JSON_FILE = os.path.join(DATA_DIR, "arxiv-metadata-oai-snapshot.json")
SAMPLED_CSV_FILE = os.path.join(DATA_DIR, "arxiv_sample.csv")
EMBEDDINGS_JSON_FILE = os.path.join(DATA_DIR, "arxiv_embeddings.json")

# Model Configuration
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 256  # Optimized for faster batch generation

# Database Configuration
COLLECTION_NAME = "research_papers"
TOP_K_RESULTS = 5

# System Configuration
SAMPLE_SIZE = 10000

# Logging Configuration
LOG_LEVEL = logging.INFO
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
