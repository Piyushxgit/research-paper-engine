import pandas as pd
import json
import os
import sys
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import INPUT_JSON_FILE, SAMPLED_CSV_FILE, SAMPLE_SIZE, DATA_DIR
from logger import get_logger

logger = get_logger(__name__)

def preprocess_data(sample_size=SAMPLE_SIZE):
    """
    Extracts paper data sequentially. Handles JSON errors natively and utilizes logging instead of standard prints.
    """
    logger.info(f"Checking for dataset at {INPUT_JSON_FILE}...")
    if not os.path.exists(INPUT_JSON_FILE):
        logger.error(f"Dataset not found. Please place 'arxiv-metadata-oai-snapshot.json' in {DATA_DIR}.")
        os.makedirs(DATA_DIR, exist_ok=True)
        return
        
    data = []
    
    logger.info(f"Processing the first {sample_size} research papers...")
    try:
        with open(INPUT_JSON_FILE, 'r') as f:
            for i, line in tqdm(enumerate(f), total=sample_size, desc="Reading JSON"):
                if i >= sample_size:
                    break
                    
                try:
                    paper = json.loads(line)
                    categories = paper.get('categories', '').split(' ')
                    primary_category = categories[0] if categories else ''
                    
                    data.append({
                        'title': paper.get('title', '').replace('\n', ' ').strip(),
                        'abstract': paper.get('abstract', '').replace('\n', ' ').strip(),
                        'category': primary_category
                    })
                except json.JSONDecodeError as e:
                    logger.warning(f"Error decoding JSON at line {i}: {e}")
                    continue
                except Exception as e:
                    logger.error(f"Unexpected error parsing line {i}: {e}")
                    continue
                    
        if not data:
            logger.warning("No papers were extracted. Check dataset schema.")
            return

        df = pd.DataFrame(data)
        logger.info(f"Saving {len(df)} sampled records to {SAMPLED_CSV_FILE}...")
        df.to_csv(SAMPLED_CSV_FILE, index=False)
        logger.info("Preprocessing step complete!")
        
    except IOError as e:
        logger.error(f"I/O error reading or writing files: {e}")
    except Exception as e:
        logger.error(f"Critical unexpected exception during preprocessing: {e}")

if __name__ == "__main__":
    preprocess_data()
