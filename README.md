# AI Research Paper Recommendation Engine

An end-to-end AI project for finding and recommending research papers using semantic search and RAG summaries based on the arXiv dataset.

## Project Overview

This complete AI pipeline allows users to semantically search through a 10,000-paper sample of arXiv metadata. By utilizing the `all-MiniLM-L6-v2` Sentence Transformer, we map papers into dense embeddings and store them within an **Endee Vector Database**. This enables blazing-fast vector similarity search, bypassing keyword limitations to perform high-quality conceptual matching. The Streamlit UI surfaces these interactions, offering RAG summaries functionality.

## Architecture Diagram

```
arXiv Dataset (arxiv-metadata-oai-snapshot.json)
       ↓
Data Preprocessing (Sample, extract metadata)
       ↓
Embedding Generation (SentenceTransformer: all-MiniLM-L6-v2)
       ↓
Endee Vector Database Storage
       ↓
Vector Similarity Search & Recommendation Engine
       ↓
Streamlit Web Application
       ↓
Optional RAG Summaries (LLM Summarization)
```

## Explanation of Semantic Search and Vector Databases

**Semantic Search** relies on generating mathematical representations of text called **embeddings**. Models like `all-MiniLM-L6-v2` take a piece of text (like a paper abstract) and convert it into a dense vector (e.g., an array of numbers). Texts with similar meanings are mathematically mapped closer together in multidimensional space.

**Vector Databases** like **Endee** are optimized to uniquely store these geometric representations. Using algorithms like Cosine Similarity, they return the most semantically relevant vectors, powering conceptual search and recommendation engines for apps exactly like this one.

## Project Structure

- `data/` - Place your arXiv JSON file here. It will additionally store output samples and embeddings.
- `scripts/` - Pipeline components.
- `config.py` - Configuration holding constants.
- `logger.py` - Standardized logging module.
- `app.py` - The main Streamlit web interface.
- `requirements.txt` - Project dependencies.

## Installation Instructions

1. Ensure you have Python 3.8+ running on your system.
2. Clone this repository or navigate to this project folder.
3. Acquire the dataset: Download `arxiv-metadata-oai-snapshot.json` and place it in the `data/` directory.
4. Set up a virtual environment and install dependencies:

```bash
# Setup
python3 -m venv venv

# Activation
# Windows:
# venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

## How to Run Scripts

Execute the pipeline sequentially:

```bash
# Run preprocessing
python scripts/preprocess.py

# Generate embeddings
python scripts/generate_embeddings.py

# Store vectors
python scripts/store_vectors.py

# Launch app
streamlit run app.py
```

## Screenshots Section
*(After running the Streamlit app, take screenshots and attach them here.)*
- Main Dashboard & Paper Search
- Filtering through Categories
- Reviewing "RAG Summaries"
- Requesting "Recommended Similar Papers"
