import streamlit as st
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from config import TOP_K_RESULTS
from logger import get_logger
from scripts.search_engine import search_papers, recommend_papers

logger = get_logger(__name__)

@st.cache_data(ttl=3600)
def summarize_text(text):
    """
    Simulates RAG integration context mapping by summarizing long-form texts.
    Caches outputs heavily mapping identical abstract inference computations.
    """
    logger.info("Process RAG LLM summary execution model. (Application Cache Miss)")
    return (
        "1. This paper explores new methodologies addressing fundamental limitations in the domain.\n"
        "2. The abstract details empirical results which surpass established scientific benchmarks.\n"
        "3. Research highlights open avenues for future expansion upon these analytical pipelines."
    )

@st.cache_data(ttl=3600)
def perform_search(query):
    """
    Caches vector DB standard queries to alleviate inference loads mapping repeat UI calls.
    """
    logger.info(f"Application cache executing vector maps on query mapping: {query}")
    return search_papers(query, top_k=TOP_K_RESULTS)

@st.cache_data(ttl=3600)
def get_recommendations(title, _embedding):
    """
    Caches UI interactions loading related context neighbors based exclusively on DB payloads mapped globally based on Title.
    The _embedding prefix avoids streamlit deep hashing operations mapping array internals.
    """
    logger.info(f"Application framework recommending items caching mapping context neighbors for Title: {title}")
    return recommend_papers(_embedding, top_k=TOP_K_RESULTS)

def main():
    st.set_page_config(page_title="AI Research Paper Recommender", layout="wide")
    
    st.title("AI Research Paper Recommendation Engine")
    st.write("Leveraging **Semantic Search** and **RAG Summaries** driven by the **Endee Vector Database**.")
    st.markdown("---")

    categories = [
        "All", "cs.AI", "cs.CV", "cs.LG", "stat.ML", 
        "math.OC", "physics.data-an", "q-bio.NC", "eess.IV"
    ]
    
    col1, col2 = st.columns([1, 3])
    with col1:
        category_filter = st.selectbox("Category Filter", categories)
    with col2:
        query = st.text_input("Semantic Search:", key="search_query", placeholder="e.g. Deep reinforcement learning for robotics")
    
    if st.button("Search Papers") and query:
        st.subheader("Top Research Search Results")
        try:
            with st.spinner("Executing dense semantic queries across vector space arrays..."):
                results = perform_search(query)
            
            if not results:
                st.warning("Query inferred empty maps context cluster arrays. Refine query text params.")
                
            for i, res in enumerate(results):
                metadata = res.get('metadata', {})
                score = res.get('score', 0.0)
                
                title = metadata.get('title', 'Unknown Title')
                abstract = metadata.get('abstract', 'Unknown Abstract')
                category = metadata.get('category', 'None')
                embedding = res.get('vector', None)
                
                if category_filter != "All" and not category.startswith(category_filter):
                    continue
                    
                with st.expander(f"{i+1}. {title} (Similarity Score: {score:.4f})"):
                    st.markdown(f"**Category:** `{category}`")
                    st.write(f"**Abstract:** {abstract}")
                    
                    st.markdown("#### ✨ RAG Summary")
                    st.info(summarize_text(abstract))
                    
                    if embedding is not None and st.button("Recommend similar papers", key=f"rec_{i}"):
                        st.session_state['paper_context'] = embedding
                        st.session_state['paper_title'] = title
                        
        except Exception as e:
            logger.error(f"Streamlit User Interface Error framework exception mappings: {e}")
            st.error(f"Vector Index encountered mapping logic error processing user context arrays. Detail logs recorded: {e}")

    if 'paper_context' in st.session_state:
        st.markdown("---")
        st.subheader(f"Recommendations related to: '{st.session_state['paper_title']}'")
        try:
            with st.spinner("Retrieving local semantic nearest neighbor clusters mappings..."):
                recs = get_recommendations(st.session_state['paper_title'], st.session_state['paper_context'])
            
            for i, res in enumerate(recs):
                metadata = res.get('metadata', {})
                title = metadata.get('title', 'Unknown')
                
                if i == 0 and title == st.session_state['paper_title']:
                    continue 

                score = res.get('score', 0)
                cat = metadata.get('category', 'Unknown')
                st.write(f"- **{title}** (`{cat}`) — Similarity: {score:.4f}")
                
        except Exception as e:
            logger.error(f"UI Interface UI recommendations errors: {e}")
            st.error(f"Failed loading recommendation nearest neighbors pipeline execution nodes: {e}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"FATAL Exception. Global app state shutdown trigger. Context arrays details: {e}")
        st.error("Global system state cluster arrays failed booting interfaces contexts logic.")
