Combined RAG App

This app combines:
- RAG with voice assistant + knowledge-base management (`rag-with-knowledge-base-management`)
- PDF-based RAG engine with local Chroma / Pinecone (`Retrieval-Augmented-Generation-Engine-with-LangChain-and-Streamlit`)

Run locally

```bash
pip install -r combined_app/requirements.txt
streamlit run combined_app/app.py
```

Provide credentials in the sidebar. Use the Navigation sidebar to switch between:
- RAG with Voice Assistant
- Knowledge Base Management
- PDF RAG Engine (local Chroma or Pinecone)

