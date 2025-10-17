Combined RAG Streamlit App
==========================

This repository contains a combined Streamlit app that merges:
- Voice RAG assistant (audio recording + Whisper transcription + chat) from `ui.py`
- Knowledge base management via `DBRouter`
- PDF RAG engine (upload PDFs, index to local Chroma or Pinecone, chat) from `rag_engine.py`

Quick setup (Windows, cmd.exe)
------------------------------

1. Create a Python virtual environment and activate it:

```cmd
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies (this may take a while):

```cmd
pip install --upgrade pip
pip install -r requirements-combined.txt
```

3. Set Streamlit secrets or environment variables for keys used by the app.
   The combined app expects the following credentials available in Streamlit's
   secrets or as environment variables in session state after using the
   `Auth` widget from your project:

- OpenAI API key
- Pinecone API key, Pinecone environment, Pinecone index name (if using Pinecone)
- Activeloop (DeepLake) org id and token (if using DeepLake)
- Apify API token (for scraping URLs into DBRouter)

4. Run the combined app:

```cmd
streamlit run combined_rag.py
```

Notes
-----
- If you prefer to use the original files, you can run `ui.py` or the separate
  RAG engine file. The combined app simply exposes both features in one place.
- If you use Pinecone, ensure the index exists in your Pinecone project or
  adjust the code to create it programmatically.

Troubleshooting
---------------
- If Streamlit complains about missing packages, double-check installation and
  consider installing any missing packages individually.
- For large PDF datasets, consider using the Pinecone back-end or adjust
  Chroma persistence settings.
