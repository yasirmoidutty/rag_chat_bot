# RAG-Based Chatbot System

A Retrieval-Augmented Generation chatbot that processes documents and provides context-aware answers.

## Features
- Document ingestion (PDF, TXT, CSV, MD)
- FAISS vector storage
- Semantic search
- OpenAI integration
- Source attribution

## Setup
1. `pip install -r requirements.txt`
2. Add documents to `data/` folder
3. Run: `python -m src.main ingest --data-path data --index-path store/faiss_store`
4. Query: `python -m src.main chat --index-path store/faiss_store --question "Your question"`




# 🤖 RAG-Based Chatbot System

A production-ready Retrieval-Augmented Generation (RAG) chatbot that processes documents and provides context-aware answers with source attribution. Built with Python, LangChain, FAISS, and Streamlit.

ragchat/
├── app.py                 # Streamlit web application
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── demo_docs/            # Sample documents for testing
│   ├── ai_basics.md
│   ├── ml_intro.txt
│   └── nlp_overview.pdf
├── src/                  # Core application code
│   ├── main.py           # CLI entry point
│   ├── ingest.py         # Document processing pipeline
│   ├── query.py          # Query handling and response generation
│   └── __init__.py
├── data/                 # User document storage
└── store/               # FAISS vector database storage
    └── faiss_store/