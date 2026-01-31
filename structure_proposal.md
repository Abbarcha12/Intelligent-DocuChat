# Modern RAG Chatbot Project Structure Proposal

Refactoring your single `app.py` into a modular architecture improves scalability, maintainability, and testing.

## Proposed Directory Structure

```text
chatbot/
├── .env                    # Environment variables (API Keys)
├── .gitignore              # Git ignore rules
├── web_app.py              # Main Entry Point (Streamlit)
├── pyproject.toml          # Dependency Management (Modern replacement for requirements.txt)
├── README.md               # Project Documentation
├── src/
│   ├── __init__.py
│   ├── config.py           # Configuration settings (Model names, chunk sizes)
│   ├── core/               # Core Application Logic
│   │   ├── __init__.py
│   │   ├── llm.py          # LLM Provider setup (Groq)
│   │   ├── embeddings.py   # Embedding model setup (HuggingFace)
│   │   ├── vectorstore.py  # Vector DB management (ChromaDB)
│   │   └── rag_chain.py    # The RAG Pipeline (LCEL)
│   ├── loaders/            # Document Loading Logic
│   │   ├── __init__.py
│   │   └── pdf_loader.py   # PDF processing & splitting
│   └── ui/                 # UI Components
│       ├── __init__.py
│       ├── components.py   # Reusable UI widgets (chat bubbles, header)
│       └── styles.py       # CSS and layout configuration
└── tests/                  # Unit and Integration Tests
    ├── __init__.py
    ├── test_rag.py
    └── test_loaders.py
```

## Key Improvements

1.  **Separation of Concerns**: UI code (`src/ui`) is separate from Logic (`src/core`).
2.  **Configuration Management**: `src/config.py` allows identifying model parameters in one place.
3.  **Modular RAG Pipeline**: `src/core/rag_chain.py` makes it easy to swap LLMs or retrievers without breaking the app.
4.  **Scalability**: Easy to add new document loaders (e.g., Docx, Web) in `src/loaders`.
