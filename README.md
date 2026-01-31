# RAG Chatbot (Phase One)

A Streamlit-based chatbot that allows you to chat with your PDF and TXT documents using Retrieval Augmented Generation (RAG).

## Features
- **Document Upload**: Support for PDF and TXT files.
- **RAG Engine**: Uses LangChain and ChromaDB to process and store document embeddings locally.
- **Chat Interface**: Interactive chat to ask questions about your documents.
- **Persistence**: Vector embeddings are saved locally in the `chroma_db` folder.

## Setup Instructions

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **API Key**
   - You need an OpenAI API Key.
   - You can enter it directly in the UI sidebar.
   - OR create a `.env` file (copy `.env.example`) and set `OPENAI_API_KEY`.

3. **Run the App**
   ```bash
   streamlit run app.py
   ```

## Usage
1. Enter your OpenAI API Key in the sidebar.
2. Upload one or more PDF/TXT documents.
3. Click **Process Documents**.
4. Once processed, start chatting!

## Technologies
- Streamlit
- LangChain
- OpenAI (GPT-3.5)
- ChromaDB
