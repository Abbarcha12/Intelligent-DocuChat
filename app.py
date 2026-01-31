import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

# LangChain Imports - LCEL Based
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma

# Load Env
load_dotenv()

# --- Page Configuration ---
st.set_page_config(
    page_title="GenAI RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for better UI ---
st.markdown("""
<style>
    .stChatFloatingInputContainer {
        bottom: 20px;
        background-color: transparent;
    }
    .user-message {
        background-color: #2b313e;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
    }
    .assistant-message {
        background-color: #1e2329;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
        border: 1px solid #3d4653;
    }
    h1 {
        color: #4CAF50;
    }
</style>
""", unsafe_allow_html=True)

# --- Header ---
col1, col2 = st.columns([1, 5])
with col1:
    st.image("https://cdn-icons-png.flaticon.com/512/4712/4712035.png", width=80) 
with col2:
    st.title("Intelligent DocuChat")
    st.caption("🚀 Powered by Groq Llama3 & HuggingFace Embeddings")

st.divider()

# --- Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

# --- Sidebar Controls ---
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # API Key
    default_key = os.environ.get("GROK_API_KEY", "")
    api_key = st.text_input("🔑 Groq API Key", value=default_key, type="password", help="Get your key from console.groq.com")
    if api_key:
        os.environ["GROK_API_KEY"] = api_key

    st.markdown("---")
    
    # Model config
    selected_model = st.selectbox(
        "🧠 AI Model", 
        ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768", "gemma2-9b-it"],
        index=0
    )
    
    st.markdown("---")
    
    # File Upload
    st.subheader("📂 Knowledge Base")
    uploaded_file = st.file_uploader("Upload PDF Document", type=["pdf"])
    
    if st.button("🚀 Process Document", use_container_width=True):
        if not uploaded_file:
            st.warning("⚠️ Please upload a PDF file first.")
        elif not api_key:
            st.error("⚠️ Please enter your Groq API Key.")
        else:
            with st.status("🏗️ Processing document...", expanded=True) as status:
                try:
                    # 1. Save Temp
                    status.write("📥 Reading file...")
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_file_path = tmp_file.name

                    # 2. Load
                    loader = PyPDFLoader(tmp_file_path)
                    docs = loader.load()
                    
                    # 3. Split (Optimized for Context)
                    status.write("✂️ Splitting text...")
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
                    splits = text_splitter.split_documents(docs)

                    # 4. Embed
                    status.write("🧠 Generating embeddings (this may take a moment)...")
                    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L12-v2")
                    
                    st.session_state.vectorstore = Chroma.from_documents(
                        documents=splits,
                        embedding=embeddings,
                        persist_directory="./chroma_db_lcel"
                    )
                    
                    status.update(label="✅ Document Processed Successfully!", state="complete", expanded=False)
                    st.success(f"Ready to chat! Processed {len(splits)} knowledge chunks.")
                    
                    # Cleanup manually
                    os.remove(tmp_file_path)

                except Exception as e:
                    status.update(label="❌ Error Occurred", state="error")
                    st.error(f"Error: {e}")

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Chat Logic ---

# Display Messages
for message in st.session_state.messages:
    if message["role"] == "user":
        with st.chat_message("user", avatar="👤"):
            st.markdown(message["content"])
    else:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(message["content"])

# Input Area
if prompt := st.chat_input("Ask something specific about the document..."):
    # 1. User Message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # 2. Validation
    if not os.environ.get("GROK_API_KEY"):
        st.error("Please configure your API Key in the sidebar.")
        st.stop()
    
    # 3. AI Response
    with st.chat_message("assistant", avatar="🤖"):
        message_placeholder = st.empty()
        
        try:
            chat_model = ChatGroq(
                api_key=os.environ["GROK_API_KEY"],
                model_name=selected_model,
                temperature=0.3 # Lower temperature for factual RAG
            )

            if st.session_state.vectorstore:
                # Optimized RAG Chain
                retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 4}) # Retrieve more context
                
                template = """Answer the question based ONLY on the following context. 
If the answer is not in the context, say "I couldn't find that information in the document."

Context:
{context}

Question: {question}
"""
                rag_prompt = ChatPromptTemplate.from_template(template)

                chain = (
                    {"context": retriever, "question": RunnablePassthrough()}
                    | rag_prompt
                    | chat_model
                    | StrOutputParser()
                )
                
                # Streaming response for better UX
                full_response = ""
                for chunk in chain.stream(prompt):
                    full_response += chunk
                    message_placeholder.markdown(full_response + "▌")
                message_placeholder.markdown(full_response)
                
            else:
                # General Chat
                prompt_template = ChatPromptTemplate.from_messages([
                    ("system", "You are a helpful AI assistant."),
                    ("user", "{user_prompt}")
                ])
                chain = prompt_template | chat_model | StrOutputParser()
                
                full_response = ""
                for chunk in chain.stream({"user_prompt": prompt}):
                    full_response += chunk
                    message_placeholder.markdown(full_response + "▌")
                message_placeholder.markdown(full_response)

            st.session_state.messages.append({"role": "assistant", "content": full_response})

        except Exception as e:
            st.error(f"Error generating response: {e}")