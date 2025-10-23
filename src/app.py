# app.py
import streamlit as st
import os
import tempfile
from pathlib import Path
import sys

# Add src to path
sys.path.append('src')

from ingest import ingest
from query import answer_query

# Page configuration
st.set_page_config(
    page_title="RAG Chatbot System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sidebar .sidebar-content {
        background-color: #f0f2f6;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: column;
    }
    .chat-message.user {
        background-color: #e6f3ff;
        border-left: 4px solid #1f77b4;
    }
    .chat-message.assistant {
        background-color: #f0f0f0;
        border-left: 4px solid #2ecc71;
    }
    .source-info {
        background-color: #fff3cd;
        padding: 0.5rem;
        border-radius: 0.25rem;
        margin-top: 0.5rem;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

def init_session_state():
    """Initialize session state variables"""
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'index_created' not in st.session_state:
        st.session_state.index_created = False
    if 'uploaded_files' not in st.session_state:
        st.session_state.uploaded_files = []

def save_uploaded_files(uploaded_files):
    """Save uploaded files to temporary directory"""
    temp_dir = Path("temp_docs")
    temp_dir.mkdir(exist_ok=True)
    
    saved_files = []
    for uploaded_file in uploaded_files:
        file_path = temp_dir / uploaded_file.name
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        saved_files.append(str(file_path))
    
    return saved_files, temp_dir

def create_vector_index(uploaded_files):
    """Create FAISS index from uploaded files"""
    try:
        with st.spinner("Processing documents and creating vector index..."):
            # Save uploaded files
            saved_files, temp_dir = save_uploaded_files(uploaded_files)
            
            # Create index
            ingest(str(temp_dir), "store/faiss_store")
            
            # Clean up temporary files
            for file_path in temp_dir.glob("*"):
                file_path.unlink()
            temp_dir.rmdir()
            
            st.session_state.index_created = True
            st.session_state.uploaded_files = [f.name for f in uploaded_files]
            return True
            
    except Exception as e:
        st.error(f"Error creating index: {str(e)}")
        return False

def main():
    st.markdown('<h1 class="main-header">🤖 RAG-Based Chatbot System</h1>', unsafe_allow_html=True)
    
    # Initialize session state
    init_session_state()
    
    # Sidebar for document upload and settings
    with st.sidebar:
        st.header("📁 Document Management")
        
        # File upload
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=['pdf', 'txt', 'csv', 'md'],
            accept_multiple_files=True,
            help="Upload PDF, TXT, CSV, or Markdown files"
        )
        
        if uploaded_files:
            st.write(f"📄 {len(uploaded_files)} file(s) selected")
            for file in uploaded_files:
                st.write(f"• {file.name} ({file.size} bytes)")
        
        # Process documents button
        if uploaded_files and st.button("🚀 Process Documents", type="primary"):
            if create_vector_index(uploaded_files):
                st.success("✅ Documents processed successfully!")
                st.info(f"Index created with {len(uploaded_files)} document(s)")
        
        # Display current status
        st.header("📊 System Status")
        if st.session_state.index_created:
            st.success("✅ Vector index ready")
            st.write(f"📚 Documents loaded: {len(st.session_state.uploaded_files)}")
            for doc in st.session_state.uploaded_files:
                st.write(f"• {doc}")
        else:
            st.warning("⚠️ No vector index created yet")
        
        # Settings
        st.header("⚙️ Settings")
        use_openai = st.checkbox("Use OpenAI GPT", value=False)
        if use_openai:
            openai_key = st.text_input("OpenAI API Key", type="password")
            if openai_key:
                os.environ["OPENAI_API_KEY"] = openai_key
                st.success("🔑 API Key set")
        
        # Clear chat history
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
    
    # Main chat interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("💬 Chat Interface")
        
        # Display chat history
        for message in st.session_state.chat_history:
            with st.container():
                if message["role"] == "user":
                    st.markdown(f"""
                    <div class="chat-message user">
                        <strong>You:</strong> {message["content"]}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    # Split response and sources
                    response_parts = message["content"].split("Sources:")
                    response_text = response_parts[0].strip()
                    sources_text = response_parts[1] if len(response_parts) > 1 else ""
                    
                    st.markdown(f"""
                    <div class="chat-message assistant">
                        <strong>Assistant:</strong> {response_text}
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if sources_text:
                        st.markdown(f"""
                        <div class="source-info">
                            <strong>📚 Sources:</strong><br>{sources_text}
                        </div>
                        """, unsafe_allow_html=True)
        
        # Chat input
        if st.session_state.index_created:
            question = st.chat_input("Ask a question about your documents...")
            
            if question:
                # Add user message to chat history
                st.session_state.chat_history.append({
                    "role": "user", 
                    "content": question
                })
                
                # Get assistant response
                with st.spinner("🔍 Searching documents..."):
                    try:
                        response = answer_query(
                            question=question,
                            index_path="store/faiss_store",
                            openai_api_key=os.environ.get("OPENAI_API_KEY")
                        )
                        
                        # Add assistant response to chat history
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": response
                        })
                        
                        # Rerun to update the display
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"Error generating response: {str(e)}")
        else:
            st.info("👆 Please upload and process documents in the sidebar to start chatting")
    
    with col2:
        st.header("ℹ️ How to Use")
        
        st.markdown("""
        ### Steps:
        1. **Upload Documents** 📁
           - Upload PDF, TXT, CSV, or MD files
        2. **Process Documents** 🚀
           - Click 'Process Documents' to create search index
        3. **Start Chatting** 💬
           - Ask questions about your documents
        
        ### Features:
        - 🔍 Semantic search across documents
        - 📚 Source attribution
        - 🤖 Optional OpenAI integration
        - 💾 Persistent chat history
        """)
        
        # System information
        st.header("🔧 System Info")
        st.write("**Vector Database:** FAISS")
        st.write("**Embedding Model:** all-MiniLM-L6-v2")
        st.write("**LLM:** OpenAI GPT-3.5-turbo (optional)")
        st.write("**Framework:** LangChain + Streamlit")

if __name__ == "__main__":
    main()