# src/ingest.py
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# PDF reading
from PyPDF2 import PdfReader
# CSV reading
import pandas as pd

def load_txt(file_path: Path):
    """Load text file with encoding detection"""
    # Try UTF-8 first (most common)
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            if content.strip():
                return content
    except (UnicodeDecodeError, UnicodeError):
        pass
    
    # Then try UTF-16
    try:
        with open(file_path, 'r', encoding='utf-16') as f:
            content = f.read()
            if content.strip():
                return content
    except (UnicodeDecodeError, UnicodeError):
        pass
    
    # Finally try other common encodings
    encodings = ['latin-1', 'cp1252', 'iso-8859-1']
    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                content = f.read()
                if content.strip():
                    return content
        except (UnicodeDecodeError, UnicodeError):
            continue
    
    # Ultimate fallback
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return ""

def load_pdf(file_path: Path):
    try:
        reader = PdfReader(str(file_path))
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    except Exception as e:
        print(f"Error reading PDF {file_path}: {e}")
        return ""

def load_csv(file_path: Path):
    try:
        df = pd.read_csv(file_path)
        # Convert dataframe to text
        text_lines = []
        for _, row in df.iterrows():
            text_lines.append(" | ".join(str(cell) for cell in row))
        return "\n".join(text_lines)
    except Exception as e:
        print(f"Error reading CSV {file_path}: {e}")
        return ""

def load_markdown(file_path: Path):
    """Load markdown file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"Error reading Markdown file {file_path}: {e}")
        return ""

def ingest(data_path: str, index_path: str, chunk_size: int = 500, chunk_overlap: int = 50):
    data_path = Path(data_path)
    all_documents = []
    
    print(f"Looking for files in: {data_path.absolute()}")

    # Ensure index directory exists
    index_dir = Path(index_path).parent
    index_dir.mkdir(parents=True, exist_ok=True)

    file_count = 0
    for file_path in data_path.glob("**/*"):
        if not file_path.is_file():
            continue
            
        file_count += 1
        print(f"Processing ({file_count}): {file_path.name}")
        
        text = ""
        if file_path.suffix.lower() == ".txt":
            text = load_txt(file_path)
        elif file_path.suffix.lower() == ".pdf":
            text = load_pdf(file_path)
        elif file_path.suffix.lower() == ".csv":
            text = load_csv(file_path)
        elif file_path.suffix.lower() in [".md", ".markdown"]:
            text = load_markdown(file_path)
        else:
            print(f"  Skipping unsupported file type: {file_path.name}")
            continue

        if text and text.strip():
            # Create proper Document objects instead of dictionaries
            document = Document(
                page_content=text.strip(),
                metadata={"source": str(file_path.name), "chunk": 0}
            )
            all_documents.append(document)
            print(f"  ✓ Successfully loaded: {file_path.name}")
            print(f"  Preview: {text[:100]}...")
        else:
            print(f"  ✗ Empty or failed to load: {file_path.name}")

    if not all_documents:
        print("No valid documents found in the data path.")
        return

    print(f"\nLoaded {len(all_documents)} documents. Splitting into chunks...")

    # Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    docs = splitter.split_documents(all_documents)
    print(f"Created {len(docs)} chunks.")

    # Create embeddings and FAISS index
    print("Creating embeddings and FAISS index...")
    try:
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        db = FAISS.from_documents(docs, embeddings)
        
        # Save FAISS index
        db.save_local(index_path)
        print(f"✓ FAISS index saved at {index_path}")
        print(f"✓ Total documents processed: {len(all_documents)}")
        print(f"✓ Total chunks created: {len(docs)}")
        
    except Exception as e:
        print(f"Error creating FAISS index: {e}")
        import traceback
        traceback.print_exc()