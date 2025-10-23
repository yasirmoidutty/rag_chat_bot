# src/query.py
from typing import List
import os
from langchain_core.prompts import PromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Try to import from langchain_openai, fallback to langchain_community
try:
    from langchain_openai import ChatOpenAI
except ImportError:
    from langchain_community.chat_models import ChatOpenAI

PROMPT = """
You are an assistant that answers questions using the provided context. Use only the context when answering. After the answer, list the sources (filename and chunk number).

Context:
{context}

Question: {question}
"""

def get_db(index_path: str):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    # Add allow_dangerous_deserialization=True since we trust our own generated files
    db = FAISS.load_local(
        index_path, 
        embeddings, 
        allow_dangerous_deserialization=True
    )
    return db

def build_context(docs):
    lines = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        chunk = d.metadata.get("chunk", "?")
        lines.append(f"[Source: {src} | chunk: {chunk}]\n{d.page_content}")
    return "\n\n---\n\n".join(lines)

def answer_query(question: str, index_path: str, top_k: int = 4, openai_api_key: str = None) -> str:
    try:
        db = get_db(index_path)
        retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": top_k})
        
        # Use the correct method name - newer LangChain versions use 'invoke'
        try:
            # Try the new method first
            docs = retriever.invoke(question)
        except AttributeError:
            # Fall back to the old method
            docs = retriever.get_relevant_documents(question)
        
        context = build_context(docs)

        prompt = PromptTemplate(template=PROMPT, input_variables=["context", "question"])
        filled = prompt.format(context=context, question=question)

        if openai_api_key or os.environ.get("OPENAI_API_KEY"):
            llm = ChatOpenAI(temperature=0, model_name="gpt-3.5-turbo")
            resp = llm.invoke(filled)
            
            # append sources
            srcs = [f"{d.metadata.get('source','?')}:chunk{d.metadata.get('chunk','?')}" for d in docs]
            return resp.content + "\n\nSources:\n" + "\n".join(srcs)
        else:
            out = "Retrieved context (no LLM key found). Please set OPENAI_API_KEY to enable generation.\n\n"
            out += f"Question: {question}\n\n"
            out += "Retrieved Documents:\n" + "="*50 + "\n"
            
            for i, d in enumerate(docs, 1):
                out += f"\nDocument {i}:\n"
                out += f"Source: {d.metadata.get('source','?')}\n"
                out += f"Content: {d.page_content.strip()}\n"
                out += "-" * 50 + "\n"
            
            return out
    except Exception as e:
        return f"Error querying the database: {str(e)}\n\nFull error details:\n{type(e).__name__}: {e}"