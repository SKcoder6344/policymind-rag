"""
PolicyMind RAG Pipeline
=======================
Insurance policy Q&A system using Retrieval-Augmented Generation.

Built by: Sujal Kumar Nayak
Stack   : LangChain · OpenAI · FAISS · Python
"""

import os
from pathlib import Path
from typing import Optional

from langchain.document_loaders import PyPDFLoader, DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.memory import ConversationBufferWindowMemory
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate


# ─── Config ────────────────────────────────────────────────────────────────

CHUNK_SIZE      = 800
CHUNK_OVERLAP   = 120
TOP_K_RETRIEVAL = 5
LLM_MODEL       = "gpt-3.5-turbo"
EMBED_MODEL     = "text-embedding-ada-002"
MEMORY_WINDOW   = 6
VECTORSTORE_DIR = Path("vectorstore")

SYSTEM_PROMPT = PromptTemplate(
    input_variables=["context", "chat_history", "question"],
    template="""You are PolicyMind, an expert insurance policy assistant powered by RAG.
Use ONLY the retrieved context below to answer the user's question accurately.
If the answer is not in the context, say so honestly.

Cite specific sections when possible (e.g., "Section 4.2 covers...").
Be concise, clear, and professional.

--- Retrieved Policy Context ---
{context}
--------------------------------

Conversation History:
{chat_history}

User: {question}
PolicyMind:"""
)


# ─── Document Ingestion ────────────────────────────────────────────────────

def load_documents(docs_dir: str = "data/sample_policies") -> list:
    """Load PDF and TXT policy documents from directory."""
    path = Path(docs_dir)
    if not path.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    loaders = []

    # Load PDFs
    pdf_files = list(path.glob("**/*.pdf"))
    for pdf in pdf_files:
        loaders.append(PyPDFLoader(str(pdf)))
        print(f"  [+] Loaded PDF: {pdf.name}")

    # Load TXT fallback (for demo)
    txt_files = list(path.glob("**/*.txt"))
    for txt in txt_files:
        loaders.append(TextLoader(str(txt)))
        print(f"  [+] Loaded TXT: {txt.name}")

    documents = []
    for loader in loaders:
        documents.extend(loader.load())

    print(f"\n  Total documents loaded: {len(documents)}")
    return documents


def chunk_documents(documents: list) -> list:
    """Split documents into overlapping chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"  Chunks created: {len(chunks)}")
    return chunks


# ─── Vector Store ──────────────────────────────────────────────────────────

def build_vectorstore(chunks: list, api_key: str) -> FAISS:
    """Embed chunks and build FAISS vector store."""
    embeddings = OpenAIEmbeddings(
        openai_api_key=api_key,
        model=EMBED_MODEL
    )
    print(f"  Embedding {len(chunks)} chunks with {EMBED_MODEL}...")
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(str(VECTORSTORE_DIR))
    print(f"  Vector store saved to: {VECTORSTORE_DIR}/")
    return store


def load_vectorstore(api_key: str) -> Optional[FAISS]:
    """Load existing FAISS vector store if it exists."""
    if VECTORSTORE_DIR.exists():
        embeddings = OpenAIEmbeddings(openai_api_key=api_key, model=EMBED_MODEL)
        store = FAISS.load_local(str(VECTORSTORE_DIR), embeddings)
        print("  Loaded existing vector store.")
        return store
    return None


# ─── RAG Chain ─────────────────────────────────────────────────────────────

def build_rag_chain(vectorstore: FAISS, api_key: str) -> ConversationalRetrievalChain:
    """Build conversational RAG chain with memory."""
    retriever = vectorstore.as_retriever(
        search_type="mmr",            # Maximal Marginal Relevance for diversity
        search_kwargs={"k": TOP_K_RETRIEVAL, "fetch_k": 20}
    )

    llm = ChatOpenAI(
        model_name=LLM_MODEL,
        temperature=0.2,
        openai_api_key=api_key
    )

    memory = ConversationBufferWindowMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
        k=MEMORY_WINDOW
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": SYSTEM_PROMPT},
        return_source_documents=True,
        verbose=False
    )
    return chain


# ─── Pipeline Entry Point ──────────────────────────────────────────────────

def build_pipeline(docs_dir: str = "data/sample_policies", force_rebuild: bool = False):
    """Full pipeline: load → chunk → embed → chain."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("Set OPENAI_API_KEY environment variable.")

    print("\n[1] Checking vector store...")
    store = None if force_rebuild else load_vectorstore(api_key)

    if store is None:
        print("\n[2] Loading policy documents...")
        docs = load_documents(docs_dir)

        print("\n[3] Chunking documents...")
        chunks = chunk_documents(docs)

        print("\n[4] Building vector store...")
        store = build_vectorstore(chunks, api_key)
    else:
        print("  Skipping ingestion (use force_rebuild=True to re-embed).")

    print("\n[5] Initialising RAG chain...")
    chain = build_rag_chain(store, api_key)
    print("  Pipeline ready.\n")
    return chain


# ─── CLI Chat Loop ─────────────────────────────────────────────────────────

def format_sources(source_docs: list) -> str:
    seen = set()
    parts = []
    for doc in source_docs[:3]:
        src = doc.metadata.get("source", "Policy Document")
        page = doc.metadata.get("page", "")
        label = f"{Path(src).stem}" + (f" · p.{page+1}" if page != "" else "")
        if label not in seen:
            seen.add(label)
            parts.append(label)
    return " | ".join(parts)


def run_chat():
    print("=" * 58)
    print("  PolicyMind — Insurance RAG Chatbot")
    print("  github.com/SKcoder6344 | Sujal Kumar Nayak")
    print("=" * 58)

    chain = build_pipeline()

    print("Ask anything about your insurance policy.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            query = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting PolicyMind. Goodbye!")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit"):
            print("Exiting PolicyMind. Goodbye!")
            break

        result = chain({"question": query})

        answer  = result.get("answer", "No answer returned.")
        sources = result.get("source_documents", [])

        print(f"\nPolicyMind: {answer}")
        if sources:
            print(f"  Sources: {format_sources(sources)}")
        print()


if __name__ == "__main__":
    run_chat()
