import io
import os
from typing import Generator, List, Tuple
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment configuration (override=True ensures .env edits take effect on hot-reload)
load_dotenv(override=True)

# System defaults
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
TOP_K = int(os.getenv("TOP_K", "4"))

# Fallback models in case the chosen one is unavailable or experiencing temporary spikes
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-2.5-pro",
]

# Grounding prompt template enforcing strict document bounds
RAG_PROMPT_TEMPLATE = (
    "You are an assistant answering questions using the provided document.\n"
    "Answer the question using ONLY the context below. If the answer is not present in the context, "
    "reply strictly: \"I couldn't find that in the document.\"\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
)


def load_pdf_from_bytes(file_bytes: bytes) -> List[Document]:
    """STAGE 1: LOAD — High-speed in-memory PDF extraction (zero disk I/O)."""
    reader = PdfReader(io.BytesIO(file_bytes))
    docs = []
    for idx, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(Document(page_content=text.strip(), metadata={"page": idx + 1}))
    return docs


def split_text_chunks(documents: List[Document]) -> List[Document]:
    """STAGE 2: CHUNK — Split extracted pages into overlapping passages."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    return splitter.split_documents(documents)


def get_embedding_model() -> HuggingFaceEmbeddings:
    """STAGE 3: EMBED — High-speed CPU embedding model."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


def build_faiss_index(chunks: List[Document], embeddings: HuggingFaceEmbeddings) -> FAISS:
    """STAGE 4: STORE — Build in-memory FAISS similarity search index."""
    return FAISS.from_documents(chunks, embeddings)


def retrieve_context(vector_store: FAISS, query: str, top_k: int = TOP_K) -> Tuple[str, List[dict]]:
    """STAGE 5: RETRIEVE & STAGE 6: AUGMENT — Retrieve top-k chunks and format context."""
    retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
    docs = retriever.invoke(query)

    sources = [
        {
            "page": d.metadata.get("page", 1),
            "text": d.page_content[:300].strip().replace("\n", " ") + "..."
        }
        for d in docs
    ]

    context_text = "\n\n".join([f"[Page {s['page']}]: {d.page_content}" for s, d in zip(sources, docs)])
    return context_text, sources


def create_lcel_chain(api_key: str = None, model_name: str = None):
    """STAGE 7: GENERATE — Build LCEL pipeline (prompt | llm | StrOutputParser)."""
    load_dotenv(override=True)
    key = api_key or os.getenv("GOOGLE_API_KEY", "")
    model = model_name or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
    llm = ChatGoogleGenerativeAI(model=model, google_api_key=key)
    return prompt | llm | StrOutputParser()


def stream_rag_response(
    chain,
    context: str,
    question: str,
    api_key: str = None,
    model_name: str = None,
) -> Generator[str, None, None]:
    """Stream response tokens in real-time with automatic fallback if a model returns 404/503."""
    load_dotenv(override=True)
    key = api_key or os.getenv("GOOGLE_API_KEY", "")
    preferred = model_name or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    models_to_try = [preferred] + [m for m in FALLBACK_MODELS if m != preferred]

    last_error = None
    for idx, candidate in enumerate(models_to_try):
        yielded = False
        try:
            active_chain = chain if idx == 0 and chain is not None else create_lcel_chain(api_key=key, model_name=candidate)
            for chunk in active_chain.stream({"context": context, "question": question}):
                yielded = True
                yield chunk
            return
        except Exception as e:
            last_error = e
            if yielded:
                raise e
            # Retry with the next fallback model if nothing was streamed yet
            continue

    if last_error:
        raise last_error
