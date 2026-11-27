# 📄 AskMyDocs — Production-Ready Fast RAG Chat with PDF

AskMyDocs is a high-speed, modular, and interview-ready Retrieval-Augmented Generation (RAG) application built with **Streamlit**, **LangChain (LCEL)**, **FAISS**, **HuggingFace**, and **Google Gemini**.

It features a clean **monochrome black & white gradient** UI, zero-disk in-memory PDF parsing, persistent embedding caching, real-time response token streaming, and automatic `.env` credential management.

---

## 📁 Project Architecture: 2-Tier Modular Design

The codebase cleanly separates the **Presentation Layer (UI)** from the **Business Logic Layer (RAG Engine)**:

```
chat-with-pdf/
├── .env                # Private API key and model configurations
├── .gitignore           # Prevents secrets, .venv, and __pycache__ from leaking
├── requirements.txt    # Project dependencies
├── rag.py              # Dedicated RAG Engine (Load, Chunk, Embed, Store, Retrieve, LCEL)
├── app.py              # Dedicated UI Layer (Streamlit, Custom CSS, Real-time Streaming)
└── README.md           # Documentation & Interview guide
```

| File | Responsibility |
| :--- | :--- |
| **`rag.py`** | RAG backend: In-memory `pypdf` extraction, `RecursiveCharacterTextSplitter`, `sentence-transformers` embeddings, `FAISS` vector store, LCEL chain (`prompt \| llm \| parser`), and real-time streaming generator. |
| **`app.py`** | UI frontend: Streamlit layout, dark gradient theme, document status badges, chat session management, and `st.write_stream` token display. Zero RAG calculations cluttering the presentation code. |

---

## ⚡ Why This Version is Blazingly Fast

1. **In-Memory PDF Extraction (`io.BytesIO`)**:
   Instead of writing uploaded bytes to a temporary disk file and re-reading them, `pypdf.PdfReader` reads directly from RAM in milliseconds.
2. **Pre-Cached Embedding Model**:
   `get_embedding_model()` is isolated and cached once in memory via `@st.cache_resource`. It stays hot in RAM, completely eliminating model reload overhead.
3. **Real-Time Token Streaming (`st.write_stream`)**:
   Answers begin typing out instantly as Gemini produces tokens, eliminating the perceived latency of waiting for full generation.
4. **Vector Store Caching**:
   `@st.cache_resource` hashes the document bytes so uploaded files are only embedded once per session.

---

## 🏗️ The 7 RAG Stages in `rag.py`

```
               [ User Uploads PDF ]
                        │
                        ▼
┌────────────────────────────────────────────────────────┐
│ 1. LOAD:   pypdf.PdfReader parses bytes in memory      │
│ 2. CHUNK:  RecursiveCharacterTextSplitter (800 / 100)  │  INDEXING
│ 3. EMBED:  MiniLM converts text chunks to 384d vectors │  PIPELINE
│ 4. STORE:  FAISS saves vectors + text in memory        │
└────────────────────────────────────────────────────────┘
                        │
            [ User Asks a Question ]
                        │
                        ▼
┌────────────────────────────────────────────────────────┐
│ 5. RETRIEVE: FAISS vector search finds top-k chunks    │
│ 6. AUGMENT:  Chunks injected into strict prompt rule   │  QUERY
│ 7. GENERATE: LCEL chain streams answer + citations     │  PIPELINE
└────────────────────────────────────────────────────────┘
```

---

## 🔑 Configuration (`.env`)

Add your Google Gemini API key to `chat-with-pdf/.env`:

```env
GOOGLE_API_KEY=AIzaSyYourActualKeyHere
GEMINI_MODEL=gemini-3.5-flash-lite
TOP_K=4
```

> **Security Note:** `.env` is automatically ignored in [.gitignore](file:///c:/Users/abc/PycharmProjects/AI/chat-with-pdf/.gitignore).

---

## 🚀 Setup and Run

### 1. Activate Environment
```powershell
.\.venv\Scripts\activate       # On Windows
source .venv/bin/activate        # On macOS/Linux
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Start Streamlit
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.
