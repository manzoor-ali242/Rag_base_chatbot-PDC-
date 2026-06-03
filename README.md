# 🤖 RAG-Based Chatbot

> **Parallel & Distributed Computing Course Project**

A Retrieval-Augmented Generation (RAG) chatbot that allows users to upload documents and ask questions. The system retrieves relevant document chunks and generates answers grounded **only** in the uploaded data.

---

## 📁 Project Folder Structure

```
rag_base_chatbot/
├── .env                          # API keys (not committed to git)
├── .gitignore
├── .streamlit/
│   └── config.toml               # Streamlit theme configuration
├── requirements.txt              # Python dependencies
├── README.md                     # This file
│
├── backend/                      # FastAPI Backend
│   ├── __init__.py
│   ├── config.py                 # Environment & project settings
│   ├── document_loader.py        # PDF / TXT file reading
│   ├── chunker.py                # Text splitting into chunks
│   ├── embeddings.py             # OpenAI embedding generation
│   ├── vector_store.py           # FAISS index management
│   ├── rag_pipeline.py           # RAG orchestration (retrieve + generate)
│   └── main.py                   # FastAPI app & API endpoints
│
├── frontend/                     # Streamlit Frontend
│   └── app.py                    # Chat UI with document management
│
├── sample_data/                  # Example test documents
│   ├── ai_in_healthcare.txt
│   └── parallel_distributed_computing.txt
│
├── uploaded_docs/                # (auto-created) Uploaded files
└── vector_store/                 # (auto-created) FAISS index files
```

---

## 🔧 Installation Steps

### Prerequisites
- Python 3.10+ installed
- pip package manager
- An OpenAI API key

### Step 1: Clone / Navigate to the project
```bash
cd rag_base_chatbot
```

### Step 2: Create a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Configure environment variables
Create a `.env` file in the project root (already provided):
```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini
```

### Step 5: Start the FastAPI backend
```bash
uvicorn backend.main:app --reload --port 8000
```

### Step 6: Start the Streamlit frontend (new terminal)
```bash
streamlit run frontend/app.py --server.port 8501
```

### Step 7: Open browser
Navigate to `http://localhost:8501`

---

## 🚀 How to Use

1. **Upload Documents**: Use the sidebar to upload PDF or TXT files.
2. **Ask Questions**: Type your question in the chat input at the bottom.
3. **View Context**: Expand the "Retrieved Context" section to see which document chunks were used.
4. **Get Answers**: The AI generates answers based **only** on your uploaded documents.

---

## 🧠 How the RAG Pipeline Works

RAG (Retrieval-Augmented Generation) combines **information retrieval** with **text generation** to produce accurate, grounded answers.

### Pipeline Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   Document   │────▶│   Chunking   │────▶│  Embedding   │────▶│  FAISS Index │
│   Upload     │     │  (Split Text)│     │ (Vectorize)  │     │  (Store)     │
└──────────────┘     └──────────────┘     └──────────────┘     └──────────────┘

┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  User Query  │────▶│  Embed Query │────▶│   Retrieve   │────▶│  Generate    │
│              │     │              │     │  Top-K Chunks │     │  Answer      │
└──────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
```

### Detailed Stages

#### 1. Document Ingestion
When a user uploads a document:
- **Loading**: `document_loader.py` reads the file (PDF via PyPDF2 or TXT).
- **Chunking**: `chunker.py` splits the text into overlapping chunks of ~1000 characters with 200-character overlap. Overlap ensures context at chunk boundaries isn't lost.
- **Embedding**: `embeddings.py` converts each chunk into a 1536-dimensional vector using OpenAI's `text-embedding-3-small` model.
- **Storage**: `vector_store.py` adds these vectors to the FAISS index and saves to disk.

#### 2. Query Processing
When a user asks a question:
- **Query Embedding**: The question is converted into the same vector space using the same embedding model.
- **Retrieval**: FAISS performs an L2 (Euclidean distance) similarity search to find the top-4 most relevant chunks.
- **Context Assembly**: The retrieved chunks are formatted with their source file names.
- **Answer Generation**: GPT-4o-mini receives the context + question and generates an answer grounded **only** in the provided context.

#### 3. Why RAG?
| Feature | Without RAG | With RAG |
|---------|-------------|----------|
| Knowledge | Limited to training data | Extended with your documents |
| Accuracy | May hallucinate facts | Grounded in actual data |
| Up-to-date | Frozen at training cutoff | Always current with new uploads |
| Source Attribution | No sources | Shows which chunks were used |
| Cost | Full fine-tuning is expensive | Simple API calls |

---

## 🔌 API Endpoints

| Method | Endpoint      | Description                          |
|--------|---------------|--------------------------------------|
| GET    | `/health`     | Check API status and indexed count   |
| POST   | `/upload`     | Upload a PDF or TXT document         |
| POST   | `/query`      | Ask a question (RAG pipeline)        |
| GET    | `/documents`  | List all uploaded documents          |
| POST   | `/clear`      | Delete all documents and embeddings  |

---

## 🧪 Example Test Questions

After uploading the sample data files:

**For `parallel_distributed_computing.txt`:**
1. "What is Amdahl's Law and why is it important?"
2. "Explain the difference between parallel and distributed computing."
3. "What is the CAP theorem?"
4. "Describe the MapReduce programming model."

**For `ai_in_healthcare.txt`:**
1. "How is AI used in medical diagnostics?"
2. "What are the ethical challenges of AI in healthcare?"
3. "How does AI help in drug discovery?"

---

## 🛠 Tech Stack

| Component          | Technology                     |
|--------------------|-------------------------------|
| Backend Framework  | FastAPI                        |
| Frontend           | Streamlit                      |
| LLM                | OpenAI GPT-4o-mini             |
| Embeddings         | OpenAI text-embedding-3-small  |
| Vector Database    | FAISS (CPU)                    |
| Document Parsing   | PyPDF2                         |
| Text Splitting     | LangChain Recursive Splitter   |
| Language           | Python 3.10+                   |

---

## 📐 Relevance to Parallel & Distributed Computing

This project demonstrates several PDC concepts:

1. **Pipeline Parallelism**: The RAG pipeline processes documents through independent stages (load → chunk → embed → store), similar to an assembly line.
2. **Client-Server Architecture**: FastAPI backend and Streamlit frontend communicate over HTTP, demonstrating distributed system communication.
3. **Batch Processing**: Embeddings are generated in batches of 100, leveraging parallelism in the API.
4. **Vector Similarity Search**: FAISS uses optimized parallel algorithms for efficient nearest-neighbour search.
5. **Scalability**: The architecture separates concerns (frontend, backend, vector store), allowing each component to be scaled independently.

---

## 📄 License

This project is created for educational purposes as part of a Parallel & Distributed Computing course.
