# DocMind: Intelligent RAG Q&A System

DocMind is a powerful, locally-hosted Retrieval-Augmented Generation (RAG) assistant that transforms your documents into an interactive knowledge base. By combining semantic search with keyword matching, it provides precise, citation-backed answers to your questions based strictly on the content of your uploaded files.

---

## 🛠 Tech Stack

This project leverages a modern AI stack for optimal performance and developer efficiency:

- **Core Framework:** [LangChain](https://python.langchain.com/) `v0.3.25`
- **Frontend UI:** [Streamlit](https://streamlit.io/) `v1.45.0`
- **Language Models:** [Google Gemini 1.5 Flash](https://ai.google.dev/) (via `langchain-google-genai v2.1.4`)
- **Embeddings:** `models/gemini-embedding-001`
- **Vector Database:** [FAISS-CPU](https://github.com/facebookresearch/faiss) `v1.10.0`
- **Keyword Search:** [Rank-BM25](https://pypi.org/project/rank-bm25/) `v0.2.2`
- **Document Processing:** 
  - `pypdf v5.4.0` (PDF Extraction)
  - `python-docx v1.1.2` (Word Documents)
- **Utilities:** `python-dotenv v1.1.0`, `rich v14.0.0`

---

## 🏗 Architecture Overview

DocMind follows a modular RAG pipeline designed for speed and accuracy:

```mermaid
graph TD
    A[User Uploads: PDF, DOCX, TXT] --> B[Ingestion: Extraction & Cleaning]
    B --> C[Chunking: Recursive Splitting]
    C --> D[Embedding: Gemini-001]
    D --> E[Vector Store: FAISS Storage]
    
    F[User Query] --> G[Hybrid Retrieval]
    E --> G
    H[BM25 Keyword Search] --> G
    
    G --> I[RRF Fusion & Ranking]
    I --> J[Prompt Generation]
    J --> K[Gemini 1.5 Flash]
    K --> L[Answer with Citations]
```

1.  **Ingestion:** Extracts raw text and metadata from various file formats.
2.  **Chunking:** Breaks down long text into manageable semantic segments.
3.  **Embedding:** Converts text segments into high-dimensional vectors.
4.  **Retrieval:** Combines Semantic Search (FAISS) and Keyword Search (BM25) using **Reciprocal Rank Fusion (RRF)** for the most relevant context.
5.  **Generation:** Synthesizes the final answer using retrieved context and conversation history.

---

## ✂️ Chunking Strategy

DocMind uses a **Recursive Character Text Splitting** strategy with a chunk size of `800` characters and an overlap of `100` characters.

*   **Why?** Unlike naive fixed-size splitting, the recursive approach attempts to split at logical semantic boundaries like paragraphs (`\n\n`), sentences (`. `), and words. This ensures that context remains coherent within a single chunk, which significantly improves the LLM's ability to reason over the content.
*   **Overlap:** The `100` character overlap ensures that concepts spanning across boundaries are not lost, providing "continuity" between chunks.

---

## 🧠 Embedding Model & Vector Database

*   **Embedding Model:** `models/gemini-embedding-001`
    *   **Selection Rationale:** We chose Google's native embedding model for its state-of-the-art performance in semantic similarity tasks and seamless integration with the Gemini LLM. It correctly handles complex technical jargon better than most open-source alternatives.
*   **Vector Database:** **FAISS (Facebook AI Similarity Search)**
    *   **Selection Rationale:** FAISS is chosen for its extreme speed and efficiency in calculating similarity scores on local machines. Since it supports local file persistence, it allows DocMind to operate without requiring an external cloud database, keeping your document indexing fast and private.

---

## 🚀 Setup Instructions

### 1. Prerequisites
Ensure you have **Python 3.10+** installed on your machine.

### 2. Clone the Repository
```bash
git clone <your-repository-url>
cd rag_qa_system
```

### 3. Create a Virtual Environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables
Create a `.env` file in the root directory:
```bash
cp .env.example .env  # If .env.example exists
# Or create it manually
echo "GEMINI_API_KEY=your_actual_key_here" > .env
```

### 6. Run the Application
```bash
streamlit run app.py
```
Open the provided URL (usually `http://localhost:8501`) in your browser.

---

## 🔑 Environment Variables

The project requires a single API key to function:

| Variable | Description | Source |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | Required for both embeddings and generation. | [Google AI Studio](https://aistudio.google.com/app/apikey) |
| `GEMINI_MODEL` | gemini-flash-latest | Generation model |

> [!WARNING]
> Never commit your `.env` file to version control. It is included in `.gitignore` by default.

---

## ❓ Example Queries

Try asking these questions to explore the system's capabilities:

1.  **Summary:** "Can you provide a high-level summary of the main points in the introduction?"
2.  **Specific Extraction:** "What are the specific dates and deadlines mentioned in the budget section?"
3.  **Synthesis:** "How does the author's conclusion align with the data presented in the first chapter?"
4.  **Technical:** "Explain the methodology used for the data analysis as described in the report."
5.  **Comparative:** "What are the key differences mentioned between the 2023 and 2024 projections?"

---

## ⚠️ Known Limitations

1.  **API Rate Limits:** Free-tier Gemini API keys have strict requests-per-minute limits. If you upload very large documents, indexing may pause briefly to respect these limits.
2.  **Text-Only Context:** The current version focuses on text extraction. Images, complex tables, and charts within PDFs may not be fully parsed or understood.
3.  **Local Storage:** Vector indexes are stored locally. Clearing your local `vectorstore_index` folder will require re-indexing your documents.
4.  **Hardware Dependency:** FAISS performance is significantly better on machines with more RAM when dealing with thousands of documents.
