# PDF RAG Application – Chat with Your PDFs

A Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask questions based on their content.

The application uses **LangChain, HuggingFace Sentence Transformers, Pinecone Vector Database, Groq LLM, and Gradio** to provide contextual answers from uploaded PDF documents.

## 🚀 Features

- Upload and process PDF documents.
- Extract text from PDFs using PyPDFLoader.
- Split documents into smaller chunks using RecursiveCharacterTextSplitter.
- Generate vector embeddings using HuggingFace Sentence Transformers.
- Store document embeddings in Pinecone.
- Maintain separate Pinecone namespaces for individual PDFs.
- Retrieve relevant document chunks using similarity search.
- Generate context-aware answers using Groq LLM.
- Interactive chat interface built using Gradio.
- Support for multiple PDF documents.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | RAG pipeline orchestration |
| Gradio | Interactive user interface |
| HuggingFace | Text embedding generation |
| Sentence Transformers | `all-MiniLM-L6-v2` embedding model |
| Pinecone | Vector database |
| Groq | LLM inference |
| PyPDF | PDF text extraction |

## 📂 Project Structure

```text
pdf-rag-project/
│
├── app.py                 # Gradio application
├── pinecone_conn.py       # Pinecone connection and vector store
├── retriever.py           # PDF ingestion and retrieval logic
├── rag.py                 # RAG pipeline and LLM interaction
├── .env                   # Environment variables
├── requirements.txt       # Project dependencies
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd pdf-rag-project
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**Linux / macOS:**
```bash
source .venv/bin/activate
```

**Windows:**
```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root directory.

```env
PINECONE_API_KEY=your_pinecone_api_key
GROQ_API_KEY=your_groq_api_key

PINECONE_INDEX_NAME=pdf-reader-rag-application
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
GROQ_MODEL=openai/gpt-oss-120b
```

Replace the placeholder values with your actual API keys.

**Important:** Never upload your `.env` file or expose your API keys on GitHub.

## ▶️ Run the Application

Start the Gradio application:

```bash
python app.py
```

Open the local URL displayed in your terminal to access the application.

## 🔍 How the Application Works

### 1. PDF Ingestion

- Users upload PDF documents through the Gradio interface.
- PyPDFLoader extracts the text and metadata from the PDF.
- RecursiveCharacterTextSplitter divides the extracted text into smaller chunks.
- Each chunk is prepared for embedding generation.

### 2. Embedding Generation

The HuggingFace Sentence Transformer model:

`sentence-transformers/all-MiniLM-L6-v2`

converts text chunks into numerical vector representations.

### 3. Vector Storage

- Generated embeddings are stored in Pinecone.
- A single Pinecone index is used for the application.
- Each PDF is assigned its own namespace.
- This allows documents to be retrieved independently.

### 4. Retrieval

When a user asks a question:

- The question is converted into an embedding.
- Pinecone performs similarity search.
- The most relevant document chunks are retrieved.
- These chunks are passed as context to the language model.

### 5. Answer Generation

Groq's language model receives:

- The user's question.
- Relevant retrieved PDF content.
- The conversation history, where supported.

The prompt instructs the model to answer using the provided PDF context rather than relying on unsupported information.

### 6. Response

The generated answer is displayed in the Gradio chatbot interface.

## 🧠 RAG Architecture

```text
             PDF Upload
                  |
                  v
             PyPDFLoader
                  |
                  v
          Text Extraction
                  |
                  v
       Recursive Text Splitter
                  |
                  v
         HuggingFace Embeddings
                  |
                  v
           Pinecone Vector DB
                  |
                  |
             User Question
                  |
                  v
          Question Embedding
                  |
                  v
          Similarity Search
                  |
                  v
          Relevant PDF Chunks
                  |
                  v
             Groq LLM
                  |
                  v
           Generated Answer
                  |
                  v
            Gradio Chat UI
```

## 📌 Key Components

- **app.py:** Handles the Gradio interface, PDF uploads, document selection, and user interactions.
- **pinecone_conn.py:** Establishes the Pinecone connection, initializes the vector store, and manages namespaces.
- **retriever.py:** Handles PDF loading, text splitting, embedding storage, and document retrieval.
- **rag.py:** Implements the RAG chain, constructs prompts, and generates answers using Groq.

## 🔮 Future Enhancements

- Add user authentication and document-level access control.
- Support additional document formats such as DOCX and TXT.
- Add conversation memory.
- Improve retrieval using hybrid search and reranking.
- Deploy the application to a cloud platform.
- Add document deletion and management functionality.

## 👨‍💻 Author

**Nitya Verma**

Developed as a PDF-based Retrieval-Augmented Generation application using modern LLM and vector database technologies.
