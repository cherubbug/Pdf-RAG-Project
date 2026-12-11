
import os
import re
import hashlib

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from pinecone_conn import (
    get_vector_store,
    get_existing_namespaces
)


# ----------------------------------
# 1. Generate unique namespace
# ----------------------------------

def generate_namespace(pdf_path):

    filename = os.path.basename(pdf_path)

    # Remove PDF extension
    name = os.path.splitext(filename)[0]

    # Make filename namespace-friendly
    name = re.sub(
        r"[^a-zA-Z0-9-]",
        "-",
        name.lower()
    )

    name = re.sub(r"-+", "-", name).strip("-")

    # Generate content hash
    with open(pdf_path, "rb") as file:
        file_hash = hashlib.sha256(
            file.read()
        ).hexdigest()

    namespace = f"{name[:30]}-{file_hash[:12]}"

    return namespace


# ----------------------------------
# 2. Upload PDF to Pinecone
# ----------------------------------

def ingest_pdf(pdf_path):

    if not pdf_path:
        raise ValueError("Please upload a PDF.")

    if not pdf_path.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported.")

    filename = os.path.basename(pdf_path)

    # Generate namespace
    namespace = generate_namespace(pdf_path)

    print(f"Processing: {filename}")
    print(f"Namespace: {namespace}")

    # ----------------------------------
    # Load PDF
    # ----------------------------------

    loader = PyPDFLoader(pdf_path)

    docs = loader.load()

    if not docs:
        raise ValueError("The uploaded PDF contains no readable pages.")

    # ----------------------------------
    # Split into chunks
    # ----------------------------------

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(docs)

    if not chunks:
        raise ValueError("No text chunks were extracted from the PDF.")

    # ----------------------------------
    # Add metadata
    # ----------------------------------

    for chunk in chunks:

        chunk.metadata["filename"] = filename
        chunk.metadata["namespace"] = namespace

    # ----------------------------------
    # Connect to namespace
    # ----------------------------------

    vector_store = get_vector_store(namespace)

    # ----------------------------------
    # Generate deterministic IDs
    # ----------------------------------

    ids = [
        f"{namespace}-{i}"
        for i in range(len(chunks))
    ]

    # ----------------------------------
    # Upload chunks and embeddings
    # ----------------------------------

    vector_store.add_documents(
        documents=chunks,
        ids=ids
    )

    print(f"Successfully uploaded {len(chunks)} chunks!")

    return {
        "filename": filename,
        "namespace": namespace,
        "total_chunks": len(chunks)
    }


# ----------------------------------
# 3. Create retriever
# ----------------------------------

def get_retriever(namespace):

    vector_store = get_vector_store(namespace)

    retriever = vector_store.as_retriever(
        search_kwargs={
            "k": 4
        }
    )

    return retriever


# ----------------------------------
# 4. Get available namespaces
# ----------------------------------

def get_available_pdfs():

    return get_existing_namespaces()
