
import os

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore


load_dotenv()

# ----------------------------------
# 1. Configuration
# ----------------------------------

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv(
    "PINECONE_INDEX_NAME",
    "pdf-reader-rag-application"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

CLOUD = os.getenv("PINECONE_CLOUD", "aws")
REGION = os.getenv("PINECONE_REGION", "us-east-1")


# ----------------------------------
# 2. Initialize Pinecone
# ----------------------------------

pc = Pinecone(api_key=PINECONE_API_KEY)


# ----------------------------------
# 3. Create index if not available
# ----------------------------------

if not pc.has_index(INDEX_NAME):

    pc.create_index(
        name=INDEX_NAME,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud=CLOUD,
            region=REGION
        )
    )

    print("Pinecone index created!")

else:
    print("Pinecone index already exists!")


# ----------------------------------
# 4. Connect to index
# ----------------------------------

index = pc.Index(INDEX_NAME)


# ----------------------------------
# 5. Initialize embeddings
# ----------------------------------

embeddings = HuggingFaceEmbeddings(
       model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ----------------------------------
# 6. Return vector store
# ----------------------------------

def get_vector_store(namespace):

    vector_store = PineconeVectorStore(
        index=index,
        embedding=embeddings,
        namespace=namespace
    )

    return vector_store


# ----------------------------------
# 7. Get existing namespaces
# ----------------------------------

def get_existing_namespaces():

    stats = index.describe_index_stats()

    namespaces = list(
        (stats.namespaces or {}).keys()
    )

    return namespaces
