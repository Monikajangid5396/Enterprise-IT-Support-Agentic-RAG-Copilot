
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pinecone import Pinecone, ServerlessSpec
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_pinecone import PineconeVectorStore

from app.core.config import get_settings


settings = get_settings()

_embeddings = None
_vectorstore = None

# Lightweight CPU-based embedding model (384 dimensions)
FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION = 384
SUPPORTED_FASTEMBED_MODELS = {
    "BAAI/bge-small-en-v1.5": 384,
}


def get_fastembed_namespace() -> str:
    """Keep the legacy MiniLM namespace untouched and avoid double-suffixing."""
    ns = (settings.pinecone_namespace or "company-it-kb").strip()
    return ns if ns.endswith("-fastembed") else f"{ns}-fastembed"


FASTEMBED_NAMESPACE = get_fastembed_namespace()


def get_embeddings():
    global _embeddings

    if _embeddings is None:
        model_name = (settings.embedding_model or FASTEMBED_MODEL).strip()
        if model_name not in SUPPORTED_FASTEMBED_MODELS:
            raise ValueError(
                f"Unsupported embedding model '{model_name}' for FastEmbed. "
                f"Expected one of: {', '.join(SUPPORTED_FASTEMBED_MODELS)}."
            )
        cache_dir = os.getenv("FASTEMBED_CACHE_PATH") or None
        _embeddings = FastEmbedEmbeddings(
            model_name=model_name,
            cache_dir=cache_dir,
            threads=1,
            batch_size=32,
        )

    return _embeddings


def ensure_index():
    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is missing")

    pc = Pinecone(api_key=settings.pinecone_api_key)

    names = [x["name"] for x in pc.list_indexes()]

    if settings.pinecone_index_name in names:
        index_info = pc.describe_index(settings.pinecone_index_name)

        current_dimension = getattr(
            index_info, "dimension", None
        )

        if current_dimension is None and isinstance(index_info, dict):
            current_dimension = index_info.get("dimension")

        if current_dimension != EMBEDDING_DIMENSION:
            raise RuntimeError(
                f"Pinecone index dimension is {current_dimension}, "
                f"but FastEmbed requires {EMBEDDING_DIMENSION}. "
                "Existing index was NOT deleted."
            )

    else:
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            ),
        )

        while not pc.describe_index(
            settings.pinecone_index_name
        ).status["ready"]:
            time.sleep(1)

    return pc.Index(settings.pinecone_index_name)


def get_vectorstore():
    global _vectorstore

    if _vectorstore is None:
        index = ensure_index()

        _vectorstore = PineconeVectorStore(
            index=index,
            embedding=get_embeddings(),
            namespace=FASTEMBED_NAMESPACE,
        )

    return _vectorstore


def get_retriever():
    return get_vectorstore().as_retriever(
        search_kwargs={"k": settings.top_k}
    )


def add_documents(chunks):
    store = get_vectorstore()
    return store.add_documents(chunks)
