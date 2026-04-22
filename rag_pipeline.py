from __future__ import annotations
from pathlib import Path
from dotenv import load_dotenv
from langchain.text_splitter import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()


KNOWLEDGE_BASE_PATH: Path = Path(__file__).parent / "knowledge_base.md"
DEFAULT_TOP_K: int = 3

CHUNK_SIZE: int = 600
CHUNK_OVERLAP: int = 100


def _load_raw_text(kb_path: Path) -> str:
    if not kb_path.exists():
        raise FileNotFoundError(
            f"Knowledge base not found at: {kb_path}"
        )
    return kb_path.read_text(encoding="utf-8")


def _split_by_headers(raw_text: str) -> list[Document]:
    headers_to_split_on = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )
    return splitter.split_text(raw_text)


def _split_large_chunks(header_docs: list[Document]) -> list[Document]:
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return char_splitter.split_documents(header_docs)


def _enrich_chunk_content(docs: list[Document]) -> list[Document]:
    enriched = []
    for doc in docs:
        meta = doc.metadata
        crumbs = " > ".join(
            v for k in ("h1", "h2", "h3") if (v := meta.get(k))
        )
        prefix = f"[{crumbs}]\n" if crumbs else ""

        enriched.append(
            Document(
                page_content=prefix + doc.page_content,
                metadata=doc.metadata,
            )
        )
    return enriched


def build_vectorstore(kb_path: Path = KNOWLEDGE_BASE_PATH) -> FAISS:
    raw_text = _load_raw_text(kb_path)
    header_docs = _split_by_headers(raw_text)
    char_docs = _split_large_chunks(header_docs)
    final_docs = _enrich_chunk_content(char_docs)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(final_docs, embeddings)
    return vectorstore


def get_retriever(
    kb_path: Path = KNOWLEDGE_BASE_PATH,
    k: int = DEFAULT_TOP_K,
) -> VectorStoreRetriever:
    vs = build_vectorstore(kb_path)
    return vs.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


def get_relevant_context(query: str, retriever: VectorStoreRetriever) -> str:
    docs = retriever.invoke(query)

    formatted_chunks = []
    for i, doc in enumerate(docs, 1):
        source = " > ".join(
            v for k in ("h1", "h2", "h3") if (v := doc.metadata.get(k))
        )
        formatted_chunks.append(
            f"[Source {i}: {source}]\n{doc.page_content}"
        )

    return "\n\n---\n\n".join(formatted_chunks)


# Cached Retriever

_cached_retriever: VectorStoreRetriever | None = None


def get_cached_retriever() -> VectorStoreRetriever:
    global _cached_retriever
    if _cached_retriever is None:
        _cached_retriever = get_retriever()
    return _cached_retriever


# Smoke Test

if __name__ == "__main__":
    from rich.console import Console
    from rich.panel import Panel

    console = Console()
    console.print("[bold cyan]Building RAG index...[/]")

    retriever = get_cached_retriever()

    test_queries = [
        "What is the price of the Pro plan?",
        "Does Basic include AI captions?",
        "What is the refund policy?",
        "Is 24/7 support available on Basic?",
    ]

    for q in test_queries:
        context = get_relevant_context(q, retriever)
        console.print(Panel(context, title=q, expand=False))