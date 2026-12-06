import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def _require_env(*names):
    missing = [n for n in names if not os.getenv(n)]
    if missing:
        print(f"Variáveis de ambiente ausentes no .env: {', '.join(missing)}")
        sys.exit(1)


def ingest_pdf():
    _require_env("GOOGLE_API_KEY", "GOOGLE_EMBEDDING_MODEL", "DATABASE_URL",
                 "PG_VECTOR_COLLECTION_NAME", "PDF_PATH")

    pdf_path = Path(os.getenv("PDF_PATH"))
    if not pdf_path.is_absolute():
        pdf_path = ROOT / pdf_path
    if not pdf_path.exists():
        print(f"PDF não encontrado: {pdf_path}")
        sys.exit(1)

    docs = PyPDFLoader(str(pdf_path)).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=False
    )
    chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
    print(f"{len(docs)} páginas -> {len(chunks)} chunks "
          f"({CHUNK_SIZE} caracteres, overlap {CHUNK_OVERLAP})")

    embeddings = GoogleGenerativeAIEmbeddings(model=os.getenv("GOOGLE_EMBEDDING_MODEL"))

    # pre_delete_collection torna a ingestão idempotente (rodar de novo não duplica)
    PGVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=os.getenv("PG_VECTOR_COLLECTION_NAME"),
        connection=os.getenv("DATABASE_URL"),
        use_jsonb=True,
        pre_delete_collection=True,
    )
    print(f"Ingestão concluída: {len(chunks)} chunks salvos "
          f"na collection '{os.getenv('PG_VECTOR_COLLECTION_NAME')}'.")


if __name__ == "__main__":
    ingest_pdf()
