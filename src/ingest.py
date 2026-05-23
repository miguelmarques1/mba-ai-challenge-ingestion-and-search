import os
from langchain_community.document_loaders import PyPDFLoader
from utils import verify_environments, get_pgvector_store
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
load_dotenv()

PDF_PATH = os.getenv("PDF_PATH")

def ingest_pdf():
    verify_environments(["PDF_PATH"])
    
    store = get_pgvector_store()
    
    docs = PyPDFLoader(PDF_PATH).load()

    splits = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150
    ).split_documents(docs)
    
    if not splits:
        raise SystemExit("Nenhum trecho extraído do PDF. Verifique o arquivo informado.")
    
    enriched = [
        Document(
            page_content=d.page_content,
            metadata={k: v for k, v in d.metadata.items() if v not in {"", None}}       
        )
        for d in splits
    ]
    ids = [f"doc-{i}" for i in range(len(enriched))]
    
    store.add_documents(documents=enriched, ids=ids)

if __name__ == "__main__":
    ingest_pdf()