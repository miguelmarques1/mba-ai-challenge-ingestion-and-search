import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector
from dotenv import load_dotenv
load_dotenv()

def get_llm(model: str | None = None, temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    verify_environments(("GOOGLE_MODEL", "GOOGLE_API_KEY"))
    
    model = model or os.getenv("GOOGLE_MODEL")

    return ChatGoogleGenerativeAI(model=model, temperature=temperature)

def get_llm_embeddings(model: str | None = None) -> GoogleGenerativeAIEmbeddings:
    verify_environments(("GOOGLE_EMBEDDING_MODEL", "GOOGLE_API_KEY"))

    model = model or os.getenv("GOOGLE_EMBEDDING_MODEL", default="gemini-embedding-001")

    embeddings = GoogleGenerativeAIEmbeddings(model=model)

    return embeddings

def get_pgvector_store() -> PGVector:
    verify_environments(("PG_VECTOR_COLLECTION_NAME", "DATABASE_URL"))

    embeddings = get_llm_embeddings()

    store = PGVector(
        embeddings=embeddings,
        collection_name=os.getenv("PG_VECTOR_COLLECTION_NAME"),
        connection=os.getenv("DATABASE_URL"),
        use_jsonb=True
    )

    return store

def verify_environments(environments):
    for k in environments:
        if not os.getenv(k):
            raise RuntimeError(f"Environment variable {k} is not set")