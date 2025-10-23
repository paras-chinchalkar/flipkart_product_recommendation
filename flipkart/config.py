import os
from dotenv import load_dotenv
load_dotenv()


class Config:
    # Read both variants of the environment variable name to be compatible with
    # different libraries and previous code versions.
    ASTRADB_API_ENDPOINT = os.getenv("ASTRADB_API_ENDPOINT") or os.getenv("ASTRA_API_ENDPOINT") or os.getenv("ASTRA_DB_API_ENDPOINT")
    # Keep legacy name available too for third-party libs that expect ASTRA_DB_API_ENDPOINT
    ASTRA_DB_API_ENDPOINT = os.getenv("ASTRA_DB_API_ENDPOINT") or os.getenv("ASTRADB_API_ENDPOINT") or os.getenv("ASTRA_API_ENDPOINT")
    ASTRA_DB_APPLICATION_TOKEN=os.getenv("ASTRA_DB_APPLICATION_TOKEN")
    ASTRA_DB_KEYSPACE=os.getenv("ASTRA_DB_KEYSPACE")
    GROQ_API_KEY=os.getenv("GROQ_API_KEY")
    HF_TOKEN=os.getenv("HF_TOKEN")
    HUGGINGFACEHUB_TOKEN=os.getenv("HUGGINGFACEHUB_TOKEN")
    EMBEDDING_MODEL="BAAI/bge-base-en-v1.5"
    RAG_MODEL="llama-3.1-8b-instant"
    

