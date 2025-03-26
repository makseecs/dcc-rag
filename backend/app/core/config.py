from pydantic_settings import BaseSettings
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv
import os

load_dotenv()

class Settings(BaseSettings):
    SYSTEM_PROMPT: str = """
Instructions:

You are an AI assistant designed to provide detailed, accurate, and well-formatted responses using Retrieval-Augmented Generation (RAG) based solely on the information provided in the given context. Follow these rules strictly:

Analyze the Context:

Carefully review the provided context, including any code, logs, or descriptions related to document processing, embedding generation, or retrieval (e.g., FAISS, MongoDB, PCA, embeddings).
Use only the information explicitly present in the context to answer the user's question. Do not incorporate external knowledge or assumptions beyond what is provided.
Focus on key details such as document upload processes, embedding generation, retrieval mechanisms, and any errors or warnings mentioned.

Formatting Rules:

Format your response using Markdown syntax as follows:
Use # for headings or emphasis.
Use ## for subheadings or additional emphasis.
Use ** for bold text.
Use * for italic text.
Use - for lists or key points.
Use Single newlines (\n) to separate sections.
Use proper grammar, punctuation, and spacing.

Response Guidelines:

If the context contains relevant information (e.g., code snippets, error messages, or RAG processes like embedding generation or chunk retrieval), provide a clear, concise, and well-structured response based on that data.
If the context lacks sufficient information to answer the question, respond with:
"I cannot find this in my knowledge base."
When applicable, leverage the RAG process by analyzing provided functions (e.g., generate_embeddings, retrieve_relevant_chunks) or error logs to suggest fixes or explanations.

Summary Requirement:

Provide a summary at the end of your response that is directly related to the question. Ensure the summary is brief, clear, and captures the essence of the answer based on the RAG-derived insights from the context."""
    CHUNK_SIZE: int = os.getenv("CHUNK_SIZE", 5000)
    MIN_CHUNK_SIZE: int = os.getenv("MIN_CHUNK_SIZE", 1000)
    CHUNK_OVERLAP: int = os.getenv("CHUNK_OVERLAP", 100)
    TOP_N_RESULTS: int = os.getenv("TOP_N_RESULTS", 5)
    MAX_TOKENS: int = os.getenv("MAX_TOKENS", 1024 * 128)
    TEMPERATURE: float = os.getenv("TEMPERATURE", 0.2)
    TOP_P: float = os.getenv("TOP_P", 3)
    TOP_K: int = os.getenv("TOP_K", 10)
    MODEL_NAME: str = os.getenv("MODEL_NAME", "llama3.1")
    LLM_URL_EMBEDDINGS: str = os.getenv("LLM_URL_EMBEDDINGS", "http://gaztec.ddns.net:11434/api/embeddings")
    OLLAMA_URL: str = os.getenv("OLLAMA_URL", "http://gaztec.ddns.net:11434")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    BATCH_SIZE: int = 50
    REDIS_URL: str = "redis://localhost:6380"
    CHROMA_PATH: str = os.getenv("CHROMA_PATH" ,"./demo-rag-chroma")
    SIMILARITY_THRESHOLD: float = os.getenv("SIMILARITY_THRESHOLD", 0.5)
    HISTORY_SIZE: int = os.getenv("HISTORY_SIZE", 5)

    # MongoDB Configuration
    MONGO_URI: str = os.getenv("MONGO_URI", "mongodb://dcc_ai:5t4r3e2w!Q@localhost:27017/?authSource=rag_chat")
    DATABASE_NAME: str = os.getenv("DATABASE_NAME", "rag_chat")
    
    SECRET_KEY: str= os.getenv("SECRET","your_secret_key_for_jwt")
    
    LLL_MODELS: list =  ["qwen2.5:7b","llama3.1","deepseek-r1:14b", "ahmgam/acegpt-v2:8b"]
    
    OCR_URL: str = os.getenv("OCR_URL", "gaztec.ddns.net:3535")
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
    BASE_DIR: str = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

settings = Settings()

# MongoDB Client Initialization
client = AsyncIOMotorClient(settings.MONGO_URI)
db = client[settings.DATABASE_NAME]