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
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 100
    TOP_N_RESULTS: int = 10
    MAX_TOKENS: int = 120000
    TEMPERATURE: float = 0.7
    TOP_P: float = 0.9
    TOP_K: int = 5
    MODEL_NAME: str = "llama3.1"
    LLM_URL_EMBEDDINGS: str = "http://192.168.1.149:11434/api/embeddings"
    OLLAMA_URL: str = "http://192.168.1.149:11434"
    EMBEDDING_MODEL: str = "paraphrase-multilingual-MiniLM-L12-v2"
    BATCH_SIZE: int = 50
    REDIS_URL: str = "redis://localhost:6380"
    CHROMA_PATH: str = "./demo-rag-chroma"
    HISTORY_SIZE: int = 5
    TOKENS_LIMIT: int = 100000

    # MongoDB Configuration
    MONGO_URI: str = os.getenv("MONGO_URI", "mongodb://localhost:27017")
    DATABASE_NAME: str = os.getenv("DATABASE_NAME", "rag_chat")
    
    SECRET_KEY: str="your_secret_key_for_jwt"
    
    LLL_MODELS: list = ["qwen2.5:7b","llama3.1","deepseek-r1:14b", "ahmgam/acegpt-v2:8b"]
    
    OCR_URL: str = "http://192.168.1.158:3535"
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
    BASE_DIR: str = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

settings = Settings()

# MongoDB Client Initialization
client = AsyncIOMotorClient(settings.MONGO_URI)
db = client[settings.DATABASE_NAME]