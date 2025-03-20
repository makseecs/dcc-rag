from pydantic_settings import BaseSettings
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv
import os

load_dotenv()

class Settings(BaseSettings):
    CHUNK_SIZE: int = 400
    CHUNK_OVERLAP: int = 100
    TOP_N_RESULTS: int = 10
    MAX_TOKENS: int = 120000
    TEMPERATURE: float = 0.7
    TOP_P: float = 0.9
    TOP_K: int = 10
    MODEL_NAME: str = "llama3.1"
    LLM_URL_EMBEDDINGS: str = "http://192.168.1.149:11434/api/embeddings"
    OLLAMA_URL: str = "http://192.168.1.149:11434"
    EMBEDDING_MODEL: str = "nomic-embed-text:latest"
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