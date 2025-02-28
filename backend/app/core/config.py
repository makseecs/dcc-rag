from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    CHUNK_SIZE: int = 400
    CHUNK_OVERLAP: int = 100
    MODEL_NAME: str = "llama3.1"
    EMBEDDING_MODEL: str = "nomic-embed-text:latest"
    BATCH_SIZE: int = 50
    REDIS_URL: str = "redis://localhost:6380"
    CHROMA_PATH: str = "./demo-rag-chroma"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

settings = Settings()