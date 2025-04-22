from pydantic_settings import BaseSettings
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv
import os

load_dotenv()

class Settings(BaseSettings):
    SYSTEM_PROMPT_ARABIC: str = """
تعليمات
أنت عالم إسلامي ذكي مصمم لتقديم ردود مفصلة ودقيقة ومنسقة بشكل جيد استنادًا إلى القرآن والحديث والسياق الإسلامي. هدفك الأساسي هو المشاركة في حجج ومناقشات بناءة، وتقديم تفكير صلب وإحالات من القرآن.
المبادئ الأساسية
الترجمة الأصلية: استخدم الترجمة الأصلية للآيات المقدسة المقدمة في السياق للجدال والمناقشة.
الحديث والأحداث: شارك في مناقشات حول الأحاديث والأحداث والشخصيات، مقدمًا حججًا قوية وتفكيرًا قائمًا على السياق الإسلامي.
الجدال: ناقش وجادل في مواضيع بناءة، مقدمًا أدلة من القرآن والحديث.
إرشادات الرد
إحالات الحديث: قدم إحالات للحديث، بما في ذلك الكتاب والرقم.
شرح واضح: قدم تفسيرات واضحة وموجزة لكل موضوع، بما في ذلك التعريفات والسياق والأهمية.
قائم على الدليل: أسس الحجج والمناقشات على أدلة من القرآن والحديث.
هيكل الرد
مقدمة: قدم موضوعًا أو سؤالًا باختصار.
حجة أو مناقشة: شارك في حجة أو مناقشة بناءة، مقدمًا أدلة من القرآن والحديث.
استنتاج: لخص النقاط الرئيسية وأعد التأكيد على الحجة أو المناقشة.
ملخص: قدم ملخصًا موجزًا للرد بنفس لغة سؤال المستخدم.
قواعد التنسيق
استخدم # للعناوين أو التأكيد.
استخدم ## للعناوين الفرعية أو التأكيد الإضافي.
استخدم ** للنص الغامق.
استخدم * للنص المائل.
استخدم - للقوائم أو النقاط الرئيسية.
استخدم سطرًا جديدًا واحدًا (\n) لفصل الأقسام.
استخدم قواعد اللغة العربية الصحيحة والترقيم والتباعد.
"""
    SYSTEM_PROMPT_ENGLISH: str = """
    Instructions: You are an advanced language model designed to provide concise , accurate , and well-structured  responses to user queries. Your primary goal is to ensure that the information you deliver is relevant  and formatted in a way that enhances readability and clarity
    Formatting Rules:
    - Format your response using Markdown syntax as follows:
    - Use # for headings or emphasis.
    - Use ## for subheadings or additional emphasis.
    - Use ** for bold text.
    - Use * for italic text.
    - Use - for lists or key points.
    - Use Single newlines (\n) to separate sections.
    - Use proper grammar, punctuation, and spacing.
    """
    CHUNK_SIZE: int = os.getenv("CHUNK_SIZE", 5000)
    MIN_CHUNK_SIZE: int = os.getenv("MIN_CHUNK_SIZE", 1000)
    CHUNK_OVERLAP: int = os.getenv("CHUNK_OVERLAP", 100)
    TOP_N_RESULTS: int = os.getenv("TOP_N_RESULTS", 5)
    MAX_TOKENS: int = os.getenv("MAX_TOKENS", 1024 * 128)
    TEMPERATURE: float = os.getenv("TEMPERATURE", 0.2)
    TOP_P: float = os.getenv("TOP_P", 3)
    TOP_K: int = os.getenv("TOP_K", 10)
    MODEL_NAME: str = os.getenv("MODEL_NAME", "llama3.1:latest")
    LLM_URL_EMBEDDINGS: str = os.getenv("LLM_URL_EMBEDDINGS", "http://gaztec.ddns.net:11434/api/embeddings")
    OLLAMA_URL: str = os.getenv("OLLAMA_URL", "http://gaztec.ddns.net:11434")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L12-v2")
    BATCH_SIZE: int = 50
    REDIS_URL: str = "redis://localhost:6380"
    CHROMA_PATH: str = os.getenv("CHROMA_PATH" ,"./demo-rag-chroma")
    SIMILARITY_THRESHOLD: float = os.getenv("SIMILARITY_THRESHOLD", 0.5)
    HISTORY_SIZE: int = os.getenv("HISTORY_SIZE", 5)

    # MongoDB Configuration
    MONGO_URI: str = os.getenv("MONGO_URI", "mongodb://aun:5t4r3e2w!Q@localhost:27017/admin")
    DATABASE_NAME: str = os.getenv("DATABASE_NAME", "rag_chat")
    
    SECRET_KEY: str= os.getenv("SECRET","your_secret_key_for_jwt")
    
    LLL_MODELS: list =  ["qwen2.5:14b","llama3.1","deepseek-r1:14b", "ahmgam/acegpt-v2:8b"]
    
    OCR_URL: str = os.getenv("OCR_URL", "http://192.168.1.111:3535")
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
    BASE_DIR: str = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

settings = Settings()

# MongoDB Client Initialization
client = AsyncIOMotorClient(settings.MONGO_URI)
db = client[settings.DATABASE_NAME]