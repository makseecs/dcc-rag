from pydantic import BaseModel
from datetime import datetime
from typing import List, Optional


class ChatMessage(BaseModel):
    role: str
    content: str
    timestamp: datetime


class ChatSession(BaseModel):
    session_id: str
    name: str
    messages: List[ChatMessage] = []  # Default to empty list if not provided
    created_at: datetime
    last_updated: datetime

    class Config:
        # Allow arbitrary types for compatibility with datetime
        arbitrary_types_allowed = True


class SettingsUpdate(BaseModel):
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    llm_model_name: Optional[str] = None  # Renamed from model_name
    embedding_model: Optional[str] = None
    batch_size: Optional[int] = None


class DocumentUpload(BaseModel):
    option: str  # "Primary (Chat-Specific)", "Cache (Shared)", "Shared Knowledge"


# New Models for User Management
class User(BaseModel):
    username: str
    email: str
    password_hash: str
    created_at: datetime = datetime.utcnow()

class UserChatSettings(BaseModel):
    user_id: str
    settings: SettingsUpdate
    created_at: datetime = datetime.utcnow()
    updated_at: datetime = datetime.utcnow()

class Chat(BaseModel):
    user_id: str
    title: str
    messages: List[ChatMessage] = []
    created_at: datetime = datetime.utcnow()
    updated_at: datetime = datetime.utcnow()
    llm_model_name: Optional[str] = None


class KnowledgeBase(BaseModel):
    user_id: str
    chat_id: Optional[str] = None  
    name: str
    content: str
    file_name: str
    embedding_modal: str
    file_path: Optional[str] = None
    created_at: datetime = datetime.utcnow()
    deactivated: bool = False