# app/core/services/knowledge_base_service.py

from typing import List
from app.core.models import KnowledgeBase
from app.core.config import db
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from bson import ObjectId
from datetime import datetime
import tempfile

async def upload_document(user_id: str, file_name: str, file_content: bytes, chat_id: str) -> dict:
    """
    Process and store the uploaded document as a knowledge base.
    """
    # Create a temporary file to store the uploaded content
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_name.split('.')[-1]}") as temp_file:
        temp_file.write(file_content)
        temp_file_path = temp_file.name

    try:
        # Extract text from the document based on file type
        if file_name.endswith(".pdf"):
            loader = PyMuPDFLoader(temp_file_path)
        elif file_name.endswith(".txt"):
            loader = TextLoader(temp_file_path)
        else:
            raise ValueError("Unsupported file format. Only PDF and TXT files are allowed.")
        
        # Load and split the document
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(documents)
        extracted_text = "\n".join([split.page_content for split in splits])
        
        # Save the knowledge base to the database
        kb_data = KnowledgeBase(
            user_id=user_id,
            chat_id=chat_id,  # Associate the knowledge base with the chat
            name=file_name,
            content=extracted_text,
            file_name=file_name,
            created_at=datetime.now(),
            shared_with_chats=[chat_id]  # Automatically share with the associated chat
        ).dict()
        result = await db.knowledge_bases.insert_one(kb_data)
        return {"kb_id": str(result.inserted_id)}
    
    finally:
        # Clean up the temporary file
        import os
        if os.path.exists(temp_file_path):
            os.unlink(temp_file_path)

async def get_user_knowledge_bases(user_id: str) -> list:
    """
    Retrieve all knowledge bases for a specific user.
    """
    kbs = await db.knowledge_bases.find({"user_id": user_id}).to_list(None)
    return [
        {
            "kb_id": str(kb["_id"]),
            "name": kb["name"],
            "file_name": kb["file_name"],
            "created_at": kb["created_at"],
            "shared_with_chats": kb.get("shared_with_chats", [])
        }
        for kb in kbs
    ]

async def share_knowledge_base_with_chat(user_id: str, kb_id: str, chat_id: str):
    """
    Share a knowledge base with a specific chat.
    """
    kb = await db.knowledge_bases.find_one({"_id": ObjectId(kb_id), "user_id": user_id})
    if not kb:
        raise ValueError("Knowledge base not found or you do not have permission to access it.")
    
    # Add the chat ID to the shared_with_chats list
    await db.knowledge_bases.update_one(
        {"_id": ObjectId(kb_id)},
        {"$addToSet": {"shared_with_chats": chat_id}}
    )

async def remove_knowledge_base_from_chat(user_id: str, kb_id: str, chat_id: str):
    """
    Remove a knowledge base from a specific chat.
    """
    kb = await db.knowledge_bases.find_one({"_id": ObjectId(kb_id), "chat_id": chat_id})
    if not kb:
        raise ValueError("Knowledge base not found or you do not have permission to access it.")
    
    # Remove the chat ID from the shared_with_chats list
    await db.knowledge_bases.delete_one(
        {"_id": ObjectId(kb_id)}
    )