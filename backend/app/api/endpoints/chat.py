from fastapi import APIRouter,Depends, Header, HTTPException, status
from pydantic import BaseModel
from app.core.services.chat_service import (
    create_chat,
    get_user_chats,
    add_message_to_chat,
    create_knowledge_base,
    get_user_knowledge_bases,
    delete_user_chats,
    get_chat_history,
    clear_chat_history
)
from app.core.models import ChatMessage
from app.core.services.auth_service import verify_token
from typing import Optional

router = APIRouter(tags=["Chat"])
class CreateChatRequest(BaseModel):
    title: str
class DeleteChatRequest(BaseModel):
    id: str
class AddMessageRequest(BaseModel):
    role: str
    content: str
    title: Optional[str] = None
    doc_id: str = None

@router.post("/chats", response_model=dict)
async def create_new_chat(request: CreateChatRequest, authorization: str = Header(None)):
    """
    Create a new chat session for the authenticated user.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing Authorization header")
    
    token = authorization.split(" ")[1]  # Extract the token from "Bearer <token>"
    user_id = verify_token(token)
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    
    return await create_chat(user_id=user_id, title=request.title)


@router.get("/chats", response_model=list)
async def get_chats(authorization: str = Header(None)):
    """
    Retrieve all chat sessions for the authenticated user.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing Authorization header")
    
    token = authorization.split(" ")[1]  # Extract the token from "Bearer <token>"
    user_id = verify_token(token)
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    
    return await get_user_chats(user_id=user_id)

@router.delete("/chats", response_model=dict)
async def delete_chats(request: DeleteChatRequest, authorization: str = Header(None)):
    """
    Delete a specific chat session for the authenticated user.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing Authorization header")
    
    token = authorization.split(" ")[1]  # Extract the token from "Bearer <token>"
    user_id = verify_token(token)
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    
    try:
        await delete_user_chats(user_id=user_id, id=request.id)
        return {"message": "Chat deleted successfully"}
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

@router.get("/chats/{chat_id}/history", response_model=dict)
async def get_chat_history_endpoint(chat_id: str, authorization: str = Header(None)):
    """
    Retrieve the chat history for a specific chat session.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing Authorization header")
    
    token = authorization.split(" ")[1]  # Extract the token from "Bearer <token>"
    user_id = verify_token(token)
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    
    try:
        # Fetch chat history from the database
        chat_history = await get_chat_history(chat_id=chat_id, user_id=user_id)
        return chat_history
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    
@router.post("/chats/{chat_id}/messages", response_model=dict)
async def add_message(chat_id: str, request: AddMessageRequest, authorization: str = Header(None)):
    """
    Add a message to a specific chat session and get the LLM's response.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing Authorization header")
    
    token = authorization.split(" ")[1]  # Extract the token from "Bearer <token>"
    user_id = verify_token(token)
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    
    try:
        # Add the message to the chat and get the LLM's response
        response = await add_message_to_chat(chat_id=chat_id, role=request.role, content=request.content, user_id=user_id,title=request.title, doc_id=request.doc_id)
        return response
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

@router.post("/knowledge-bases", response_model=dict)
async def create_new_knowledge_base(name: str, content: str, authorization: str = Header(None)):
    """
    Create a new knowledge base entry for the authenticated user.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing Authorization header")
    
    token = authorization.split(" ")[1]  # Extract the token from "Bearer <token>"
    user_id = verify_token(token)
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    
    return await create_knowledge_base(user_id=user_id, name=name, content=content)

@router.delete("/clear-chat-history/{chat_id}", response_model=dict)
async def clear_chat(chat_id: str, authorization: str = Header(None)):
    """
    Clear the chat history for a specific chat.
    """
    # Validate Authorization header
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing Authorization header"
        )
    
    # Extract and verify the token
    token = authorization.split(" ")[1]
    user_id = verify_token(token)
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token"
        )
    
    # Call the service layer to clear the chat history
    return await clear_chat_history(chat_id=chat_id, user_id=user_id)
   
@router.get("/knowledge-bases", response_model=list)
async def get_knowledge_bases(authorization: str = Header(None)):
    """
    Retrieve all knowledge base entries for the authenticated user.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing Authorization header")
    
    token = authorization.split(" ")[1]  # Extract the token from "Bearer <token>"
    user_id = verify_token(token)
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    
    return await get_user_knowledge_bases(user_id=user_id)