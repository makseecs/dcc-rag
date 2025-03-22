from typing import List
from app.core.models import Chat, KnowledgeBase, ChatMessage
from datetime import datetime
from app.core.config import db
from app.core.services.llm_services import call_llm
from app.core.config import settings
from bson import ObjectId
from typing import Optional


# Chat Management Services
async def create_chat(user_id: str, title: str) -> dict:
    """
    Create a new chat for a specific user.
    """
    chat_data = Chat(user_id=user_id, title=title , llm_model_name=settings.MODEL_NAME, messages=[], created_at=datetime.utcnow()).dict()
    result = await db.chats.insert_one(chat_data)
    return {"chat_id": str(result.inserted_id), "message": "Chat created successfully"}

async def delete_user_chats(user_id: str, id: str) -> dict:
    """
    Delete a chat for a specific user.
    """
    result = await db.chats.delete_one({"_id": ObjectId(id), "user_id": user_id})
    if result.deleted_count == 0:
        raise ValueError("Chat not found")
    return {"message": "Chat Deleted successfully"}


async def get_user_chats(user_id: str) -> List[dict]:
    """
    Retrieve all chats for a specific user.
    """
    chats = await db.chats.find({"user_id": user_id}).to_list(None)
    return [{"chat_id": str(chat["_id"]), "title": chat["title"], "created_at": chat["created_at"]} for chat in chats]
async def clear_chat_history(chat_id: str, user_id: str) -> List[dict]:
    """
    Retrieve all chats for a specific user.
    """
     # Find the chat and ensure it belongs to the user
    chat = await db.chats.find_one({"_id": ObjectId(chat_id), "user_id": user_id})
    if not chat:
        raise ValueError("Chat not found or you do not have permission to access it.")

    # Clear the chat history
    result = await db.chats.update_one(
        {"_id": ObjectId(chat_id)},
        {"$set": {"messages": []}}
    )

    if result.modified_count > 0:
        return {"message": "Chat history cleared successfully"}
    else:
        raise ValueError("Failed To clear chat history")

async def get_chat_history(chat_id: str, user_id: str) -> list:
    """
    Retrieve the chat history for a specific chat session.
    """
    # Fetch the chat document from the database
    chat = await db.chats.find_one({"_id": ObjectId(chat_id), "user_id": user_id})
    if not chat:
        raise ValueError("Chat not found or you do not have permission to access it.")
    chatObj = Chat(**chat)
    chat = chatObj.dict()
    # Return the messages field (chat history)
    return chat

async def add_message_to_chat(chat_id: str, role: str, content: str, user_id: str,title: Optional[str] = None, doc_id: str = None) -> dict:
    """
    Add a message to a specific chat, query the knowledge base for context, send it to the LLM,
    and save the LLM's response.
    """
    print("calling llm")
    # Fetch the chat session to get the chat history
    chat = await db.chats.find_one({"_id": ObjectId(chat_id)})
    if not chat:
        raise ValueError("Chat not found")

    # Extract chat history for context
    chat_history = chat.get("messages", [])
    
    if(doc_id):
        print("Doc Id found", doc_id)
        try:
            llm_res = await call_llm(
                prompt=content,  # Use the augmented prompt with context
                chat_id=chat_id,
                chat_history=[],
                session_id=str(chat["_id"]),
                doc_id=doc_id
            )
        except Exception as e:
            raise ValueError(f"Failed to generate LLM response: {str(e)}")
    
    else:
        # Add the user's message to the chat history
        user_message = ChatMessage(role=role, content=content, timestamp=datetime.utcnow()).dict()
        chat_history.append(user_message)

        try:
            llm_res = await call_llm(
                prompt=content,  # Use the augmented prompt with context
                chat_id=chat_id,
                chat_history=chat_history,
                session_id=str(chat["_id"])
            )
        except Exception as e:
            raise ValueError(f"Failed to generate LLM response: {str(e)}")
    llm_response = llm_res.get("formatted_response", "")
    # Handle cases where the LLM cannot answer due to lack of context
    if not llm_response.strip():
        llm_response = "I cannot find this in my knowledge base."

    # Add the LLM's response to the chat history
    assistant_message = ChatMessage(role="assistant", content=llm_response, timestamp=datetime.utcnow()).dict()
    chat_history.append(assistant_message)

    # Dynamically construct the update payload
    update_payload = {
        "$set": {
            "messages": chat_history  # Always include the messages field
        }
    }

    # Add the title field only if it exists
    if title:
        update_payload["$set"]["title"] = title
        
    # Update the chat in the database with the new messages
    result = await db.chats.update_one(
        {"_id": ObjectId(chat_id)},
        update_payload
    )

    if result.modified_count == 0:
        raise ValueError("Failed to update chat messages")

    return {"message": "Message added successfully", 
            "response": llm_response ,
            "language": llm_res.get("language","en"), 
            "context": llm_res.get("context",{}),
            "total_tokens": llm_res.get("total_tokens",0),
            }


# Knowledge Base Management Services
async def create_knowledge_base(user_id: str, name: str, content: str) -> dict:
    """
    Create a new knowledge base entry for a specific user.
    """
    kb_data = KnowledgeBase(user_id=user_id, name=name, content=content, created_at=datetime.utcnow()).dict()
    result = await db.knowledge_bases.insert_one(kb_data)
    return {"kb_id": str(result.inserted_id), "message": "Knowledge base created successfully"}


async def get_user_knowledge_bases(user_id: str) -> List[dict]:
    """
    Retrieve all knowledge bases for a specific user.
    """
    kbs = await db.knowledge_bases.find({"user_id": user_id}).to_list(None)
    return [{"kb_id": str(kb["_id"]), "name": kb["name"], "created_at": kb["created_at"]} for kb in kbs]