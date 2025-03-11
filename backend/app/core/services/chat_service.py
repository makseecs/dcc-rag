from typing import List
from app.core.models import Chat, KnowledgeBase, ChatMessage
from datetime import datetime
from app.core.config import db
from app.core.services.llm_services import call_llm, query_collection
from app.core.config import settings
from bson import ObjectId


# Chat Management Services
async def create_chat(user_id: str, title: str) -> dict:
    """
    Create a new chat for a specific user.
    """
    chat_data = Chat(user_id=user_id, title=title, llm_model_name=settings.MODEL_NAME, messages=[], created_at=datetime.utcnow()).dict()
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

async def add_message_to_chat(chat_id: str, role: str, content: str, user_id: str) -> dict:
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

    # Add the user's message to the chat history
    user_message = ChatMessage(role=role, content=content, timestamp=datetime.utcnow()).dict()
    chat_history.append(user_message)

    # Query the knowledge base for relevant context
    collection_name = f"chat_{chat_id}"  # Collection name tied to the chat
    print("calling llm for embedding")
    try:
        query_results = await query_collection(prompt=content, collection_name=collection_name, user_id=user_id)
        relevant_chunks = query_results.get("results", [])  # Safely extract the results
    except Exception as e:
        print(f"Error querying knowledge base: {str(e)}")
    relevant_chunks = []

    # Format the retrieved context into a single string
    context = "\n".join(relevant_chunks) if relevant_chunks else None

    # Prepare the prompt for the LLM
    if context:
        augmented_prompt = f"Context: {context}\n\nQuestion: {content}"
    else:
        augmented_prompt = content  # Fallback to just the user's question if no context is found

    # Send the message to the LLM and get the response

    print("embeddings fetched: ",context)
    try:
        llm_res = await call_llm(
            prompt=augmented_prompt,  # Use the augmented prompt with context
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

    # Update the chat in the database with the new messages
    result = await db.chats.update_one(
        {"_id": ObjectId(chat_id)},
        {"$set": {"messages": chat_history}}
    )

    if result.modified_count == 0:
        raise ValueError("Failed to update chat messages")

    return {"message": "Message added successfully", "response": llm_response ,"language": llm_res.get("language","en")}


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