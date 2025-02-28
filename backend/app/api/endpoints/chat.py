from fastapi import APIRouter, HTTPException, Body
from starlette.responses import JSONResponse
from datetime import datetime
from typing import List
from app.core.models import ChatMessage, ChatSession
from app.core.services import create_chat_session, call_llm, query_semantic_cache, query_collection, re_rank_cross_encoders, sessions

router = APIRouter()

@router.post("/sessions", response_model=ChatSession)
def create_session(name: str = Body(..., embed=True)):
    try:
        return create_chat_session(name)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/sessions", response_model=List[ChatSession])
def get_sessions():
    return list(sessions.values())

@router.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    del sessions[session_id]
    return {"message": "Session deleted"}

@router.post("/sessions/{session_id}/clear")
def clear_history(session_id: str):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    sessions[session_id].messages = []
    sessions[session_id].last_updated = datetime.now()
    return {"message": "History cleared"}

@router.post("/sessions/{session_id}/message")
async def send_message(session_id: str, prompt: str = Body(..., embed=True)):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    session = sessions[session_id]
    
    cached_results = query_semantic_cache(prompt)
    if cached_results:
        answer = cached_results[0][0].metadata["answer"]
        session.messages.extend([ChatMessage(role="user", content=prompt, timestamp=datetime.now()), ChatMessage(role="assistant", content=answer, timestamp=datetime.now())])
        return JSONResponse(content={"answer": answer})
    
    # Query collections for context
    chat_results = query_collection(prompt, f"chat_{session_id}")
    shared_results = query_collection(prompt, "shared_knowledge")
    all_docs = list(set(chat_results.get("documents")[0] + shared_results.get("documents")[0]))
    
    if not all_docs:
        answer = "No results found."
        session.messages.extend([ChatMessage(role="user", content=prompt, timestamp=datetime.now()), ChatMessage(role="assistant", content=answer, timestamp=datetime.now())])
        return JSONResponse(content={"answer": answer})
    
    # Get relevant text for context
    relevant_text, _ = re_rank_cross_encoders(prompt, all_docs)
    
    # Get the full LLM response (non-streaming)
    answer = await call_llm(relevant_text, prompt, session.messages, session_id)
    
    # Update session after receiving full response
    session.last_updated = datetime.now()
    
    return JSONResponse(content={"answer": answer})