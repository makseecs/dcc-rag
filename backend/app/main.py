from fastapi import FastAPI, Header, status, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from app.api.endpoints import chat, documents, settings, auth, knowledge_base # Import the auth router
from app.core.services.auth_service import verify_token
from app.core.config import settings as config
from app.core.config import db
from datetime import datetime
from bson import ObjectId

class SelectLlmRequest(BaseModel):
    chat_id: str
    llm_model: str
    
app = FastAPI(title="RAG Chat Backend")

# CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://gaztec.ddns.net3000",
        "http://gaztec.ddns.net:57330",
        "http://192.168.1.41:3000",
        "http://192.168.1.149:3000",
        "http://localhost:3001",
        "http://gaztec.ddns.net:3000",
        "http://gaztec.ddns.net:3001",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routers
app.include_router(chat.router, prefix="/api/chat", tags=["chat"])
app.include_router(documents.router, prefix="/api/documents", tags=["documents"])
app.include_router(settings.router, prefix="/api/settings", tags=["settings"])
app.include_router(auth.router, prefix="/api/auth", tags=["auth"]) 
app.include_router(knowledge_base.router, prefix="/api/knowledge_base", tags=["knowledge_base"]) 

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/api/save-llm-model")
async def select_llm_model(request: SelectLlmRequest, authorization: str = Header(None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing Authorization header")
    
    token = authorization.split(" ")[1]  
    user_id = verify_token(token)
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
   
    result = await db.chats.update_one(
        {"_id": ObjectId(request.chat_id)},
        {"$set": {"llm_model_name": request.llm_model, "updated_at": datetime.utcnow()}}
    )
    
    return {"message": "LLM model saved successfully"}
   
@app.get("/api/fetch-llm-models")
def fetch_llm_models(authorization: str = Header(None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing Authorization header")
    
    token = authorization.split(" ")[1]  
    user_id = verify_token(token)
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    
    return {
        "models": config.LLL_MODELS,
    }