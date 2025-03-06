from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.endpoints import chat, documents, settings, auth, knowledge_base # Import the auth router
from app.core.config import settings as config
from datetime import datetime

app = FastAPI(title="RAG Chat Backend")

# CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://192.168.1.149:3000",
        "http://localhost:3001",
        "http://192.168.1.149:3001",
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