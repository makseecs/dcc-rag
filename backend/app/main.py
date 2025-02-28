from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.endpoints import chat, documents, settings  # Ensure settings is imported
from app.core.config import settings as config
from datetime import datetime

app = FastAPI(title="RAG Chat Backend")

print("Loading routers:", chat, documents, settings)  # Debug print
print("Settings router:", settings.router if hasattr(settings, 'router') else "No router attribute")  # Debug settings router

# CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routers
app.include_router(chat.router, prefix="/api/chat", tags=["chat"])
app.include_router(documents.router, prefix="/api/documents", tags=["documents"])
app.include_router(settings.router, prefix="/api/settings", tags=["settings"])  # Ensure this line exists

@app.get("/health")
def health_check():
    return {"status": "healthy"}