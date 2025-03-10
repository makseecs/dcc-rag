from fastapi import APIRouter, UploadFile, HTTPException, Form, Header, status
from app.core.services.auth_service import verify_token
from app.core.services.llm_services import create_cached_contents, process_document, add_to_vector_collection
from app.core.models import DocumentUpload

router = APIRouter()

@router.post("/upload")
async def upload_document(
    file: UploadFile = Form(...),  # Ensure file is required
    option: str = Form(..., regex="^(Primary \(Chat-Specific\)|Cache \(Shared\)|Shared Knowledge)$"),  # Validate option
    session_id: str = Form(None),  # Optional for non-chat-specific uploads
    authorization: str = Header(None)
):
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
    
    if not file.filename:
        raise HTTPException(status_code=422, detail="No file provided for upload.")
    
    content = await file.read()
    file_name = file.filename.translate(str.maketrans({"-": "_", ".": "_", " ": "_"}))
    
    if option == "Primary (Chat-Specific)" and file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="CSV is only allowed for 'Cache' option.")
    
    if option == "Primary (Chat-Specific)" and not session_id:
        raise HTTPException(status_code=422, detail="Session ID is required for Chat-Specific uploads.")
    
    try:
        if option == "Cache (Shared)":
            create_cached_contents(content)
            return {"message": "Cached contents added!"}
        else:
            splits = process_document(content, user_id)
            collection_name = f"chat_{session_id}" if option == "Primary (Chat-Specific)" else "shared_knowledge"
            add_to_vector_collection(splits, collection_name, file_name)
            return {"message": f"Data added to {'chat-specific' if option == 'Primary (Chat-Specific)' else 'shared'} knowledge base!"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")