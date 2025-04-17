# app/api/endpoints/knowledge_base.py


from typing import List
from app.core.config import settings
from app.core.services.document_processor import DocumentProcessor
from pydantic import BaseModel

from fastapi import APIRouter, Body, File, UploadFile, HTTPException, status, Header, Form, Query, BackgroundTasks
from app.core.config import db
from mammoth import convert_to_html
import io
from pathlib import Path
import logging
import tempfile
import json
import aiofiles
import os

from bson import ObjectId

from app.core.services.knowledge_base_service import (
    calculate_embeddings,
    cleanup_temp_dir,
    insert_quran_verses,
    process_quran_array,
    remove_uploaded_document,
    search_quran_verses,
    upload_document,
    get_user_knowledge_bases,
    toggle_knowledge_base,
    preview_document,
)
from app.core.services.auth_service import verify_token
from fastapi.responses import FileResponse, HTMLResponse

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG)

router = APIRouter(tags=["Knowledge Base"])


class ToggleDeactivateRequest(BaseModel):
    kb_id: str
    deactivate: bool
     
@router.post("/knowledge-bases/upload", response_model=dict)
async def upload_document_endpoint(
    file: UploadFile = File(...),
    chat_id: str = Form(...),
    file_type: str = Form(...),
    language: str = Form(...),
    authorization: str = Header(None),
):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing Authorization header")
    
    token = authorization.split(" ")[1]
    user_id = verify_token(token)
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    
    try:
        file_content = await file.read()
        kb_data = await upload_document(
            user_id=user_id,
            file_name=file.filename,
            file_content=file_content,
            file_type=file_type,
            language=language,
            chat_id=chat_id,
            embedding_model_name=settings.EMBEDDING_MODEL, 
        )
        return {"message": "Document uploaded successfully", "kb_id": kb_data["kb_id"]}
    except Exception as e:
        logger.error(f"Endpoint error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))
    
    
@router.get("/knowledge-bases", response_model=list)
async def get_user_knowledge_bases_endpoint(authorization: str = Header(None)):
    """
    Retrieve all knowledge bases for the authenticated user.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing Authorization header")
    
    token = authorization.split(" ")[1]
    user_id = verify_token(token)
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    
    try:
        kbs = await get_user_knowledge_bases(user_id=user_id)
        return kbs
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@router.delete("/knowledge-bases/deactivate", response_model=dict)
async def share_knowledge_base_endpoint(
    request: ToggleDeactivateRequest,
    authorization: str = Header(None)
):
    """
    Share a knowledge base with a specific chat.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing Authorization header")
    
    token = authorization.split(" ")[1]
    user_id = verify_token(token)
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    
    try:
        await toggle_knowledge_base(user_id=user_id, kb_id=request.kb_id, deactivate=request.deactivate)
        return {"message": "Knowledge base shared successfully"}
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))

@router.get("/knowledge-bases/chat/{chat_id}", response_model=List[dict])
async def get_documents_for_chat(chat_id: str, authorization: str = Header(None)):
    """
    Retrieve all documents uploaded by the user for a specific chat.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing Authorization header")
    
    token = authorization.split(" ")[1]
    user_id = verify_token(token)
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    
    # Query the database for documents linked to the chat
    documents = await db.knowledge_bases.find(
        {"user_id": user_id, "chat_id": chat_id}
    ).to_list(None)
    
    return [
        {
            "kb_id": str(doc["_id"]),
            "name": doc["name"],
            "file_name": doc["file_name"],
             "file_path": doc["file_path"],
            "created_at": doc["created_at"],
            "deactivated": doc.get("deactivated", False)
        }
        for doc in documents
    ]

@router.post("/knowledge-bases/remove-from-chat")
async def remove_kb_from_chat_endpoint(
    user_id: str = Query(..., description="The ID of the user"),
    kb_id: str = Query(..., description="The ID of the knowledge base"),
    chat_id: str = Query(..., description="The ID of the chat")
):
    try:
        await remove_uploaded_document( kb_id, chat_id, user_id)
        return {"message": "Knowledge base removed from chat successfully."}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/knowledge-bases/{kb_id}/preview")
async def preview_document_endpoint(
    kb_id: str,
    authorization: str = Header(None)
):
    """
    Preview a document from the knowledge base.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing Authorization header")
    
    token = authorization.split(" ")[1]
    user_id = verify_token(token)
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    
    kb_collection = db["knowledge_bases"]
    kb_query = {"_id": ObjectId(kb_id)}
    kb_doc = await kb_collection.find_one(kb_query)
    
    if not kb_doc:
            logger.error(f"Knowledge base with ID {kb_id} not found for user_id {user_id}")
            return {"status": "error", "message": "Knowledge base not found or access denied"}
        
    processor = DocumentProcessor(chat_id=kb_doc.get("chat_id"),user_id=user_id)
    
    try:
        file_path = await preview_document(user_id, kb_id)
        file_extension = Path(file_path).suffix.lower()
        print(f"File path: {file_path}")

        if file_extension in ['.doc', '.docx']:
            html_content = await processor.convert_to_html(file_path)  # Add 'await' here
            styled_html = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <style>
                    body {{ 
                        font-family: Arial, sans-serif;
                        line-height: 1.6;
                        margin: 20px;
                        max-width: 800px;
                        margin: 0 auto;
                    }}
                </style>
            </head>
            <body>
                {html_content}
            </body>
            </html>
            """
            return HTMLResponse(content=styled_html)
        
        return FileResponse(file_path)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class QuranSurahRequestBody(BaseModel):
    index: str
    name: str
    verse: dict
    count: int

@router.post("/knowledge-bases/convert-surah")
async def extract_ayats_from_surah(
    request_body: QuranSurahRequestBody = Body(...),  # Expecting JSON body
):
    """
    Extract ayats from a given Surah text received in the request body.
    """
    return await insert_quran_verses(request_body)

class QuranVerseRequestBody(BaseModel):
    text: str
    
@router.post("/knowledge-bases/search-ayat", response_model=dict)
async def search_ayat_endpoint(
    request_body: QuranVerseRequestBody = Body(...),  # Expecting JSON body
):
    """
    Search for ayats based on a given query.
    """
    try:
        results = await search_quran_verses(request_body.text)
        if not results:
            return {"message": "No results found."}
        return {"results": results}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
class TextRequest(BaseModel):
    text: str
@router.post("/quran/search")
async def quran_search_endpoint(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    model_name: str = "llama3.1",
    top_k: int = 5,
):
    """
    Endpoint to upload a Quran verse JSON file, process it with search_quran_verses, and return the results as a JSON file.
    
    Args:
        background_tasks (BackgroundTasks): FastAPI background tasks for cleanup.
        file (UploadFile): Uploaded JSON file containing the Quran verse array.
        model_name (str): Model name for embeddings (default: "llama3.1").
        top_k (int): Number of top results to retrieve from search_quran_verses.
        db (AsyncIOMotorDatabase): MongoDB database instance.
    
    Returns:
        FileResponse: The generated search results JSON file.
    """
    # Validate file type
    if not file.filename.endswith('.json'):
        raise HTTPException(status_code=400, detail="File must be a JSON file")
    
    # Create a temporary directory
    temp_dir = tempfile.mkdtemp()
    input_path = os.path.join(temp_dir, "input.json")
    output_path = os.path.join(temp_dir, "search_results.json")
    
    try:
        # Save uploaded file to temporary input file
        async with aiofiles.open(input_path, 'wb') as f:
            content = await file.read()
            await f.write(content)
        
        # Validate JSON content
        async with aiofiles.open(input_path, 'r', encoding='utf-8') as f:
            try:
                json.loads(await f.read())
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="Invalid JSON file")
        
        # Process the Quran array
        await process_quran_array(
            input_file=input_path,
            output_file=output_path,
            model_name=model_name,
            top_k=top_k
        )
        
        # Verify output file exists
        if not os.path.exists(output_path):
            logger.error(f"Output file {output_path} does not exist after processing")
            raise HTTPException(status_code=500, detail="Failed to generate output file")
        
        logger.debug(f"Output file {output_path} exists, size: {os.path.getsize(output_path)} bytes")
        
        # Schedule cleanup as a background task
        background_tasks.add_task(cleanup_temp_dir, temp_dir)
        
        # Return the output file as a downloadable response
        return FileResponse(
            path=output_path,
            filename="search_results.json",
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=search_results.json"}
        )
    
    except Exception as e:
        logger.error(f"Error processing request: {str(e)}")
        # Clean up immediately on error
        cleanup_temp_dir(temp_dir)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")
                   
@router.post("/knowledge-bases/camelize-text")
async def camelize_text_endpoint(
    request_body: TextRequest = Body(...),  # Expecting JSON body with "text" field
    # authorization: str = Header(None)      # Authorization header remains the same
):
    """
    Camelize a given text received in the request body.
    """
    # Preprocess the Arabic text
    processor = DocumentProcessor('cahtd', 'user_id')

    print(f"Received text: {request_body.text}")
    camelized_text = processor.preprocess_arabic_text(request_body.text)
    
    # Return the camelized text
    return {"camelized_text": camelized_text}
class EmbeddingRequest(BaseModel):
    text1: str
    text2: str
    
@router.post("/check-embeddings")
async def check_embeddings_endpoint(
    request_body: EmbeddingRequest = Body(...),  # Expecting JSON body with "text" field
):
    """
    Check the embeddings for a given text received in the request body.
    """
    
    print(f"Received text: {request_body.text1, request_body.text2}")
    embeddings = await calculate_embeddings(request_body.text1, request_body.text2)
    
    # Return the embeddings
    return {"embeddings": embeddings}