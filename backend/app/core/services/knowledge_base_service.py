import os
import tempfile
import requests
import json
import aiofiles
import faiss
import nltk
from nltk.tokenize import sent_tokenize

from datetime import datetime
from typing import List, Dict

import numpy as np
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer
from bson import ObjectId

from app.core.models import KnowledgeBase
from app.core.config import db, settings
from app.core.services.document_processor import DocumentProcessor

nltk.download('punkt')

import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Define the path for storing FAISS index files
FAISS_INDEX_DIR = os.path.join(os.getcwd(), "faiss_indexes")
os.makedirs(FAISS_INDEX_DIR, exist_ok=True)

# Initialize MongoDB client
mongo_client = MongoClient(settings.MONGO_URI)
mongo_db = mongo_client["knowledge_base"]
mongo_collection = mongo_db["documents"]

# Initialize embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

DIMENSION = embedding_model.get_sentence_embedding_dimension()

async def generate_embeddings(texts: List[str]) -> np.ndarray:
    """Generate optimized embeddings using batch processing."""
    try:
        embeddings = embedding_model.encode(
            texts,
            batch_size=32,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True
        )
        logger.info(f"Generated embeddings for {len(texts)} texts. Shape: {embeddings.shape}")
        return embeddings
    except Exception as e:
        logger.error(f"Error generating embeddings: {str(e)}")
        raise

async def split_document_into_chunks(documents: List[Dict], max_chunk_size: int = 500, similarity_threshold: float = 0.9) -> List[Dict]:
    """Split documents using semantic chunking based on sentence similarity."""
    try:
        chunked_docs = []
        
        for doc in documents:
            sentences = sent_tokenize(doc["content"])
            current_chunk = []
            current_length = 0
            previous_embedding = None

            sentence_embeddings = await generate_embeddings(sentences)

            for i, (sentence, embedding) in enumerate(zip(sentences, sentence_embeddings)):
                sentence_length = len(sentence)
                
                if current_length + sentence_length > max_chunk_size and current_chunk:
                    chunked_docs.append({
                        "content": " ".join(current_chunk),
                        "metadata": {
                            **doc["metadata"],
                            "chunk_id": len(chunked_docs),
                            "timestamp": datetime.utcnow()
                        }
                    })
                    current_chunk = [sentence]
                    current_length = sentence_length
                    previous_embedding = embedding
                    continue

                if previous_embedding is not None:
                    similarity = np.dot(embedding, previous_embedding)
                    if similarity < similarity_threshold and current_chunk:
                        chunked_docs.append({
                            "content": " ".join(current_chunk),
                            "metadata": {
                                **doc["metadata"],
                                "chunk_id": len(chunked_docs),
                                "timestamp": datetime.utcnow()
                            }
                        })
                        current_chunk = [sentence]
                        current_length = sentence_length
                    else:
                        current_chunk.append(sentence)
                        current_length += sentence_length
                else:
                    current_chunk.append(sentence)
                    current_length += sentence_length
                
                previous_embedding = embedding

            if current_chunk:
                chunked_docs.append({
                    "content": " ".join(current_chunk),
                    "metadata": {
                        **doc["metadata"],
                        "chunk_id": len(chunked_docs),
                        "timestamp": datetime.utcnow()
                    }
                })

        logger.info(f"Split {len(documents)} documents into {len(chunked_docs)} chunks")
        return chunked_docs
    except Exception as e:
        logger.error(f"Error splitting documents: {str(e)}")
        raise

async def upload_document(user_id: str, 
                         file_name: str, 
                         file_content: bytes, 
                         chat_id: str,
                         embedding_model_name: str
                         ) -> Dict:
    """Process and store document with optimized pipeline including KnowledgeBase."""
    try:
        extracted_text = await process_file(file_name, file_content)
        server_file_path = await save_file_to_server(file_content, file_name, user_id)
        
        document = [{
            "content": extracted_text,
            "metadata": {
                "user_id": user_id,
                "file_name": file_name,
                "chat_id": chat_id,
                "created_at": datetime.utcnow()
            }
        }]

        # Split into semantic chunks
        chunks = await split_document_into_chunks(document)
        
        # Generate embeddings
        chunk_texts = [chunk["content"] for chunk in chunks]
        embeddings = await generate_embeddings(chunk_texts)

        # Store chunks in MongoDB
        collection = db[f"chat_{chat_id}"]
        documents_to_store = []
        for chunk, embedding in zip(chunks, embeddings):
            doc_id = ObjectId()
            doc = {
                "_id": doc_id,
                "text": chunk["content"],
                "embedding": embedding.tolist(),
                "metadata": {
                    **chunk["metadata"],
                    "embedding_model": "all-MiniLM-L6-v2",
                    "active": True
                }
            }
            documents_to_store.append(doc)

        chunk_result = collection.insert_many(documents_to_store)  # This might need to be awaited if using Motor
        
        # Build and store FAISS index
        await _build_faiss_index(embeddings, [str(doc["_id"]) for doc in documents_to_store], chat_id)

        # Save the knowledge base to the database
        kb_data = KnowledgeBase(
            user_id=user_id,
            chat_id=chat_id,
            name=file_name,
            content="\n".join([chunk["content"] for chunk in chunks]),
            file_name=file_name,
            file_path=server_file_path,
            created_at=datetime.now(),
            shared_with_chats=[chat_id],
            deactivated=False,
            embedding_modal=embedding_model_name or "all-MiniLM-L6-v2"
        ).dict()
        
        # Await the insert_one operation since db might be using an async driver
        result = await db.knowledge_bases.insert_one(kb_data)
        
        return {"kb_id": str(result.inserted_id)}
    except Exception as e:
        logger.error(f"Error processing document: {str(e)}")
        raise

async def _build_faiss_index(embeddings: np.ndarray, doc_ids: List[str], chat_id: str):
    """Build and save optimized FAISS index."""
    try:
        embeddings = embeddings.astype('float32')
        
        index = faiss.IndexHNSWFlat(DIMENSION, 32)
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = 64
        
        index.add(embeddings)
        
        os.makedirs("faiss_indexes", exist_ok=True)
        index_path = f"faiss_indexes/{chat_id}_hnsw.index"
        faiss.write_index(index, index_path)
        
        mapping_path = f"faiss_indexes/{chat_id}_id_mapping.json"
        async with aiofiles.open(mapping_path, 'w') as f:
            await f.write(json.dumps(doc_ids))
            
        logger.info(f"FAISS HNSW index built and saved for {chat_id}")
    except Exception as e:
        logger.error(f"Error building FAISS index: {str(e)}")
        raise

async def retrieve_relevant_chunks(prompt: str, 
                                 chat_id: str, 
                                 top_k: int = 5) -> List[str]:  # Changed return type to List[str]
    """Retrieve relevant chunks using optimized similarity search."""
    try:
        query_embedding = await generate_embeddings([prompt])
        query_embedding = query_embedding.astype('float32')

        index_path = f"faiss_indexes/{chat_id}_hnsw.index"
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index not found for chat {chat_id}")
        
        index = faiss.read_index(index_path)
        
        distances, indices = index.search(query_embedding, top_k)
        
        mapping_path = f"faiss_indexes/{chat_id}_id_mapping.json"
        async with aiofiles.open(mapping_path, 'r') as f:
            id_mapping = json.loads(await f.read())

        collection = db[f"chat_{chat_id}"]
        mongo_ids = [ObjectId(id_mapping[i]) for i in indices[0] if i < len(id_mapping)]
        relevant_docs = await collection.find({"_id": {"$in": mongo_ids}, "metadata.deactivate": True}).to_list(length=None)
        
        sorted_docs = sorted(
            relevant_docs,
            key=lambda x: distances[0][mongo_ids.index(x["_id"])]
        )
        
        logger.info(f"Retrieved {len(sorted_docs)} relevant chunks for query")
        return [doc["text"] for doc in sorted_docs]  # Return only the text field as a list of strings
    except Exception as e:
        logger.error(f"Error retrieving chunks: {str(e)}")
        raise

async def process_file(file_name: str, file_content: bytes) -> str:
    """Process different file types."""
    processor = DocumentProcessor()

    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_name.split('.')[-1]}") as temp_file:
        temp_file.write(file_content)
        temp_file_path = temp_file.name

    try:
        if file_name.lower().endswith((".png", ".jpg", ".jpeg")):
            extracted_text = await processor.process_image(file_name, file_content)
        elif file_name.endswith(".pdf"):
            extracted_text = await processor.process_pdf(file_name, file_content)
        elif file_name.endswith(".txt"):
            extracted_text = processor.process_txt(file_content)
        else:
            raise ValueError("Unsupported file format. Only PDF, TXT, PNG, JPG, and JPEG files are allowed.")

        temp_file_path = processor.save_to_temp_file(extracted_text, suffix=".md")
        return extracted_text
    finally:
        if os.path.exists(temp_file_path):
            os.unlink(temp_file_path)

async def save_file_to_server(file_content: bytes, file_name: str, user_id: str) -> str:
    """Save the uploaded file to the server's filesystem under uploads/knowledge-base folder."""
    upload_dir = os.path.join(settings.BASE_DIR, "uploads", "knowledge-base")
    os.makedirs(upload_dir, exist_ok=True)

    file_path = os.path.join(upload_dir, file_name)
    async with aiofiles.open(file_path, "wb") as f:
        await f.write(file_content)

    return file_path
                      
async def toggle_knowledge_base(user_id: str, kb_id: str, deactivate: bool = True):
    """
    Deactivate or activate a knowledge base.
    """
    kb = await db.knowledge_bases.find_one({"_id": ObjectId(kb_id), "user_id": user_id})
    if not kb:
        raise ValueError("Knowledge base not found or you do not have permission to access it.")

    # Update the 'deactivated' field
    await db.knowledge_bases.update_one(
        {"_id": ObjectId(kb_id)},
        {"$set": {"deactivated": deactivate}}
    )
    chat_id = kb["chat_id"]
    collection_name = f"chat_{chat_id}"  
    doc_name = kb["name"]
    update_collection_deactivation(collection_name, deactivate, doc_name)

    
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
            "shared_with_chats": kb.get("shared_with_chats", []),
            "deactivated": kb.get("deactivated", False)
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
    kb = await db.knowledge_bases.find_one({"_id": ObjectId(kb_id)})
    if not kb:
        raise ValueError("Knowledge base not found or you do not have permission to access it.")

    # Remove the chat ID from the shared_with_chats list
    await db.knowledge_bases.delete_one({"_id": ObjectId(kb_id)})



def update_collection_deactivation(collection_name: str, deactivated: bool, doc_name: str):
    """
    Deactivate or activate all chunks in a specific MongoDB collection by setting the 'deactivated' field.
    """
    print('Deactivating document:', doc_name)
    try:
        # Update the 'deactivated' field in the metadata for all documents in the collection
        mongo_collection.update_many(
            {'metadata.file_name': doc_name, 'metadata.chat_id': collection_name },  # Match all documents
            {"$set": {"metadata.deactivated": deactivated}}
        )

        print(f"All chunks in collection '{collection_name}' have been {'deactivated' if deactivated else 'activated'}.")

    except Exception as e:
        print(f"Error updating 'deactivated' status in collection '{collection_name}': {str(e)}")
        raise
    

async def preview_document(user_id: str, kb_id: str) -> str:
    """
    Get the file path for document preview.
    
    Args:
        user_id: The ID of the user requesting the preview
        kb_id: The ID of the knowledge base document
        
    Returns:
        str: The file path of the document
        
    Raises:
        ValueError: If the document is not found or user doesn't have access
    """
    # Find the document in the database
    kb = await db.knowledge_bases.find_one({
        "_id": ObjectId(kb_id),
        "user_id": user_id
    })
    
    if not kb:
        raise ValueError("Document not found or you don't have permission to access it")
    
    file_path = kb.get("file_path")
    if not file_path or not os.path.exists(file_path):
        raise ValueError("Document file not found on server")
    
    return file_path
