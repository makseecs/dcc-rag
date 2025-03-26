import os
import tempfile
import requests
import json
import aiofiles
import faiss
import nltk
from camel_tools.tokenizers.word import simple_word_tokenize
from langdetect import detect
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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

FAISS_INDEX_DIR = os.path.join(os.getcwd(), "faiss_indexes")
os.makedirs(FAISS_INDEX_DIR, exist_ok=True)

mongo_client = MongoClient(settings.MONGO_URI)
mongo_db = mongo_client["knowledge_base"]
mongo_collection = mongo_db["documents"]

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
DIMENSION = embedding_model.get_sentence_embedding_dimension()

async def generate_embeddings(texts: List[str]) -> np.ndarray:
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

async def split_document_into_chunks(documents: List[Dict], 
                                      max_chunk_size: int = settings.CHUNK_SIZE or 5000, 
                                      min_chunk_size: int = settings.MIN_CHUNK_SIZE or 2000,  
                                      similarity_threshold: float = settings.SIMILARITY_THRESHOLD or 0.5) -> List[Dict]:
    """
    Split documents into paragraph-sized chunks based on semantic similarity.
    Supports both English and Arabic languages.
    """
    try:
        chunked_docs = []
        for doc in documents:
            content = doc["content"]
            language = detect(content)  # Detect the language of the document
            sentences = []

            if language == "ar":  # Arabic text
                # Use camel_tools for Arabic sentence tokenization
                words = simple_word_tokenize(content)
                sentences = " ".join(words).split(".")  # Basic sentence splitting on periods
                sentences = [s.strip() for s in sentences if s.strip()]
            else:  # Default to English or other languages
                sentences = sent_tokenize(content)

            if not sentences:
                continue

            current_chunk = []
            current_length = 0
            previous_embedding = None
            sentence_embeddings = await generate_embeddings(sentences)

            for i, (sentence, embedding) in enumerate(zip(sentences, sentence_embeddings)):
                sentence_length = len(sentence)

                # If adding the sentence exceeds max_chunk_size and current_chunk meets min_chunk_size
                if (current_length + sentence_length > max_chunk_size and current_length >= min_chunk_size) and current_chunk:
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

                # If we have a previous embedding, check similarity
                if previous_embedding is not None:
                    similarity = np.dot(embedding, previous_embedding)
                    # Only split if similarity is low and current chunk is large enough
                    if similarity < similarity_threshold and current_length >= min_chunk_size and current_chunk:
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

            # Handle the last chunk
            if current_chunk:
                # If the last chunk is too small and there are previous chunks, merge with the last one
                if current_length < min_chunk_size and chunked_docs:
                    last_chunk = chunked_docs.pop()
                    last_chunk["content"] += " " + " ".join(current_chunk)
                    last_chunk["metadata"]["timestamp"] = datetime.utcnow()
                    chunked_docs.append(last_chunk)
                else:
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

        chunks = await split_document_into_chunks(document)
        chunk_texts = [chunk["content"] for chunk in chunks]
        embeddings = await generate_embeddings(chunk_texts)

        # Store chunks and embeddings in 'embeddings' collection
        embeddings_collection = db["embeddings"]
        embeddings_to_store = []
        now = datetime.utcnow()

        for chunk, embedding in zip(chunks, embeddings):
            doc_id = ObjectId()
            embedding_doc = {
                "_id": doc_id,
                "text": chunk["content"],  # Store text here
                "embedding": embedding.tolist(),
                "chat_id": chat_id,
                "user_id": user_id,
                "deactivated": False,
                "createdAt": now,
                "updatedAt": now,
                "metadata": chunk["metadata"]  # Keep metadata for additional info
            }
            embeddings_to_store.append(embedding_doc)

        await embeddings_collection.insert_many(embeddings_to_store)

        await _build_faiss_index(embeddings, [str(doc["_id"]) for doc in embeddings_to_store], chat_id)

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
        
        result = await db.knowledge_bases.insert_one(kb_data)

        # Ensure chat exists in 'chats' collection (create if not present)
        chats_collection = db["chats"]
        chat_exists = await chats_collection.find_one({"_id": ObjectId(chat_id), "user_id": user_id})
        if not chat_exists:
            await chats_collection.insert_one({
                "_id": ObjectId(chat_id),
                "user_id": user_id,
                "title": file_name,  # Default title from file_name; adjust as needed
                "messages": [],
                "created_at": datetime.utcnow()
            })

        return {"kb_id": str(result.inserted_id)}
    except Exception as e:
        logger.error(f"Error processing document: {str(e)}")
        raise

async def _build_faiss_index(embeddings: np.ndarray, doc_ids: List[str], chat_id: str):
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
                                 user_id: str,
                                 top_k: int = settings.TOP_K or 5) -> List[str]:
    try:
        query_embedding = await generate_embeddings([prompt])
        query_embedding = query_embedding.astype('float32')

        embeddings_collection = db["embeddings"]
        active_embeddings = await embeddings_collection.find({
            "chat_id": chat_id,
            "user_id": user_id,
            "deactivated": False
        }).to_list(length=None)

        if not active_embeddings:
            logger.info(f"No active embeddings found for chat_id: {chat_id}, user_id: {user_id}")
            return []

        embedding_ids = [doc["_id"] for doc in active_embeddings]
        embedding_vectors = np.array([doc["embedding"] for doc in active_embeddings], dtype='float32')

        index = faiss.IndexFlatL2(DIMENSION)
        index.add(embedding_vectors)
        distances, indices = index.search(query_embedding, min(top_k, len(embedding_vectors)))

        top_embedding_ids = [embedding_ids[i] for i in indices[0] if i < len(embedding_ids)]
        relevant_docs = await embeddings_collection.find({
            "_id": {"$in": top_embedding_ids}
        }).to_list(length=None)

        sorted_docs = sorted(
            relevant_docs,
            key=lambda x: distances[0][top_embedding_ids.index(x["_id"])] if x["_id"] in top_embedding_ids else float('inf')
        )

        logger.info(f"Retrieved {len(sorted_docs)} relevant chunks for query")
        return [doc["text"] for doc in sorted_docs]
    except Exception as e:
        logger.error(f"Error retrieving chunks: {str(e)}")
        raise

async def process_file(file_name: str, file_content: bytes) -> str:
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
    upload_dir = os.path.join(settings.BASE_DIR, "uploads", "knowledge-base")
    os.makedirs(upload_dir, exist_ok=True)
    file_path = os.path.join(upload_dir, file_name)
    async with aiofiles.open(file_path, "wb") as f:
        await f.write(file_content)
    return file_path

async def toggle_knowledge_base(user_id: str, kb_id: str, deactivate: bool = True):
    kb = await db.knowledge_bases.find_one({"_id": ObjectId(kb_id), "user_id": user_id})
    if not kb:
        raise ValueError("Knowledge base not found or you do not have permission to access it.")
    
    await db.knowledge_bases.update_one(
        {"_id": ObjectId(kb_id)},
        {"$set": {"deactivated": deactivate}}
    )
    chat_id = kb["chat_id"]
    doc_name = kb["name"]
    await update_collection_deactivation(chat_id, user_id, deactivate, doc_name)

async def get_user_knowledge_bases(user_id: str) -> list:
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
    kb = await db.knowledge_bases.find_one({"_id": ObjectId(kb_id), "user_id": user_id})
    if not kb:
        raise ValueError("Knowledge base not found or you do not have permission to access it.")
    
    await db.knowledge_bases.update_one(
        {"_id": ObjectId(kb_id)},
        {"$addToSet": {"shared_with_chats": chat_id}}
    )

async def remove_knowledge_base_from_chat(user_id: str, kb_id: str, chat_id: str):
    kb = await db.knowledge_bases.find_one({"_id": ObjectId(kb_id)})
    if not kb:
        raise ValueError("Knowledge base not found or you do not have permission to access it.")
    
    await db.knowledge_bases.delete_one({"_id": ObjectId(kb_id)})

async def update_collection_deactivation(chat_id: str, user_id: str, deactivated: bool, doc_name: str):
    try:
        now = datetime.utcnow()
        result = await db["embeddings"].update_many(
            {
                "chat_id": chat_id,
                "user_id": user_id,
                "metadata.file_name": doc_name
            },
            {
                "$set": {
                    "deactivated": deactivated,
                    "updatedAt": now
                }
            }
        )
        logger.info(f"Updated {result.modified_count} embeddings in 'embeddings' collection for chat_id '{chat_id}', user_id '{user_id}', and doc '{doc_name}' to {'deactivated' if deactivated else 'activated'}.")
    except Exception as e:
        logger.error(f"Error updating 'deactivated' status in 'embeddings' collection: {str(e)}")
        raise

async def preview_document(user_id: str, kb_id: str) -> str:
    kb = await db.knowledge_bases.find_one({"_id": ObjectId(kb_id), "user_id": user_id})
    if not kb:
        raise ValueError("Document not found or you don't have permission to access it")
    
    file_path = kb.get("file_path")
    if not file_path or not os.path.exists(file_path):
        raise ValueError("Document file not found on server")
    
    return file_path