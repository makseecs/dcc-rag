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

embedding_model = SentenceTransformer("all-MiniLM-L12-v2")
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
        return embeddings
    except Exception as e:
        logger.error(f"Error generating embeddings: {str(e)}")
        raise

async def split_document_into_chunks(documents: List[Dict], 
                                   max_chunk_size: int = 5000,
                                   min_chunk_size: int = 2000,
                                   similarity_threshold: float = 0.7) -> List[Dict]:
    try:
        chunked_docs = []
        for doc in documents:
            content = doc["content"]
            language = detect(content)
            sentences = sent_tokenize(content) if language != "ar" else simple_word_tokenize(content)

            if not sentences:
                continue

            current_chunk = []
            current_length = 0
            previous_embedding = None
            sentence_embeddings = await generate_embeddings(sentences)

            for sentence, embedding in zip(sentences, sentence_embeddings):
                sentence_length = len(sentence)

                if (current_length + sentence_length > max_chunk_size and current_length >= min_chunk_size) and current_chunk:
                    chunked_docs.append({
                        "content": " ".join(current_chunk),
                        "metadata": {**doc["metadata"], "chunk_id": len(chunked_docs), "timestamp": datetime.utcnow()}
                    })
                    current_chunk = [sentence]
                    current_length = sentence_length
                    previous_embedding = embedding
                    continue

                if previous_embedding is not None:
                    similarity = np.dot(embedding, previous_embedding)
                    if similarity < similarity_threshold and current_length >= min_chunk_size and current_chunk:
                        chunked_docs.append({
                            "content": " ".join(current_chunk),
                            "metadata": {**doc["metadata"], "chunk_id": len(chunked_docs), "timestamp": datetime.utcnow()}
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
                if current_length < min_chunk_size and chunked_docs:
                    last_chunk = chunked_docs.pop()
                    last_chunk["content"] += " " + " ".join(current_chunk)
                    last_chunk["metadata"]["timestamp"] = datetime.utcnow()
                    chunked_docs.append(last_chunk)
                else:
                    chunked_docs.append({
                        "content": " ".join(current_chunk),
                        "metadata": {**doc["metadata"], "chunk_id": len(chunked_docs), "timestamp": datetime.utcnow()}
                    })

        logger.info(f"Split {len(documents)} documents into {len(chunked_docs)} chunks")
        return chunked_docs
    except Exception as e:
        logger.error(f"Error splitting documents: {str(e)}")
        raise

async def upload_document(user_id: str, file_name: str, file_content: bytes, chat_id: str, embedding_model_name: str) -> Dict:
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
        kb_id = str(result.inserted_id)

        # Handle chat creation
        chats_collection = db["chats"]
        chat_exists = await chats_collection.find_one({"_id": ObjectId(chat_id), "user_id": user_id})
        if not chat_exists:
            await chats_collection.insert_one({
                "_id": ObjectId(chat_id),
                "user_id": user_id,
                "title": file_name,
                "messages": [],
                "created_at": datetime.utcnow()
            })

        chunk_texts = [chunk["content"] for chunk in chunks]
        embeddings = await generate_embeddings(chunk_texts)

        embeddings_collection = db["embeddings"]
        embeddings_to_store = [
            {
                "_id": ObjectId(),
                "text": chunk["content"],
                "embedding": embedding.tolist(),
                "chat_id": chat_id,
                "user_id": user_id,
                "kb_id": kb_id,
                "deactivated": False,
                "createdAt": datetime.utcnow(),
                "metadata": chunk["metadata"]
            }
            for chunk, embedding in zip(chunks, embeddings)
        ]

        await embeddings_collection.insert_many(embeddings_to_store)
        await _build_faiss_index(embeddings, [str(doc["_id"]) for doc in embeddings_to_store], chat_id, kb_id)

        return {"kb_id": kb_id}
    except Exception as e:
        logger.error(f"Error processing document: {str(e)}")
        raise

async def _build_faiss_index(embeddings: np.ndarray, doc_ids: List[str], chat_id: str, kb_id: str):
    try:
        embeddings = embeddings.astype('float32')
        # Use IndexHNSWFlat and handle cosine similarity manually
        index = faiss.IndexHNSWFlat(DIMENSION, 32)  # 32 neighbors
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = 100
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        index.add(embeddings)
        
        index_path = os.path.join(FAISS_INDEX_DIR, f"{chat_id}_{kb_id}_hnsw.index")
        mapping_path = os.path.join(FAISS_INDEX_DIR, f"{chat_id}_{kb_id}_id_mapping.json")
        
        faiss.write_index(index, index_path)
        async with aiofiles.open(mapping_path, 'w') as f:
            await f.write(json.dumps(doc_ids))
        logger.info(f"FAISS HNSW index built and saved for {chat_id}_{kb_id}")
    except Exception as e:
        logger.error(f"Error building FAISS index: {str(e)}")
        raise

async def retrieve_relevant_chunks(prompt: str, chat_id: str, user_id: str, top_k: int = 5, similarity_threshold: float = 0.75) -> List[str]:
    try:
        # Generate and normalize query embedding
        query_embedding = await generate_embeddings([prompt])
        query_embedding = query_embedding.astype('float32')
        faiss.normalize_L2(query_embedding)

        # Find all knowledge bases for this chat
        kb_docs = await db.knowledge_bases.find({"chat_id": chat_id, "user_id": user_id, "deactivated": False}).to_list(length=None)
        if not kb_docs:
            logger.info(f"No knowledge bases found for chat_id: {chat_id}")
            return []

        relevant_chunks = []
        embeddings_collection = db["embeddings"]

        for kb_doc in kb_docs:
            kb_id = str(kb_doc["_id"])
            index_path = os.path.join(FAISS_INDEX_DIR, f"{chat_id}_{kb_id}_hnsw.index")
            mapping_path = os.path.join(FAISS_INDEX_DIR, f"{chat_id}_{kb_id}_id_mapping.json")

            if not os.path.exists(index_path) or not os.path.exists(mapping_path):
                logger.warning(f"Index or mapping not found for {chat_id}_{kb_id}")
                continue

            # Load the pre-built HNSW index
            index = faiss.read_index(index_path)
            async with aiofiles.open(mapping_path, 'r') as f:
                doc_ids = json.loads(await f.read())

            # Search with HNSW
            distances, indices = index.search(query_embedding, top_k * 2)
            
            # Convert L2 distances to cosine similarity (since embeddings are normalized)
            # For normalized vectors, cosine similarity = 1 - (L2_distance^2 / 2)
            valid_results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx != -1:
                    similarity = 1 - (dist * dist / 2)  # Convert L2 distance to cosine similarity
                    if similarity >= similarity_threshold:
                        valid_results.append((dist, idx))

            # Sort by distance (ascending) and take top_k
            valid_results = sorted(valid_results, key=lambda x: x[0])[:top_k]
            top_indices = [idx for _, idx in valid_results]
            top_doc_ids = [ObjectId(doc_ids[idx]) for idx in top_indices if idx < len(doc_ids)]

            # Fetch the actual chunks
            chunks = await embeddings_collection.find({
                "_id": {"$in": top_doc_ids},
                "chat_id": chat_id,
                "deactivated": False
            }).to_list(length=None)

            relevant_chunks.extend([chunk["text"] for chunk in chunks])

        logger.info(f"Retrieved {len(relevant_chunks)} relevant chunks for query")
        return relevant_chunks[:top_k]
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