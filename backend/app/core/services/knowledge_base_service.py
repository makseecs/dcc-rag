import os
import shutil
import aiohttp
import torch
import re
import jwt
import json
import aiofiles
from app.core.services.embedding_handler import EmbeddingHandler
from app.core.services.trilietrization import ArabicRootExtractor
import faiss
import nltk
from langdetect import detect

from datetime import datetime
from typing import List, Dict


import numpy as np
from pymongo import MongoClient
from bson import ObjectId

from app.core.models import KnowledgeBase
from app.core.config import db, settings
from app.core.services.document_processor import DocumentProcessor
from app.core.services.llm_embeddings import LLMEmbeddingProcessor

nltk.download('punkt')

import logging

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

FAISS_INDEX_DIR = os.path.join(os.getcwd(), "faiss_indexes")
os.makedirs(FAISS_INDEX_DIR, exist_ok=True)

mongo_client = MongoClient(settings.MONGO_URI)
mongo_db = mongo_client["knowledge_base"]
mongo_collection = mongo_db["documents"]

embedding_handler = EmbeddingHandler()
DIMENSION = embedding_handler.dimension


async def split_document_into_chunks(documents: List[Dict], embedding_model_name: str = "mixed-arabert-english") -> List[Dict]:
    try:
        chunked_docs = []
        for doc in documents:
            content = doc["content"]
            language = detect(content)
            logger.debug(f"Detected language: {language}")

            # Split the text using the (X/Y) pattern for Arabic documents
            if language == "ar":

                # Pattern to match (X/Y) where X and Y are numbers
                separator_pattern = r'\(\d+/\d+\)'
                
                # Split the text using the pattern, including the separator in the chunks
                parts = re.split(f'({separator_pattern})', content)
                chunks = []
                current_chunk = ""

                for part in parts:
                    if re.match(separator_pattern, part):
                        # If the current chunk has content, add it to the chunks list
                        if current_chunk.strip():
                            chunks.append(current_chunk.strip())
                        # Start a new chunk with the separator
                        current_chunk = part
                    else:
                        # Append the part to the current chunk
                        current_chunk += part

                # Add the last chunk if it has content
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())

                # Log the number of chunks and a preview of each chunk
                logger.debug(f"Number of chunks after splitting: {len(chunks)}")
                if len(chunks) <= 1 :
                    chunks = [para.strip() for para in re.split(r'\n\s*\n|[\u061f\u060c]\s*\n', content) if para.strip()]
                logger.debug(f"Number of chunks after Arabic split: {len(chunks)}")
                
            else:
                # For non-Arabic languages, fall back to the original paragraph-based splitting
                paragraphs = re.split(r'\n\s*\n|[.!?]\s*\n', content)
                chunks = [para.strip() for para in paragraphs if para.strip()]
                if not chunks:
                    logger.debug("No paragraphs from double newline split, trying single newline")
                    chunks = [p.strip() for p in content.split('\n') if p.strip()]
                logger.debug(f"Number of chunks after splitting (non-Arabic): {len(chunks)}")

            if not chunks:
                logger.warning("No chunks produced")
                continue

            # Generate embeddings for all chunks at once
            chunk_embeddings = await embedding_handler.generate_embeddings(chunks)
            page_number = doc["metadata"].get("page_number", 1)

            # Create one chunk per split section
            for chunk_num, (chunk, embedding) in enumerate(zip(chunks, chunk_embeddings)):
                chunked_docs.append({
                    "content": chunk,
                    "metadata": {
                        **doc["metadata"],
                        "chunk_id": len(chunked_docs),
                        "chunk_number": chunk_num,
                        "page_number": page_number,
                        "embedding_model": embedding_model_name,
                        "timestamp": datetime.utcnow()
                    }
                })

        logger.info(f"Split {len(documents)} documents into {len(chunked_docs)} chunks")
        return chunked_docs
    except Exception as e:
        logger.error(f"Error splitting documents: {str(e)}")
        raise

async def upload_document(user_id: str, file_name: str, file_content: bytes, file_type: str, language: str, chat_id: str, embedding_model_name: str) -> Dict:
    try:
        processor = DocumentProcessor(chat_id=chat_id, user_id=user_id)
        logger.debug(f"Uploading document: {file_name} of type: {file_type} for user: {user_id} and chat: {chat_id}")
        extracted_text = await processor.process_file(file_name, file_content, language)
        # extracted_text = " ".join(extracted_text.split()).strip()
        logger.debug(f"Extracted text length: {len(extracted_text)} characters")
        server_file_path = await save_file_to_server(file_content, file_name, user_id)
        
        document = [{
            "content": extracted_text,
            "metadata": {
                "user_id": user_id,
                "file_name": file_name,
                "chat_id": chat_id,
                "page_number": 1,
                "created_at": datetime.utcnow()
            }
        }]

        chunks = await split_document_into_chunks(document, embedding_model_name=embedding_model_name)
        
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
            embedding_modal=embedding_model_name or "mixed-arabert-english"
        ).dict()
        
        result = await db.knowledge_bases.insert_one(kb_data)
        kb_id = str(result.inserted_id)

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
        embeddings = await embedding_handler.generate_embeddings(chunk_texts)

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
                "metadata": {
                    **chunk["metadata"],
                    "embedding_model": embedding_model_name
                }
            }
            for chunk, embedding in zip(chunks, embeddings)
        ]

        await embeddings_collection.insert_many(embeddings_to_store)
        await _build_faiss_index(embeddings, [str(doc["_id"]) for doc in embeddings_to_store], chat_id, kb_id)

        return {"kb_id": kb_id}
    except Exception as e:
        logger.error(f"Error processing document: {str(e)}", exc_info=True)
        raise

async def _build_faiss_index(embeddings: np.ndarray, doc_ids: List[str], chat_id: str, kb_id: str):
    try:
        embeddings = embeddings.astype('float32')
        
        logger.debug(f"CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            logger.debug(f"Device: {torch.cuda.current_device()} - {torch.cuda.get_device_name(0)}")
            logger.debug(f"Memory Allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
            logger.debug(f"Memory Reserved: {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB")
        
        logger.info("Building FAISS index (testing CPU-only)")
        index = faiss.IndexHNSWFlat(DIMENSION, 32)
        logger.debug("HNSW index created")
        
        logger.debug("Setting HNSW parameters")
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = 100
        logger.debug("HNSW parameters set")
        
        logger.debug(f"Normalizing embeddings, shape: {embeddings.shape}")
        faiss.normalize_L2(embeddings)
        logger.debug("Embeddings normalized")
        
        logger.debug("Adding embeddings to index")
        index.add(embeddings)
        logger.debug("Embeddings added to index")
        
        index_to_save = index
        total_embeddings = index.ntotal
        
        logger.debug(f"FAISS_INDEX_DIR: {FAISS_INDEX_DIR}")
        index_path = os.path.join(FAISS_INDEX_DIR, f"{chat_id}_{kb_id}_hnsw.index")
        mapping_path = os.path.join(FAISS_INDEX_DIR, f"{chat_id}_{kb_id}_id_mapping.json")
        logger.debug(f"Index path: {index_path}")
        logger.debug(f"Mapping path: {mapping_path}")
        logger.debug(f"Directory exists: {os.path.exists(FAISS_INDEX_DIR)}")
        logger.debug(f"Directory writable: {os.access(FAISS_INDEX_DIR, os.W_OK)}")
        
        if not os.path.exists(FAISS_INDEX_DIR):
            logger.debug("Creating FAISS_INDEX_DIR")
            os.makedirs(FAISS_INDEX_DIR, exist_ok=True)
        if not os.access(FAISS_INDEX_DIR, os.W_OK):
            logger.error(f"Directory {FAISS_INDEX_DIR} is not writable")
            raise PermissionError(f"Cannot write to {FAISS_INDEX_DIR}")
        
        logger.debug("Writing FAISS index to disk")
        faiss.write_index(index_to_save, index_path)
        logger.debug("FAISS index written successfully")
        
        logger.debug("Writing ID mapping")
        async with aiofiles.open(mapping_path, 'w') as f:
            await f.write(json.dumps(doc_ids))
        logger.debug("ID mapping written successfully")
        
        logger.info(f"FAISS HNSW index built and saved for {chat_id}_{kb_id} with {total_embeddings} embeddings")
    except Exception as e:
        logger.error(f"Error building FAISS index: {str(e)}")
        raise

async def retrieve_relevant_chunks(prompt: str, chat_id: str, user_id: str, model_name: str, top_k: int = 5, similarity_threshold: float = 0.5) -> List[str]:
    try:
        # Defensive check: Ensure prompt is a meaningful string
        if not isinstance(prompt, str) or not prompt.strip() or re.match(r'^[0-9a-f]{24}$', prompt):
            logger.error(f"Invalid prompt received: {prompt}. It looks like an ID, which might indicate an argument mismatch.")
            raise ValueError("Prompt must be a non-empty string and not an ID-like value.")

        # Check if the prompt is in Arabic
        is_arabic = bool(re.search(r'[\u0600-\u06FF]', prompt))
        logger.debug(f"Prompt: '{prompt}', Is Arabic: {is_arabic}")

        if is_arabic:
            # Step 1: Handle Arabic prompt
            logger.info("Processing Arabic prompt")
            processor = DocumentProcessor(chat_id=chat_id, user_id=user_id)
            
            # Step 2: Find keys in the chunks_key_values_collection
            root_extractor = ArabicRootExtractor() 
            
            triliterization_words = await root_extractor.perform_triliterization(prompt)
            
            logger.debug(f"Triliterization words: {len(triliterization_words)}")
            
            # Check if triliterization_words has items
            if triliterization_words:
                logger.info("Processing triliterization_words with LLM")
                llm_response_key_value = []
                
                # Loop through triliterization_words (assuming it's an array of {key: str, value: str})
                for word_item in triliterization_words:
                    key = word_item.get('key', '')
                    value = word_item.get('value', '')
                    word_count = word_item.get('word_count', 0)
                    
                    if not key or not value or word_count <= 100:
                        logger.debug(f"Skipping invalid triliterization item: {word_item}")
                        continue
                    
                    # Create prompt for LLM
                    llm_prompt = (
                        f"This is a detailed explanation of the word '{key}'. "
                        f"Extract its meaning from the following text: '{value}'. "
                        f"Remove unnecessary information and provide a concise meaning. It should not increase 100 arabic words"
                    )
                    logger.debug(f"Created LLM prompt for word '{key}': {llm_prompt[:100]}...")
                    
                    # Placeholder LLM call
                    llm_response = await call_llm(llm_prompt, model_name=model_name)
                    
                    # Store the response in llm_response_key_value
                    llm_response_key_value.append({
                        'key': key,
                        'value': llm_response
                    })
                    logger.debug(f"Added LLM response for word '{key}': {llm_response[:100]}...")
                
                # Construct response using llm_response_key_value
                if llm_response_key_value:
                    logger.info(f"Constructing response from {len(llm_response_key_value)} LLM responses")
                    response = f"السؤال: {prompt}\n\n"
                    response += "المعلومات المستردة:\n"
                    
                    for item in llm_response_key_value:
                        response += f"- كلمة '{item['key']}': {item['value']}\n"
                    
                    relevant_chunks = [response]
                    logger.debug(f"Constructed response: {response}...")
                    return relevant_chunks
                
                else:
                    logger.info("No valid LLM responses; falling back to embedding-based search")
            
            # Continue with the original word-based search if triliterization_words is empty
            # a. Break the sentence into words
            cleaned_prompt = processor.preprocess_arabic_text(prompt)
            logger.debug(f"Cleaned prompt: '{cleaned_prompt}'")
            words = cleaned_prompt.split()
            logger.debug(f"Words extracted from prompt: {words}")

            # b. Find each word in chunks_key_values_collection where key matches the word
            chunks_key_values_collection = db["chunks_key_values"]
            word_values = []
            matched_words = set()  # To track which words were found

            for word in words:
                # Skip empty words or words that are purely special characters or problematic tokens
                if not word or re.match(r'^[?*+.|(){}\[\]\\^$<>]+$', word) or re.search(r'[\(\[\{]\d*$', word):
                    logger.debug(f"Skipping invalid or problematic word: '{word}'")
                    continue

                logger.debug(f"Searching for word: '{word}' in chunks_key_values_collection")
                # Escape special regex characters in the word
                escaped_word = re.escape(word)
                # Search for the word as a key in the collection
                chunk = await chunks_key_values_collection.find_one({
                    "key": {"$regex": f"^{escaped_word}$", "$options": "i"},
                    "status": "processed"
                })

                if chunk:
                    logger.debug(f"Found chunk for word '{word}': {chunk['value'][:100]}...")
                    word_values.append((word, chunk["value"]))
                    matched_words.add(word)
                else:
                    logger.debug(f"No chunk found for word: '{word}'")

            # c. Check if we found any chunks
            if word_values:
                # d. Construct a meaningful response
                logger.info(f"Found values for {len(word_values)} words: {matched_words}")
                # Start with the user prompt
                response = f"السؤال: {prompt}\n\n"
                response += "المعلومات المستردة:\n"
                
                # Add the values for each matched word
                for word, value in word_values:
                    response += f"- كلمة '{word}': {value}\n"
                
                relevant_chunks = [response]
                logger.debug(f"Constructed response: {response[:500]}...")
                return relevant_chunks[:top_k * 3]

            else:
                logger.info("No chunks found in chunks_key_values_collection for Arabic prompt; falling back to embedding-based search")

        # Step 3: If prompt is not Arabic or no chunks were found for Arabic prompt, proceed with the original embedding-based search
        logger.info("Proceeding with embedding-based search")

        # Generate the query embedding for the prompt
        query_embedding = await embedding_handler.generate_embeddings([prompt])
        query_embedding = query_embedding.astype('float32')
        faiss.normalize_L2(query_embedding)
        logger.debug(f"Query embedding generated: {query_embedding.shape}")

        # Fetch knowledge bases for the user and chat
        kb_docs = await db.knowledge_bases.find({"chat_id": chat_id, "user_id": user_id, "deactivated": False}).to_list(length=None)
        if not kb_docs:
            logger.info(f"No knowledge bases found for chat_id: {chat_id}")
            return []

        relevant_chunks = []
        seen_chunks = set()
        embeddings_collection = db["embeddings"]

        # Embedding-based search
        for kb_doc in kb_docs:
            kb_id = str(kb_doc["_id"])
            index_path = os.path.join(FAISS_INDEX_DIR, f"{chat_id}_{kb_id}_hnsw.index")
            mapping_path = os.path.join(FAISS_INDEX_DIR, f"{chat_id}_{kb_id}_id_mapping.json")

            if not os.path.exists(index_path) or not os.path.exists(mapping_path):
                logger.warning(f"Index or mapping not found for {chat_id}_{kb_id}")
                continue

            # Load the FAISS index and search for similar embeddings
            index = faiss.read_index(index_path)
            if hasattr(faiss, "StandardGpuResources") and torch.cuda.is_available():
                gpu_index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index)
                distances, indices = gpu_index.search(query_embedding, top_k * 3)
            else:
                distances, indices = index.search(query_embedding, top_k * 3)
            
            async with aiofiles.open(mapping_path, 'r') as f:
                doc_ids = json.loads(await f.read())
            logger.debug(f"Loaded index with {index.ntotal} embeddings, doc_ids: {len(doc_ids)}")
            logger.debug(f"Search results - distances: {distances[0]}, indices: {indices[0]}")

            # Filter results based on similarity threshold
            valid_results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx != -1:
                    similarity = 1 - (dist * dist / 2)
                    logger.debug(f"Idx: {idx}, Distance: {dist}, Similarity: {similarity}")
                    if similarity >= similarity_threshold:
                        valid_results.append((dist, idx))

            if not valid_results:
                logger.warning(f"No chunks met similarity threshold {similarity_threshold} for kb_id: {kb_id}")
                continue

            # Sort by distance and take the top_k results
            valid_results = sorted(valid_results, key=lambda x: x[0])[:top_k]
            top_indices = [idx for _, idx in valid_results if idx < len(doc_ids)]
            top_doc_ids = [ObjectId(doc_ids[idx]) for idx in top_indices]
            logger.debug(f"Top doc IDs: {top_doc_ids}")

            # Fetch the corresponding chunks from the embeddings collection
            main_chunks = await embeddings_collection.find({
                "_id": {"$in": top_doc_ids},
                "chat_id": chat_id,
                "deactivated": False
            }).to_list(length=None)
            logger.debug(f"Retrieved {len(main_chunks)} main chunks")

            # Add the main chunk and its context (previous and next chunks)
            for chunk in main_chunks:
                if chunk["_id"] in seen_chunks:
                    continue

                chunk_num = chunk["metadata"]["chunk_number"]
                embedding_model = chunk["metadata"]["embedding_model"]
                kb_id = chunk["kb_id"]

                # Fetch the previous chunk for context
                prev_chunk = await embeddings_collection.find_one({
                    "chat_id": chat_id,
                    "kb_id": kb_id,
                    "metadata.chunk_number": chunk_num - 1,
                    "metadata.embedding_model": embedding_model,
                    "deactivated": False
                })

                # Fetch the next chunk for context
                next_chunk = await embeddings_collection.find_one({
                    "chat_id": chat_id,
                    "kb_id": kb_id,
                    "metadata.chunk_number": chunk_num + 1,
                    "metadata.embedding_model": embedding_model,
                    "deactivated": False
                })

                # Add the previous chunk if it exists and hasn't been seen
                if prev_chunk and prev_chunk["_id"] not in seen_chunks:
                    relevant_chunks.append(prev_chunk["text"])
                    seen_chunks.add(prev_chunk["_id"])
                    logger.debug(f"Added previous chunk: {prev_chunk['_id']}")

                # Add the main chunk
                relevant_chunks.append(chunk["text"])
                seen_chunks.add(chunk["_id"])
                logger.debug(f"Added main chunk: {chunk['_id']}")

                # Add the next chunk if it exists and hasn't been seen
                if next_chunk and next_chunk["_id"] not in seen_chunks:
                    relevant_chunks.append(next_chunk["text"])
                    seen_chunks.add(next_chunk["_id"])
                    logger.debug(f"Added next chunk: {next_chunk['_id']}")

        logger.info(f"Retrieved {len(relevant_chunks)} relevant chunks with context for query")
        return relevant_chunks[:top_k * 3]

    except Exception as e:
        logger.error(f"Error retrieving chunks: {str(e)}")
        raise

# Placeholder LLM call method (to be replaced with actual implementation)
async def call_llm(prompt: str, model_name: str = settings.MODEL_NAME, max_tokens: int = 4096, temperature: float = 0.7, timeout: int = 60) -> str:
    """
    Call the Ollama API with a non-streaming request to get a complete response.
    
    Args:
        prompt: The input prompt for the LLM.
        model_name: The name of the model to use.
        max_tokens: Maximum context tokens for the model.
        temperature: Sampling temperature for the model.
        timeout: Timeout for the HTTP request in seconds.
    
    Returns:
        The formatted response from the LLM as a string.
    """
    try:
        # Construct the message payload
        payload = {
            "model": model_name,
            "stream": False,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "options": {
                "num_ctx": max_tokens,
                "temperature": temperature,
                "num_predict": 500
            }
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{settings.OLLAMA_URL}/api/chat",
                json=payload,
                timeout=aiohttp.ClientTimeout(None)
            ) as response:
                if response.status != 200:
                    logger.error(f"Ollama API error: {response.status}")
                    raise Exception(f"Ollama API error: {response.status}")
                
                # Parse the response
                data = await response.json()
                content = data.get("message", {}).get("content", "")
                
                if not content:
                    logger.warning("No content received from Ollama API")
                    return ""
                
                return content.strip()
                
    except Exception as e:
        logger.error(f"Error calling LLM: {str(e)}")
        raise
   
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

async def remove_uploaded_document(kb_id: str, chat_id: str, user_id: str) -> Dict[str, str]:
    """
    Remove an uploaded document, its chunks, server file, FAISS index, and related database entries.
    
    Args:
        kb_id (str): The knowledge base ID of the document to remove.
        chat_id (str): The chat ID associated with the document.
        user_id (str): The user ID or JWT token of the user who uploaded the document.
        jwt_secret (str): The secret key used to decode the JWT token.
    
    Returns:
        Dict[str, str]: A dictionary with a status message indicating the result of the operation.
    
    Raises:
        Exception: If any part of the removal process fails.
    """
    try:
        # Decode JWT token if provided
        if user_id.startswith("eyJ"):
            try:
                decoded_token = jwt.decode(user_id, settings.SECRET_KEY, algorithms=["HS256"])
                actual_user_id = decoded_token.get("sub")
                if not actual_user_id:
                    raise ValueError("Invalid JWT token: no 'sub' field found")
                user_id = actual_user_id
                logger.debug(f"Decoded user_id from JWT: {user_id}")
            except jwt.InvalidTokenError as e:
                logger.error(f"Failed to decode JWT token: {str(e)}")
                return {"status": "error", "message": f"Invalid JWT token: {str(e)}"}
        else:
            logger.debug(f"Using provided user_id: {user_id}")

        # Initialize asynchronous MongoDB client
       
        kb_collection = db["knowledge_bases"]
        embeddings_collection = db["embeddings"]
        chats_collection = db["chats"]

        # Step 1: Verify the knowledge base exists and belongs to the user
        kb_query = {"_id": ObjectId(kb_id), "chat_id": chat_id, "user_id": user_id}
        kb_doc = await kb_collection.find_one(kb_query)
        if not kb_doc:
            logger.error(f"Knowledge base with ID {kb_id} not found for chat_id {chat_id} and user_id {user_id}")
            return {"status": "error", "message": "Knowledge base not found or access denied"}

        # Step 2: Remove the document file from the server
        file_path = kb_doc.get("file_path")
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
                logger.info(f"Removed document file from server: {file_path}")
            except OSError as e:
                logger.error(f"Failed to remove file {file_path}: {str(e)}")
                raise Exception(f"Failed to remove file from server: {str(e)}")
        else:
            logger.warning(f"No file found at path: {file_path}")

        # Step 3: Remove FAISS index and mapping files
        FAISS_INDEX_DIR = os.path.join(os.getcwd(), "faiss_indexes")
        index_path = os.path.join(FAISS_INDEX_DIR, f"{chat_id}_{kb_id}_hnsw.index")
        mapping_path = os.path.join(FAISS_INDEX_DIR, f"{chat_id}_{kb_id}_id_mapping.json")

        if os.path.exists(index_path):
            try:
                os.remove(index_path)
                logger.info(f"Removed FAISS index: {index_path}")
            except OSError as e:
                logger.error(f"Failed to remove FAISS index {index_path}: {str(e)}")
                raise Exception(f"Failed to remove FAISS index: {str(e)}")
        else:
            logger.warning(f"FAISS index not found: {index_path}")

        if os.path.exists(mapping_path):
            try:
                os.remove(mapping_path)
                logger.info(f"Removed FAISS mapping: {mapping_path}")
            except OSError as e:
                logger.error(f"Failed to remove FAISS mapping {mapping_path}: {str(e)}")
                raise Exception(f"Failed to remove FAISS mapping: {str(e)}")
        else:
            logger.warning(f"FAISS mapping not found: {mapping_path}")

        # Step 4: Remove embeddings from the embeddings collection
        embeddings_result = await embeddings_collection.delete_many({
            "kb_id": kb_id,
            "chat_id": chat_id,
            "user_id": user_id
        })
        logger.info(f"Deleted {embeddings_result.deleted_count} embeddings for kb_id: {kb_id}")

        # Step 5: Remove the knowledge base entry
        kb_result = await kb_collection.delete_one(kb_query)
        if kb_result.deleted_count == 1:
            logger.info(f"Deleted knowledge base entry for kb_id: {kb_id}")
        else:
            logger.warning(f"No knowledge base entry deleted for kb_id: {kb_id}")

        # Step 6: Update the chat's shared_knowledge_bases
        chat_update_result = await chats_collection.update_one(
            {"_id": ObjectId(chat_id), "user_id": user_id},
            {"$pull": {"shared_knowledge_bases": kb_id}}
        )
        if chat_update_result.modified_count > 0:
            logger.info(f"Removed kb_id {kb_id} from chat {chat_id}'s shared_knowledge_bases")
        else:
            logger.debug(f"No update needed for chat {chat_id}'s shared_knowledge_bases")

        return {"status": "success", "message": f"Successfully removed document and associated data for kb_id: {kb_id}"}

    except Exception as e:
        logger.error(f"Error removing document for kb_id {kb_id}: {str(e)}")
        return {"status": "error", "message": f"Failed to remove document: {str(e)}"}
    
    finally:
        logger.info(f"Removed kb_id {kb_id} from chat {chat_id}'s shared_knowledge_bases")

        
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

async def insert_quran_verses(
    body,
    embedding_model_name: str = "llama3.1"
) -> Dict:
     # Step 1: Preprocess the Arabic text
    transformed = []
    # Remove leading zeros from index
    cleaned_index = str(int(body.index.lstrip("0")))
    for verse_key, verse_text in body.verse.items():
        # Extract verse number from key (e.g., "verse_1" -> 1)
        verse_number = int(verse_key.split("_")[1])
        # Create new verse object
        verse_obj = {
            "text": verse_text,
            "surah_name": body.name,
            "surah_index": cleaned_index,
            "verse_number": verse_number,
        }
        transformed.append(verse_obj)
    
    try:
        # Step 2: Process the verses and generate embeddings
        chunked_docs = []
        processor = DocumentProcessor('', '')
        for verse in transformed:
            content = processor.preprocess_arabic_text( verse["text"])
            metadata = {
                "surah_name": verse["surah_name"],
                "surah_index": verse["surah_index"],
                "verse_number": verse["verse_number"],
                "original_verse": verse["text"]
            }
            chunked_docs.append({
                "content": content,
                "metadata": {
                    **metadata,
                    "embedding_model": embedding_model_name,
                    "timestamp": datetime.utcnow()
                }
            })

        # Step 4: Generate embeddings for the chunks
        chunk_texts = [chunk["content"] for chunk in chunked_docs]
        embeddings = await embedding_handler.generate_embeddings(chunk_texts)

        # Step 5: Store the embeddings in the database
        embeddings_collection = db[f"quran_embeddings_{embedding_model_name}"]
        embeddings_to_store = [
            {
                "_id": ObjectId(),
                "text": chunk["content"],
                "embedding": embedding.tolist(),
                "deactivated": False,
                "createdAt": datetime.utcnow(),
                "metadata": {
                    **chunk["metadata"],
                }
            }
            for chunk, embedding in zip(chunked_docs, embeddings)
        ]

        await embeddings_collection.insert_many(embeddings_to_store)
        await _build_faiss_index(embeddings, [str(doc["_id"]) for doc in embeddings_to_store], body.name, body.index)
        
        # Step 6: Insert the Quran verses into the Quran_Verses collection
        Quran_Verses = db["Quran_Verses"]
        await Quran_Verses.insert_many(transformed)
        logger.info(f"Inserted {len(transformed)} Quran verses into the database")
        
        # Step 7: Return a success message
        return { "message": "Quran verses inserted successfully and Embeddings were geenerated" }

    except Exception as e:
        logger.error(f"Error inserting Quran verses: {str(e)}")
        raise
    
    
    
async def search_quran_verses(
    prompt: str,
    model_name: str = "llama3.1",
    top_k: int = 5,
    similarity_threshold: float = 0.7
) -> List[dict]:
    try:
        # Defensive check: Ensure prompt is a meaningful string
        if not isinstance(prompt, str) or not prompt.strip() or re.match(r'^[0-9a-f]{24}$', prompt):
            logger.error(f"Invalid prompt received: {prompt}. It looks like an ID, which might indicate an argument mismatch.")
            raise ValueError("Prompt must be a non-empty string and not an ID-like value.")
        # Check if the prompt is in Arabic
        is_arabic = bool(re.search(r'[\u0600-\u06FF]', prompt))
        logger.debug(f"Prompt: '{prompt}', Is Arabic: {is_arabic}")
        if not is_arabic:
            logger.error(f"Prompt is not in Arabic: {prompt}")
            raise ValueError("Prompt must be in Arabic")
        
        # Step 0: Normalize and fetch the surah_name and surah_index
        processor = DocumentProcessor('', '')
        normalized_prompt = processor.preprocess_arabic_text(prompt)
        logger.debug(f"Normalized prompt: '{normalized_prompt}'")
        
        quran_verses_collection = db["Quran_Verses"]
        quran_verse = await quran_verses_collection.find_one({"text": {"$in": [prompt, normalized_prompt]}})
        if not quran_verse:
            logger.warning(f"Prompt not found in Quran verses: {prompt}")
            # Proceed with embedding search even if no exact match
            surah_name = None
            surah_index = None
            formatted_surah_index = None
        else:
            # Extract surah_name and surah_index
            surah_name = quran_verse["surah_name"]
            surah_index = quran_verse["surah_index"]
            try:
                surah_index_num = int(surah_index)
                if 0 < surah_index_num < 9:
                    formatted_surah_index = f"00{surah_index_num}"
                elif 9 <= surah_index_num < 99:
                    formatted_surah_index = f"0{surah_index_num}"
                else:
                    formatted_surah_index = str(surah_index_num)
            except ValueError:
                logger.error(f"Invalid surah_index format: {surah_index}")
                raise ValueError("surah_index must be a valid number")
            logger.debug(f"Surah Name: {surah_name}, Surah Index: {formatted_surah_index}")
        
        # Step 0: Check from embeddings collection
        embeddings_collection = db[f"quran_embeddings_{model_name}"]
        existing_embedding = await embeddings_collection.find_one({
            "text": normalized_prompt,
          })
        if existing_embedding:
            logger.debug(f"Found existing embedding for prompt: {normalized_prompt}")
            return [{
                "text": quran_verse["text"],
                "distance": 100,
                "surah_name": surah_name,
                "surah_index": surah_index,
                "ayat_number": quran_verse.get("verse_number", 1)
            }]
        # Step 1: Generate the query embedding for the prompt
        query_embedding = await embedding_handler.generate_embeddings_quran([normalized_prompt])
        query_embedding = query_embedding.astype('float32')
        faiss.normalize_L2(query_embedding)
        logger.debug(f"Query embedding generated: {query_embedding.shape}")

        # Step 2: Load the FAISS index and search for similar embeddings
        result = []
        if surah_name and formatted_surah_index:
            index_path = os.path.join(FAISS_INDEX_DIR, f"{surah_name}_{formatted_surah_index}_hnsw.index")
            mapping_path = os.path.join(FAISS_INDEX_DIR, f"{surah_name}_{formatted_surah_index}_id_mapping.json")

            if not os.path.exists(index_path) or not os.path.exists(mapping_path):
                logger.warning(f"Index or mapping not found for {surah_name}_{formatted_surah_index}")
                if quran_verse:
                    # Fallback to exact match
                    result.append({
                        "text": quran_verse["text"],
                        "distance": 0,
                        "surah_name": surah_name,
                        "surah_index": surah_index,
                        "ayat_number": quran_verse.get("verse_number", 1)
                    })
                return result

            # Load the FAISS index
            index = faiss.read_index(index_path)
            if hasattr(faiss, "StandardGpuResources") and torch.cuda.is_available():
                gpu_index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index)
                distances, indices = gpu_index.search(query_embedding, top_k * 5)
            else:
                distances, indices = index.search(query_embedding, top_k * 5)

            async with aiofiles.open(mapping_path, 'r') as f:
                doc_ids = json.loads(await f.read())
            
            logger.debug(f"Loaded index with {index.ntotal} embeddings, doc_ids: {len(doc_ids)}")
            logger.debug(f"Search results - distances: {distances[0]}, indices: {indices[0]}")

            # Step 3: Filter results based on similarity threshold
            valid_results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx != -1 and idx < len(doc_ids):
                    similarity = max(0, 1 - (dist * dist / 2))
                    # logger.debug(f"Idx: {idx}, Distance: {dist}, Similarity: {similarity}")
                    if similarity >= similarity_threshold:
                        valid_results.append((dist, idx, similarity))

            if not valid_results:
                logger.warning(f"No chunks met similarity threshold {similarity_threshold} for model name: {model_name}")
                if quran_verse:
                    # Fallback to exact match
                    result.append({
                        "text": quran_verse["text"],
                        "distance": 0,
                        "surah_name": surah_name,
                        "surah_index": surah_index,
                        "ayat_number": quran_verse.get("verse_number", 1)
                    })
                return result

            # Step 4: Sort by distance and select top results
            valid_results = sorted(valid_results, key=lambda x: x[0])  # Sort by distance (ascending)
            
            # Get the top similarity for filtering
            top_similarity = valid_results[0][2]
            similarity_margin = top_similarity * 0.95  # Relaxed to 95%
            
            filtered_results = [
                (dist, idx) for dist, idx, sim in valid_results
                if sim >= similarity_margin
            ][:top_k]

            if not filtered_results:
                logger.warning(f"No chunks within similarity margin {similarity_margin}")
                if quran_verse:
                    # Fallback to exact match
                    result.append({
                        "text": quran_verse["text"],
                        "distance": 0.0,
                        "surah_name": surah_name,
                        "surah_index": surah_index,
                        "ayat_number": quran_verse.get("verse_number", 1)
                    })
                return result

            top_indices = [idx for _, idx in filtered_results]
            top_doc_ids = [ObjectId(doc_ids[idx]) for idx in top_indices]
            logger.debug(f"Top doc IDs: {top_doc_ids}")

            # Step 5: Fetch the corresponding chunks
            embeddings_collection = db[f"quran_embeddings_{model_name}"]
            main_chunks = await embeddings_collection.find({
                "_id": {"$in": top_doc_ids},
            }).to_list(length=None)
            logger.debug(f"Retrieved {len(main_chunks)} main chunks")

            # Step 6: Map chunks to their distances and validate
            doc_id_to_distance = {ObjectId(doc_ids[idx]): dist for dist, idx in filtered_results}
            for chunk in main_chunks:
                doc_id = chunk["_id"]
                if doc_id in doc_id_to_distance:
                    chunk_text = chunk["text"]
                    # Validate relevance by comparing normalized texts
                    normalized_chunk = processor.preprocess_arabic_text(chunk_text)
                    if normalized_chunk == normalized_prompt:
                        distance = 100  # Exact match
                    else:
                        distance = (doc_id_to_distance[doc_id]*100)
                    result.append({
                        "text": chunk_text,
                        "distance": float(distance),
                        "surah_name": surah_name,
                        "surah_index": surah_index,
                        "ayat_number": chunk["metadata"].get("verse_number", 1)
                    })

        # If no results and exact match exists, use it
        if not result and quran_verse:
            result.append({
                "text": quran_verse["text"],
                "distance": 0.0,
                "surah_name": surah_name,
                "surah_index": surah_index,
                "ayat_number": quran_verse.get("verse_number", 1)
            })

        logger.info(f"Returning {len(result)} chunks with text and distance")
        return result
    
    except Exception as e:
        logger.error(f"Error retrieving Quran verses: {str(e)}")
        raise

async def process_quran_array(input_file: str, output_file: str, model_name: str = "llama3.1", top_k: int = 5):
    """
    Process a Quran verse array, search for matches using search_quran_verses, and write results to a JSON file.
    
    Args:
        input_file (str): Path to the input JSON file containing the Quran verse array.
        output_file (str): Path to the output JSON file to store the results.
        db (AsyncIOMotorDatabase): MongoDB database instance.
        model_name (str): Model name for embeddings (default: "llama3.1").
        top_k (int): Number of top results to retrieve from search_quran_verses.
    """
    # Load the input JSON array
    async with aiofiles.open(input_file, 'r', encoding='utf-8') as f:
        quran_array = json.loads(await f.read())
    
    logger.info(f"Loaded {len(quran_array)} verses from {input_file}")
    
    # Initialize results list
    results = []
    
    # Iterate through each verse in the array
    for index, verse in enumerate(quran_array, start=1):
        text = verse.get("text", "").strip()
        number = verse.get("number", index)
        
        if not text:
            logger.warning(f"Skipping verse at index {index} due to empty text")
            continue
            
        logger.debug(f"Processing verse {index}: {text[:50]}...")
        
        # Call search_quran_verses
        try:
            search_results = await search_quran_verses(
                prompt=text,
                model_name=model_name,
                top_k=top_k
            )
        except Exception as e:
            logger.error(f"Error searching for verse {index}: {str(e)}")
            search_results = []
        
        # Process search results
        for search_result in search_results:
            results.append({
                "text_from_array": text,
                "matched": search_result["text"],
                "distance": search_result["distance"],
                "number": number,
                "reference": f"{search_result['surah_name']}:{search_result['ayat_number']}"
            })
        
        # Log progress
        if index % 100 == 0:
            logger.info(f"Processed {index} verses")
    
    # Write results to output JSON file
    async with aiofiles.open(output_file, 'w', encoding='utf-8') as f:
        await f.write(json.dumps(results, ensure_ascii=False, indent=2))
    
    logger.info(f"Written {len(results)} results to {output_file}")

def cleanup_temp_dir(temp_dir: str):
    """
    Clean up the temporary directory and its contents.
    
    Args:
        temp_dir (str): Path to the temporary directory to clean up.
    """
    try:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
            logger.debug(f"Cleaned up temporary directory: {temp_dir}")
    except Exception as e:
        logger.error(f"Error cleaning up temporary directory {temp_dir}: {str(e)}")  
        
async def calculate_embeddings(text1: str, text2: str):
    """
    Calculate the cosine similarity between two text embeddings.
    
    Args:
        text1 (str): First text input.
        text2 (str): Second text input.
    
    Returns:
        float: Cosine similarity score between the two embeddings.
    """
    try:
        processor = LLMEmbeddingProcessor()
        # Generate embeddings for both texts
        embedding1 = await processor.generate_query_embedding(text1)
        embedding2 = await processor.generate_query_embedding(text2)
        print(f"EMBEDDINGS 1: {embedding1}")
        print(f"EMBEDDINGS 2: {embedding2}")
        # Calculate cosine similarity
        distance = processor.calculate_cosine_distance(embedding1, embedding2)
        print(f"Cosine distance between prompts: {distance}")
        return float(distance)
    except Exception as e:
        logger.error(f"Error calculating embeddings: {str(e)}")
        raise       