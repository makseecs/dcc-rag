import os
import shutil
import aiohttp
import torch
import re
import jwt
import json
import aiofiles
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
from app.core.services.llm_embeddings import LLMEmbeddingHandler, LLMEmbeddingProcessor

nltk.download('punkt')

import logging

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

FAISS_INDEX_DIR = os.path.join(os.getcwd(), "faiss_indexes")
os.makedirs(FAISS_INDEX_DIR, exist_ok=True)

mongo_client = MongoClient(settings.MONGO_URI)
mongo_db = mongo_client["knowledge_base"]
mongo_collection = mongo_db["documents"]

embedding_handler = LLMEmbeddingHandler()
DIMENSION = embedding_handler.dimension

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    
async def split_document_into_chunks(documents: List[Dict], embedding_model_name: str = settings.MODEL_NAME) -> List[Dict]:
    try:
        chunked_docs = []
        for doc in documents:
            content = doc["content"]
            language = detect(content)
            logger.debug(f"Detected language: {language}")

            if language == "ar":
                separator_pattern = r'\(\d+/\d+\)'
                parts = re.split(f'({separator_pattern})', content)
                chunks = []
                current_chunk = ""

                for part in parts:
                    if re.match(separator_pattern, part):
                        if current_chunk.strip():
                            chunks.append(current_chunk.strip())
                        current_chunk = part
                    else:
                        current_chunk += part

                if current_chunk.strip():
                    chunks.append(current_chunk.strip())

                logger.debug(f"Number of chunks after splitting: {len(chunks)}")
                if len(chunks) <= 1:
                    chunks = [para.strip() for para in re.split(r'\n\s*\n|[\u061f\u060c]\s*\n', content) if para.strip()]
                logger.debug(f"Number of chunks after Arabic split: {len(chunks)}")
                
            else:
                paragraphs = re.split(r'\n\s*\n|[.!?]\s*\n', content)
                chunks = [para.strip() for para in paragraphs if para.strip()]
                if not chunks:
                    logger.debug("No paragraphs from double newline split, trying single newline")
                    chunks = [p.strip() for p in content.split('\n') if p.strip()]
                logger.debug(f"Number of chunks after splitting (non-Arabic): {len(chunks)}")

            if not chunks:
                logger.warning("No chunks produced")
                continue

            chunk_embeddings = await embedding_handler.generate_embeddings(chunks)
            page_number = doc["metadata"].get("page_number", 1)

            for chunk_num, (chunk, embedding) in enumerate(zip(chunks, chunk_embeddings)):
                chunked_docs.append({
                    "content": chunk,
                    "embedding": embedding.tolist(),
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
        
        # Clean up any existing temporary chunks to prevent accumulation
        await db.embeddings.delete_many({
            "chat_id": chat_id,
            "user_id": user_id,
            "metadata.file_name": file_name,
            "kb_id": f"temp_{file_name}"
        })
        
        # Process the file, which stores chunks with embeddings in the embeddings collection
        extracted_text = await processor.process_file(file_name, file_content, file_type, language)
        logger.debug(f"Extracted text length: {len(extracted_text)} characters")
        
        # Save the file to the server
        server_file_path = await save_file_to_server(file_content, file_name, user_id)
        
        # Retrieve chunks stored by DocumentProcessor
        chunks = await db.embeddings.find({
            "chat_id": chat_id,
            "user_id": user_id,
            "metadata.file_name": file_name,
            "kb_id": f"temp_{file_name}"
        }).to_list(length=None)
        
        if not chunks:
            logger.warning(f"No chunks found for file: {file_name}, falling back to split_document_into_chunks")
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
            # Convert split_document_into_chunks format to embeddings collection format
            chunks = [
                {
                    "_id": ObjectId(),
                    "text": chunk["content"],
                    "embedding": chunk["embedding"],
                    "chat_id": chat_id,
                    "user_id": user_id,
                    "kb_id": f"temp_{file_name}",
                    "deactivated": False,
                    "createdAt": datetime.utcnow(),
                    "metadata": chunk["metadata"]
                }
                for chunk in chunks
            ]
            if chunks:
                await db.embeddings.insert_many(chunks)
        
        # Create knowledge base entry
        kb_data = KnowledgeBase(
            user_id=user_id,
            chat_id=chat_id,
            name=file_name,
            content="\n".join([chunk["text"] for chunk in chunks]),
            file_name=file_name,
            file_path=server_file_path,
            created_at=datetime.now(),
            shared_with_chats=[chat_id],
            deactivated=False,
            embedding_modal=embedding_model_name or settings.MODEL_NAME
        ).dict()
        
        result = await db.knowledge_bases.insert_one(kb_data)
        kb_id = str(result.inserted_id)

        # Update chunks with the final kb_id
        await db.embeddings.update_many(
            {
                "chat_id": chat_id,
                "user_id": user_id,
                "metadata.file_name": file_name,
                "kb_id": f"temp_{file_name}"
            },
            {"$set": {"kb_id": kb_id}}
        )

        # Ensure chat exists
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

        logger.info(f"Stored {len(chunks)} embeddings for kb_id: {kb_id}")
        return {"kb_id": kb_id}
    except Exception as e:
        logger.error(f"Error processing document: {str(e)}", exc_info=True)
        raise

async def retrieve_relevant_chunks(prompt: str, chat_id: str, user_id: str, model_name: str, top_k: int = 5, similarity_threshold: float = 0.5) -> List[str]:
    try:
        if not isinstance(prompt, str) or not prompt.strip() or re.match(r'^[0-9a-f]{24}$', prompt):
            logger.error(f"Invalid prompt received: {prompt}")
            raise ValueError("Prompt must be a non-empty string and not an ID-like value.")

        is_arabic = bool(re.search(r'[\u0600-\u06FF]', prompt))

        modified_prompt = prompt
        quran_references = []

        if is_arabic:
            logger.info("Processing Arabic prompt")
            processor = DocumentProcessor(chat_id=chat_id, user_id=user_id)

            # Step 1: Extract complete Quranic ayats from the prompt
            # Pattern to match continuous Arabic text with Quranic symbols, diacritics, spaces, and newlines
            arabic_pattern = r'[\u0600-\u06FF\u0610-\u061A\u064B-\u065F\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED\s\n]+(?:[\u0600-\u06FF\u0610-\u061A\u064B-\u065F\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED\s\n]+[\u061B\u061F\u060C\u06DD]?)*'
            potential_ayats = re.findall(arabic_pattern, prompt, re.MULTILINE | re.DOTALL)

            # Step 2: Check each ayat for Quran verses
            try:
                quran_results = []
                for ayat in potential_ayats:
                    ayat = ayat.strip()
                    print(f"Found potential ayat: '{ayat}'")
                    if len(ayat) < 20:  # Increased threshold to avoid non-ayat text
                        continue

                    logger.debug(f"Searching for ayat: ...'")
                    ayat_results = await search_quran_verses(prompt=ayat)
                    logger.debug(f"Quran search for ayat ...' returned {len(ayat_results)} results")
                    quran_results.extend(ayat_results)

                # Step 3: Process found ayats and update prompt
                if quran_results:
                    for result in quran_results:
                        verse_text = result["text"]
                        surah_name = result["surah_name"]
                        surah_index = result["surah_index"]
                        ayat_number = result["ayat_number"]
                        verse_id = result["verse_id"]

                        logger.debug(f"Matched verse...' with ID: {verse_id}")

                        # Replace the verse text in the prompt if it exists
                        if verse_text in modified_prompt:
                            modified_prompt = modified_prompt.replace(verse_text, verse_text)
                            logger.debug(f"Verse '...' found in prompt, keeping as is")
                        else:
                            logger.debug(f"Verse '...' not found in prompt, attempting replacement")
                            # Replace similar text segments
                            modified_prompt = re.sub(
                                r'[\u0600-\u06FF\u0610-\u061A\u064B-\u065F\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED\s\n]+',
                                lambda m: verse_text if m.group(0).strip() in verse_text or verse_text in m.group(0).strip() else m.group(0),
                                modified_prompt,
                                flags=re.MULTILINE | re.DOTALL
                            )
                            logger.debug(f"Updated prompt after replacement")

                        reference = f"سورة {surah_name} ({surah_index}:{ayat_number})"
                        quran_references.append(reference)
                        logger.debug(f"Added reference: {reference}")

                else:
                    logger.warning("No Quran verses found in any ayats")

            except Exception as e:
                logger.warning(f"Quran verse search failed: {str(e)}, proceeding with original prompt")

            # Step 4: Process triliterization for Arabic prompt
            root_extractor = ArabicRootExtractor()
            triliterization_words = await root_extractor.perform_triliterization(modified_prompt)
            logger.debug(f"Triliterization words: {len(triliterization_words)}")

            if triliterization_words:
                logger.info("Processing triliterization_words with LLM")
                llm_response_key_value = []

                for word_item in triliterization_words:
                    key = word_item.get('key', '')
                    value = word_item.get('value', '')
                    word_count = word_item.get('word_count', 0)

                    if not key or not value:
                        logger.debug(f"Skipping invalid triliterization item: {word_item}")
                        continue

                    references_text = "\n".join([f"- {ref}" for ref in quran_references]) if quran_references else "لا توجد مراجع قرآنية"
                    llm_prompt = (
                        f"This is a detailed explanation of the word '{key}'. "
                        f"Extract its meaning from the following text: '{value}'. "
                        f"Provide a comprehensive meaning without removing any relevant details. "
                        f"If relevant, include the following Quranic references in the response:\n{references_text}"
                    )
                    logger.debug(f"Created LLM prompt for word '{key}'")

                    llm_response = await call_llm(llm_prompt, model_name=model_name)
                    llm_response_key_value.append({
                        'key': key,
                        'value': llm_response
                    })
                    logger.debug(f"Added LLM response for word '{key}'")

                if llm_response_key_value:
                    logger.info(f"Constructing response from {len(llm_response_key_value)} LLM responses")
                    response = f"السؤال: {modified_prompt}\n\n"
                    response += "المعلومات المستردة:\n"
                    for item in llm_response_key_value:
                        response += f"- كلمة '{item['key']}': {item['value']}\n"
                    if quran_references:
                        response += "\nالمراجع القرآنية:\n"
                        for ref in quran_references:
                            response += f"- {ref}\n"
                    relevant_chunks = [response]
                    logger.debug(f"Constructed response:")
                    return relevant_chunks

                logger.info("No valid LLM responses; falling back to embedding-based search")

            cleaned_prompt = processor.preprocess_arabic_text(modified_prompt)
            logger.debug(f"Cleaned prompt: '{cleaned_prompt}'")
            words = cleaned_prompt.split()
            logger.debug(f"Words extracted from prompt")

            chunks_key_values_collection = db["chunks_key_values"]
            word_values = []
            matched_words = set()

            for word in words:
                if not word or re.match(r'^[?*+.|(){}\[\]\\^$<>]+$', word) or re.search(r'[\(\[\{]\d*$', word):
                    logger.debug(f"Skipping invalid word: '{word}'")
                    continue

                logger.debug(f"Searching for word: '{word}' in chunks_key_values_collection")
                escaped_word = re.escape(word)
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

            if word_values:
                logger.info(f"Found values for {len(word_values)} words: {matched_words}")
                response = f"السؤال: {modified_prompt}\n\n"
                response += "المعلومات المستردة:\n"
                for word, value in word_values:
                    response += f"- كلمة '{word}': {value}\n"
                if quran_references:
                    response += "\nالمراجع القرآنية:\n"
                    for ref in quran_references:
                        response += f"- {ref}\n"
                relevant_chunks = [response]
                logger.debug(f"Constructed response: ...")
                return relevant_chunks[:top_k * 3]

            logger.info("No chunks found in chunks_key_values_collection; falling back to embedding-based search")

        logger.info("Proceeding with embedding-based search")
        query_embedding = await embedding_handler.generate_embeddings([modified_prompt])
        query_embedding = query_embedding.astype('float32')
        query_embedding /= np.linalg.norm(query_embedding, axis=1, keepdims=True)
        logger.debug(f"Query embedding generated: {query_embedding.shape}")

        kb_docs = await db.knowledge_bases.find({"chat_id": chat_id, "user_id": user_id, "deactivated": False}).to_list(length=None)
        if not kb_docs:
            logger.info(f"No knowledge bases found for chat_id: {chat_id}")
            return []

        relevant_chunks = []
        seen_chunks = set()
        embeddings_collection = db["embeddings"]

        for kb_doc in kb_docs:
            kb_id = str(kb_doc["_id"])
            chunks = await embeddings_collection.find({
                "chat_id": chat_id,
                "kb_id": kb_id,
                "deactivated": False
            }).to_list(length=None)
            logger.debug(f"Retrieved {len(chunks)} chunks for kb_id: {kb_id}")

            if not chunks:
                continue

            chunk_embeddings = np.array([chunk["embedding"] for chunk in chunks], dtype=np.float32)
            chunk_embeddings /= np.linalg.norm(chunk_embeddings, axis=1, keepdims=True)
            similarities = np.dot(chunk_embeddings, query_embedding.T).flatten()
            logger.debug(f"Computed similarities: {similarities.shape}")

            scored_chunks = [
                (sim, chunk) for sim, chunk in zip(similarities, chunks)
                if sim >= similarity_threshold
            ]
            scored_chunks = sorted(scored_chunks, key=lambda x: x[0], reverse=True)[:top_k]

            for sim, chunk in scored_chunks:
                if chunk["_id"] in seen_chunks:
                    continue

                chunk_num = chunk["metadata"]["chunk_number"]
                embedding_model = chunk["metadata"]["embedding_model"]

                prev_chunk = await embeddings_collection.find_one({
                    "chat_id": chat_id,
                    "kb_id": kb_id,
                    "metadata.chunk_number": chunk_num - 1,
                    "metadata.embedding_model": embedding_model,
                    "deactivated": False
                })

                next_chunk = await embeddings_collection.find_one({
                    "chat_id": chat_id,
                    "kb_id": kb_id,
                    "metadata.chunk_number": chunk_num + 1,
                    "metadata.embedding_model": embedding_model,
                    "deactivated": False
                })

                if prev_chunk and prev_chunk["_id"] not in seen_chunks:
                    relevant_chunks.append(prev_chunk["text"])
                    seen_chunks.add(prev_chunk["_id"])
                    logger.debug(f"Added previous chunk: {prev_chunk['_id']}")

                relevant_chunks.append(chunk["text"])
                seen_chunks.add(chunk["_id"])
                logger.debug(f"Added main chunk: {chunk['_id']} (similarity: {sim})")

                if next_chunk and next_chunk["_id"] not in seen_chunks:
                    relevant_chunks.append(next_chunk["text"])
                    seen_chunks.add(next_chunk["_id"])
                    logger.debug(f"Added next chunk: {next_chunk['_id']}")

        if quran_references and relevant_chunks:
            relevant_chunks[-1] += "\n\nالمراجع القرآنية:\n" + "\n".join([f"- {ref}" for ref in quran_references])
            logger.debug(f"Appended Quran references to last chunk")

        logger.info(f"Retrieved {len(relevant_chunks)} relevant chunks with context")
        return relevant_chunks[:top_k * 3]
    except Exception as e:
        logger.error(f"Error retrieving chunks: {str(e)}")
        raise
    
async def call_llm(prompt: str, model_name: str = settings.MODEL_NAME, max_tokens: int = 4096, temperature: float = 0.7, timeout: int = 60) -> str:
    try:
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
                timeout=aiohttp.ClientTimeout(total=timeout)
            ) as response:
                if response.status != 200:
                    logger.error(f"Ollama API error: {response.status}")
                    raise Exception(f"Ollama API error: {response.status}")
                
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
    similarity_threshold: float = 0.5,
    similarity_margin: float = 0.95
) -> List[Dict]:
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

        # Step 0: Normalize the prompt
        processor = DocumentProcessor(chat_id='quran_search', user_id='system')
        normalized_prompt = processor.preprocess_arabic_text(prompt)
        logger.debug(f"Normalized prompt: '{normalized_prompt}'")

        # Step 1: Check for exact match in Quran_Verses collection
        quran_verses_collection = db["Quran_Verses"]
        quran_verse = await quran_verses_collection.find_one({"text": {"$in": [prompt, normalized_prompt]}})
        surah_name = None
        surah_index = None
        formatted_surah_index = None

        if quran_verse:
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

        # Step 2: Check embeddings collection for exact match
        embeddings_collection = db[f"quran_embeddings_{model_name}"]
        existing_embedding = await embeddings_collection.find_one({"text": {"$regex":normalized_prompt, "$options": "i"}})
        if existing_embedding:
            logger.debug(f"Found existing embedding for prompt: {normalized_prompt}")
            return [{
                "text": existing_embedding["text"],
                "distance": 100.0,
                "surah_name": existing_embedding["metadata"].get("surah_name", surah_name or "Unknown"),
                "surah_index": existing_embedding["metadata"].get("surah_index", surah_index or "Unknown"),
                "ayat_number": existing_embedding["metadata"].get("verse_number", 1),
                "verse_id": str(existing_embedding["_id"])
            }]

        # Step 3: Generate query embedding using generate_embeddings
        try:
            query_embeddings = await embedding_handler.generate_embeddings([normalized_prompt])
            query_embedding = query_embeddings[0].astype('float32')
            faiss.normalize_L2(query_embedding.reshape(1, -1))
            logger.debug(f"Query embedding generated: {query_embedding.shape}")
        except Exception as e:
            logger.error(f"Failed to generate query embedding: {str(e)}")
            if quran_verse:
                return [{
                    "text": quran_verse["text"],
                    "distance": 0.0,
                    "surah_name": surah_name,
                    "surah_index": surah_index,
                    "ayat_number": quran_verse.get("verse_number", 1),
                    "verse_id": str(quran_verse["_id"])
                }]
            raise ValueError(f"Embedding generation failed: {str(e)}")

        # Step 4: Load FAISS index and search
        result = []
        if surah_name and formatted_surah_index:
            index_path = os.path.join(FAISS_INDEX_DIR, f"{surah_name}_{formatted_surah_index}_hnsw.index")
            mapping_path = os.path.join(FAISS_INDEX_DIR, f"{surah_name}_{formatted_surah_index}_id_mapping.json")

            if not os.path.exists(index_path) or not os.path.exists(mapping_path):
                logger.warning(f"Index or mapping not found for {surah_name}_{formatted_surah_index}")
                if quran_verse:
                    result.append({
                        "text": quran_verse["text"],
                        "distance": 0.0,
                        "surah_name": surah_name,
                        "surah_index": surah_index,
                        "ayat_number": quran_verse.get("verse_number", 1),
                        "verse_id": str(quran_verse["_id"])
                    })
                return result

            try:
                index = faiss.read_index(index_path)
                logger.debug(f"Loaded FAISS index: {index_path} with {index.ntotal} embeddings")
            except Exception as e:
                logger.error(f"Failed to load FAISS index {index_path}: {str(e)}")
                if quran_verse:
                    result.append({
                        "text": quran_verse["text"],
                        "distance": 0.0,
                        "surah_name": surah_name,
                        "surah_index": surah_index,
                        "ayat_number": quran_verse.get("verse_number", 1),
                        "verse_id": str(quran_verse["_id"])
                    })
                return result

            try:
                async with aiofiles.open(mapping_path, 'r') as f:
                    doc_ids = json.loads(await f.read())
                logger.debug(f"Loaded mapping: {mapping_path} with {len(doc_ids)} IDs")
            except Exception as e:
                logger.error(f"Failed to load mapping {mapping_path}: {str(e)}")
                if quran_verse:
                    result.append({
                        "text": quran_verse["text"],
                        "distance": 0.0,
                        "surah_name": surah_name,
                        "surah_index": surah_index,
                        "ayat_number": quran_verse.get("verse_number", 1),
                        "verse_id": str(quran_verse["_id"])
                    })
                return result

            try:
                if TORCH_AVAILABLE and torch.cuda.is_available():
                    gpu_index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index)
                    distances, indices = gpu_index.search(query_embedding.reshape(1, -1), top_k * 5)
                else:
                    distances, indices = index.search(query_embedding.reshape(1, -1), top_k * 5)
                logger.debug(f"FAISS search results - distances: {distances[0]}, indices: {indices[0]}")
            except Exception as e:
                logger.error(f"FAISS search failed: {str(e)}")
                if quran_verse:
                    result.append({
                        "text": quran_verse["text"],
                        "distance": 0.0,
                        "surah_name": surah_name,
                        "surah_index": surah_index,
                        "ayat_number": quran_verse.get("verse_number", 1),
                        "verse_id": str(quran_verse["_id"])
                    })
                return result

            # Step 5: Filter results
            valid_results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx != -1 and idx < len(doc_ids):
                    similarity = max(0, 1 - (dist * dist / 2))
                    if similarity >= similarity_threshold:
                        valid_results.append((dist, idx, similarity))
                        logger.debug(f"Idx: {idx}, Distance: {dist}, Similarity: {similarity}")

            if not valid_results:
                logger.warning(f"No chunks met similarity threshold {similarity_threshold} for model: {model_name}")
                if quran_verse:
                    result.append({
                        "text": quran_verse["text"],
                        "distance": 0.0,
                        "surah_name": surah_name,
                        "surah_index": surah_index,
                        "ayat_number": quran_verse.get("verse_number", 1),
                        "verse_id": str(quran_verse["_id"])
                    })
                return result

            # Step 6: Sort and filter by similarity margin
            valid_results = sorted(valid_results, key=lambda x: x[0])
            top_similarity = valid_results[0][2]
            similarity_margin_threshold = top_similarity * similarity_margin
            filtered_results = [
                (dist, idx) for dist, idx, sim in valid_results
                if sim >= similarity_margin_threshold
            ][:top_k]

            if not filtered_results:
                logger.warning(f"No chunks within similarity margin {similarity_margin_threshold}")
                if quran_verse:
                    result.append({
                        "text": quran_verse["text"],
                        "distance": 0.0,
                        "surah_name": surah_name,
                        "surah_index": surah_index,
                        "ayat_number": quran_verse.get("verse_number", 1),
                        "verse_id": str(quran_verse["_id"])
                    })
                return result

            top_indices = [idx for _, idx in filtered_results]
            top_doc_ids = [ObjectId(doc_ids[idx]) for idx in top_indices]
            logger.debug(f"Top doc IDs: {top_doc_ids}")

            # Step 7: Fetch chunks from embeddings collection
            try:
                main_chunks = await embeddings_collection.find({
                    "_id": {"$in": top_doc_ids},
                }).to_list(length=None)
                logger.debug(f"Retrieved {len(main_chunks)} main chunks")
            except Exception as e:
                logger.error(f"Failed to fetch chunks from embeddings collection: {str(e)}")
                if quran_verse:
                    result.append({
                        "text": quran_verse["text"],
                        "distance": 0.0,
                        "surah_name": surah_name,
                        "surah_index": surah_index,
                        "ayat_number": quran_verse.get("verse_number", 1),
                        "verse_id": str(quran_verse["_id"])
                    })
                return result

            # Step 8: Map chunks to distances and validate
            doc_id_to_distance = {ObjectId(doc_ids[idx]): dist for dist, idx in filtered_results}
            for chunk in main_chunks:
                doc_id = chunk["_id"]
                if doc_id in doc_id_to_distance:
                    chunk_text = chunk["text"]
                    normalized_chunk = processor.preprocess_arabic_text(chunk_text)
                    if normalized_chunk == normalized_prompt:
                        distance = 100.0
                    else:
                        distance = doc_id_to_distance[doc_id] * 100
                    result.append({
                        "text": chunk_text,
                        "distance": float(distance),
                        "surah_name": chunk["metadata"].get("surah_name", surah_name or "Unknown"),
                        "surah_index": chunk["metadata"].get("surah_index", surah_index or "Unknown"),
                        "ayat_number": chunk["metadata"].get("verse_number", 1),
                        "verse_id": str(doc_id)
                    })

        # Step 9: Fallback to exact match if no results
        if not result and quran_verse:
            result.append({
                "text": quran_verse["text"],
                "distance": 0.0,
                "surah_name": surah_name,
                "surah_index": surah_index,
                "ayat_number": quran_verse.get("verse_number", 1),
                "verse_id": str(quran_verse["_id"])
            })

        logger.info(f"Returning {len(result)} Quran verses with text and distance")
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