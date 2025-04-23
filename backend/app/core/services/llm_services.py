import os
import asyncio
import torch
import aiohttp
import aiofiles
import re
import logging
import json
import ollama
import tiktoken
import numpy as np
from numpy import dot
from numpy.linalg import norm

from typing import AsyncGenerator, List, Optional, Tuple, Union, Dict

from sentence_transformers import SentenceTransformer, util

from bson import ObjectId

from app.core.services.llm_embeddings import LLMEmbeddingHandler
from app.core.services.knowledge_base_service import retrieve_relevant_chunks
from app.core.config import settings, db
from app.core.models import ChatMessage
from datetime import datetime
sessions: dict[str, ChatMessage] = {}
ollama.base_url = settings.OLLAMA_URL


# Ensure the log directory exists
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "debug_logs.log")

# Configure a single file handler with immediate flushing
file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(
    logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")
)
file_handler.stream.flush()  # Ensure file is ready

# Configure root logger to avoid propagation issues
logging.basicConfig(
    level=logging.DEBUG,
    handlers=[
        file_handler,
        logging.StreamHandler()  # Console output for diagnostics
    ]
)

# Create custom logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)  # Explicitly set level

# Test logging immediately
logger.debug("Logging initialized for module: %s", __name__)
logger.info("Log file path: %s", os.path.abspath(LOG_FILE))

# Suppress third-party logs
logging.getLogger("pymongo").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("aiohttp").setLevel(logging.WARNING)
logging.getLogger("asyncio").setLevel(logging.WARNING)

system_prompt = settings.SYSTEM_PROMPT_ENGLISH
# Initialize embedding model globally
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

class CustomJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder to handle datetime, ObjectId, and other non-serializable types."""
    def default(self, obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        if isinstance(obj, ObjectId):
            return str(obj)
        return super().default(obj)

def sanitize_dict(data):
    """Recursively convert datetime and ObjectId to strings in a dictionary or list."""
    if isinstance(data, dict):
        return {k: sanitize_dict(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [sanitize_dict(item) for item in data]
    elif isinstance(data, datetime):
        return data.isoformat()
    elif isinstance(data, ObjectId):
        return str(data)
    return data

def count_tokens(text):
    """
    Estimates the number of tokens in a message for Llama 3.1.
    """
    encoder = tiktoken.get_encoding("cl100k_base")
    try:
        messages_json = json.dumps(text, cls=CustomJSONEncoder)
        total_tokens = len(encoder.encode(messages_json))
        return total_tokens
    except Exception as e:
        logger.error(f"Token counting failed: {str(e)}")
        return 0

async def fetch_data_with_timeout(chat_id: str, doc_id: Optional[str] = None) -> Tuple[Dict, List[Dict], Dict]:
    """Fetch chat data, settings, and history concurrently with timeout"""
    chat_query = {"_id": ObjectId(chat_id)}
    chat = await db.chats.find_one(chat_query)
    if not chat:
        raise ValueError("Chat not found or access denied")

    kb_query = {"chat_id": chat_id, "deactivated": False}
    if doc_id:
        kb_query = {"_id": ObjectId(doc_id)}

    tasks = [
        db.knowledge_bases.find(kb_query).to_list(None),
        get_user_chat_settings(user_id=chat["user_id"])
    ]
    knowledge_bases, user_settings = await asyncio.gather(*tasks)
    return chat, knowledge_bases, user_settings

async def summarize_history(history: List[dict], max_tokens: int) -> List[dict]:
    """Summarize older chat history to reduce token usage"""
    if not history:
        return []

    summarized = []
    current_tokens = 0
    recent_messages = history[-3:]
    older_messages = history[:-3]

    for msg in older_messages:
        if msg.get("role") == "user":
            content = msg.get("content", "")
            tokens = count_tokens([msg])
            if current_tokens + tokens <= max_tokens * 0.5:
                summarized.append(msg)
                current_tokens += tokens
            else:
                summary = f"{content[:100]}... [Summarized]"
                summarized.append({"role": "user", "content": summary})
                current_tokens += count_tokens([{"role": "user", "content": summary}])

    for msg in recent_messages:
        tokens = count_tokens([msg])
        if current_tokens + tokens <= max_tokens:
            summarized.append(msg)
            current_tokens += tokens

    return summarized

async def filter_relevant_history(history: List[dict], prompt: str, max_tokens: int, top_k: int = 5) -> List[dict]:
    """Filter chat history based on relevance to the current prompt using embeddings"""
    if not history:
        logger.debug("No chat history provided, returning empty list")
        return []

    prompt_embedding = embedding_model.encode(prompt, convert_to_tensor=True).cpu()
    logger.debug(f"Prompt embedding shape: {prompt_embedding.shape}")

    history_embeddings = []
    valid_history = []
    for msg in history:
        if msg.get("role") == "user" and msg.get("content"):
            content = msg["content"]
            try:
                embedding = embedding_model.encode(content, convert_to_tensor=True).cpu()
                history_embeddings.append(embedding)
                valid_history.append(msg)
            except Exception as e:
                logger.warning(f"Failed to encode history message: {str(e)}")

    if not history_embeddings:
        logger.debug("No valid history embeddings, falling back to last 3 messages")
        return history[-3:] if history else []

    try:
        history_embeddings = torch.stack(history_embeddings).cpu()
        logger.debug(f"History embeddings shape: {history_embeddings.shape}")
    except Exception as e:
        logger.error(f"Failed to stack history embeddings: {str(e)}")
        return history[-3:] if history else []

    try:
        similarities = util.cos_sim(prompt_embedding, history_embeddings).cpu()
        logger.debug(f"Raw similarities shape: {similarities.shape}")
        similarities = similarities.squeeze()
        if similarities.ndim == 0:
            similarities = similarities.unsqueeze(0)
        similarities = similarities.numpy()
        logger.debug(f"Processed similarities shape: {similarities.shape}")
        if similarities.ndim != 1:
            logger.error(f"Unexpected similarities shape: {similarities.shape}")
            return history[-3:] if history else []
    except Exception as e:
        logger.error(f"Cosine similarity computation failed: {str(e)}")
        return history[-3:] if history else []

    ranked_indices = np.argsort(similarities)[::-1][:min(top_k, len(similarities))]
    filtered_history = []
    current_tokens = 0
    for idx in ranked_indices:
        msg = valid_history[idx]
        tokens = count_tokens([msg])
        if current_tokens + tokens <= max_tokens:
            filtered_history.append(msg)
            current_tokens += tokens

    logger.debug(f"Filtered {len(filtered_history)} relevant history messages")
    return filtered_history

async def stream_ollama_response(
    message_chunk: List[dict],
    is_arabic: bool,
    context: str,
    context_metadata: Dict,
    total_tokens: int,
    max_tokens: int,
    temperature: float,
    system_prompt: str
) -> AsyncGenerator[dict, None]:
    """Stream LLM response with Markdown formatting and enhanced metadata"""
    if not any(msg["role"] == "system" and msg["content"] == system_prompt for msg in message_chunk):
        message_chunk.insert(0, {"role": "system", "content": system_prompt})

    log_file = "ollama_message_log.jsonl"
    try:
        async with aiofiles.open(log_file, "a", encoding="utf-8") as f:
            log_entry = {
                "timestamp": datetime.utcnow().isoformat(),
                "message_chunk": message_chunk
            }
            await f.write(json.dumps(log_entry, ensure_ascii=False, cls=CustomJSONEncoder) + "\n")
            await f.flush()
        logger.debug(f"Successfully wrote message_chunk to {log_file}")
    except Exception as e:
        logger.error(f"Failed to write message_chunk to {log_file}: {str(e)}")

    payload = {
        "model": settings.MODEL_NAME,
        "stream": True,
        "messages": message_chunk,
        "options": {
            "temperature": temperature,
            "num_predict": 500
        }
    }

    async with aiohttp.ClientSession() as session:
        async with session.post(
            f"{settings.OLLAMA_URL}/api/chat",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=None)
        ) as response:
            if response.status != 200:
                raise Exception(f"Ollama API error: {response.status}")

            buffer = ""
            async for line in response.content:
                if not line:
                    continue

                data = json.loads(line.decode('utf-8'))
                content = data.get("message", {}).get("content", "")
                if content:
                    buffer += content
                    lines = buffer.split("\n")
                    buffer = lines[-1]

                    for line in lines[:-1]:
                        formatted_line = format_to_markdown(line.strip())
                        if formatted_line:
                            yield {
                                "formatted_response": formatted_line,
                                "language": "ar" if is_arabic else "en",
                                "context": context,
                                "context_metadata": context_metadata,
                                "total_tokens": total_tokens
                            }

                if data.get("done") and buffer:
                    formatted_buffer = format_to_markdown(buffer.strip())
                    if formatted_buffer:
                        yield {
                            "formatted_response": formatted_buffer,
                            "language": "ar" if is_arabic else "en",
                            "context": context,
                            "context_metadata": context_metadata,
                            "total_tokens": total_tokens
                        }

def format_to_markdown(text: str) -> str:
    """Convert plain text to well-structured Markdown with proper line breaks and lists"""
    if not text:
        return ""

    if re.match(r"^[A-Z][A-Za-z\s]+:$", text):
        return f"## {text}\n"
    if re.match(r"^\d+\.\s", text):
        return f"{text}\n"
    if text.startswith(("-", "*")):
        return f"- {text[1:].strip()}\n"
    if re.match(r"^[A-Za-z\s]+Tasks\d+\.\s", text):
        parts = text.split("Tasks", 1)
        category = parts[0].strip()
        tasks = parts[1].strip()
        return f"## {category} Tasks\n\n{tasks}\n"
    if text.endswith("."):
        return f"{text}\n\n"

    text = text.replace("**", "**").replace("__", "**").replace("*", "*").replace("_", "_")
    return f"{text}\n\n"
def cosine_similarity(a: List[float], b: List[float]) -> float:
    return dot(a, b) / (norm(a) * norm(b))

async def call_llm(
    prompt: str,
    chat_id: str,
    chat_history: List[Union["ChatMessage", dict]] = None,
    session_id: str = None,
    doc_id: str = None,
    temperature: float = 0.5,
    timeout: int = 30,
    system_prompt: str = settings.SYSTEM_PROMPT_ENGLISH
) -> AsyncGenerator[dict, None]:
    logger.debug(f"Starting optimized call_llm for chat_id: {chat_id}")

    try:
        # Step 1: Retrieve from Database
        chat, knowledge_bases, user_settings = await asyncio.wait_for(fetch_data_with_timeout(chat_id, doc_id), timeout=timeout)
        max_tokens = min(user_settings.get("MAX_TOKENS", 20000), 40000)
        max_context_tokens = int(max_tokens * 0.7)
        max_history_tokens = int(max_tokens * 0.2)

        # Step 2: Classify Query and Retrieve Relevant Chunks
        context = ""
        context_metadata = {}
        rag_results = None
        is_arabic = False

        # Sanitize chat_history
        if chat_history:
            chat_history = sanitize_dict(chat_history)
            logger.debug(f"Sanitized chat history: {chat_history}")

        if doc_id:
            kb_content = next((kb["content"] for kb in knowledge_bases if str(kb["_id"]) == doc_id), "")
            context = kb_content
            context_metadata = {"source": f"Document ID: {doc_id}", "file_name": next((kb["file_name"] for kb in knowledge_bases if str(kb["_id"]) == doc_id), "Unknown")}
        else:
            try:
                is_arabic = bool(re.search(r'[\u0600-\u06FF]', prompt))
                if is_arabic:
                    system_prompt = settings.SYSTEM_PROMPT_ARABIC

                rag_results = await retrieve_relevant_chunks(
                    prompt, chat_id, chat["user_id"],
                    chat["llm_model_name"],
                    user_settings.get('TOP_K', settings.TOP_K),
                    user_settings.get('SIMILARITY_THRESHOLD', settings.SIMILARITY_THRESHOLD)
                )
                if rag_results:
                    embeddings_collection = db["embeddings"]
                    chunk_details = await embeddings_collection.find({
                        "text": {"$in": rag_results},
                        "chat_id": chat_id,
                        "deactivated": False
                    }).to_list(length=None)

                    context_lines = []
                    context_tokens = 0
                    for chunk in sorted(chunk_details, key=lambda x: x["metadata"]["chunk_number"]):
                        meta = chunk["metadata"]
                        chunk_text = (
                            f"**Chunk {meta['chunk_number']} (Page {meta['page_number']}, File: {meta['file_name']}) - Model: {meta['embedding_model']}**\n"
                            f"{chunk['text']}\n"
                        )
                        chunk_tokens = count_tokens([{"role": "user", "content": chunk_text}])
                        if context_tokens + chunk_tokens <= max_context_tokens:
                            context_lines.append(chunk_text)
                            context_tokens += chunk_tokens
                        else:
                            logger.debug(f"Truncating context: token limit reached at {context_tokens} tokens")
                            break
                    context = "\n".join(context_lines)
                    if not context:
                        context = "\n".join(rag_results[:max_context_tokens//100])
                    context_metadata = {
                        "source": "RAG retrieval",
                        "chunks": [
                            {
                                "chunk_number": c["metadata"]["chunk_number"],
                                "page_number": c["metadata"]["page_number"],
                                "file_name": c["metadata"]["file_name"],
                                "embedding_model": c["metadata"]["embedding_model"]
                            } for c in chunk_details
                        ]
                    }
                    logger.debug(f"Context constructed with {len(chunk_details)} chunks, {context_tokens} tokens")
                else:
                    logger.warning(f"No relevant chunks found, proceeding to internal reasoning")
                    context = ""
                    context_metadata = {"source": "No database match", "warning": "No relevant chunks found"}
            except Exception as e:
                logger.error(f"RAG retrieval failed: {str(e)}")
                embeddings_collection = db["embeddings"]
                recent_chunks = await embeddings_collection.find({
                    "chat_id": chat_id,
                    "deactivated": False
                }).sort("createdAt", -1).limit(5).to_list(None)
                context_lines = []
                context_tokens = 0
                for chunk in recent_chunks:
                    meta = chunk["metadata"]
                    chunk_text = (
                        f"**Chunk {meta['chunk_number']} (Page {meta['page_number']}, File: {meta['file_name']}) - Model: {meta['embedding_model']}**\n"
                        f"{chunk['text']}\n"
                    )
                    chunk_tokens = count_tokens([{"role": "user", "content": chunk_text}])
                    if context_tokens + chunk_tokens <= max_context_tokens:
                        context_lines.append(chunk_text)
                        context_tokens += chunk_tokens
                    else:
                        break
                context = "\n".join(context_lines)
                context_metadata = {
                    "source": "Recent chunks fallback",
                    "error": str(e),
                    "chunks": [
                        {
                            "chunk_number": c["metadata"]["chunk_number"],
                            "page_number": c["metadata"]["page_number"],
                            "file_name": c["metadata"]["file_name"],
                            "embedding_model": c["metadata"]["embedding_model"]
                        } for c in recent_chunks
                    ]
                }
                logger.debug(f"Fallback context constructed with {len(recent_chunks)} recent chunks")

        # Sanitize context_metadata
        context_metadata = sanitize_dict(context_metadata)
        logger.debug(f"Sanitized context_metadata: {context_metadata}")

        # Step 3: Process Chat History (Only if Relevant)
        messages = [{"role": "system", "content": system_prompt}]
        if chat_history:
            logger.info(f"Processing chat history for relevance, history_length: {len(chat_history)}")
            
            # Convert chat history to a list of strings for embedding
            history_texts = []
            for msg in chat_history:
                if isinstance(msg, dict) and "content" in msg and "role" in msg:
                    history_texts.append(msg["content"])
                elif hasattr(msg, "content") and hasattr(msg, "role"):
                    history_texts.append(msg.content)
            
            if history_texts:
                try:
                    # Use an embedding model to compute similarity between prompt and history
                    embeddings_collection = db["embeddings"]
                    embedding_handler = LLMEmbeddingHandler()
                    prompt_embedding = await embedding_handler.generate_embeddings(prompt, chat["llm_model_name"])
                    history_embeddings = await embedding_handler.generate_embeddings(history_texts, chat["llm_model_name"])
                    
                    # Calculate cosine similarity between prompt and each history entry
                    similarities = [
                        cosine_similarity(prompt_embedding, history_emb)
                        for history_emb in history_embeddings
                    ]
                    
                    # Select history entries with similarity above a threshold
                    similarity_threshold = user_settings.get("HISTORY_SIMILARITY_THRESHOLD", 0.7)
                    relevant_history_indices = [
                        i for i, sim in enumerate(similarities) if sim >= similarity_threshold
                    ]
                    
                    if relevant_history_indices:
                        logger.debug(f"Found {len(relevant_history_indices)} relevant history entries")
                        # Sort by similarity (descending) and respect token limits
                        relevant_history = [
                            chat_history[i] for i in sorted(
                                relevant_history_indices,
                                key=lambda x: similarities[x],
                                reverse=True
                            )
                        ]
                        
                        # Filter and summarize history to fit within token limits
                        filtered_history = await filter_relevant_history(
                            relevant_history, prompt, max_history_tokens
                        )
                        logger.debug(f"Filtered history: {len(filtered_history)} messages")
                        
                        summarized_history = await summarize_history(
                            filtered_history, max_history_tokens
                        )
                        logger.debug(f"Summarized history: {len(summarized_history)} messages")
                        
                        messages.extend(summarized_history)
                    else:
                        logger.debug("No relevant history found based on semantic similarity")
                except Exception as e:
                    logger.error(f"Failed to process history with embeddings: {str(e)}")
                    # Fallback to minimal history (e.g., last 1-2 messages) if embedding fails
                    filtered_history = chat_history[-2:] if len(chat_history) > 2 else chat_history
                    summarized_history = await summarize_history(filtered_history, max_history_tokens)
                    messages.extend(summarized_history)
                    logger.debug(f"Fallback: Used last {len(summarized_history)} messages")
            else:
                logger.debug("Chat history is empty or malformed, skipping")
        else:
            logger.debug("No chat history provided")

        # Step 4: Add Context and Prompt
        if rag_results and context:
            messages.append({
                "role": "user",
                "content": f"**Context:**\n\n{context}\n\n**Question:**\n\n{prompt}"
            })
        else:
            logger.info("Performing internal reasoning")
            reasoning_prompt = f"Let's reason through the query: {prompt}\nBased on my internal knowledge, I think..."
            messages.append({
                "role": "system",
                "content": reasoning_prompt
            })

            if knowledge_bases and not doc_id:
                context_lines = []
                context_tokens = 0
                for kb in knowledge_bases[:2]:
                    chunk_text = f"**Document: {kb['file_name']}**\n{kb['content'][:1000]}\n"
                    chunk_tokens = count_tokens([{"role": "system", "content": chunk_text}])
                    if context_tokens + chunk_tokens <= max_context_tokens:
                        context_lines.append(chunk_text)
                        context_tokens += chunk_tokens
                    else:
                        break
                if context_lines:
                    messages.append({
                        "role": "system",
                        "content": f"Using uploaded document content:\n\n{''.join(context_lines)}"
                    })
                    context_metadata["uploaded_doc"] = "Used truncated knowledge base content"

            messages.append({
                "role": "user",
                "content": f"**Context:**\n\n{context}\n\n**Question:**\n\n{prompt}"
            })

        # Log messages for debugging
        total_tokens = count_tokens(messages)
        logger.debug(f"Total tokens: {total_tokens}")
        MAX_TOKEN_LIMIT = min(settings.MAX_TOKENS, 120000)

        if total_tokens > MAX_TOKEN_LIMIT:
            message_chunks = []
            current_chunk = [{"role": "system", "content": system_prompt}]
            current_tokens = count_tokens([{"role": "system", "content": system_prompt}])

            # Ensure context and prompt are preserved in each chunk
            context_message = messages[-1] if messages[-1]["role"] == "user" else messages[-2]
            for msg in messages[1:-1]:  # Exclude system prompt and final context+prompt
                msg_tokens = count_tokens([msg])
                if msg_tokens > MAX_TOKEN_LIMIT:
                    content = msg["content"]
                    chars_per_chunk = int(MAX_TOKEN_LIMIT * (len(content) / msg_tokens) * 0.9)
                    for i in range(0, len(content), chars_per_chunk):
                        chunk_content = content[i:i + chars_per_chunk]
                        message_chunks.append([{"role": "system", "content": system_prompt}, {"role": msg["role"], "content": chunk_content}, context_message])
                elif current_tokens + msg_tokens > MAX_TOKEN_LIMIT and current_chunk:
                    message_chunks.append(current_chunk + [context_message])
                    current_chunk = [{"role": "system", "content": system_prompt}, msg]
                    current_tokens = count_tokens([{"role": "system", "content": system_prompt}]) + msg_tokens
                else:
                    current_chunk.append(msg)
                    current_tokens += msg_tokens

            if current_chunk:
                message_chunks.append(current_chunk + [context_message])

            for idx, chunk in enumerate(message_chunks):
                logger.debug(f"Streaming chunk {idx + 1}/{len(message_chunks)} with {count_tokens(chunk)} tokens")
                async for response in stream_ollama_response(chunk, is_arabic, context, context_metadata, total_tokens, max_tokens, temperature, system_prompt):
                    yield response
        else:
            logger.debug(f"Streaming single message with {total_tokens} tokens")
            async for response in stream_ollama_response(messages, is_arabic, context, context_metadata, total_tokens, max_tokens, temperature, system_prompt):
                yield response

    except asyncio.TimeoutError:
        logger.error(f"LLM call timed out after {timeout} seconds")
        yield {
            "formatted_response": f"**Error:** Response timed out after {timeout} seconds\n",
            "language": "en",
            "context": context if 'context' in locals() else "",
            "context_metadata": sanitize_dict(context_metadata) if 'context_metadata' in locals() else {},
            "total_tokens": total_tokens if 'total_tokens' in locals() else 0
        }
    except Exception as e:
        logger.error(f"LLM call failed: {str(e)}")
        yield {
            "formatted_response": f"**Error:** {str(e)}\n",
            "language": "en",
            "context": context if 'context' in locals() else "",
            "context_metadata": sanitize_dict(context_metadata) if 'context_metadata' in locals() else {},
            "total_tokens": total_tokens if 'total_tokens' in locals() else 0
        }
class AsyncIteratorWrapper:
    def __init__(self, iterable):
        self.iterable = iterable
        self.iterator = iter(iterable)
    
    def __aiter__(self):
        return self
    
    async def __anext__(self):
        try:
            return next(self.iterator)
        except StopIteration:
            raise StopAsyncIteration

async def get_user_chat_settings(user_id: str) -> dict:
    """
    Fetch the user's chat settings from the database.
    If no settings exist, return default values.
    """
    # Default settings
    default_settings = {
        "TEMPERATURE": settings.TEMPERATURE,
        "TOP_N": settings.TOP_N_RESULTS,
        "TOP_P": settings.TOP_P,
        "TOP_K": settings.TOP_K,
        "MAX_TOKENS": settings.MAX_TOKENS,
        "CHUNK_SIZE": settings.CHUNK_SIZE,
        "CHUNK_OVERLAP": settings.CHUNK_OVERLAP,
        "SIMILARITY_THRESHOLD": settings.SIMILARITY_THRESHOLD,
        "EMBEDDING_MODEL": settings.EMBEDDING_MODEL,
        "BATCH_SIZE": settings.BATCH_SIZE,
      
    }

    # Fetch the user's settings from the database
    user_settings_doc = await db.userChatSettings.find_one({"user_id": user_id})
    if user_settings_doc:
        return user_settings_doc.get("settings", default_settings)
    return default_settings