import os
import asyncio
import aiohttp
import aiofiles
import tempfile
import uuid
import re
import requests
import logging
from logging.handlers import RotatingFileHandler
import json
import ollama
import tiktoken

from typing import AsyncGenerator, List, Optional, Tuple, Union, Dict
from datetime import datetime

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langdetect import detect, LangDetectException
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder
from bson import ObjectId

from app.core.services.knowledge_base_service import retrieve_relevant_chunks
from app.core.config import settings, db
from app.core.models import Chat, KnowledgeBase, ChatMessage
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

# def get_redis_store() -> Optional[RedisVectorStore]:
#     try:
#         embeddings = OllamaEmbeddings(model=settings.EMBEDDING_MODEL)
#         return RedisVectorStore(embeddings, config=RedisConfig(index_name="cached_contents", redis_url=settings.REDIS_URL, distance_metric="COSINE", metadata_schema=[{"name": "answer", "type": "text"}]))
#     except Exception as e:
#         raise Exception(f"Failed to initialize Redis store: {str(e)}")

def create_chat_session(name: str) -> ChatMessage:
    if not name.strip():
        raise ValueError("Chat name cannot be empty.")
    session_id = str(uuid.uuid4())
    session = ChatMessage(
        session_id=session_id,
        name=name,
        messages=[],  # Explicitly set to empty list
        created_at=datetime.now(),
        last_updated=datetime.now()
    )
    sessions[session_id] = session
    return session

# def create_cached_contents(file_content: bytes) -> List[Document]:
#     data = file_content.decode("utf-8")
#     if not data.strip():
#         raise ValueError("Uploaded CSV file is empty.")
#     csv_reader = csv.DictReader(StringIO(data))
#     if "question" not in csv_reader.fieldnames or "answer" not in csv_reader.fieldnames:
#         raise ValueError("CSV must contain 'question' and 'answer' columns.")
#     docs = [Document(page_content=row["question"], metadata={"answer": row["answer"]}) for row in csv_reader]
#     vector_store = get_redis_store()
#     vector_store.add_documents(docs)
#     return docs

async def process_document(file_content: bytes, user_id: str) -> List[Document]:
    with tempfile.NamedTemporaryFile("wb", suffix=".pdf", delete=False) as temp_file:
        temp_file.write(file_content)
        temp_file_path = temp_file.name
    try:
        loader = PyMuPDFLoader(temp_file_path)
        docs = loader.load()
        if not docs:
            raise ValueError("No content extracted from PDF.")
        # Fetch user-specific settings
        user_settings = await get_user_chat_settings(user_id)
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=user_settings.get("CHUNK_SIZE", 500), chunk_overlap=user_settings.get("CHUNK_OVERLAP", 100), separators=["\n\n", "\n", ".", "?", "!", " ", ""])
        return text_splitter.split_documents(docs)
    finally:
        os.unlink(temp_file_path)

def count_tokens(text):
    """
    Estimates the number of tokens in a message for Llama 3.1.
    
    """
    # Llama 3.1 uses a tokenizer similar to OpenAI's cl100k_base
    encoder = tiktoken.get_encoding("cl100k_base")
    
    # Calculate tokens for the entire messages array structure
    # First, convert to JSON string to account for the structure itself
    messages_json = json.dumps(text)
    total_tokens = len(encoder.encode(messages_json))
    
    return total_tokens



# def query_semantic_cache(query: str) -> Optional[List[Tuple[Document, float]]]:
#     vector_store = get_redis_store()
#     results = vector_store.similarity_search_with_score(query, k=1)
#     if not results:
#         return None
#     match_percentage = (1 - abs(results[0][1])) * 100
#     return results if match_percentage >= 80 else None

def re_rank_cross_encoders(prompt: str, documents: List[str]) -> Tuple[str, List[int]]:
    encoder_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    ranks = encoder_model.rank(prompt, documents, top_k=3)
    relevant_text = "".join(documents[rank["corpus_id"]] for rank in ranks)
    relevant_text_ids = [rank["corpus_id"] for rank in ranks]
    return relevant_text, relevant_text_ids



class Generate:
    def __init__(self, prompt: str, model_name: dict):
        self.prompt = prompt
        self.model_name = model_name

    def call_ollama(self, user_input: Optional[Union[str, List[str], List[dict[str, str]]]] = None, max_tokens: int = 20000, temperature: float = 0.1) -> str:
        """Sends a request to the Ollama API and returns the response."""
        
        if isinstance(user_input, list):
            if all(isinstance(item, dict) for item in user_input):
                messages = user_input  # List of dicts
            elif all(isinstance(item, str) for item in user_input):
                messages = [{"role": "user", "content": msg.strip()} for msg in user_input if msg.strip()]
                if not messages:
                    raise ValueError("User input list is empty or contains only whitespace.")
                messages.insert(0, {"role": "system", "content": self.prompt})
            else:
                raise ValueError("Invalid input: List must contain only strings or only dictionaries.")
        else:
            messages = [{"role": "system", "content": self.prompt}]
            if user_input and isinstance(user_input, str) and user_input.strip():
                messages.append({"role": "user", "content": user_input.strip()})
                
        payload = {
            "model": self.model_name or settings.MODEL_NAME,
            "stream": False,  # Disable streaming to get the full response
            "messages": messages,
            "options": {
                "num_ctx": max_tokens,
                "temperature": temperature
                }
        }

        headers = {"Content-Type": "application/json"}
        response = requests.post(f"{settings.OLLAMA_URL}/api/chat", json=payload, headers=headers)

        if response.status_code != 200:
            raise Exception(f"Ollama API error: {response.status_code}, {response.text}")

        response_data = response.json()
        return response_data.get("message", {}).get("content", "").strip()


def reranker(query: str, documents: List[str]) -> List[str]:
    if not documents:
        raise ValueError("Documents list is empty.")
    
    rerank_prompt = f"""
    Given the query: "{query}", rank the following documents from most to least relevant.

    Return the ranked list in the format: [0, 1, 2, ...] based on relevance.

    Documents:
    """ + "\n".join(f"{i}: {doc}" for i, doc in enumerate(documents))
    
    gen = Generate(rerank_prompt)
    ranked_response = gen.call_ollama("Rank the documents.")  # Explicit instruction
    
    try:
        cleaned_response = ranked_response.strip("[] ")  # Remove brackets and extra spaces
        ranked_indices = [int(i.strip()) for i in cleaned_response.split(",") if i.strip().isdigit()]

        if not ranked_indices or any(i < 0 or i >= len(documents) for i in ranked_indices):
            raise ValueError(f"Invalid ranking response: {ranked_response}")
    except ValueError:
        raise Exception(f"Failed to parse the ranked response from Ollama: {ranked_response}")
    
    return [documents[i] for i in ranked_indices]



def rewriter(text:str) -> str:
    rewrite_prompt = "Rephrase the following query in 3 ways: "
    gen2 = Generate(rewrite_prompt)
    rewritten_response = gen2.call_ollama(text)
    return rewritten_response

async def call_llm(
    prompt: str,
    chat_id: str,
    chat_history: List[Union["ChatMessage", dict]] = None,
    session_id: str = None,
    doc_id: str = None,
    temperature: float = 0.3,
    timeout: int = 30,
    system_prompt: str = settings.SYSTEM_PROMPT_ENGLISH
) -> AsyncGenerator[dict, None]:
    logger.debug(f"Starting optimized call_llm for chat_id: {chat_id}")

    async def fetch_data_with_timeout():
        """Fetch chat data, settings, and history concurrently with timeout"""
        chat_query = {"_id": ObjectId(chat_id)}
        chat = await db.chats.find_one(chat_query)
        if not chat:
            raise ValueError("Chat not found or access denied")

        kb_query = {"chat_id": chat_id, "deactivated": False}
        if doc_id:
            kb_query = {"_id": ObjectId(doc_id)}
       
        history = chat_history

        tasks = [
            db.knowledge_bases.find(kb_query).to_list(None),
            get_user_chat_settings(user_id=chat["user_id"])
        ]
        knowledge_bases, user_settings = await asyncio.gather(*tasks)
        return chat, knowledge_bases, user_settings, history

    try:
        # Step 1: Retrieve from Database
        chat, knowledge_bases, user_settings, history = await asyncio.wait_for(fetch_data_with_timeout(), timeout=timeout)
        max_tokens = min(user_settings.get("MAX_TOKENS", 20000), 4000)
        max_context_tokens = int(max_tokens * 0.7)  # Reserve 70% of tokens for context

        # Step 2: Classify Query and Retrieve Relevant Chunks
        context = ""
        context_metadata = {}
        rag_results = None

        if doc_id:
            # Use uploaded document directly if doc_id is provided
            kb_content = next((kb["content"] for kb in knowledge_bases if str(kb["_id"]) == doc_id), "")
            context = kb_content
            context_metadata = {"source": f"Document ID: {doc_id}", "file_name": next((kb["file_name"] for kb in knowledge_bases if str(kb["_id"]) == doc_id), "Unknown")}
        else:
            try:
                # Check if the prompt is in Arabic
                is_arabic = bool(re.search(r'[\u0600-\u06FF]', prompt))
                if is_arabic:
                    system_prompt = "You are an Arabic-speaking assistant. Please respond in Arabic. " + settings.SYSTEM_PROMPT_ARABIC
                  
                # Classify query and retrieve from database (RAG retrieval)
                rag_results = await retrieve_relevant_chunks(
                    prompt, chat_id, chat["user_id"],
                    chat["llm_model_name"],
                    user_settings.get('TOP_K', settings.TOP_K),
                    user_settings.get('SIMILARITY_THRESHOLD', settings.SIMILARITY_THRESHOLD)
                )
                if rag_results:
                    # Answer found in database, prepare context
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
                        context = "\n".join(rag_results[:max_context_tokens//100])  # Fallback to raw chunks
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
                    # Answer not found in database, proceed to next steps
                    logger.warning(f"No relevant chunks found, proceeding to internal reasoning")
                    context = ""
                    context_metadata = {"source": "No database match", "warning": "No relevant chunks found"}
            except Exception as e:
                logger.error(f"RAG retrieval failed: {str(e)}")
                # Fallback to recent chunks from embeddings collection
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

        # Step 3: Construct Messages with System Prompt and Chat History
        messages = [{"role": "system", "content": system_prompt}]

        # Incorporate chat history
        if chat_history:
            logger.info(f"Adding chat history to messages, history_length: {len(chat_history)}")
            current_tokens = count_tokens([{"role": "system", "content": system_prompt}])
            temp_messages = []

            for entry in reversed(chat_history):
                if isinstance(entry, dict) and "role" in entry and "content" in entry:
                    if entry["role"] == "user":
                        message_tokens = count_tokens([{"role": entry["role"], "content": entry["content"]}])
                        if current_tokens + message_tokens <= max_tokens * 0.2:  # Reserve 20% for history
                            temp_messages.append({"role": entry["role"], "content": entry["content"]})
                            current_tokens += message_tokens
                        else:
                            logger.debug(f"Truncating history: token limit reached, skipping message: {entry['content'][:50]}...")
                            break

            messages.extend(reversed(temp_messages))
            logger.debug(f"Chat history added: {len(temp_messages)} user messages after truncation")

        # Add context from RAG or document
        if rag_results and context:
            messages.append({
                "role": "user",
                "content": f"**Context:**\n\n{context}\n\n**Question:**\n\n{prompt}"
            })
        else:
            # Step 4: Internal Reasoning
            logger.info("Performing internal reasoning")
            reasoning_prompt = f"Let's reason through the query: {prompt}\nBased on my internal knowledge, I think..."
            messages.append({
                "role": "system",
                "content": reasoning_prompt
            })

            # Step 5: Use Uploaded Document (if no doc_id was provided)
            if knowledge_bases and not doc_id:
                context_lines = []
                context_tokens = 0
                for kb in knowledge_bases[:2]:  # Limit to 2 knowledge bases to avoid token overflow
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

            # Final user prompt
            messages.append({
                "role": "user",
                "content": f"**Context:**\n\n{context}\n\n**Question:**\n\n{prompt}"
            })

        total_tokens = count_tokens(messages)
        MAX_TOKEN_LIMIT = min(settings.MAX_TOKENS, 120000)

        # Step 6: Generate Answer
        gen = Generate(system_prompt, chat["llm_model_name"])
        model_name = gen.model_name or settings.MODEL_NAME

        async def stream_ollama_response(message_chunk: List[dict]) -> AsyncGenerator[dict, None]:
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
                    await f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
                    await f.flush()
                logger.debug(f"Successfully wrote message_chunk to {log_file}")
            except Exception as e:
                logger.error(f"Failed to write message_chunk to {log_file}: {str(e)}")

            payload = {
                "model": model_name,
                "stream": True,
                "messages": message_chunk,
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

        # Process messages based on token count
        if total_tokens > MAX_TOKEN_LIMIT:
            message_chunks = []
            current_chunk = [{"role": "system", "content": system_prompt}]
            current_tokens = count_tokens([{"role": "system", "content": system_prompt}])

            for msg in messages[1:]:
                msg_tokens = count_tokens([msg])
                if msg_tokens > MAX_TOKEN_LIMIT:
                    content = msg["content"]
                    chars_per_chunk = int(MAX_TOKEN_LIMIT * (len(content) / msg_tokens) * 0.9)
                    for i in range(0, len(content), chars_per_chunk):
                        chunk_content = content[i:i + chars_per_chunk]
                        message_chunks.append([{"role": "system", "content": system_prompt}, {"role": msg["role"], "content": chunk_content}])
                elif current_tokens + msg_tokens > MAX_TOKEN_LIMIT and current_chunk:
                    message_chunks.append(current_chunk)
                    current_chunk = [{"role": "system", "content": system_prompt}, msg]
                    current_tokens = count_tokens([{"role": "system", "content": system_prompt}]) + msg_tokens
                else:
                    current_chunk.append(msg)
                    current_tokens += msg_tokens

            if current_chunk:
                message_chunks.append(current_chunk)

            for chunk in message_chunks:
                async for response in stream_ollama_response(chunk):
                    yield response
        else:
            async for response in stream_ollama_response(messages):
                yield response

    except asyncio.TimeoutError:
        logger.error(f"LLM call timed out after {timeout} seconds")
        yield {
            "formatted_response": f"**Error:** Response timed out after {timeout} seconds\n",
            "language": "en",
            "context": context if 'context' in locals() else "",
            "context_metadata": context_metadata if 'context_metadata' in locals() else {},
            "total_tokens": total_tokens if 'total_tokens' in locals() else 0
        }
    except Exception as e:
        logger.error(f"LLM call failed: {str(e)}")
        yield {
            "formatted_response": f"**Error:** {str(e)}\n",
            "language": "en",
            "context": context if 'context' in locals() else "",
            "context_metadata": context_metadata if 'context_metadata' in locals() else {},
            "total_tokens": total_tokens if 'total_tokens' in locals() else 0
        }

def aiter(iterable):
    return AsyncIteratorWrapper(iterable)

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


# Chat Management Services
async def create_chat(user_id: str, title: str) -> dict:
    """
    Create a new chat session for a specific user.
    """
    chat_data = Chat(user_id=user_id, title=title, messages=[], created_at=datetime.utcnow()).dict()
    result = await db.chats.insert_one(chat_data)
    return {"chat_id": str(result.inserted_id), "message": "Chat created successfully"}


async def get_user_chats(user_id: str) -> List[dict]:
    """
    Retrieve all chats for a specific user.
    """
    chats = await db.chats.find({"user_id": user_id}).to_list(None)
    return [{"chat_id": str(chat["_id"]), "title": chat["title"], "created_at": chat["created_at"]} for chat in chats]


async def add_message_to_chat(chat_id: str, role: str, content: str) -> dict:
    """
    Add a message to a specific chat.
    """
    message = ChatMessage(role=role, content=content, timestamp=datetime.utcnow()).dict()
    result = await db.chats.update_one({"_id": ObjectId(chat_id)}, {"$push": {"messages": message}})
    if result.modified_count == 0:
        raise ValueError("Chat not found or message not added")
    return {"message": "Message added successfully"}


# Knowledge Base Management Services
async def create_knowledge_base(user_id: str, name: str, content: str) -> dict:
    """
    Create a new knowledge base entry for a specific user.
    """
    kb_data = KnowledgeBase(user_id=user_id, name=name, content=content, created_at=datetime.utcnow()).dict()
    result = await db.knowledge_bases.insert_one(kb_data)
    return {"kb_id": str(result.inserted_id), "message": "Knowledge base created successfully"}


async def get_user_knowledge_bases(user_id: str) -> List[dict]:
    """
    Retrieve all knowledge bases for a specific user.
    """
    kbs = await db.knowledge_bases.find({"user_id": user_id}).to_list(None)
    return [{"kb_id": str(kb["_id"]), "name": kb["name"], "created_at": kb["created_at"]} for kb in kbs]


async def update_knowledge_base(kb_id: str, content: str) -> dict:
    """
    Update the content of a specific knowledge base.
    """
    result = await db.knowledge_bases.update_one({"_id": ObjectId(kb_id)}, {"$set": {"content": content}})
    if result.modified_count == 0:
        raise ValueError("Knowledge base not found or not updated")
    return {"message": "Knowledge base updated successfully"}        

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