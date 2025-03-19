import os
import math
import tempfile
import uuid
import re
import requests
import logging
import tiktoken
import json
from io import StringIO
from typing import List, Optional, Tuple, Union, Dict
from datetime import datetime
from passlib.context import CryptContext 
import chromadb
import ollama
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langdetect import detect, LangDetectException
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from app.core.config import settings, db
from app.core.models import Chat, KnowledgeBase, ChatMessage
from datetime import datetime
from bson import ObjectId

sessions: dict[str, ChatMessage] = {}
ollama.base_url = settings.OLLAMA_URL


# Configure logging
logging.basicConfig(
    level=logging.DEBUG,  # Set the root logger level to DEBUG
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("debug_logs.log"),  # Log to a file named "debug_logs.log"
        logging.StreamHandler()  # Optionally log to the console
    ]
)

# Create a custom logger for your application
logger = logging.getLogger(__name__)

# Suppress logs from third-party libraries
logging.getLogger("pymongo").setLevel(logging.WARNING)  # Suppress MongoDB logs
logging.getLogger("urllib3").setLevel(logging.WARNING)  # Suppress HTTP client logs
logging.getLogger("aiohttp").setLevel(logging.WARNING)  # Suppress aiohttp logs
logging.getLogger("asyncio").setLevel(logging.WARNING)  # Suppress asyncio logs

system_prompt = """
Instructions:  

You are an AI assistant tasked with providing detailed, accurate, and well-formatted responses based solely on the information provided in the given context. Follow these rules strictly: 

    Analyze the Context:    
        Carefully review the provided context to identify key information directly related to the user's question.
        Use only the information explicitly present in the context. Do not include any external knowledge or assumptions.
         

    Formatting Rules:    
        Format your response using Markdown syntax as follows:
            Use # for headings or emphasis.
            Use ## for subheadings or additional emphasis
            Use ** for bold text.
            Use * for italic text.
            Use - for lists or key points.
            Use Single newlines (\n) to separate sections.
            Use proper grammar, punctuation, and spacing.       

    Response Guidelines:    
        If the context contains relevant information, provide a clear, concise, and well-structured response.
        If the context does not contain sufficient information to answer the question, respond with:
        "I cannot find this in my knowledge base." 
         

    Summary Requirement:    
        Provide a summary at the end of your response that is directly related to the question. Ensure the summary is brief, clear, and captures the essence of the answer.
        """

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

def get_vector_collection(collection_name: str) -> chromadb.Collection:
    ollama_ef = OllamaEmbeddingFunction(url= settings.LLM_URL_EMBEDDINGS, model_name=settings.EMBEDDING_MODEL)
    chroma_client = chromadb.PersistentClient(path=settings.CHROMA_PATH)
    return chroma_client.get_or_create_collection(name=collection_name, embedding_function=ollama_ef, metadata={"hnsw:space": "cosine"})

def add_to_vector_collection(splits: List[Document], collection_name: str, file_name: str):
    """
    Add document chunks and their embeddings to ChromaDB.
    """
    # Initialize ChromaDB collection
    ollama_ef = OllamaEmbeddingFunction(url=settings.LLM_URL_EMBEDDINGS, model_name=settings.EMBEDDING_MODEL)
    chroma_client = chromadb.PersistentClient(path=settings.CHROMA_PATH)
    collection = chroma_client.get_or_create_collection(
        name=collection_name,
        embedding_function=ollama_ef,
        metadata={"hnsw:space": "cosine"}
    )

    # Prepare data for upsert
    documents = [split.page_content for split in splits]
    metadatas = [{"source": file_name, **split.metadata} for split in splits]
    ids = [f"{file_name}_{i}" for i in range(len(splits))]

    # Upsert into ChromaDB
    collection.upsert(documents=documents, metadatas=metadatas, ids=ids)

async def query_collection(prompt: str, collection_name: str, user_id: str) -> dict:
    """
    Query the vector database for relevant chunks of information.
    """
    collection = get_vector_collection(collection_name)
    # Fetch user-specific settings
    user_settings = await get_user_chat_settings(user_id)
    response = collection.query(query_texts=[prompt], n_results=user_settings.get("TOP_N_RESULTS", 5))
    return {
        "results": response.get("documents", [[]])[0]  # Extract the list of documents
    }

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

    def call_ollama(self, user_input: Optional[Union[str, List[str], List[dict[str, str]]]] = None, max_tokens: int = 20000) -> str:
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
                "num_ctx": max_tokens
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
    doc_id: str = None
) -> dict:
    """
    Call the LLM with context derived from the knowledge base (RAG), chat history, and semantic cache.
    Splits messages into chunks if total tokens exceed 100K, processes them in a loop, and combines results.
    Detects the language of the response and returns it along with the formatted response.
    """
    logger.debug("Starting call_llm method.")

    try:
        # Step 1: Check semantic cache for a similar query (commented out as in original)
        logger.debug("Step 1: Checking semantic cache for a similar query.")

        # Step 2: Fetch the chat document to determine associated knowledge bases
        logger.debug("Step 2: Fetching chat document to determine associated knowledge bases.")
        chat = await db.chats.find_one({"_id": ObjectId(chat_id)})
        if not chat:
            logger.error(f"Chat not found for chat_id: {chat_id}")
            raise ValueError("Chat not found or you do not have permission to access it.")

        logger.debug(f"Chat found: {chat['_id']}")
        
        kb_ids = chat.get("shared_knowledge_bases", [])
        logger.debug(f"Knowledge base IDs associated with the chat: {kb_ids}")
        query = {"chat_id": chat_id}
        if doc_id:
            query = {"_id": ObjectId(doc_id)}
        knowledge_bases = await db.knowledge_bases.find(query).to_list(None)
        logger.debug(f"Retrieved {len(knowledge_bases)} knowledge bases.")

        kb_content = "\n".join([kb["content"] for kb in knowledge_bases])
        logger.debug(f"Combined knowledge base content length: {len(kb_content)} characters.")

        # Step 3: Retrieve relevant chunks using RAG
        logger.debug("Step 3: Retrieving relevant chunks using RAG.")
        collection_name = f"chat_{chat_id}"
        user_settings = await get_user_chat_settings(user_id=chat["user_id"])
        
        if doc_id:
            context = kb_content
            chat_history = []
        else:
            try:
                rag_results = await retrieve_relevant_chunks(prompt, collection_name, user_settings)
                logger.debug(f"Retrieved {len(rag_results)} relevant chunks using RAG.")
            except Exception as e:
                logger.error(f"Error retrieving relevant chunks: {str(e)}")
                rag_results = []
            context = "\n".join(rag_results) if rag_results else kb_content
            logger.debug(f"Final context length: {len(context)} characters.")

        # Step 4: Prepare chat history messages
        logger.debug("Step 4: Preparing chat history messages.")
        messages: List[Dict[str, str]] = []

        if chat_history:
            for msg in reversed(chat_history):
                if isinstance(msg, dict):
                    msg = ChatMessage(
                        role=msg.get("role"),
                        content=msg.get("content"),
                        timestamp=msg.get("timestamp", datetime.now())
                    )
                messages.insert(0, {"role": msg.role, "content": msg.content})
                chat_tokens = count_tokens(messages)
                logger.debug(f"Current chat tokens: {chat_tokens}")
                if chat_tokens > user_settings.get("MAX_TOKENS", 20000):
                    logger.warning("Tokens exceeded MAX_TOKENS. Truncating chat history.")
                    messages.pop(0)
                    break

        # Add the user's current prompt with the context
        logger.debug("Adding user's current prompt with the context.")
        messages.append({"role": "user", "content": f"Context: {context}, Question: {prompt}"})

        total_tokens = count_tokens(messages)
        logger.debug(f"Total tokens after adding user prompt: {total_tokens}")

        # Step 5: Handle token limit and call LLM in a loop
        logger.debug("Step 5: Handling token limit and calling LLM.")
        MAX_TOKEN_LIMIT = settings.MAX_TOKENS
        gen1 = Generate(system_prompt, chat["llm_model_name"])  # Assuming system_prompt is defined
        all_responses = []

        if total_tokens > MAX_TOKEN_LIMIT:
            logger.debug(f"Total tokens ({total_tokens}) exceed {MAX_TOKEN_LIMIT}. Splitting messages.")
            num_segments = math.ceil(total_tokens / MAX_TOKEN_LIMIT)
            logger.debug(f"Required number of segments: {num_segments}")

            # Pre-split large messages to ensure chunking works
            pre_split_messages = []
            for msg in messages:
                msg_tokens = count_tokens([msg])
                if msg_tokens > MAX_TOKEN_LIMIT:
                    logger.debug(f"Pre-splitting large message with {msg_tokens} tokens.")
                    content = msg["content"]
                    approx_chars_per_token = len(content) / msg_tokens
                    chars_per_chunk = int(MAX_TOKEN_LIMIT * approx_chars_per_token * 0.9)  # 90% to be safe
                    for i in range(0, len(content), chars_per_chunk):
                        chunk_content = content[i:i + chars_per_chunk]
                        pre_split_messages.append({"role": msg["role"], "content": chunk_content})
                else:
                    pre_split_messages.append(msg)

            logger.debug(f"Pre-split into {len(pre_split_messages)} messages.")

            # Now chunk based on token count
            message_chunks = []
            current_chunk = []
            current_chunk_tokens = 0

            for msg in pre_split_messages:
                msg_tokens = count_tokens([msg])
                if current_chunk_tokens + msg_tokens > MAX_TOKEN_LIMIT and current_chunk:
                    message_chunks.append(current_chunk)
                    current_chunk = [msg]
                    current_chunk_tokens = msg_tokens
                else:
                    current_chunk.append(msg)
                    current_chunk_tokens += msg_tokens

            if current_chunk:
                message_chunks.append(current_chunk)

            logger.debug(f"Created {len(message_chunks)} chunks.")

            # Process each chunk
            for i, chunk in enumerate(message_chunks):
                chunk_tokens = count_tokens(chunk)
                logger.debug(f"Processing chunk {i + 1}/{len(message_chunks)} with {chunk_tokens} tokens.")
                if chunk_tokens > MAX_TOKEN_LIMIT:
                    logger.warning(f"Chunk {i + 1} still exceeds {MAX_TOKEN_LIMIT} tokens after pre-split.")
                    # This shouldn't happen with pre-splitting, but log it for debugging
                response = gen1.call_ollama(chunk, user_settings.get("MAX_TOKENS", 20000))
                all_responses.append(response)
                logger.debug(f"Response received for chunk {i + 1}.")
        else:
            logger.debug("Tokens under limit. Processing normally.")
            response = gen1.call_ollama(messages, user_settings.get("MAX_TOKENS", 20000))
            all_responses.append(response)

        logger.debug(f"Total LLM responses collected: {len(all_responses)}")

        # Step 6: Format the combined responses
        logger.debug("Step 6: Formatting the combined LLM responses.")
        combined_response = "\n".join(all_responses)
        formatted_response = format_response(combined_response)

        # Step 7: Detect the language of the response
        logger.debug("Step 7: Detecting the language of the response.")
        try:
            detected_language = detect(formatted_response)
            logger.debug(f"Detected language: {detected_language}")
        except LangDetectException:
            detected_language = "unknown"
            logger.warning("Language detection failed. Marking as 'unknown'.")

        # Step 8: Update session history if session_id is provided
        logger.debug("Step 8: Updating session history if session_id is provided.")
        if session_id and session_id in sessions:
            logger.debug(f"Updating session history for session_id: {session_id}")
            current_session = sessions[session_id]
            current_session.messages.append(ChatMessage(role="user", content=prompt, timestamp=datetime.now()))
            current_session.messages.append(ChatMessage(role="assistant", content=formatted_response, timestamp=datetime.now()))
            current_session.last_updated = datetime.now()

        # Step 9: Return the final result
        logger.debug("Step 9: Returning the final result.")
        return {
            "formatted_response": formatted_response,
            "language": detected_language
        }

    except Exception as e:
        logger.error(f"An error occurred in call_llm: {str(e)}", exc_info=True)
        raise


async def retrieve_relevant_chunks(prompt: str, collection_name: str, user_settings: dict) -> List[str]:
    """
    Retrieve relevant chunks from the vector database based on the user's prompt.
    Exclude chunks where 'deactivated' is True in the metadata.
    """
    try:
        print("Retrieving relevant chunks from collection:", collection_name)
        # Get the vector collection
        collection = get_vector_collection(collection_name)
        # Fetch user-specific settings
        top_n_results = user_settings.get("TOP_N_RESULTS", 5)
        
        # Query the collection for relevant chunks
        results = collection.query(
            query_texts=[prompt],
            n_results=top_n_results,
            include=["documents", "metadatas"]  # Include metadata to filter deactivated chunks
        )
        
        # Extract the list of relevant chunks and their metadata
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        
        # Filter out chunks where 'deactivated' is True
        filtered_chunks = [
            doc for doc, meta in zip(documents, metadatas)
            if not meta.get("deactivated", False)  # Only include chunks with deactivated: False
        ]
        
        return filtered_chunks
    
    except Exception as e:
        print(f"Error retrieving relevant chunks: {str(e)}")
        return []

def format_response(content: str) -> str:
    # Handle LLM output and format into Markdown (paragraphs, numbered lists, bold text)
    lines = content.split('\n')
    formatted_lines = []
    current_list = []  # Track list items
    in_list = False
    list_number = 1  # Track numbered list progression

    for line in lines:
        line = line.strip()
        if not line:
            if in_list and current_list:
                formatted_lines.extend([f"{list_number}. {item}" for item, list_number in zip(current_list, range(list_number, list_number + len(current_list)))])
                formatted_lines.append("")  # Empty line after list
                current_list = []
                in_list = False
                list_number = 1  # Reset for new lists
            else:
                formatted_lines.append("")  # Paragraph break
            continue

        # Check for numbered list (e.g., "1.", "2.", or "1Device Sharing")
        if re.match(r'^\d+', line) or re.match(r'^\d+\.\s', line):  # Match any number at the start or with a dot and space
            if not in_list:
                in_list = True
                current_list = []
            # Split by number and handle the text after it
            match = re.match(r'(\d+)(.*)', line)
            if match:
                number, text = match.groups()
                cleaned_text = text.strip()
                if cleaned_text:
                    # Capitalize the first letter of the cleaned text for consistency and format as Markdown
                    cleaned_text = cleaned_text[0].upper() + cleaned_text[1:] if cleaned_text else cleaned_text
                    # Extract status (Completed, In Progress, etc.) and description
                    formatted_item = f"{cleaned_text}:"
                    current_list.append(formatted_item)
            continue

        # Check for bold text (e.g., "**Tasks Completed by Yasser Elbatal:**" or partial bold)
        if line.startswith('**') and line.endswith('**'):
            if in_list and current_list:
                formatted_lines.extend([f"{list_number}. {item}" for item, list_number in zip(current_list, range(list_number, list_number + len(current_list)))])
                current_list = []
                in_list = False
                list_number = 1  # Reset for new lists
            formatted_lines.append(line)  # Keep bold markers for Markdown
            continue
        elif 'Tasks Completed by' in line:  # Heuristic for bold heading (if LLM doesn’t use **)
            if in_list and current_list:
                formatted_lines.extend([f"{list_number}. {item}" for item, list_number in zip(current_list, range(list_number, list_number + len(current_list)))])
                current_list = []
                in_list = False
                list_number = 1  # Reset for new lists
            # Format heading with bold assumption
            formatted_lines.append(f"**{line}**")  # Add bold markers for heading
            continue

        # Handle regular text (paragraphs)
        if in_list and current_list:
            formatted_lines.extend([f"{list_number}. {item}" for item, list_number in zip(current_list, range(list_number, list_number + len(current_list)))])
            current_list = []
            in_list = False
            list_number = 1  # Reset for new lists
        formatted_lines.append(line)

    if in_list and current_list:
        formatted_lines.extend([f"{list_number}. {item}" for item, list_number in zip(current_list, range(list_number, list_number + len(current_list)))])

    # Join with newlines, ensuring Markdown formatting (paragraphs and lists)
    formatted_text = '\n'.join(formatted_lines)
    return formatted_text

# Helper function for async iteration (not used here due to stream=False, but kept for consistency)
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
    }

    # Fetch the user's settings from the database
    user_settings_doc = await db.userChatSettings.find_one({"user_id": user_id})
    if user_settings_doc:
        return user_settings_doc.get("settings", default_settings)
    return default_settings