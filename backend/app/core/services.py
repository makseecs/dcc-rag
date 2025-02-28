import os
import csv
import tempfile
import uuid
import re
from io import StringIO
from typing import List, Optional, Tuple
from datetime import datetime

import chromadb
import ollama
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_redis import RedisConfig, RedisVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction

from app.core.config import settings
from app.core.models import ChatMessage, ChatSession

sessions: dict[str, ChatSession] = {}

system_prompt = """
You are an AI assistant tasked with providing detailed answers based solely on the given context. Your goal is to analyze the information provided and formulate a comprehensive, well-structured response to the question.

context will be passed as "Context:"
user question will be passed as "Question:"

To answer the question:
1. Thoroughly analyze the context, identifying key information relevant to the question.
2. Organize your thoughts and plan your response to ensure a logical flow of information.
3. Format your response EXACTLY as follows in Markdown:
   - Use **bold** for headings (e.g., **Tasks Completed by Yasser Elbatal:**).
   - Use numbered lists for tasks, starting each line with "n. " where n is the number (e.g., 1. Device Sharing: Completed), ensuring each list item is on a new line with a single newline (\n) after each item.
   - Separate sections (e.g., tasks for different people) with double newlines (\n\n).
   - Include a description for each task on the same line after the task name and status (e.g., "1. Device Sharing: Completed - Description: Working on Device Sharing issues").
   - Ensure proper grammar, punctuation, and spelling throughout your answer.
   - Do NOT combine list items into a single line; ensure each item starts with its number (e.g., 1., 2., 3.) on a new line, followed by a space and the description.
4. If the context doesn't contain sufficient information to fully answer the question, state this clearly in your response, formatted with Markdown (headings, lists, paragraphs).

Important: Base your entire response solely on the information provided in the context. Do not include any external knowledge or assumptions not present in the given text. Ensure EVERY response uses Markdown formatting with bold headings, numbered lists, and newlines as specified.
"""

def get_redis_store() -> Optional[RedisVectorStore]:
    try:
        embeddings = OllamaEmbeddings(model=settings.EMBEDDING_MODEL)
        return RedisVectorStore(embeddings, config=RedisConfig(index_name="cached_contents", redis_url=settings.REDIS_URL, distance_metric="COSINE", metadata_schema=[{"name": "answer", "type": "text"}]))
    except Exception as e:
        raise Exception(f"Failed to initialize Redis store: {str(e)}")

def create_chat_session(name: str) -> ChatSession:
    if not name.strip():
        raise ValueError("Chat name cannot be empty.")
    session_id = str(uuid.uuid4())
    session = ChatSession(
        session_id=session_id,
        name=name,
        messages=[],  # Explicitly set to empty list
        created_at=datetime.now(),
        last_updated=datetime.now()
    )
    sessions[session_id] = session
    return session

def create_cached_contents(file_content: bytes) -> List[Document]:
    data = file_content.decode("utf-8")
    if not data.strip():
        raise ValueError("Uploaded CSV file is empty.")
    csv_reader = csv.DictReader(StringIO(data))
    if "question" not in csv_reader.fieldnames or "answer" not in csv_reader.fieldnames:
        raise ValueError("CSV must contain 'question' and 'answer' columns.")
    docs = [Document(page_content=row["question"], metadata={"answer": row["answer"]}) for row in csv_reader]
    vector_store = get_redis_store()
    vector_store.add_documents(docs)
    return docs

def process_document(file_content: bytes) -> List[Document]:
    with tempfile.NamedTemporaryFile("wb", suffix=".pdf", delete=False) as temp_file:
        temp_file.write(file_content)
        temp_file_path = temp_file.name
    try:
        loader = PyMuPDFLoader(temp_file_path)
        docs = loader.load()
        if not docs:
            raise ValueError("No content extracted from PDF.")
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP, separators=["\n\n", "\n", ".", "?", "!", " ", ""])
        return text_splitter.split_documents(docs)
    finally:
        os.unlink(temp_file_path)

def get_vector_collection(collection_name: str) -> chromadb.Collection:
    ollama_ef = OllamaEmbeddingFunction(url="http://localhost:11434/api/embeddings", model_name=settings.EMBEDDING_MODEL)
    chroma_client = chromadb.PersistentClient(path=settings.CHROMA_PATH)
    return chroma_client.get_or_create_collection(name=collection_name, embedding_function=ollama_ef, metadata={"hnsw:space": "cosine"})

def add_to_vector_collection(splits: List[Document], collection_name: str, file_name: str):
    collection = get_vector_collection(collection_name)
    for i in range(0, len(splits), settings.BATCH_SIZE):
        batch = splits[i:i + settings.BATCH_SIZE]
        documents = [split.page_content for split in batch]
        metadatas = [split.metadata for split in batch]
        ids = [f"{file_name}_{i + idx}" for idx in range(len(batch))]
        collection.upsert(documents=documents, metadatas=metadatas, ids=ids)

def query_collection(prompt: str, collection_name: str) -> dict:
    collection = get_vector_collection(collection_name)
    return collection.query(query_texts=[prompt], n_results=10)

def query_semantic_cache(query: str) -> Optional[List[Tuple[Document, float]]]:
    vector_store = get_redis_store()
    results = vector_store.similarity_search_with_score(query, k=1)
    if not results:
        return None
    match_percentage = (1 - abs(results[0][1])) * 100
    return results if match_percentage >= 80 else None

def re_rank_cross_encoders(prompt: str, documents: List[str]) -> Tuple[str, List[int]]:
    encoder_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    ranks = encoder_model.rank(prompt, documents, top_k=3)
    relevant_text = "".join(documents[rank["corpus_id"]] for rank in ranks)
    relevant_text_ids = [rank["corpus_id"] for rank in ranks]
    return relevant_text, relevant_text_ids

async def call_llm(context: str, prompt: str, chat_history: List[ChatMessage] = None, session_id: str = None) -> str:
    messages = [{"role": "system", "content": system_prompt}]
    
    if chat_history:
        for msg in chat_history[-5:]:
            messages.append({"role": msg.role, "content": msg.content})
    
    messages.append({"role": "user", "content": f"Context: {context}, Question: {prompt}"})
    
    # Use non-streaming mode to get the full response at once
    response = ollama.chat(
        model=settings.MODEL_NAME,
        stream=False,  # Disable streaming to get the full response
        messages=messages,
    )
    
    full_response = response['message']['content']
    print(f"Debug: Full LLM response: {full_response}")  # Debug log to check the full response
    
    # Format the response to include newlines, paragraphs, and numbered lists in Markdown
    formatted_response = format_response(full_response)
    print(f"Debug: Formatted response: {formatted_response}")  # Debug log to check formatted output
    
    # Update session history if session_id is provided
    if session_id and session_id in sessions:
        current_session = sessions[session_id]
        current_session.messages.append(ChatMessage(role="user", content=prompt, timestamp=datetime.now()))
        current_session.messages.append(ChatMessage(role="assistant", content=formatted_response, timestamp=datetime.now()))
        current_session.last_updated = datetime.now()
    
    return formatted_response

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
                    status_match = re.search(r':\s*(Completed|In Progress|Planned)?\s*-?\s*(Description:.*)?$', cleaned_text)
                    if status_match:
                        status_part = status_match.group(1) or ""
                        desc_part = status_match.group(2) or ""
                        formatted_item = f"{cleaned_text.replace(status_match.group(0), '')}{status_part}{desc_part}"
                    else:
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