import base64
import os
import tempfile
from datetime import datetime
from typing import List
import aiohttp
import requests
from app.core.models import KnowledgeBase
from app.core.config import db, settings
from app.core.services.llm_services import call_llm, get_user_chat_settings

from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from chromadb import PersistentClient
from bson import ObjectId
from langdetect import detect  # Library for language detection


async def upload_document(user_id: str, file_name: str, file_content: bytes, chat_id: str) -> dict:
    """
    Process and store the uploaded document as a knowledge base.
    Supports PDF, TXT, and image files (using OCR for images).
    Detects if the PDF content is Arabic and calls OCR; otherwise, uses PyMuPDFLoader for English.
    """
    # Create a temporary file to store the uploaded content
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_name.split('.')[-1]}") as temp_file:
        temp_file.write(file_content)
        temp_file_path = temp_file.name

    try:
        # Check if the file is an image
        if file_name.lower().endswith((".png", ".jpg", ".jpeg")):
            # Prepare base64-encoded data for the OCR API
            base64_content = base64.b64encode(file_content).decode("utf-8")
            payload = {
                "filename": file_name,
                "file": base64_content
            }

            # Perform OCR on the image by calling the API
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    "http://192.168.1.158:3535/extract",
                    json=payload,
                    headers={"Content-Type": "application/json"}
                ) as response:
                    print("response: ", response)
                    if response.status != 200:
                        error_text = await response.text()
                        raise ValueError(f"OCR extraction failed: {error_text}")
                    ocr_result = await response.text()  # OCR result in .md format

            # Write the OCR result to a temporary .md file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".md") as md_temp_file:
                md_temp_file.write(ocr_result.encode("utf-8"))
                md_temp_file_path = md_temp_file.name

            # Load the OCR result as a text document
            loader = TextLoader(md_temp_file_path)

        elif file_name.endswith(".pdf"):
            # Load the PDF document using PyMuPDFLoader to extract text
            loader = PyMuPDFLoader(temp_file_path)
            documents = loader.load()

            # Detect the language of the extracted text
            combined_text = "\n".join([doc.page_content for doc in documents])
            detected_language = detect(combined_text)

            if detected_language == "ar":
                # If the content is in Arabic, call the OCR server
                base64_content = base64.b64encode(file_content).decode("utf-8")
                payload = {
                    "filename": file_name,
                    "file": base64_content
                }

                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        "http://192.168.1.158:3535/convert_and_extract",
                        json=payload,
                        headers={"Content-Type": "application/json"}
                    ) as response:
                        print("response: ", response)
                        if response.status != 200:
                            error_text = await response.text()
                            raise ValueError(f"OCR extraction failed: {error_text}")
                        ocr_result = await response.text()  # OCR result in .md format

                # Write the OCR result to a temporary .md file
                with tempfile.NamedTemporaryFile(delete=False, suffix=".md") as md_temp_file:
                    md_temp_file.write(ocr_result.encode("utf-8"))
                    md_temp_file_path = md_temp_file.name

                # Load the OCR result as a text document
                loader = TextLoader(md_temp_file_path)
            else:
                # If the content is in English, proceed with the extracted text
                pass  # No action needed, `loader` already contains the extracted text

        elif file_name.endswith(".txt"):
            # Load the TXT document
            loader = TextLoader(temp_file_path)
        else:
            raise ValueError("Unsupported file format. Only PDF, TXT, PNG, JPG, and JPEG files are allowed.")

        # Load and split the document
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", "?", "!", " ", ""]
        )
        splits = text_splitter.split_documents(documents)

        # Add metadata (e.g., file name) to each chunk
        for split in splits:
            split.metadata["file_name"] = file_name

        # Embed and store chunks in the vector database
        collection_name = f"chat_{chat_id}"  # Collection tied to the chat
        embed_and_store_chunks(splits, collection_name)

        # Save the knowledge base to the database
        kb_data = KnowledgeBase(
            user_id=user_id,
            chat_id=chat_id,  # Associate the knowledge base with the chat
            name=file_name,
            content="\n".join([split.page_content for split in splits]),
            file_name=file_name,
            created_at=datetime.now(),
            shared_with_chats=[chat_id],  # Automatically share with the associated chat
            deactivated=False  # Default to False
        ).dict()
        result = await db.knowledge_bases.insert_one(kb_data)
        return {"kb_id": str(result.inserted_id)}

    finally:
        # Clean up temporary files
        if os.path.exists(temp_file_path):
            os.unlink(temp_file_path)
        if "md_temp_file_path" in locals() and os.path.exists(md_temp_file_path):
            os.unlink(md_temp_file_path)
                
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
    update_collection_deactivation(collection_name, deactivate)

    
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


def process_and_split_document(file_content: bytes, file_name: str) -> List[Document]:
    """
    Process the uploaded document, split it into chunks, and return as a list of Documents.
    """
    # Save the file temporarily
    with tempfile.NamedTemporaryFile("wb", suffix=".pdf", delete=False) as temp_file:
        temp_file.write(file_content)
        temp_file_path = temp_file.name

    try:
        # Load the document
        loader = PyMuPDFLoader(temp_file_path)
        documents = loader.load()

        # Split the document into smaller chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", "?", "!", " ", ""]
        )
        splits = text_splitter.split_documents(documents)

        # Add metadata (e.g., file name) to each chunk
        for split in splits:
            split.metadata["file_name"] = file_name

        return splits
    finally:
        os.unlink(temp_file_path)

def embed_and_store_chunks(splits: List[Document], collection_name: str):
    """
    Embed the document chunks and store them in a vector database.
    Include a 'deactivated' field in the metadata for future filtering.
    """
    # Initialize embeddings and vector store
    ollama_ef = OllamaEmbeddingFunction(url=settings.LLM_URL_EMBEDDINGS, model_name=settings.EMBEDDING_MODEL)
    chroma_client = PersistentClient(path=settings.CHROMA_PATH)
    collection = chroma_client.get_or_create_collection(
        name=collection_name,
        embedding_function=ollama_ef,
        metadata={"hnsw:space": "cosine"}
    )

    # Prepare data for upsert
    documents = [split.page_content for split in splits]
    
    # Add 'deactivated: False' to each chunk's metadata
    metadatas = [
        {**split.metadata, "deactivated": False}  # Default to False
        for split in splits
    ]
    
    # Generate unique IDs for each chunk
    ids = [f"{split.metadata['file_name']}_{i}" for i, split in enumerate(splits)]

    # Upsert chunks into the collection
    collection.upsert(documents=documents, metadatas=metadatas, ids=ids)

async def retrieve_relevant_chunks(prompt: str, collection_name: str, user_id: str) -> List[str]:
    """
    Retrieve relevant chunks from the vector database based on the user's prompt.
    Exclude deactivated documents.
    """
    # Get the vector collection
    collection = get_vector_collection(collection_name)

    # Fetch user-specific settings
    user_settings = await get_user_chat_settings(user_id)

    # Query the collection for relevant chunks
    results = collection.query(
        query_texts=[prompt],
        n_results=user_settings.get("TOP_N", 5),
        where={"deactivated": False}  # Exclude deactivated documents
    )
    relevant_chunks = results.get("documents", [[]])[0]  # Extract the list of documents
    return relevant_chunks


def get_vector_collection(collection_name: str):
    """
    Get or create a ChromaDB collection for storing embeddings.
    """
    ollama_ef = OllamaEmbeddingFunction(url=settings.LLM_URL_EMBEDDINGS, model_name=settings.EMBEDDING_MODEL)
    chroma_client = PersistentClient(path=settings.CHROMA_PATH)
    return chroma_client.get_or_create_collection(
        name=collection_name,
        embedding_function=ollama_ef,
        metadata={"hnsw:space": "cosine"}
    )

def update_collection_deactivation(collection_name: str, deactivated: bool):
    """
    Deactivate all chunks in a specific ChromaDB collection by setting the 'deactivated' field to True or False.
    """
    # Initialize the ChromaDB client
    chroma_client = PersistentClient(path=settings.CHROMA_PATH)

    # Get the collection
    collection = chroma_client.get_collection(name=collection_name)

    if not collection:
        raise ValueError(f"Collection '{collection_name}' not found.")

    try:
        # Fetch all chunks (documents, embeddings, and metadata) from the collection
        all_data = collection.get(include=["documents", "embeddings", "metadatas"])

        # Extract the data
        ids = all_data["ids"]  # IDs are always returned by default
        documents = all_data["documents"]
        embeddings = all_data["embeddings"]
        metadatas = all_data["metadatas"]

        # Update the 'deactivated' field in the metadata for each chunk
        updated_metadatas = [
            {**meta, "deactivated": deactivated}  # Set 'deactivated' to True or False
            for meta in metadatas
        ]

        # Clear the existing collection data
        collection.delete(ids=ids)

        # Re-upsert the updated chunks back into the collection
        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=updated_metadatas
        )

        print(f"All chunks in collection '{collection_name}' have been {'deactivated' if deactivated else 'activated'}.")

    except Exception as e:
        print(f"Error deactivating chunks in collection '{collection_name}': {str(e)}")
        raise
        
async def generate_response_with_rag(chat_id: str, prompt: str, user_id: str) -> str:
    """
    Generate a response using RAG (Retrieval-Augmented Generation).
    """
    collection_name = f"chat_{chat_id}"  # Collection tied to the chat

    # Step 1: Retrieve relevant chunks from the vector database
    relevant_chunks = await (prompt, collection_name, user_id)

    if not relevant_chunks:
        return "I cannot find this in my knowledge base."

    # Step 2: Augment the prompt with the retrieved context
    context = "\n".join(relevant_chunks)
    augmented_prompt = f"Context: {context}\n\nQuestion: {prompt}"

    # Step 3: Send the augmented prompt to the LLM for generation
    try:
        response = await call_llm(context=context, prompt=prompt)
        return response
    except Exception as e:
        raise ValueError(f"Failed to generate response: {str(e)}")