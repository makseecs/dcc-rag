import os
import tempfile

from datetime import datetime
from typing import List

from app.core.models import KnowledgeBase
from app.core.config import db, settings
from app.core.services.llm_services import call_llm, get_user_chat_settings
from app.core.services.document_processor import DocumentProcessor

from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from chromadb import PersistentClient
from bson import ObjectId


async def upload_document(user_id: str, file_name: str, file_content: bytes, chat_id: str) -> dict:
    """
    Process and store the uploaded document as a knowledge base.
    Supports PDF, TXT, DOC, DOCX, and image files (using OCR for images).
    Detects if the PDF content is Arabic and processes accordingly.
    """
    

    # Save the file to the server first
    server_file_path = save_file_to_server(file_content, file_name, user_id)
    
    processor = DocumentProcessor()

    # Create a temporary file to store the uploaded content
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_name.split('.')[-1]}") as temp_file:
        temp_file.write(file_content)
        temp_file_path = temp_file.name

    try:
        # Determine the file type and process accordingly
        if file_name.lower().endswith((".png", ".jpg", ".jpeg")):
            # Process image files
            extracted_text = processor.process_image(file_content)
        elif file_name.endswith(".pdf"):
            # Process PDF files
            extracted_text = processor.process_pdf(temp_file_path)
        elif file_name.lower().endswith((".docx", ".doc")):
            # Process DOCX or DOC files
            extracted_text = processor.process_docx_or_doc(temp_file_path, file_name)
        elif file_name.endswith(".txt"):
            # Process TXT files
            extracted_text = processor.process_txt(file_content)
        else:
            raise ValueError("Unsupported file format. Only PDF, TXT, DOC, DOCX, PNG, JPG, and JPEG files are allowed.")

        # Save the extracted text to a temporary .md file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".md") as md_temp_file:
            md_temp_file.write(extracted_text.encode("utf-8"))
            md_temp_file_path = md_temp_file.name

        # Load the extracted text as a document
        loader = TextLoader(md_temp_file_path)
        documents = loader.load()

        # Split the document into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", "?", "!", " ", ""]
        )
        splits = text_splitter.split_documents(documents)

        # Add metadata (e.g., file name) to each chunk
        for split in splits:
            split.metadata["file_name"] = file_name
            split.metadata["server_path"] = server_file_path  # Add the server path to metadata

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
            file_path=server_file_path,  # Store the server file path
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


def save_file_to_server(file_content: bytes, file_name: str, user_id: str) -> str:
    """
    Save the uploaded file to the server's filesystem under uploads/knowledge-base folder.
    
    Args:
        file_content: The binary content of the file
        file_name: The name of the file
        user_id: The ID of the user uploading the file
        
    Returns:
        str: The path where the file was saved
    """
    

    # Create the directory structure if it doesn't exist
    upload_dir = os.path.join(settings.BASE_DIR,"uploads", "knowledge-base")
   
    os.makedirs(upload_dir, exist_ok=True)
    
    # Generate a unique filename to avoid overwriting existing files
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    unique_filename = f"{timestamp}_{file_name}"
    file_path = os.path.join(upload_dir, unique_filename)
    
    # Save the file
    with open(file_path, "wb") as f:
        f.write(file_content)
    
    return file_path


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
