import os
import tempfile
import requests

from datetime import datetime
from typing import List
from sklearn.decomposition import PCA

import json
import faiss
import numpy as np
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer

from app.core.models import KnowledgeBase
from app.core.config import db, settings
from app.core.services.document_processor import DocumentProcessor

from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from bson import ObjectId
from langdetect import detect


# Define the path for storing FAISS index files
FAISS_INDEX_DIR = os.path.join(os.getcwd(), "faiss_indexes")
os.makedirs(FAISS_INDEX_DIR, exist_ok=True)  # Create the directory if it doesn't exist

# Initialize MongoDB client
mongo_client = MongoClient(settings.MONGO_URI)
mongo_db = mongo_client["knowledge_base"]
mongo_collection = mongo_db["documents"]

# Initialize embedding model



def generate_embeddings(texts: list[str], model_name: str) -> list[list[float]]:
    """
    Generate embeddings for a list of text inputs using the Ollama embedding endpoint.
    Normalize embeddings for cosine similarity.
    """
    # Define the Ollama embedding endpoint
    embedding_url = f"{settings.LLM_URL_EMBEDDINGS}"

    # Prepare the request payload
    payload = {
        "model": model_name,
        "input": texts
    }

    try:
        # Send the request to the Ollama embedding endpoint
        response = requests.post(embedding_url, json=payload)
        response.raise_for_status()  # Raise an exception for HTTP errors

        # Parse the response JSON
        response_data = response.json()
        
        print(f"Ollama response: {response_data}")

        # Validate the response structure
        if "data" not in response_data:
            raise ValueError("Invalid response from Ollama embedding endpoint: 'data' key is missing.")

        # Extract embeddings from the response
        embeddings = response_data["data"]

        # Convert embeddings to a NumPy array
        embeddings_array = np.array([item["embedding"] for item in embeddings]).astype('float32')

        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings_array)

        # Convert back to a list of lists
        embeddings = embeddings_array.tolist()

    except requests.exceptions.RequestException as e:
        print(f"HTTP request failed: {str(e)}")
        raise
    except KeyError as e:
        print(f"KeyError: Missing key in Ollama response - {str(e)}")
        raise
    except Exception as e:
        print(f"Error generating embeddings: {str(e)}")
        raise

    return embeddings

def split_document_into_chunks(documents: List[Document], chunk_size: int = 500, chunk_overlap: int = 100) -> List[Document]:
    """
    Split documents into semantically meaningful chunks.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", "?", "!", " ", ""],
        keep_separator=True
    )
    splits = text_splitter.split_documents(documents)
    return splits

async def upload_document(user_id: str, file_name: str, file_content: bytes, chat_id: str, embedding_model_name: str) -> dict:
    """
    Process and store the uploaded document as a knowledge base.
    Supports PDF, TXT, DOC, DOCX, and image files (using OCR for images).
    Embedding model name is provided by the frontend.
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
            extracted_text = await processor.process_image(file_name, file_content)
        elif file_name.endswith(".pdf"):
            extracted_text = await processor.process_pdf(file_name, file_content)
        elif file_name.endswith(".txt"):
            extracted_text = processor.process_txt(file_content)
        else:
            raise ValueError("Unsupported file format. Only PDF, TXT, PNG, JPG, and JPEG files are allowed.")

        # Save the extracted text to a temporary .md file
        temp_file_path = processor.save_to_temp_file(extracted_text, suffix=".md")

        # Load the extracted text as a document
        loader = TextLoader(temp_file_path)
        documents = loader.load()

        # Detect language
        combined_text = "\n".join([doc.page_content for doc in documents])
        detected_language = detect(combined_text)
        print(f"Language detected: {detected_language}")

        splits = split_document_into_chunks(documents, chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP)

        # Add metadata to each chunk
        for split in splits:
            split.metadata["file_name"] = file_name
            split.metadata["server_path"] = server_file_path

        # Embed and store chunks in MongoDB + FAISS
        collection_name = f"chat_{chat_id}"
        embed_and_store_chunks(splits, collection_name, embedding_model_name)

        # Save the knowledge base to the database
        kb_data = KnowledgeBase(
            user_id=user_id,
            chat_id=chat_id,
            name=file_name,
            content="\n".join([split.page_content for split in splits]),
            file_name=file_name,
            file_path=server_file_path,
            created_at=datetime.now(),
            shared_with_chats=[chat_id],
            deactivated=False,
            embedding_modal=embedding_model_name
        ).dict()
        result = await db.knowledge_bases.insert_one(kb_data)
        return {"kb_id": str(result.inserted_id)}

    except Exception as e:
        print(f"Error embedding and storing chunks: {str(e)}")
        raise
    finally:
        # Clean up temporary files
        if os.path.exists(temp_file_path):
            os.unlink(temp_file_path)

def embed_and_store_chunks(splits: List[Document], collection_name: str, embedding_model_name: str):
    """
    Embed the document chunks and store them in MongoDB.
    Use FAISS for similarity search and save the FAISS index to /faiss_indexes.
    Store the embedding model name in the metadata.
    """
    try:
        # Generate embeddings for the chunks using the specified model
        texts = [split.page_content for split in splits]
        embeddings = generate_embeddings(texts, embedding_model_name)

        # Store embeddings and metadata in MongoDB
        documents = []
        doc_ids = []  # To maintain order for FAISS
        for i, (split, embedding) in enumerate(zip(splits, embeddings)):
            doc_id = ObjectId()
            doc_ids.append(doc_id)  # Track order
            documents.append({
                "_id": doc_id,
                "text": split.page_content,
                "embedding": embedding,
                "metadata": {
                    **split.metadata,
                    "deactivated": False,
                    "chat_id": collection_name,
                    "embedding_model": embedding_model_name
                }
            })
            split.metadata["mongo_id"] = str(doc_id)

        mongo_collection.insert_many(documents)

        # Build and save FAISS index
        embeddings_array = np.array([doc["embedding"] for doc in documents]).astype('float32')
        dimension = embeddings_array.shape[1]  # Full embedding dimensionality
        nlist = min(100, len(documents))  # Number of clusters for IVF
        quantizer = faiss.IndexFlatIP(dimension)  # Inner Product (cosine similarity)
        faiss_index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)
        faiss_index.train(embeddings_array)
        faiss_index.add_with_ids(embeddings_array, np.array(doc_ids))  # Add IDs directly to FAISS

        # Save FAISS index to the /faiss_indexes directory
        faiss_index_path = os.path.join(FAISS_INDEX_DIR, f"{collection_name}_faiss.index")
        faiss.write_index(faiss_index, faiss_index_path)

        print(f"Successfully embedded and stored {len(documents)} chunks in MongoDB.")
        print(f"FAISS index saved to: {faiss_index_path}")

    except Exception as e:
        print(f"Error embedding and storing chunks: {str(e)}")
        raise

async def retrieve_relevant_chunks(prompt: str, collection_name: str, embedding_model_name: str, doc_names: list[str]) -> List[str]:
    """
    Retrieve relevant chunks from MongoDB + FAISS based on the user's prompt.
    Exclude deactivated documents and filter by the specified embedding model name.
    """
    try:
        # Generate embedding for the query text using the Ollama embedding endpoint
        query_embedding = generate_embeddings([prompt], embedding_model_name)[0]
        query_embedding = np.array([query_embedding]).astype('float32')

        # Normalize query embedding for cosine similarity
        faiss.normalize_L2(query_embedding)

        # Load FAISS index from the /faiss_indexes directory
        faiss_index_path = os.path.join(FAISS_INDEX_DIR, f"{collection_name}_faiss.index")
        faiss_index = faiss.read_index(faiss_index_path)

        # Perform similarity search
        distances, indices = faiss_index.search(query_embedding, settings.TOP_K)

        # Fetch all document IDs and their corresponding FAISS indices
        all_docs = list(mongo_collection.find({}, {"_id": 1}))  # Fetch only the _id field
        doc_ids = [doc["_id"] for doc in all_docs]

        # Fetch corresponding documents from MongoDB
        relevant_chunks = []
        for i in indices[0]:
            doc_id = doc_ids[i]  # Get the document ID from the list
            doc = mongo_collection.find_one({
                "_id": doc_id,
                "metadata.chat_id": collection_name,
                "metadata.deactivated": False,
                "metadata.embedding_model": embedding_model_name,
                "metadata.file_name": {"$in": doc_names}
            })

            if doc and "text" in doc:
                relevant_chunks.append(doc["text"])

        return relevant_chunks

    except Exception as e:
        print(f"Error performing vector search: {str(e)}")
        raise
    
def vector_search(query_text: str, collection_name: str, top_k: int = 5):
    """
    Perform a vector similarity search using FAISS.
    """
    try:
        # Generate embedding for the query text
        query_embedding = np.array(generate_embeddings([query_text])[0]).astype('float32')

        # Load FAISS index from disk
        faiss_index = faiss.read_index(f"{collection_name}_faiss.index")

        # Perform search
        distances, indices = faiss_index.search(np.array([query_embedding]), top_k)

        # Fetch corresponding documents from MongoDB
        results = []
        for i in indices[0]:
            doc = mongo_collection.find_one({"_id": ObjectId(list(mongo_collection.find())[i]["_id"])})
            results.append({
                "text": doc["text"],
                "metadata": doc["metadata"],
                "distance": float(distances[0][i])
            })

        return results

    except Exception as e:
        print(f"Error performing vector search: {str(e)}")
        raise


def save_file_to_server(file_content: bytes, file_name: str, user_id: str) -> str:
    """
    Save the uploaded file to the server's filesystem under uploads/knowledge-base folder.
    """
    # Create the directory structure if it doesn't exist
    upload_dir = os.path.join(settings.BASE_DIR, "uploads", "knowledge-base")
    os.makedirs(upload_dir, exist_ok=True)

    # Save the file
    file_path = os.path.join(upload_dir, file_name)
    with open(file_path, "wb") as f:
        f.write(file_content)

    return file_path
                      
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
    doc_name = kb["name"]
    update_collection_deactivation(collection_name, deactivate, doc_name)

    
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



def update_collection_deactivation(collection_name: str, deactivated: bool, doc_name: str):
    """
    Deactivate or activate all chunks in a specific MongoDB collection by setting the 'deactivated' field.
    """
    print('Deactivating document:', doc_name)
    try:
        # Update the 'deactivated' field in the metadata for all documents in the collection
        mongo_collection.update_many(
            {'metadata.file_name': doc_name, 'metadata.chat_id': collection_name },  # Match all documents
            {"$set": {"metadata.deactivated": deactivated}}
        )

        print(f"All chunks in collection '{collection_name}' have been {'deactivated' if deactivated else 'activated'}.")

    except Exception as e:
        print(f"Error updating 'deactivated' status in collection '{collection_name}': {str(e)}")
        raise
    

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
