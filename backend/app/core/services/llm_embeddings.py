import numpy as np
from typing import List
from langdetect import detect
import logging
import asyncio
import requests
import json
import faiss

from app.core.config import settings
# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

class LLMEmbeddingHandler:
    def __init__(self, model_name= settings.MODEL_NAME, api_url=settings.OLLAMA_URL):
        """Initialize the Ollama embedding model via REST API."""
        self.model = model_name
        self.api_url = api_url.rstrip('/')
        
        # Verify model is available in Ollama
        try:
            response = requests.get(f"{self.api_url}/api/tags")
            response.raise_for_status()
            models = response.json().get('models', [])
            model_names = [m['name'] for m in models]
            print(f"Available models: {model_names}")
            if self.model not in model_names:
                raise ValueError(f"Model {self.model} not found in Ollama")
            logger.info(f"Using Ollama model: {self.model}")
        except Exception as e:
            logger.error(f"Error checking model availability in Ollama: {str(e)}")
            raise ValueError(f"Model {self.model} not available in Ollama")
        
        # Set dimension based on model (confirm with a test embedding)
        test_embedding = self._generate_single_embedding("test", self.model)
        self.dimension = test_embedding.shape[-1]
        logger.info(f"Embedding dimension: {self.dimension}")

    def _generate_single_embedding(self, text: str, model_name) -> np.ndarray:
        """Generate embedding for a single text using Ollama REST API."""
        try:
            payload = {
                "model": model_name or self.model,
                "prompt": text
            }
            response = requests.post(f"{self.api_url}/api/embeddings", json=payload)
            response.raise_for_status()
            embedding = np.array(response.json()['embedding'], dtype=np.float32)
            return embedding
        except Exception as e:
            logger.error(f"Error generating single embedding: {str(e)}")
            raise

    async def generate_embeddings(self, texts: List[str], model_name) -> np.ndarray:
        """Generate embeddings for a list of texts using Ollama."""
        try:
            embeddings = []
            batch_size = 32
            logger.debug(f"Generating embeddings for {len(texts)} texts")
            
            # Pre-filter empty texts
            texts = [t for t in texts if t.strip()]
            if not texts:
                logger.error("All texts are empty after filtering")
                raise ValueError("No features in text")
            
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                logger.debug(f"Processing batch of size: {len(batch)}")
                
                # Detect language for logging (model handles multilingual input)
                sample_text = " ".join(batch[:5]) if len(batch) >= 5 else " ".join(batch)
                lang = detect(sample_text)
                logger.debug(f"Batch language: {lang}")
                
                # Generate embeddings for the batch
                batch_embeddings = []
                for text in batch:
                    embedding = self._generate_single_embedding(text, model_name)
                    batch_embeddings.append(embedding)
                
                embeddings.extend(batch_embeddings)
            
            embeddings_array = np.array(embeddings, dtype=np.float32)
            logger.debug(f"Generated embeddings shape: {embeddings_array.shape}")
            return embeddings_array
        except Exception as e:
            logger.error(f"Error generating embeddings: {str(e)}")
            raise

class LLMEmbeddingProcessor:
    def __init__(self):
        """Initialize the embedding handler and FAISS utilities."""
        self.embedding_handler = LLMEmbeddingHandler()
    
    async def generate_query_embedding(self, prompt: str, model_name) -> np.ndarray:
        """Generate and normalize a query embedding for a single prompt."""
        # Validate prompt
        if not isinstance(prompt, str):
            logger.error(f"Prompt must be a string, got {type(prompt)}")
            raise ValueError("Prompt must be a string")
        
        # Normalize prompt (basic cleaning, can be extended)
        normalized_prompt = prompt.strip().lower()
        logger.debug(f"Normalized prompt: {normalized_prompt}")
        
        # Generate embedding
        query_embedding = await self.embedding_handler.generate_embeddings([normalized_prompt], model_name)
        query_embedding = query_embedding.astype('float32')
        
        # Normalize embedding using FAISS L2 normalization
        faiss.normalize_L2(query_embedding)
        logger.debug(f"Query embedding generated: {query_embedding.shape}")
        
        return query_embedding

    def calculate_cosine_distance(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate cosine distance between two embeddings."""
        # Ensure embeddings are 2D arrays
        if embedding1.ndim == 1:
            embedding1 = embedding1.reshape(1, -1)
        if embedding2.ndim == 1:
            embedding2 = embedding2.reshape(1, -1)
        
        # Cosine distance = 1 - cosine similarity
        cosine_similarity = np.dot(embedding1, embedding2.T) / (
            np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
        )
        cosine_distance = 1 - cosine_similarity
        
        logger.debug(f"Cosine distance calculated: {cosine_distance}")
        return cosine_distance

