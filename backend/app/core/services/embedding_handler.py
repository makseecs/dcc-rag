
import numpy as np
from typing import List
from langdetect import detect
import torch
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer
import logging

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

class EmbeddingHandler:
    def __init__(self):
        # Set device to GPU (RTX 4090)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"GPU Memory Available: {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB")
        logger.info(f"Using device: {self.device} (GPU: {torch.cuda.get_device_name(0)})")
        
        # English model (MiniLM)
        self.english_model = SentenceTransformer("all-MiniLM-L12-v2")
        self.english_model.to(self.device)  # Move to GPU
        
        # Arabic model (AraBERT)
        self.arabic_tokenizer = AutoTokenizer.from_pretrained("aubmindlab/bert-base-arabertv2")
        self.arabic_model = AutoModel.from_pretrained("aubmindlab/bert-base-arabertv2")
        self.arabic_model.to(self.device)  # Move to GPU
        
        # Dimension (using AraBERT's 768 as standard since it's larger)
        self.dimension = 768
        
        # Optimize for GPU
        torch.cuda.empty_cache()  # Clear any residual memory
        
    async def generate_embeddings(self, texts: List[str]) -> np.ndarray:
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
                
                # Detect language on a larger sample to avoid URL confusion
                sample_text = " ".join(batch[:5]) if len(batch) >= 5 else " ".join(batch)
                lang = detect(sample_text)
                logger.debug(f"Batch language: {lang}")
                
                if lang == "ar":
                    logger.debug(f"Tokenizing Arabic batch")
                    inputs = self.arabic_tokenizer(
                        batch,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=512
                    )
                    logger.debug(f"Tokenized input IDs shape: {inputs['input_ids'].shape}")
                    if inputs['input_ids'].shape[1] <= 2:  # Only [CLS] and [SEP]
                        logger.error("No meaningful tokens produced by Arabic tokenizer")
                        raise ValueError("No features in text")
                    
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    with torch.no_grad():
                        outputs = self.arabic_model(**inputs)
                        batch_embeddings = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
                else:
                    logger.debug(f"Encoding English batch")
                    batch_embeddings = self.english_model.encode(
                        batch,
                        batch_size=len(batch),
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                        device=self.device
                    )
                    batch_embeddings = self._pad_to_768(batch_embeddings)
                
                embeddings.extend(batch_embeddings)
            
            embeddings_array = np.array(embeddings, dtype=np.float32)
            logger.debug(f"Generated embeddings shape: {embeddings_array.shape}")
            return embeddings_array
        except Exception as e:
            logger.error(f"Error generating embeddings: {str(e)}")
            raise
    
    def _pad_to_768(self, embeddings: np.ndarray) -> np.ndarray:
        """Pad MiniLM's 384 dimensions to match AraBERT's 768 dimensions."""
        if embeddings.shape[-1] == 768:
            return embeddings
        padded = np.zeros((len(embeddings), 768), dtype=np.float32)
        padded[:, :384] = embeddings  # Copy original embeddings
        return padded

