import base64
import io
import os
import aiohttp
import asyncio
import tempfile
import pdf2image
import pytesseract
import cv2
import numpy as np
import mammoth
import subprocess
from PIL import Image
from langchain_community.document_loaders import PyMuPDFLoader
from langdetect import detect
from docx import Document as DocxDocument
import pandas as pd
from camel_tools.utils.charmap import CharMapper
from camel_tools.utils.dediac import dediac_ar
from camel_tools.utils.normalize import normalize_unicode
from datetime import datetime
import re
from concurrent.futures import ThreadPoolExecutor
import logging
from app.core.config import db
from app.core.services.llm_embeddings import LLMEmbeddingHandler

logger = logging.getLogger(__name__)
embedding_handler = LLMEmbeddingHandler()

class DocumentProcessor:
    def __init__(self, chat_id: str, user_id: str):
        self.ocr_server_url = "http://192.168.1.111:3535"
        self.ocr_configs = {
            "default": {"lang": "eng", "config": "--psm 6 --oem 3", "preprocess": "basic"},
            "law_book": {"lang": "eng", "config": "--psm 3 --oem 3", "preprocess": "high_contrast"},
            "research_paper": {"lang": "eng", "config": "--psm 3 --oem 3", "preprocess": "high_contrast"},
            "medical_book": {"lang": "eng", "config": "--psm 3 --oem 3", "preprocess": "denoise"},
            "banner": {"lang": "eng", "config": "--psm 7 --oem 3", "preprocess": "sharpen"},
            "pamphlet": {"lang": "eng", "config": "--psm 6 --oem 3", "preprocess": "basic"},
            "brochure": {"lang": "eng", "config": "--psm 6 --oem 3", "preprocess": "basic"},
            "bank_statement": {"lang": "eng", "config": "--psm 4 --oem 3", "preprocess": "table"},
            "financial_sheet": {"lang": "eng", "config": "--psm 4 --oem 3", "preprocess": "table"},
            "arabic": {"lang": "ara", "config": "--psm 6 --oem 3", "preprocess": "basic"}
        }
        self.chat_id = chat_id
        self.user_id = user_id
        self.db = db
        self.embeddings_collection = self.db["embeddings"]
        self.chunks_key_values_collection = self.db["chunks_key_values"]
        self.executor = ThreadPoolExecutor(max_workers=4)

    async def store_chunks(self, file_name: str, file_type: str, chunks: list, language: str, page_number: int = 1, kb_id: str = None):
        """Store text chunks with embeddings in MongoDB embeddings collection."""
        try:
            if not chunks:
                logger.warning(f"No chunks to store for file: {file_name}, page: {page_number}")
                return

            chunk_embeddings = await embedding_handler.generate_embeddings(chunks)
            embedding_model_name = "qwen2.5:14b"

            embeddings_to_store = []
            for chunk_num, (chunk, embedding) in enumerate(zip(chunks, chunk_embeddings), 1):
                chunk_doc = {
                    "text": chunk,
                    "embedding": embedding.tolist(),
                    "chat_id": self.chat_id,
                    "user_id": self.user_id,
                    "kb_id": kb_id or f"temp_{file_name}",
                    "deactivated": False,
                    "createdAt": datetime.utcnow(),
                    "metadata": {
                        "file_name": file_name,
                        "file_type": file_type,
                        "language": language,
                        "page_number": page_number,
                        "chunk_id": f"{file_name}_{page_number}_{chunk_num}",
                        "chunk_number": chunk_num,
                        "embedding_model": embedding_model_name,
                        "word_count": len(chunk.split()),
                        "character_count": len(chunk),
                        "processed_date": datetime.utcnow().isoformat(),
                        "source": "document_processor",
                        "timestamp": datetime.utcnow()
                    }
                }
                embeddings_to_store.append(chunk_doc)

            if embeddings_to_store:
                await self.embeddings_collection.insert_many(embeddings_to_store)
                logger.debug(f"Stored {len(embeddings_to_store)} chunks with embeddings for file: {file_name}, page: {page_number}")
        except Exception as e:
            logger.error(f"Error storing chunks for file {file_name}, page {page_number}: {str(e)}")
            raise

    def preprocess_image(self, image: Image.Image, preprocess_type: str) -> Image.Image:
        """Preprocess image based on document type."""
        img = np.array(image)
        if preprocess_type == "basic":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        elif preprocess_type == "high_contrast":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            img = cv2.convertScaleAbs(img, alpha=2.0, beta=10)
            img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        elif preprocess_type == "denoise":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            img = cv2.medianBlur(img, 3)
            img = cv2.fastNlMeansDenoising(img, h=30)
        elif preprocess_type == "sharpen":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            img = cv2.filter2D(img, -1, kernel)
        elif preprocess_type == "table":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                      cv2.THRESH_BINARY_INV, 11, 2)
        return Image.fromarray(img)

    def preprocess_arabic_text(self, text: str) -> str:
        """Preprocess Arabic text."""
        normalized_text = normalize_unicode(text)
        dediacritized_text = dediac_ar(normalized_text)
        char_mapper = CharMapper.builtin_mapper("arclean")
        return char_mapper.map_string(dediacritized_text)

    async def call_ocr_server(self, file_name: str, file_content: bytes) -> str:
        """Call external OCR server for Arabic text."""
        base64_content = base64.b64encode(file_content).decode("utf-8")
        payload = {"filename": file_name, "file": base64_content}
        async with aiohttp.ClientSession(timeout=None) as session:
            async with session.post(
                f"{self.ocr_server_url}/convert_and_extract",
                json=payload,
                headers={"Content-Type": "application/json"}
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise ValueError(f"OCR server extraction failed: {error_text}")
                return await response.text()

    def chunk_by_law_sections(self, text: str) -> list:
        """Chunk legal documents by articles and sections."""
        patterns = [
            r'(Article|Section|§)\s*\d+[.:]?\s*',
            r'\d+\.\d+\s*[.-]',
            r'[IVXLCDM]+\.\s*'
        ]
        combined_pattern = '|'.join(patterns)
        chunks = re.split(f'({combined_pattern})', text)
        results = []
        current_chunk = ""
        
        for chunk in chunks:
            if re.match(combined_pattern, chunk):
                if current_chunk.strip():
                    results.append(current_chunk.strip())
                current_chunk = chunk
            else:
                current_chunk += chunk
        if current_chunk.strip():
            results.append(current_chunk.strip())
        return [chunk for chunk in results if chunk.strip()]

    def chunk_by_table_rows(self, text: str) -> list:
        """Chunk table-based documents by rows."""
        lines = text.split('\n')
        chunks = []
        current_chunk = []
        
        for line in lines:
            if line.strip():
                if len(line.split()) > 2:
                    if current_chunk:
                        chunks.append('\n'.join(current_chunk))
                        current_chunk = []
                    chunks.append(line.strip())
                else:
                    current_chunk.append(line.strip())
        if current_chunk:
            chunks.append('\n'.join(current_chunk))
        return [chunk for chunk in chunks if chunk.strip()]

    def chunk_by_paragraphs(self, text: str, language: str) -> list:
        """Chunk regular documents by paragraphs."""
        if language == "ar":
            return [para.strip() for para in re.split(r'\n\s*\n|[\u061f\u060c]\s*\n', text) if para.strip()]
        return [para.strip() for para in re.split(r'\n\s*\n|[.!?]\s*\n', text) if para.strip()]

    def chunk_arabic_by_separator(self, text: str) -> list:
        """Chunk Arabic text by (X/Y) pattern, falling back to paragraph separation if pattern not found."""
        separator_pattern = r'\(\d+/\d+\)'
        parts = re.split(f'({separator_pattern})', text)
        chunks = []
        current_chunk = ""
        pattern_found = False
        
        for part in parts:
            if re.match(separator_pattern, part):
                pattern_found = True
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                current_chunk = part
            else:
                current_chunk += part
        
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        if pattern_found and chunks:
            return chunks
        
        paragraph_pattern = r'\n\s*\n|[\u061f\u060c]\s*\n'
        paragraphs = re.split(paragraph_pattern, text)
        return [para.strip() for para in paragraphs if para.strip()]

    async def process_arabic_with_key_value(self, file_name: str, text: str):
        """Process Arabic text by extracting bracketed Arabic text as key and other text as value."""
        key_pattern = r'[\u0600-\u06FF\s]+'
        bracket_pattern = r'\([^()]*?\)'
        logger.debug("Finding bracketed sections with pattern: %s", bracket_pattern)
        bracket_matches = list(re.finditer(bracket_pattern, text))
        if not bracket_matches:
            logger.debug("No bracketed sections found, falling back to paragraph chunking")
            paragraphs = self.chunk_arabic_by_separator(text)
            chunks = [{"key": f"Paragraph_{i+1}", "value": para} for i, para in enumerate(paragraphs)]
        else:
            chunks = []
            current_key = None
            last_pos = 0
            
            for i, match in enumerate(bracket_matches):
                start, end = match.span()
                bracket_content = match.group(0)[1:-1]
                
                if re.fullmatch(key_pattern, bracket_content):
                    logger.debug("Found key at position %d: %s", start, bracket_content)
                    if current_key is not None:
                        value = text[last_pos:start].strip()
                        if value:
                            chunks.append({"key": current_key, "value": value})
                    current_key = bracket_content
                    last_pos = end
                else:
                    logger.debug("Bracket at position %d is not a key: %s", start, bracket_content)
                    continue
            
            if current_key:
                value = text[last_pos:].strip()
                if value:
                    chunks.append({"key": current_key, "value": value})
        
        logger.debug("Extracted chunks: %s", chunks)
        
        for chunk in chunks:
            chunk_doc = {
                "file_name": file_name,
                "file_type": "arabic_text",
                "createdAt": datetime.utcnow(),
                "language": "ar",
                "key": chunk["key"],
                "value": chunk["value"],
                "chat_id": self.chat_id,
                "user_id": self.user_id,
                "clean_word": self.preprocess_arabic_text(chunk["key"]),
                "word_count": len(chunk["value"].split()),
                "character_count": len(chunk["value"]),
                "processed_date": datetime.utcnow().isoformat(),
                "source": "document_processor",
                "status": "processed"
            }
            logger.debug("Inserting chunk into chunks_key_values: %s", chunk_doc["key"])
            await self.chunks_key_values_collection.insert_one(chunk_doc)
        
        return text

    async def process_pdf(self, file_name: str, file_content: bytes, doc_type: str = "default", language: str = 'english') -> str:
        """Process PDF files with type-specific chunking, optimized for large documents."""
        config = self.ocr_configs.get(doc_type, self.ocr_configs["default"])
        logger.debug("Processing PDF file: %s, doc_type: %s", file_name, doc_type)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(file_content)
            temp_file_path = temp_file.name

        try:
            all_text = ""
            if language == "arabic":
                original_text = await self.call_ocr_server(file_name, file_content)
                text = self.preprocess_arabic_text(original_text.strip())
                chunks = self.chunk_arabic_by_separator(text)
                await self.store_chunks(file_name, "pdf", chunks, "ar")
                await self.process_arabic_with_key_value(file_name, text)
                return text

            try:
                loader = PyMuPDFLoader(temp_file_path)
                documents = loader.load()
            except Exception as e:
                logger.error(f"Failed to load PDF with PyMuPDFLoader: {str(e)}")
                documents = []

            # Batch process pages to manage memory
            batch_size = 50
            for batch_start in range(0, len(documents), batch_size):
                batch_docs = documents[batch_start:batch_start + batch_size]
                for page_num, doc in enumerate(batch_docs, batch_start + 1):
                    text = doc.page_content.strip()
                    logger.debug(f"Processing page {page_num}: {'non-empty' if text else 'empty'}")

                    if not text:
                        logger.warning(f"Page {page_num} is empty, attempting OCR fallback")
                        try:
                            images = pdf2image.convert_from_path(temp_file_path, dpi=200, first_page=page_num, last_page=page_num)
                            if not images:
                                logger.warning(f"No image extracted for page {page_num}, skipping")
                                continue
                            page_image = images[0]
                            
                            # Check if the page has meaningful content (e.g., non-blank image)
                            img_array = np.array(page_image)
                            if img_array.std() < 10:  # Low standard deviation indicates a blank page
                                logger.debug(f"Page {page_num} appears blank, skipping OCR")
                                continue

                            preprocessed = self.preprocess_image(page_image, config["preprocess"])
                            text = await asyncio.get_event_loop().run_in_executor(
                                self.executor,
                                lambda: pytesseract.image_to_string(preprocessed, lang=config["lang"], config=config["config"])
                            )
                            text = text.strip()
                            logger.debug(f"OCR extracted {len(text)} characters from page {page_num}")
                        except Exception as e:
                            logger.error(f"OCR failed for page {page_num}: {str(e)}")
                            text = ""

                    if not text:
                        logger.warning(f"No content extracted for page {page_num}, skipping")
                        continue

                    language = detect(text)
                    if doc_type in ["bank_statement", "financial_sheet"]:
                        chunks = self.chunk_by_table_rows(text)
                    elif doc_type == "law_book":
                        chunks = self.chunk_by_law_sections(text)
                    elif doc_type == "medical_book":
                        chunks = self.chunk_by_paragraphs(text, language)  # Optimized for medical books
                    else:
                        chunks = self.chunk_by_paragraphs(text, language)
                    
                    if chunks:
                        await self.store_chunks(file_name, "pdf", chunks, language, page_num)
                        all_text += text + "\n"
                    else:
                        logger.debug(f"No chunks generated for page {page_num}")

            if not all_text.strip():
                logger.warning(f"No text extracted from PDF: {file_name}")
            return all_text.strip()
        except Exception as e:
            logger.error(f"Error processing PDF {file_name}: {str(e)}")
            raise
        finally:
            try:
                os.unlink(temp_file_path)
            except Exception as e:
                logger.error(f"Error deleting temp file {temp_file_path}: {str(e)}")

    async def process_image(self, file_name: str, file_content: bytes, doc_type: str = "default", language: str = 'english') -> str:
        """Process image files with type-specific chunking."""
        config = self.ocr_configs.get(doc_type, self.ocr_configs["default"])
        image = Image.open(io.BytesIO(file_content))
        preprocessed = self.preprocess_image(image, config["preprocess"])
        
        if language == "arabic":
            original_text = await self.call_ocr_server(file_name, file_content)
            text = self.preprocess_arabic_text(original_text.strip())
            chunks = self.chunk_arabic_by_separator(text)
            await self.store_chunks(file_name, "image", chunks, "ar")
            await self.process_arabic_with_key_value(file_name, text)
        else:
            text = await asyncio.get_event_loop().run_in_executor(
                self.executor,
                lambda: pytesseract.image_to_string(preprocessed, lang=config["lang"], config=config["config"])
            )
            language = detect(text)
            if doc_type in ["bank_statement", "financial_sheet"]:
                chunks = self.chunk_by_table_rows(text)
            elif doc_type == "law_book":
                chunks = self.chunk_by_law_sections(text)
            else:
                chunks = self.chunk_by_paragraphs(text, language)
            await self.store_chunks(file_name, "image", chunks, language)
        
        return text.strip()

    async def process_docx(self, file_name: str, file_content: bytes, doc_type: str = "default", language: str = 'english') -> str:
        """Process DOCX files with type-specific chunking."""
        config = self.ocr_configs.get(doc_type, self.ocr_configs["default"])
        
        with io.BytesIO(file_content) as f:
            doc = DocxDocument(f)
            text = "\n".join([para.text for para in doc.paragraphs]).strip()
        
        if language == "arabic":
            original_text = self.preprocess_arabic_text(text)
            chunks = self.chunk_arabic_by_separator(original_text)
            await self.store_chunks(file_name, "docx", chunks, "ar")
            await self.process_arabic_with_key_value(file_name, original_text)
        else:
            if doc_type in ["bank_statement", "financial_sheet"]:
                chunks = self.chunk_by_table_rows(text)
            elif doc_type == "law_book":
                chunks = self.chunk_by_law_sections(text)
            else:
                chunks = self.chunk_by_paragraphs(text, language)
            await self.store_chunks(file_name, "docx", chunks, language)
        
        return text

    async def process_doc(self, file_name: str, file_content: bytes, doc_type: str = "default", language: str = 'english') -> str:
        """Process DOC files with type-specific chunking."""
        config = self.ocr_configs.get(doc_type, self.ocr_configs["default"])
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".doc") as temp_file:
            temp_file.write(file_content)
            temp_file_path = temp_file.name
        
        try:
            result = subprocess.run(["antiword", temp_file_path], capture_output=True, text=True, check=True)
            text = result.stdout.strip()
            
            if language == "arabic":
                original_text = self.preprocess_arabic_text(text)
                chunks = self.chunk_arabic_by_separator(original_text)
                await self.store_chunks(file_name, "doc", chunks, "ar")
                await self.process_arabic_with_key_value(file_name, original_text)
            else:
                if doc_type in ["bank_statement", "financial_sheet"]:
                    chunks = self.chunk_by_table_rows(text)
                elif doc_type == "law_book":
                    chunks = self.chunk_by_law_sections(text)
                else:
                    chunks = self.chunk_by_paragraphs(text, language)
                await self.store_chunks(file_name, "doc", chunks, language)
            
            return text
        finally:
            os.unlink(temp_file_path)

    async def process_csv(self, file_name: str, file_content: bytes, doc_type: str = "default", language: str = 'english') -> str:
        """Process CSV files with row-based chunking."""
        config = self.ocr_configs.get(doc_type, self.ocr_configs["default"])
        
        df = pd.read_csv(io.BytesIO(file_content))
        text = df.to_string()
        
        chunks = [f"Row {i}: {', '.join(map(str, row))}" for i, row in df.iterrows()]
        await self.store_chunks(file_name, "csv", chunks, language)
        return text

    async def process_xlsx(self, file_name: str, file_content: bytes, doc_type: str = "default", language: str = 'english') -> str:
        """Process XLSX files with row-based chunking."""
        config = self.ocr_configs.get(doc_type, self.ocr_configs["default"])
        
        df = pd.read_excel(io.BytesIO(file_content))
        text = df.to_string()
        
        
        chunks = [f"Row {i}: {', '.join(map(str, row))}" for i, row in df.iterrows()]
        await self.store_chunks(file_name, "xlsx", chunks, language)
        return text

    async def process_txt(self, file_name: str, file_content: bytes, doc_type: str = "default", language: str = 'english') -> str:
        """Process TXT files with type-specific chunking."""
        config = self.ocr_configs.get(doc_type, self.ocr_configs["default"])
        
        text = file_content.decode("utf-8")
        
        if language == "ar":
            original_text = self.preprocess_arabic_text(text)
            chunks = self.chunk_arabic_by_separator(original_text)
            await self.store_chunks(file_name, "txt", chunks, "ar")
            await self.process_arabic_with_key_value(file_name, original_text)
        else:
            if doc_type in ["bank_statement", "financial_sheet"]:
                chunks = self.chunk_by_table_rows(text)
            elif doc_type == "law_book":
                chunks = self.chunk_by_law_sections(text)
            else:
                chunks = self.chunk_by_paragraphs(text, language)
            await self.store_chunks(file_name, "txt", chunks, language)
        
        return text

    async def process_file(self, file_name: str, file_content: bytes, doc_type: str = "default", language: str = 'english') -> str:
        """Main entry point to process different file types."""
        extension = os.path.splitext(file_name.lower())[1]
        
        processors = {
            '.pdf': self.process_pdf,
            '.png': self.process_image,
            '.jpg': self.process_image,
            '.jpeg': self.process_image,
            '.tiff': self.process_image,
            '.bmp': self.process_image,
            '.docx': self.process_docx,
            '.doc': self.process_doc,
            '.csv': self.process_csv,
            '.xlsx': self.process_xlsx,
            '.xls': self.process_xlsx,
            '.txt': self.process_txt
        }
        
        if extension not in processors:
            raise ValueError(f"Unsupported file type: {extension}")
        
        return await processors[extension](file_name, file_content, doc_type, language)

    async def convert_to_html(self, file_path: str) -> str:
        def _convert_to_html_sync(file_path):
            extension = os.path.splitext(file_path.lower())[1]
            temp_docx_path = None
            
            if extension == ".doc":
                temp_docx_path = file_path.replace(".doc", ".docx")
                process = subprocess.run(
                    ["libreoffice", "--headless", "--convert-to", "docx", file_path, "--outdir", os.path.dirname(file_path)],
                    capture_output=True,
                    text=True,
                    check=True
                )
                if process.returncode != 0:
                    raise ValueError(f"Failed to convert .doc to .docx: {process.stderr}")
                if not os.path.exists(temp_docx_path):
                    raise ValueError("Conversion to .docx failed: output file not found")
                file_path = temp_docx_path
            
            with open(file_path, 'rb') as docx_file:
                docx_content = docx_file.read()
            
            result = mammoth.convert_to_html(io.BytesIO(docx_content))
            html_content = result.value
            
            with io.BytesIO(docx_content) as f:
                doc = DocxDocument(f)
                sample_text = "\n".join([para.text for para in doc.paragraphs]).strip()[:500]
            
            if detect(sample_text) == "ar":
                html_content = f'<div dir="rtl">{html_content}</div>'
            
            if temp_docx_path and os.path.exists(temp_docx_path):
                os.unlink(temp_docx_path)
            
            return html_content
        
        return await asyncio.get_event_loop().run_in_executor(
            self.executor,
            _convert_to_html_sync,
            file_path
        )

    def __del__(self):
        self.executor.shutdown(wait=False)