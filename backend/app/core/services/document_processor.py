import base64
import io
import os
import aiohttp
import tempfile
import pdf2image
import pytesseract
from app.core.config import settings

from langchain_community.document_loaders import PyMuPDFLoader
from langdetect import detect
from docx import Document as DocxDocument
from camel_tools.utils.charmap import CharMapper
from camel_tools.utils.dediac import dediac_ar
from camel_tools.utils.normalize import normalize_unicode

class DocumentProcessor:
    def __init__(self):
        self.ocr_server_url = settings.OCR_URL or "http://192.168.1.158:3535"
        # Configuration for different document types
        self.ocr_configs = {
            "default": {"lang": "eng", "config": "--psm 6"},
            "law_book": {"lang": "eng", "config": "--psm 3"},
            "research_paper": {"lang": "eng", "config": "--psm 3"},
            "medical_book": {"lang": "eng", "config": "--psm 3"},
            "banner": {"lang": "eng", "config": "--psm 7"},
            "pamphlet": {"lang": "eng", "config": "--psm 6"},
            "brochure": {"lang": "eng", "config": "--psm 6"},
            "bank_statement": {"lang": "eng", "config": "--psm 4"},
            "financial_sheet": {"lang": "eng", "config": "--psm 4"}
        }
        # Arabic-specific configuration
        self.arabic_config = {"lang": "ara", "config": "--psm 6"}

    async def process_image(self, file_name: str, file_content: bytes) -> str:
        """
        Perform OCR on an image file.
        """
        base64_content = base64.b64encode(file_content).decode("utf-8")
        payload = {"filename": file_name, "file": base64_content}

        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.ocr_server_url}/convert_and_extract",
                json=payload,
                headers={"Content-Type": "application/json"}
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise ValueError(f"OCR extraction failed: {error_text}")
                return await response.text()
    async def process_images(self, images: list, doc_type: str) -> str:
        """
        Process images using Tesseract OCR with document-specific configuration.
        """
        config = self.ocr_configs.get(doc_type, self.ocr_configs["default"])
        if doc_type == "arabic":
            config = self.arabic_config

        extracted_text = []
        for image in images:
            # Optimize image for OCR (optional: add more preprocessing if needed)
            text = pytesseract.image_to_string(
                image,
                lang=config["lang"],
                config=config["config"]
            )
            extracted_text.append(text.strip())

        return "\n".join(extracted_text)
    async def process_pdf(self, file_content: bytes, doc_type: str = "default") -> str:
        """
        Process a PDF file based on document type. Handles both text-based and image-based PDFs.
        
        Args:
            file_name: Name of the PDF file
            file_content: Bytes content of the PDF
            doc_type: Type of document (e.g., 'law_book', 'banner', 'bank_statement')
        
        Returns:
            Extracted and processed text
        """
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(file_content)
            temp_file_path = temp_file.name

        try:
            # First attempt: Extract text using PyMuPDFLoader for text-based PDFs
            loader = PyMuPDFLoader(temp_file_path)
            documents = loader.load()
            combined_text = "\n".join([doc.page_content for doc in documents]).strip()

            # Detect if text was extracted successfully or if it's an image-based PDF
            if not combined_text or len(combined_text) < 10:  # Threshold for minimal text
                # Convert PDF to images and perform OCR
                images = pdf2image.convert_from_path(temp_file_path)
                extracted_text = await self.process_images(images, doc_type)
            else:
                extracted_text = combined_text

            # Detect language
            detected_language = detect(extracted_text)

            if detected_language == "ar":
                if not combined_text:  # If it was image-based
                    # Use Arabic-specific OCR configuration
                    images = pdf2image.convert_from_path(temp_file_path)
                    extracted_text = await self.process_images(images, "arabic")
                # Preprocess Arabic text
                processed_text = self.preprocess_arabic_text(extracted_text)
                return processed_text
            else:
                return extracted_text

        except Exception as e:
            raise ValueError(f"PDF processing failed: {str(e)}")
        finally:
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)

    def process_txt(self, file_content: bytes) -> str:
        """
        Process a plain text file.
        """
        return file_content.decode("utf-8")
    
    def save_to_temp_file(self, content: str, suffix: str = ".md") -> str:
        """
        Save content to a temporary file and return its path.
        """
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(content.encode("utf-8"))
            return temp_file.name
        
    def preprocess_arabic_text(self, text: str) -> str:
        """
        Preprocess Arabic text using camel_tools:
        - Normalize Unicode characters.
        - Remove diacritics.
        - Map characters to standard forms if needed.
        """
        # Normalize Unicode characters
        normalized_text = normalize_unicode(text)

        # Remove diacritics
        dediacritized_text = dediac_ar(normalized_text)

        # Optionally, map characters to standard forms (if needed)
        char_mapper = CharMapper.builtin_mapper("arclean")
        cleaned_text = char_mapper.map_string(dediacritized_text)
        return cleaned_text