import base64
import io
import os
import aiohttp
import tempfile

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

    async def process_pdf(self, file_name: str, file_content: bytes) -> str:
        """
        Process a PDF file. Detects language and performs OCR for Arabic content.
        """
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(file_content)
            temp_file_path = temp_file.name

        try:
            # Extract text using PyMuPDFLoader
            loader = PyMuPDFLoader(temp_file_path)
            documents = loader.load()
            combined_text = "\n".join([doc.page_content for doc in documents])

            # Detect language
            detected_language = detect(combined_text)

            if detected_language == "ar":
                # Perform OCR for Arabic content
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
                        ocr_result = await response.text()

                # Preprocess Arabic text using camel_tools
                processed_text = self.preprocess_arabic_text(ocr_result)
                return processed_text
            else:
                # Return extracted text for English content
                return combined_text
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