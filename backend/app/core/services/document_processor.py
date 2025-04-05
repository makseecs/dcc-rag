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
import subprocess
from PIL import Image
from langchain_community.document_loaders import PyMuPDFLoader
from langdetect import detect
from docx import Document as DocxDocument
import pandas as pd
from camel_tools.utils.charmap import CharMapper
from camel_tools.utils.dediac import dediac_ar
from camel_tools.utils.normalize import normalize_unicode
import mammoth

class DocumentProcessor:
    def __init__(self):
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

    def preprocess_image(self, image: Image.Image, preprocess_type: str) -> Image.Image:
        img = np.array(image)
        if preprocess_type == "basic":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        elif preprocess_type == "high_contrast":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            img = cv2.convertScaleAbs(img, alpha=1.5, beta=0)
            img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        elif preprocess_type == "denoise":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            img = cv2.fastNlMeansDenoising(img, h=30)
            img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        elif preprocess_type == "sharpen":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            img = cv2.filter2D(img, -1, kernel)
            img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        elif preprocess_type == "table":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                        cv2.THRESH_BINARY, 11, 2)
        return Image.fromarray(img)

    async def call_ocr_server(self, file_name: str, file_content: bytes) -> str:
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
                    raise ValueError(f"OCR server extraction failed: {error_text}")
                return await response.text()

    def save_to_temp_file(self, content: str, suffix: str = ".md") -> str:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(content.encode("utf-8"))
            return temp_file.name

    async def process_image(self, file_name: str, file_content: bytes, doc_type: str = "default") -> str:
        config = self.ocr_configs.get(doc_type, self.ocr_configs["default"])
        image = Image.open(io.BytesIO(file_content))
        if doc_type == "arabic":
            text = await self.call_ocr_server(file_name, file_content)
            return self.preprocess_arabic_text(text.strip())
        preprocessed_image = self.preprocess_image(image, config["preprocess"])
        text = pytesseract.image_to_string(preprocessed_image, lang=config["lang"], config=config["config"])
        return text.strip()

    async def process_images(self, images: list, doc_type: str) -> str:
        config = self.ocr_configs.get(doc_type, self.ocr_configs["default"])
        extracted_text = []
        if doc_type == "arabic":
            raise ValueError("Use process_pdf or process_image for Arabic multi-page documents.")
        for image in images:
            preprocessed_image = self.preprocess_image(image, config["preprocess"])
            text = pytesseract.image_to_string(preprocessed_image, lang=config["lang"], config=config["config"])
            extracted_text.append(text.strip())
        return "\n".join(extracted_text)

    async def process_pdf(self, file_name: str, file_content: bytes, doc_type: str = "default") -> str:
        config = self.ocr_configs.get(doc_type, self.ocr_configs["default"])
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(file_content)
            temp_file_path = temp_file.name
        try:
            loader = PyMuPDFLoader(temp_file_path)
            documents = loader.load()
            combined_text = "\n".join([doc.page_content for doc in documents]).strip()
            if combined_text:
                detected_language = detect(combined_text)
                if detected_language == "ar":
                    ocr_result = await self.call_ocr_server(file_name, file_content)
                    return self.preprocess_arabic_text(ocr_result.strip())
                return combined_text
            images = pdf2image.convert_from_path(temp_file_path, dpi=300)
            if doc_type == "arabic":
                ocr_result = await self.call_ocr_server(file_name, file_content)
                return self.preprocess_arabic_text(ocr_result.strip())
            else:
                extracted_text = await self.process_images(images, doc_type)
                detected_language = detect(extracted_text)
                if detected_language == "ar":
                    ocr_result = await self.call_ocr_server(file_name, file_content)
                    return self.preprocess_arabic_text(ocr_result.strip())
                return extracted_text
        finally:
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)

    def process_txt(self, file_content: bytes) -> str:
        return file_content.decode("utf-8")

    def process_docx(self, file_content: bytes) -> str:
        with io.BytesIO(file_content) as f:
            doc = DocxDocument(f)
            text = "\n".join([para.text for para in doc.paragraphs])
        return text.strip()

    def process_doc(self, file_content: bytes) -> str:
        """Process a .doc file using antiword."""
        with tempfile.NamedTemporaryFile(delete=False, suffix=".doc") as temp_file:
            temp_file.write(file_content)
            temp_file_path = temp_file.name
        try:
            result = subprocess.run(
                ["antiword", temp_file_path],
                capture_output=True,
                text=True,
                check=True
            )
            text = result.stdout
            if not text:
                raise ValueError("No text extracted from .doc file")
            # Check if the text is likely Arabic
            if detect(text) == "ar":
                return self.preprocess_arabic_text(text.strip())
            return text.strip()
        except subprocess.CalledProcessError as e:
            raise ValueError(f"Failed to process .doc file with antiword: {e.stderr}")
        except FileNotFoundError:
            raise ValueError("antiword is not installed. Please install it to process .doc files.")
        finally:
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)

    def process_csv(self, file_content: bytes) -> str:
        df = pd.read_csv(io.BytesIO(file_content))
        return df.to_string()

    def process_xlsx(self, file_content: bytes) -> str:
        df = pd.read_excel(io.BytesIO(file_content))
        return df.to_string()
    
    async def convert_to_html(self, file_path: str) -> str:
        """Asynchronously convert a .doc or .docx file at the given file path to HTML using mammoth."""
        extension = os.path.splitext(file_path.lower())[1]
        temp_docx_path = None
        
        if extension == ".doc":
            temp_docx_path = file_path.replace(".doc", ".docx")
            # Run LibreOffice conversion asynchronously
            process = await asyncio.create_subprocess_exec(
                "libreoffice", "--headless", "--convert-to", "docx", file_path,
                "--outdir", os.path.dirname(file_path),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await process.communicate()
            if process.returncode != 0:
                raise ValueError(f"Failed to convert .doc to .docx: {stderr.decode()}")
            if not os.path.exists(temp_docx_path):
                raise ValueError("Conversion to .docx failed: output file not found")
            file_path = temp_docx_path
        
        # Offload mammoth conversion to a thread since it's synchronous
        loop = asyncio.get_running_loop()
        with open(file_path, 'rb') as docx_file:
            docx_content = docx_file.read()
        
        def mammoth_convert(content):
            result = mammoth.convert_to_html(io.BytesIO(content))
            return result.value
        
        html_content = await loop.run_in_executor(None, mammoth_convert, docx_content)
        
        # Detect Arabic and adjust direction
        sample_text = await loop.run_in_executor(None, self.process_docx, docx_content)
        sample_text = sample_text[:500]  # Sample first 500 chars
        if detect(sample_text) == "ar":
            html_content = f'<div dir="rtl">{html_content}</div>'
        
        # Clean up temporary .docx file asynchronously
        if temp_docx_path and os.path.exists(temp_docx_path):
            await loop.run_in_executor(None, os.unlink, temp_docx_path)
        
        return html_content

    def preprocess_arabic_text(self, text: str) -> str:
        normalized_text = normalize_unicode(text)
        dediacritized_text = dediac_ar(normalized_text)
        char_mapper = CharMapper.builtin_mapper("arclean")
        cleaned_text = char_mapper.map_string(dediacritized_text)
        return cleaned_text

    async def process_file(self, file_name: str, file_content: bytes, doc_type: str = "default") -> str:
        extension = os.path.splitext(file_name.lower())[1]
        if extension in [".png", ".jpg", ".jpeg", ".tiff", ".bmp"]:
            return await self.process_image(file_name, file_content, doc_type)
        elif extension == ".pdf":
            return await self.process_pdf(file_name, file_content, doc_type)
        elif extension == ".txt":
            return self.process_txt(file_content)
        elif extension == ".docx":
            return self.process_docx(file_content)
        elif extension == ".doc":
            return self.process_doc(file_content)
        elif extension == ".csv":
            return self.process_csv(file_content)
        elif extension in [".xls", ".xlsx"]:
            return self.process_xlsx(file_content)
        else:
            raise ValueError(f"Unsupported file type: {extension}")