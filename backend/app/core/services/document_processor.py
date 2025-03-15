import io
import tempfile
import fitz  # PyMuPDF
import pytesseract

from PIL import Image

from langdetect import detect
from docx import Document as DocxDocument
from camel_tools.utils.charmap import CharMapper
from camel_tools.utils.dediac import dediac_ar
from camel_tools.utils.normalize import normalize_unicode

class DocumentProcessor:
    def __init__(self):
        pass

    def process_image(self, file_content: bytes) -> str:
        """
        Perform OCR on an image file using Tesseract.
        """
        try:
            image = Image.open(io.BytesIO(file_content))
            ocr_text = pytesseract.image_to_string(image, lang="ara")
            return self.process_arabic_text(ocr_text)
        except Exception as e:
            raise ValueError(f"Failed to process image: {str(e)}")

    def process_pdf(self, pdf_path: str) -> str:
        """
        Process a PDF file. Extracts text or performs OCR if needed.
        """

        pdf_document = fitz.open(pdf_path)
        extracted_text = []

        for page_num in range(len(pdf_document)):
            page = pdf_document.load_page(page_num)

            # Extract images from the page
            image_list = page.get_images(full=True)

            if not image_list:
                # No images found, extract embedded text directly
                raw_text = page.get_text("text")
                if raw_text.strip():
                    processed_text = self.process_arabic_text(raw_text) if detect(raw_text) == "ar" else raw_text
                    extracted_text.append(processed_text)
                continue

            # Process images if found
            for img_index, img in enumerate(image_list):
                xref = img[0]  # XREF of the image
                base_image = pdf_document.extract_image(xref)
                image_bytes = base_image["image"]

                # Convert image bytes to a PIL Image
                image = Image.open(io.BytesIO(image_bytes))

                # Perform OCR on the image using Tesseract
                ocr_text = pytesseract.image_to_string(image, lang="ara")

                # Post-process the Arabic text using camel_tools
                processed_text = self.process_arabic_text(ocr_text)

                extracted_text.append(processed_text)

        return "\n".join(extracted_text)

    def process_docx_or_doc(self, file_path: str, file_name: str) -> str:
        """
        Extract text from DOCX or DOC files.
        """
        if file_name.lower().endswith(".docx"):
            # Use python-docx to extract text from DOCX files
            doc = DocxDocument(file_path)
            paragraphs = [paragraph.text for paragraph in doc.paragraphs]
            return "\n".join(paragraphs)
        elif file_name.lower().endswith(".doc"):
            # Convert DOC to text using unoconv or another tool
            import subprocess
            try:
                # Convert .doc to .txt using unoconv
                subprocess.run(["unoconv", "-f", "txt", file_path], check=True)
                txt_file_path = file_path.replace(".doc", ".txt")

                # Read the converted text file
                with open(txt_file_path, "r", encoding="utf-8") as txt_file:
                    return txt_file.read()
            except Exception as e:
                raise ValueError(f"Failed to process .doc file: {str(e)}")

    def process_txt(self, file_content: bytes) -> str:
        """
        Process a plain text file.
        """
        return file_content.decode("utf-8")

    def process_arabic_text(self, text: str) -> str:
        """
        Process Arabic text using camel_tools:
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
        print("Clean text is", cleaned_text)
        return cleaned_text