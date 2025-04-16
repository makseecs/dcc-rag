import re
try:
    from docx import Document
except ImportError:
    Document = None

from camel_tools.morphology.database import MorphologyDB
from camel_tools.morphology.analyzer import Analyzer
from camel_tools.utils.dediac import dediac_ar
from camel_tools.tokenizers.word import simple_word_tokenize
from camel_tools.disambig.mle import MLEDisambiguator
from camel_tools.tokenizers.morphological import MorphologicalTokenizer
import arabic_reshaper
from bidi.algorithm import get_display
import chardet
import csv

from app.core.config import db

class ArabicRootExtractor:
    """
    A class to extract and analyze triliteral roots from Arabic text,
    with support for file reading, Buckwalter conversion, and CSV comparison.
    """
    
    def __init__(self):
        """
        Initialize the ArabicRootExtractor with Camel Tools components.
        """
        # Initialize Camel Tools analyzer
        self.db = MorphologyDB.builtin_db()
        self.analyzer = Analyzer(self.db)
        self.mle_disambiguator = MLEDisambiguator.pretrained('calima-msa-r13')
        self.morph_tokenizer = MorphologicalTokenizer(
            disambiguator=self.mle_disambiguator,
            scheme='atbtok',
            split=True
        )
        
        # Buckwalter to Arabic mapping
        self.buckwalter_mapping = {
            'A': 'ا', 'b': 'ب', 't': 'ت', 'v': 'ث', 'j': 'ج', 'H': 'ح', 'x': 'خ',
            'd': 'د', 'r': 'ر', 'z': 'ز', 's': 'س', '$': 'ش', 'S': 'ص', 'D': 'ض',
            'T': 'ط', 'Z': 'ظ', 'E': 'ع', 'g': 'غ', 'f': 'ف', 'q': 'ق', 'k': 'ك',
            'l': 'ل', 'm': 'م', 'n': 'ن', 'h': 'ه', 'w': 'و', 'y': 'ي', "'": 'ء',
            '>': 'أ', '<': 'إ', '&': 'ؤ', '}': 'ئ', 'Y': 'ى', 'p': 'ة'
        }

    def format_arabic(self, text):
        """
        Reshape Arabic text and apply bidirectional processing for RTL display.
        
        Args:
            text (str): Input Arabic text.
            
        Returns:
            str: Formatted text for proper RTL display.
        """
        reshaped = arabic_reshaper.reshape(text)
        bidi_text = get_display(reshaped)
        return bidi_text

    def extract_text_from_file(self, file_path):
        """
        Extract text from a file, detecting its encoding.
        
        Args:
            file_path (str): Path to the input file.
            
        Returns:
            str: Extracted text content.
        """
        with open(file_path, 'rb') as f:
            raw_data = f.read()
            result = chardet.detect(raw_data)
        
        print("Encoding detected:", result['encoding'])
        print("Confidence:", result['confidence'])
        if 'language' in result:
            print("Language:", result['language'])
        
        encoding = result['encoding'] or 'utf-8'
        try:
            text = raw_data.decode(encoding)
        except UnicodeDecodeError:
            print(f"Failed to decode with {encoding}, trying UTF-8...")
            text = raw_data.decode('utf-8', errors='replace')
        
        return text

    def buckwalter_to_arabic(self, buck_str):
        """
        Convert a Buckwalter-transliterated string to Arabic.
        
        Args:
            buck_str (str): Buckwalter-transliterated string.
            
        Returns:
            str: Converted Arabic string.
        """
        buck_str = buck_str.replace('.', '').replace('#', '')
        arabic_str = "".join(self.buckwalter_mapping.get(ch, ch) for ch in buck_str)
        return arabic_str

    def get_root(self, word):
        """
        Get the root of an Arabic word using Camel Tools.
        
        Args:
            word (str): Input Arabic word.
            
        Returns:
            str or None: The root of the word, or None if no root is found.
        """
        analyses = self.analyzer.analyze(word)
        if not analyses:
            return None
        analysis = analyses[0]
        root = analysis.get('root')
        if root:
            root = root.replace('.', '').replace('#', '')
            if root and not ('\u0600' <= root[0] <= '\u06FF'):
                print("Not in Arabic:", root)
                root = self.buckwalter_to_arabic(root)
        return root

    def extract_triliteral_roots_from_text(self, text):
        """
        Extract triliteral roots from Arabic text.
        
        Args:
            text (str): Input Arabic text.
            
        Returns:
            tuple: (list of all roots, set of unique roots)
        """
        text = dediac_ar(text)
        words = simple_word_tokenize(text)
        
        print("*******************************************")
        for word in words:
            formatted_word = self.format_arabic(word)
            unicode_list = [f"U+{ord(char):04X}" for char in word]
            unicode_str = ' '.join(unicode_list)
            print(f"{formatted_word} [{unicode_str}]")
        print('__________________________________')
        
        words = [word for word in words if re.match(r'^[\u0600-\u06FF]+$', word)]
        
        for word in words:
            print(self.format_arabic(word))
        
        all_roots = []
        unique_roots = set()
        
        for word in words:
            root = self.get_root(word)
            if root and len(root) >= 3:
                all_roots.append(root)
                unique_roots.add(root)
        
        return all_roots, unique_roots
    
    def remove_none_values(sefl, array):
        """
        Removes all None values from the given list.

        Parameters:
            array (list): The input list from which None values are to be removed.

        Returns:
            list: A new list with all None values removed.
        """
        if not isinstance(array, list):
            raise ValueError("Input must be a list.")
        
        # Use list comprehension to filter out None values
        return [item for item in array if item is not None]
    
    def compare_roots_with_csv(self, roots_set, csv_file_path):
        """
        Compare a set of roots with entries in a CSV file.
        
        Args:
            roots_set (set): Set of roots to compare.
            csv_file_path (str): Path to the CSV file.
            
        Returns:
            str: Comparison results as a formatted string.
        """
        csv_lines = []
        with open(csv_file_path, 'r', encoding='utf-8') as csvfile:
            reader = csv.reader(csvfile)
            for row in reader:
                csv_lines.append(row)
        
        total_roots = len(roots_set)
        matched_words = 0
        match_details = []
        
        print("#########################################")
        for idx, root in enumerate(roots_set, start=1):
            root_matched = False
            for line_num, line in enumerate(csv_lines, start=1):
                for cell in line:
                    if root in cell:
                        matched_words += 1
                        print(self.format_arabic(cell))
                        match_details.append(f"Word no {idx} of roots_set matches with word at line {line_num} of CSV file")
                        root_matched = True
                        break
                if root_matched:
                    break
        
        output = []
        output.append(f"1. The total words in roots_set is {total_roots}, and the matched words found in the CSV file are {matched_words}.")
        output.append("2. Match details:")
        output.extend(match_details)
        
        return "\n".join(output)
    
    async def compare_roots_in_db(self, roots_set):
        """
        Compare a set of roots with entries in a MongoDB collection.
        
        Args:
            roots_set (set): Set of roots to compare.
            
        Returns:
            str: Comparison results as a formatted string.
        """ 
        match_details = []
        
        print("#########################################")
        for idx, root in enumerate(roots_set, start=1):
            # Query MongoDB for documents where 'key' matches the root
            doc = await db.chunks_key_values.find_one({"key": f" {root} "})
            if doc:
                match_details.append(match_details.append({
                "key": doc.get("key"),
                "value": doc.get("value"),
                "word_count": doc.get("word_count"),
            }))
        
        print(f"Retrieved {len(match_details)} main key values from MongoDB collection")
                
        return self.remove_none_values(match_details)
    
    async def perform_triliterization(self, text):
        """
        Perform triliterization on the provided text.
        
        Args:
            text (str): Input Arabic text.
            
        Returns:
            str: Comparison results from MongoDB as a formatted string.
        """
        # Extract triliteral roots from the text
        roots_list, roots_set = self.extract_triliteral_roots_from_text(text)
        
        # Perform comparison with MongoDB collection
        result = await self.compare_roots_in_db(roots_set)
        
        return result  
# --- Example usage ---
# if __name__ == "__main__":
#     # Set the path to your input file (either 'essay.txt' or 'essay.docx')
#     file_path = "fateha.txt"
#     text = extract_text_from_file(file_path)
#     roots_list, roots_set = extract_triliteral_roots_from_text(text)
    
#     # Print unique triliteral roots in proper RTL format
#     print(format_arabic("الجذور الثلاثية الفريدة:"))
#     for root in (roots_list):  # Sort for better readability
#         print(format_arabic(root))
        
        
#      # Assuming roots_set is already populated from the previous script
#     #roots_set = {"فعل", "كتب", "علم"}  # Example roots_set (replace with actual data)
#     csv_file_path = "rag_chat.chunks_key_values.csv"
    
#     # Perform the comparison
#     result = compare_roots_with_csv(roots_set, csv_file_path)
    
#     # Print the result
#     print(result)