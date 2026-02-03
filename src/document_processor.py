"""
Document Processing Module
Handles document ingestion, text extraction, and chunking for RAG system
"""

import os
from typing import List, Dict
from PyPDF2 import PdfReader
import re


class DocumentProcessor:
    """
    Document Processor for RAG System
    
    Handles:
    - PDF and text file reading
    - Text extraction and cleaning
    - Intelligent text chunking with overlap for better context preservation
    """
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize Document Processor
        
        Args:
            chunk_size: Maximum number of characters per chunk (optimized to 1000 for better context)
            chunk_overlap: Number of overlapping characters between chunks (optimized to 200)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def load_document(self, file_path: str) -> str:
        """
        Load document from file path
        
        Supports PDF and TXT files
        
        Args:
            file_path: Path to the document file
        
        Returns:
            Extracted text content as string
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_extension = os.path.splitext(file_path)[1].lower()
        
        if file_extension == '.pdf':
            return self._extract_pdf_text(file_path)
        elif file_extension == '.txt':
            return self._extract_text_file(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_extension}. Supported: .pdf, .txt")
    
    def _extract_pdf_text(self, pdf_path: str) -> str:
        """
        Extract text from PDF file
        
        Args:
            pdf_path: Path to PDF file
        
        Returns:
            Extracted text content
        """
        try:
            reader = PdfReader(pdf_path)
            text = ""
            
            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            
            print(f"✓ Extracted text from PDF: {len(reader.pages)} pages, {len(text)} characters")
            return text
        
        except Exception as e:
            raise Exception(f"Error extracting PDF text: {str(e)}")
    
    def _extract_text_file(self, txt_path: str) -> str:
        """
        Extract text from TXT file
        
        Args:
            txt_path: Path to text file
        
        Returns:
            File content as string
        """
        try:
            with open(txt_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            print(f"✓ Loaded text file: {len(text)} characters")
            return text
        
        except Exception as e:
            raise Exception(f"Error reading text file: {str(e)}")
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize extracted text
        
        Removes excessive whitespace, special characters, etc.
        
        Args:
            text: Raw text content
        
        Returns:
            Cleaned text
        """
        # Remove multiple spaces
        text = re.sub(r'\s+', ' ', text)
        
        # Remove multiple newlines
        text = re.sub(r'\n+', '\n', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def chunk_text(self, text: str) -> List[Dict]:
        """
        Split text into overlapping chunks
        
        CRITICAL FOR RAG: Chunking preserves context while keeping chunks
        small enough for embedding models and LLM context windows.
        
        Overlap ensures important information isn't lost at chunk boundaries.
        
        Args:
            text: Text to be chunked
        
        Returns:
            List of dictionaries containing chunk text and metadata
        """
        # Clean the text first
        text = self.clean_text(text)
        
        chunks = []
        start = 0
        chunk_id = 0
        
        while start < len(text):
            # Calculate end position
            end = start + self.chunk_size
            
            # If this is not the last chunk, try to break at sentence boundary
            if end < len(text):
                # Look for sentence endings (., !, ?) near the end position
                boundary_search = text[end-100:end+100] if end+100 < len(text) else text[end-100:]
                
                # Find the last sentence boundary (prioritize paragraph breaks)
                paragraph_end = boundary_search.rfind('\n\n')
                if paragraph_end != -1:
                    sentence_end = paragraph_end
                else:
                    # Find the last sentence boundary
                    sentence_end = max(
                        boundary_search.rfind('. '),
                        boundary_search.rfind('! '),
                        boundary_search.rfind('? '),
                        boundary_search.rfind('\n')
                    )
                
                if sentence_end != -1:
                    # Adjust end to sentence boundary (relative to start)
                    end = (end - 50) + sentence_end + 1
            
            # Extract chunk
            chunk_text = text[start:end].strip()
            
            if chunk_text:  # Only add non-empty chunks
                chunks.append({
                    'chunk_id': chunk_id,
                    'text': chunk_text,
                    'start_char': start,
                    'end_char': end,
                    'chunk_size': len(chunk_text)
                })
                chunk_id += 1
            
            # Move to next chunk with overlap
            start = end - self.chunk_overlap
            
            # Prevent infinite loop
            if start >= len(text):
                break
        
        print(f"✓ Created {len(chunks)} chunks (size={self.chunk_size}, overlap={self.chunk_overlap})")
        
        return chunks
    
    def process_document(self, file_path: str) -> List[Dict]:
        """
        Complete document processing pipeline
        
        Loads document -> Extracts text -> Cleans -> Chunks
        
        Args:
            file_path: Path to document file
        
        Returns:
            List of document chunks with metadata
        """
        print(f"\n{'='*60}")
        print(f"Processing document: {os.path.basename(file_path)}")
        print(f"{'='*60}")
        
        # Load and extract text
        text = self.load_document(file_path)
        
        # Create chunks
        chunks = self.chunk_text(text)
        
        # Add source file metadata to each chunk
        for chunk in chunks:
            chunk['source'] = os.path.basename(file_path)
            chunk['source_path'] = file_path
        
        print(f"{'='*60}\n")
        
        return chunks
