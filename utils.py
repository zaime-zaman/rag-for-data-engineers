"""
RAG Utilities Module
Provides helper functions for document processing and RAG operations
"""

import os
from pathlib import Path
from typing import List, Optional
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma


class RAGProcessor:
    """Main class for RAG operations"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100):
        """Initialize RAG processor with chunking parameters"""
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks"""
        return self.splitter.split_documents(documents)
    
    @staticmethod
    def create_vector_store(
        documents: List[Document],
        persist_directory: Optional[str] = None,
        embedding_model: str = "text-embedding-3-small"
    ) -> Chroma:
        """Create or load a vector store"""
        embedding = OpenAIEmbeddings(model=embedding_model)
        
        if persist_directory:
            return Chroma.from_documents(
                documents=documents,
                embedding=embedding,
                persist_directory=persist_directory
            )
        else:
            return Chroma.from_documents(
                documents=documents,
                embedding=embedding
            )
    
    @staticmethod
    def load_vector_store(
        persist_directory: str,
        embedding_model: str = "text-embedding-3-small"
    ) -> Chroma:
        """Load an existing vector store"""
        embedding = OpenAIEmbeddings(model=embedding_model)
        return Chroma(
            persist_directory=persist_directory,
            embedding_function=embedding
        )
    
    @staticmethod
    def search_similar_documents(
        vectorstore: Chroma,
        query: str,
        k: int = 3
    ) -> List[Document]:
        """Search for similar documents"""
        return vectorstore.similarity_search(query, k=k)


def setup_environment():
    """Load environment variables from .env file"""
    from dotenv import load_dotenv
    load_dotenv()
    
    if not os.environ.get('OPENAI_API_KEY'):
        raise ValueError(
            "OPENAI_API_KEY not found in environment variables. "
            "Please set it in .env file"
        )


def create_document(content: str, metadata: dict) -> Document:
    """Create a LangChain Document"""
    return Document(page_content=content, metadata=metadata)


def ensure_directory(directory: str) -> Path:
    """Ensure a directory exists"""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    return path
