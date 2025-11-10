"""
This code scans a given folder for all PDF files, extracts their text content using PyMuPDFLoader, and returns a list of LangChain Document objects containing the loaded text data.
"""

from typing import List
from pathlib import Path

from langchain_core.documents.base import Document
from langchain_community.document_loaders import PyMuPDFLoader


def load_pdf_documents(data_dir: str) -> List[Document]:
    data_path = Path(data_dir).resolve()
    pdf_files = list(data_path.glob('**/*.pdf'))
    
    if not pdf_files:
        print(f"\nNo PDF files found in directory: {data_path}")
        return []

    documents = []
    for pdf_file in pdf_files:
        try:
            loader = PyMuPDFLoader(str(pdf_file))
            loaded = loader.load()
            documents.extend(loaded)
        except Exception as e:
            print(f"Error loading {pdf_file}: {e}")

    print(f"Loaded {len(documents)} documents.")
    return documents
