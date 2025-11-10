# 🧠 RAG

A lightweight **Retrieval-Augmented Generation (RAG)** system built with **LangChain**, **FAISS**, and **Azure OpenAI** that enables question-answering directly from your local PDF documents.

## 🚀 Overview

This project demonstrates how to:
1. Load and process PDFs into structured text using **LangChain document loaders**.  
2. Split text into chunks and generate embeddings using **SentenceTransformers**.  
3. Store embeddings in a **FAISS vector database** for efficient semantic retrieval.  
4. Use **Azure OpenAI (GPT model)** to generate context-aware answers from the retrieved content.  

🧩 **Tech Stack**
- 🐍 Python 3.10+
- ⚡ FAISS for vector similarity search
- 🧠 SentenceTransformers (`all-MiniLM-L6-v2`) for embeddings
- 🔗 LangChain for document handling
- ☁️ Azure OpenAI (ChatGPT API) for generation

## ⚙️ Installation
### 1️⃣ Clone the repository
```bash
git clone https://github.com/vatsallolariya/RAG.git
cd RAG
```

### 2️⃣ Create and activate a virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate     # (Windows)
# or
source .venv/bin/activate  # (Mac/Linux)
```

### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Configure Azure OpenAI credentials
```bash
Open the file `src/search.py` and replace the placeholder credentials with your actual Azure OpenAI values:

# Azure OpenAI Configuration (inside src/search.py)
self.llm = AzureChatOpenAI(
    azure_endpoint="https://YOUR-RESOURCE-NAME.openai.azure.com/",
    openai_api_key="YOUR-AZURE-OPENAI-API-KEY",
    deployment_name="YOUR-DEPLOYMENT-NAME",
    openai_api_version="2024-05-01-preview"
)
```

## 🧾 Usage

### 1️⃣ Place your PDFs inside the data/ folder.
### 2️⃣ Run the main program:
```bash
python main.py
```
### 3️⃣ Ask questions interactively:
```bash
------------------------------------------------------------
Enter your question (or type 'exit' to quit): What is the flash point of this chemical?
Searching and generating response...

--- AI Answer ---
The flash point is 24°C, according to the SDS document.
------------------------------------------------------------
```

## 🧠 How It Works
1. Document Loading → PDFs from data/ are converted to text via PyMuPDFLoader
2. Chunking & Embedding → Text split into smaller chunks (1000 chars, 200 overlap)
3. Vector Store → FAISS index stores dense vector embeddings
4. Query → User input embedded → top matching chunks retrieved
5. LLM Generation → Azure OpenAI GPT model uses retrieved context to answer
