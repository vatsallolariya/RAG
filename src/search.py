import os
from src.vector_store import FaissVectorStore
from langchain_openai import AzureChatOpenAI

class RAGSearch:
    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self.vectorstore = FaissVectorStore(persist_dir, embedding_model)
        
        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")
        
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            from src.document_loader import load_pdf_documents
            docs = load_pdf_documents("data")
            self.vectorstore.build_from_documents(docs)
        else:
            self.vectorstore.load()
        
        # Replace the placeholder values below with your actual Azure OpenAI credentials before running
        self.llm = AzureChatOpenAI(
            azure_endpoint="azure_endpoint",
            openai_api_key="openai_api_key",
            deployment_name="deployment_name",
            openai_api_version="openai_api_version"
        )

    def search(self, query: str, top_k: int = 3) -> str:
        results = self.vectorstore.query(query, top_k=top_k)
        texts = [r["metadata"].get("text", "") for r in results if r["metadata"]]
        context = "\n\n".join(texts)

        if not context:
            return "No relevant documents found."

        prompt = f"""
        You are a helpful AI assistant. Use the retrieved context to answer the question factually.
        If the context does not contain the answer, say "I could not find this information."

        CONTEXT:
        {context}

        QUESTION:
        {query}
        """
        
        response = self.llm.invoke(prompt)
        return response.content
