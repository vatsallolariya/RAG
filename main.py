"""
This code runs an interactive RAG-based question-answering system that takes user queries, retrieves relevant information using a FAISS vector store with the "all-MiniLM-L6-v2" embedding model, and generates AI responses until the user exits.
"""

from src.search import RAGSearch

def main():
    rag = RAGSearch(
        persist_dir="faiss_store",
        embedding_model="all-MiniLM-L6-v2"
    )
    
    print("-" * 60)

    while True:
        query = input("\nEnter your question (or type 'exit' to quit): ").strip()
        if query.lower() in {"exit"}:
            print("Goodbye!")
            break

        print("\nSearching and generating response...")
        response = rag.search(query)
        print("\n--- AI Answer ---")
        print(response)
        print("-" * 60)

if __name__ == "__main__":
    main()
