import sys
from pathlib import Path
from app.pipeline import RAGPipeline

def test_pipeline():
    pdf_path = Path("test_tender.pdf")
    if not pdf_path.is_file():
        print("Sample PDF not found!")
        return

    print("Initializing RAGPipeline on test_tender.pdf...")
    rag = RAGPipeline(pdf_path)
    print("Pipeline initialized successfully!")

    question = "What is the turnover requirement?"
    print(f"Asking question: '{question}'")

    # Test retrieval
    query_embedding = rag.embedding_service.embed(question)
    dense_results = rag.vector_store.search(query_embedding, k=3)
    print(f"Retrieved {len(dense_results)} passages.")
    for r in dense_results:
        print(f" - [Page {r.get('page')}] {r.get('text')}")

    # Test generation (if API key available, else test context building)
    try:
        answer = rag.generator.generate(question, dense_results)
        print(f"\nGenerated Answer:\n{answer}")
    except Exception as e:
        print(f"\nGeneration test note (API key required for LLM call): {e}")

if __name__ == "__main__":
    test_pipeline()
