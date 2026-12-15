from collections import defaultdict
from vector_store import store
from multi_query import generate_multi_queries

# Retrieve documents using RAG Fusion
def retrieve_rag_fusion(
    store,
    question,
    k=4,
    rrf_k=60,
    n_variants=3
):
    # Generate multiple queries
    all_queries = generate_multi_queries(
        question,
        n=n_variants
    )

    rrf_scores = defaultdict(float)
    doc_by_key = {}

    # Search documents for every query
    for q in all_queries:

        ranked_docs = store.similarity_search(
            q,
            k=k * 2
        )

        # Calculate Reciprocal Rank Fusion scores
        for rank, doc in enumerate(ranked_docs, start=1):

            key = (
                doc.metadata.get("page"),
                doc.page_content
            )

            doc_by_key[key] = doc

            rrf_scores[key] += 1.0 / (rrf_k + rank)

    # Sort documents by RRF score
    fused = sorted(
        doc_by_key.keys(),
        key=lambda key: rrf_scores[key],
        reverse=True
    )[:k]

    # Return ranked documents and generated queries
    return [
        (doc_by_key[key], rrf_scores[key])
        for key in fused
    ], all_queries
if __name__ == "__main__":

    print("===== RAG FUSION =====")

    question = input("\nEnter your question: ")

    results, queries = retrieve_rag_fusion(
        store,
        question,
        k=4
    )

    print("\nGenerated Queries:")

    for q in queries:
        print("-", q)

    print("\nRetrieved Documents:")

    for i, (doc, score) in enumerate(results, 1):
        print(f"\nDocument {i}")
        print("Score:", score)
        print("Content:", doc.page_content)