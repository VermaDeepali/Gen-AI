
def semantic_search(query, model, collection, top_k=5):

    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    print("\nTop matching documents:\n")

    for i, document in enumerate(results["documents"][0]):

        distance = results["distances"][0][i]
        similarity = 1 - distance

        print(f"Result {i + 1}")
        print(f"Document: {document}")
        print(f"Similarity: {similarity:.4f}")
        print("-" * 50)
