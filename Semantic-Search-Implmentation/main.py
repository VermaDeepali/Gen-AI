
from sentence_transformers import SentenceTransformer, util

# 1. Load model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 2. Sentences
sentences = [
    "The weather is lovely today.",
    "It's so sunny outside!",
    "He drove to the stadium."
]

# 3. Generate embeddings
embeddings = model.encode(
    sentences,
    convert_to_tensor=True
)

# Return embedding shape
print("Embedding Shape:")
print(embeddings.shape)

# 4. Calculate similarity between all sentences
similarities = util.cos_sim(embeddings, embeddings)

print("\nSimilarity Matrix:")
print(similarities)

# 5. User query
query = "The weather is beautiful and sunny."

# 6. Generate query embedding
query_embedding = model.encode(
    query,
    convert_to_tensor=True
)

# 7. Compare query with all sentences
query_similarities = util.cos_sim(
    query_embedding,
    embeddings
)[0]

# 8. Find best match
best_match_index = query_similarities.argmax().item()

print("\nBest Match:")
print(sentences[best_match_index])

print("\nSimilarity Score:")
print(query_similarities[best_match_index].item())


# Output
# Embedding Shape:
# torch.Size([3, 384])

# Similarity Matrix:
# tensor([[1.0000, 0.6660, 0.1046],
#         [0.6660, 1.0000, 0.1411],
#         [0.1046, 0.1411, 1.0000]], device='mps:0')

# Best Match:
# The weather is lovely today.

# Similarity Score:
# 0.8451820611953735
