
import chromadb
from sentence_transformers import SentenceTransformer

from indexing import index_documents
from search import semantic_search

# 1. Load embedding model once
print("Loading embedding model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# 2. Connect to persistent ChromaDB
client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name="simple_wiki",
    configuration={
        "hnsw": {
            "space": "cosine",
            "ef_construction": 200,
            "ef_search": 100,
            "max_neighbors": 16
        }
    }
)

# 3. Index documents if database is empty
index_documents(model, collection)

# 4. Start semantic search
print("\nSemantic Search is ready!")

while True:

    query = input("\nEnter your query (or exit): ")

    if query.lower() == "exit":
        print("Exiting...")
        break

    if not query.strip():
        print("Please enter a valid query.")
        continue

    semantic_search(
        query,
        model,
        collection,
        top_k=5
    )

# Output
# Top matching documents:

# Result 1
# Document: Happy Tree Friends is a show created by Rhode Montijo , Kenn Navarro , Warren Graff , and Aubrey Ankrum .
# Similarity: 0.2982
# --------------------------------------------------
# Result 2
# Document: There his burden falls off his back , so he is very relieved . Three shining ones give him the greeting of peace .
# Similarity: 0.2569
# --------------------------------------------------
# Result 3
# Document: According to the website , the idea for Happy Tree Friends was created by Rhode Montijo when he drew a yellow rabbit , slightly resembling the character Cuddles , on a piece of paper and wrote `` Resistance Is Futile '' underneath it .
# Similarity: 0.2452
# --------------------------------------------------
# Result 4
# Document: Happy slapping began in South London , particularly the London Borough of Lewisham , The first use was as Slap Happy TV , where many people would watch and judge the exploit of a happy slapper .
# Similarity: 0.2184
# --------------------------------------------------
# Result 5
# Document: Amazing grace , how sweet the sound That savâ d a wretch like me !
# Similarity: 0.2133
# --------------------------------------------------

# Enter your query (or exit): hey

# Top matching documents:

# Result 1
# Document: hey soon moved to Fresno , California .
# Similarity: 0.3266
# --------------------------------------------------
# Result 2
# Document: Hickman is a city in Kentucky in the United States .
# Similarity: 0.2551
# --------------------------------------------------
# Result 3
# Document: For Your Entertainment is the debut mainstream single by pop singer\/songwriter and runner up of American Idol 's 8th season Adam Lambert .
# Similarity: 0.2375
# --------------------------------------------------
# Result 4
# Document: The band now tours with John Hiatt .
# Similarity: 0.2345
# --------------------------------------------------
# Result 5
# Document: Three Cheers for Sweet Revenge is the second studio album by band My Chemical Romance .
# Similarity: 0.2122
# --------------------------------------------------
