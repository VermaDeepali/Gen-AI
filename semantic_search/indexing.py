
import chromadb
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

def index_documents(model, collection):

    if collection.count() > 0:
        print(f"Database already contains {collection.count()} documents.")
        return

    print("Loading Wiki dataset...")

    dataset = load_dataset(
        "sentence-transformers/simple-wiki",
        "pair",
        split="train[:10000]"
    )

    documents = []
    metadatas = []
    ids = []

    for index, row in enumerate(dataset):

        sentence = (row["simplified"] or "").strip()

        if not sentence:
            continue

        documents.append(sentence)
        metadatas.append({
            "original_text": (row["text"] or "").strip()
        })
        ids.append(f"wiki-{index}")

    print("Generating embeddings...")

    embeddings = model.encode(
        documents,
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    batch_size = 500

    for start in range(0, len(documents), batch_size):

        end = start + batch_size

        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            embeddings=embeddings[start:end].tolist(),
            metadatas=metadatas[start:end]
        )

        print(f"Indexed {min(end, len(documents))}/{len(documents)}")

    print("Indexing completed!")
    print("Total documents:", collection.count())
