import chromadb
from chunker import model, ROOT

client = chromadb.PersistentClient(path=str(ROOT / "chroma_db"))
col = client.get_collection("notes")

def retrieve(question, k=5):
    res = col.query(
        query_embeddings=[model.encode_query(question).tolist()],
        n_results=k,
    )
    return [
        {"score": 1 - dist, "text": doc, **meta}
        for dist, doc, meta in zip(
            res["distances"][0], res["documents"][0], res["metadatas"][0])
    ]

if __name__ == "__main__":
    while question := input("\nQuestion (Enter to quit): ").strip():
        for hit in retrieve(question):
            print(f"{hit['score']:.3f}  {hit['file']}  |  {hit['heading']}")