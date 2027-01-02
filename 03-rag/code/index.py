import chromadb
from chunker import build_chunks, model, ROOT

chunks = build_chunks()
embeddings = model.encode_document([c["text"] for c in chunks])

client = chromadb.PersistentClient(path=str(ROOT / "chroma_db"))
if "notes" in [c.name for c in client.list_collections()]:
    client.delete_collection("notes")
col = client.create_collection("notes", configuration={"hnsw": {"space": "cosine"}})

col.add(
    ids=[str(i) for i in range(len(chunks))],
    embeddings=embeddings.tolist(),
    documents=[c["text"] for c in chunks],
    metadatas=[{"file": c["file"], "heading": c["heading"]} for c in chunks],
)
print("Indexed:", col.count())