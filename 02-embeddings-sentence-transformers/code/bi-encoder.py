
from sentence_transformers import SentenceTransformer

# Load the pretrained model
model = SentenceTransformer(
    "sentence-transformers/multi-qa-mpnet-base-dot-v1"
)

docs = [
    "My first paragraph that contains information.",
    "Python is a programming language."
]

# Generate document embeddings
document_embeddings = model.encode(docs)

# Generate query embedding
query = "What is Python?"
query_embedding = model.encode(query)

print("Document embeddings shape:", document_embeddings.shape)
print("Query embedding shape:", query_embedding.shape)

scores = model.similarity(query_embedding, document_embeddings)
print('Score: ',scores)