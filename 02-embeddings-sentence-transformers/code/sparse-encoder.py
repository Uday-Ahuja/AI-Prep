from sentence_transformers import SparseEncoder

model = SparseEncoder("naver/splade-cocondenser-ensembledistil")

sentences = [
    "Machine learning is a subset of artificial intelligence.",
    "Deep learning uses neural networks.",
    "Python is used for data science."
]

embeddings = model.encode(sentences)

# Check sparsity
stats = SparseEncoder.sparsity(embeddings)

print("Embeddings:", embeddings)
print("Sparsity:", stats)