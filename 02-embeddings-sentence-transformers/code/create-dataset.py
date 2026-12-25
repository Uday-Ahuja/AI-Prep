from datasets import Dataset

dataset = Dataset.from_dict({
    "anchor": [
        "What is RAG?",
        "Define vector search."
    ],
    "positive": [
        "RAG combines retrieval with LLM generation.",
        "Vector search compares embeddings."
    ]
})

print(dataset.column_names)