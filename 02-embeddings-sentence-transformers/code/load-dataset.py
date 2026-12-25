from datasets import load_dataset

dataset = load_dataset("sentence-transformers/all-nli", "pair")

print(dataset.column_names)