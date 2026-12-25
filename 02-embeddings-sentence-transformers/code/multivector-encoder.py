from sentence_transformers import MultiVectorEncoder

model = MultiVectorEncoder("lightonai/LateOn")

q_emb = model.encode_query(
    ["What is the capital of France?"]
)

d_emb = model.encode_document(
    ["Paris is the capital of France."]
)

scores = model.similarity(q_emb, d_emb)
print('Scores: ',scores)
# The output is a matrix of token-level vectors rather than one vector per text.