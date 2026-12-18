from sentence_transformers import CrossEncoder

model=CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
query = "How many people live in Berlin?"
passages=[
    "Berlin had a population of 3,520,031 registered inhabitants.",
    "Berlin has a yearly total of about 135 million day visitors.",
]
# Predict scores for pairs directly 
scores = model.predict([(query, passage) for passage in passages])
# Rank list of passages for a query 
ranks = model.rank(query, passages, return_documents=True)

print('Scores: ', scores,'\n')
print('Ranks: ', ranks,'\n')