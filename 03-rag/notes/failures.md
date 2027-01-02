# RAG failure log

Setup: all-MiniLM-L6-v2, Chroma (cosine), llama3.2:3b, temperature 0, k=5, max 200 tokens per chunk, overlap up to 40

| # | Question | Type | What went wrong |
|---|---|---|---|
| 1 | How do I stop overfitting? | Generation | Added cross-validation and admitted it was not in the sources, despite the "ONLY sources" prompt. |
| 2 | How does a transformer's attention work? | Generation | Answered from model memory instead of refusing, then appended "not in the notes" and cited [6], which does not exist. |

## To verify
- "How does KNN choose a label?": does source [3] state the majority vote?
- Overfitting answer: is the claim about "order of the features" supported by source [4]?