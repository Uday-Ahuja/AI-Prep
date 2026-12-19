# Sentence Transformers: overview and core concepts
Status: cleaned   Source: sbert.net (SentenceTransformers documentation), via NotebookLM

## TL;DR
- Sentence Transformers is a Python framework for using and fine-tuning embedding models (bi-encoders), rerankers (cross-encoders), sparse encoders and multi-vector models.
- A plain BERT model reads a query and a document together, so searching 10,000 documents takes 10,000 forward passes. That does not scale.
- Sentence Transformers encodes each text into its own dense vector. Document vectors are computed once and searched by fast vector comparison, in milliseconds.
- Standard pipeline: a bi-encoder retrieves top-k candidates, a cross-encoder reranks them, an LLM answers from the best passages.
- With asymmetric models, use encode_query for questions and encode_document for stored text.

## Key terms
- Embedding: a numerical vector for a text (or image) in a continuous space where similar meanings sit close together.
- Bi-encoder: the SentenceTransformer model class. Encodes queries and documents independently, which makes retrieval fast.
- Cross-encoder: the CrossEncoder model class. Reads a query and a document together and outputs one relevance score. More precise, much slower.
- Cosine similarity: cosine of the angle between two vectors; higher means more similar (util.cos_sim).
- Dot product: sum of element-wise products of two vectors (util.dot_score). Equals cosine similarity when both vectors have unit length.
- Normalisation: scaling vectors to unit length (normalize_embeddings), so dot product and cosine similarity agree.
- Top-k: the number k of highest-scoring results returned by a search.
- Query vs document: the query is the user's search text; the document (or passage) is the stored text searched against.
- Symmetric search: query and document have similar length and form, such as sentence-to-sentence similarity.
- Asymmetric search: query and document differ in length or role, such as a short question against a long passage.
- Max sequence length (max_seq_length): the most tokens the model reads at once. Longer input is truncated.

## Explanation
### Bi-encoder vs cross-encoder
- Bi-encoder: each text becomes a vector on its own. Document vectors can be stored in advance, so a new query needs only one encoding plus a fast vector comparison. Use it to retrieve candidates from large collections.
- Cross-encoder: the query and a candidate are processed together in one pass, giving a precise relevance score. Cost grows with every pair, so it cannot scan a large corpus. Use it only on the small candidate set a bi-encoder returns.

### encode vs encode_query vs encode_document
Asymmetric retrieval models treat questions and reference text differently. They expect a model-specific prompt or prefix in front of each, and the two methods add the right one automatically.

| Method | Input | Prompt applied | Use |
|---|---|---|---|
| encode | Generic text or sentences | None (default) | Symmetric similarity, clustering |
| encode_query | User search queries | Query prompt | Encoding the question in asymmetric search |
| encode_document | Corpus passages or notes | Document prompt | Indexing the stored text in asymmetric search |

Models that need the split include Qwen3-Embedding, LateOn, vidore/colqwen2.5 and INSTRUCTOR. Plain symmetric models do not depend on separate prompts.

Decision rule:
1. Indexing notes or passages: encode_document.
2. Encoding a user question to search with: encode_query.
3. Comparing sentences of similar kind: encode.

Using the wrong method applies the wrong prompt, which misaligns the vectors and lowers retrieval quality.

### Retrieve and rerank pipeline (RAG workflow)

| Step | Stage | Purpose | Method | Output |
|---|---|---|---|---|
| 1. Split | Preparation | Turn raw markdown notes into separate passages | Own parsing script | List of passage strings |
| 2. Index | Preparation | Convert passages to vectors | model.encode_document(passages) | Document embeddings, shape (M, dim) |
| 3. Encode query | Retrieval | Put the question in the same vector space | model.encode_query(query) | Query embedding, shape (dim,) |
| 4. Retrieve | Retrieval | Find top-k candidates quickly (for example k = 100) | util.semantic_search(query_emb, doc_embs, top_k=100) | Candidate indices and scores |
| 5. Rerank | Reranking | Score each candidate jointly with the query | cross_encoder.rank(query, candidates, return_documents=True) | Top 3 to 5 passages with scores |
| 6. Generate | Generation | Answer from the best passages | LLM call (outside the library) | Grounded answer |

## Code
### Similarity scores
```python
from sentence_transformers import util

scores = model.similarity(query_embedding, doc_embeddings)
# or
cos_scores = util.cos_sim(query_embedding, doc_embeddings)
```
- model.similarity(...) compares every query vector with every document vector.
- util.cos_sim(...) does the same with cosine similarity explicitly.
- Both take shapes (N, dim) and (M, dim) and return an (N, M) matrix of float scores.

### Top-k search
```python
from sentence_transformers import util

hits = util.semantic_search(query_embedding, doc_embeddings, top_k=5)
```
- semantic_search runs a fast vector search of the queries over the corpus embeddings.
- top_k=5 limits the result to the five best matches per query.
- It returns one list per query. Each list holds dicts like {'corpus_id': int, 'score': float}, sorted by score. corpus_id is the index of the passage in the document list.

### Calls at a glance
| Call | Input | Returns |
|---|---|---|
| SentenceTransformer("model-name") | Hugging Face model name or local path | Bi-encoder model object |
| model.encode(texts) | String or list of strings | Embeddings, shape (N, dim) |
| model.encode_query(q) | Query string or list | Embeddings, shape (dim,) or (N, dim) |
| model.encode_document(docs) | Document string or list | Embeddings, shape (M, dim) |
| CrossEncoder("model-name").predict(pairs) | List of (query, passage) tuples | 1D array of scores |
| CrossEncoder("model-name").rank(query, passages) | Query string, list of passages | Sorted list of dicts: corpus_id, score, text |

Runnable examples for each model class are in 02-usage.md.

## Common mistakes
- Using encode on an asymmetric model, or swapping encode_query and encode_document. The prompts no longer match and retrieval quality drops.
- Comparing embeddings produced by different models. Vectors from different checkpoints do not share a space.
- Using dot_score on unnormalised vectors. Scores then depend on vector length, not only direction.
- Running a cross-encoder over the whole corpus. Retrieve candidates with the bi-encoder first, then rerank.
- Passing text longer than max_seq_length. It is cut off without a warning.

## Self-test
1. Why does a bi-encoder scale to large collections while a cross-encoder does not?
   Answer: document vectors are computed once and compared by fast vector operations. A cross-encoder needs one joint forward pass per query-document pair.
2. When do you call encode_document instead of encode?
   Answer: when indexing stored passages for an asymmetric retrieval model, so the document prompt is applied.
3. What does util.semantic_search return?
   Answer: for each query, a sorted list of dicts with corpus_id and score for the top-k matches.