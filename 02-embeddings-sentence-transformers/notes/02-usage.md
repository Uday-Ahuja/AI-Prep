# Usage: the four model classes
Status: cleaned   Source: sbert.net (SentenceTransformers documentation, Usage section), via NotebookLM

## TL;DR
- The library has four model classes: SentenceTransformer (dense bi-encoder), CrossEncoder (reranker), SparseEncoder (sparse vectors) and MultiVectorEncoder (token-level vectors).
- Dense and multi-vector models share the encode_query and encode_document interface. The cross-encoder scores pairs with predict or rank.
- Typical stack: a first-stage model retrieves candidates, a cross-encoder reranks them.
- Multimodal inputs (images, audio, video) go through the same API as text.

## Key terms
- SentenceTransformer: bi-encoder class that turns text or media into one dense vector.
- CrossEncoder: reranker class that scores a query-passage pair directly.
- SparseEncoder: class (for example SPLADE models) that outputs vocabulary-sized vectors where almost all entries are zero.
- Sparsity: the share of zero entries in a sparse embedding. SparseEncoder.sparsity(embeddings) reports it.
- MultiVectorEncoder: late-interaction class (ColBERT, LateOn, ColPali, ColQwen style) that keeps one vector per token or image patch.
- MaxSim: the late-interaction score. Each query token takes its best match among the document vectors, and those maxima are summed.
- Logit score: the raw, unbounded relevance score a cross-encoder outputs.

## Explanation
### Setup
Requires Python 3.10+ and PyTorch 1.11.0+. Gated or private Hugging Face models need `hf auth login` first.
```bash
pip install -U sentence-transformers
```
- Installs or upgrades the library to the latest version. uv and conda work as well.

### SentenceTransformer (bi-encoder)
Maps text or media to a fixed-size vector so that similar inputs sit close together. Documents can be encoded in advance. Use it for asymmetric semantic search, symmetric similarity, clustering and vector database retrieval.

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")

query = "Which planet is known as the Red Planet?"
documents = [
    "Jupiter is the largest planet in our solar system.",
    "Mars gets its reddish color from iron minerals in its soil.",
]

query_embedding = model.encode_query(query)
document_embeddings = model.encode_document(documents)

scores = model.similarity(query_embedding, document_embeddings)
```
- SentenceTransformer("...") loads a pretrained bi-encoder checkpoint.
- encode_query encodes the question and adds any query prompt the model needs. The result has shape (1024,).
- encode_document encodes the passages with the document prompt. The result has shape (2, 1024).
- model.similarity computes the pairwise scores between the query and each document.

Multimodal models embed images into the same space as text. Pass image URLs or local file paths to encode_document, encode the text query with encode_query, and compare with model.similarity. Structured inputs such as {"text": ..., "image": ...} are also accepted.

### CrossEncoder (reranker)
Feeds the query and passage through joint cross-attention and outputs one relevance score. Use it in the reranking stage, on a small candidate set retrieved by a bi-encoder.

```python
from sentence_transformers import CrossEncoder

model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
query = "How many people live in Berlin?"
passages = [
    "Berlin had a population of 3,520,031 registered inhabitants.",
    "Berlin has a yearly total of about 135 million day visitors.",
]

# Predict scores for pairs directly
scores = model.predict([(query, passage) for passage in passages])

# Rank list of passages for a query
ranks = model.rank(query, passages, return_documents=True)
```
- CrossEncoder("...") loads a pretrained reranker.
- predict takes a list of (query, passage) tuples and returns a NumPy array with one raw score per pair.
- rank takes one query and a list of passages. It returns a list of dicts with corpus_id, score and text, sorted by score.

### SparseEncoder
Maps text or images to a vector as long as the model vocabulary, keeping only a few active token weights (over 99% of entries are zero). Use it for lexical-semantic search, term expansion, inverted-index setups and retrieval whose results can be inspected token by token.

```python
from sentence_transformers import SparseEncoder

model = SparseEncoder("naver/splade-cocondenser-ensembledistil")
sentences = ["The weather is lovely today.", "It's so sunny outside!"]

embeddings = model.encode(sentences)
stats = SparseEncoder.sparsity(embeddings)
similarities = model.similarity(embeddings, embeddings)
```
- SparseEncoder("...") loads a pretrained SPLADE model.
- encode returns sparse vectors of shape [N, vocab_size].
- SparseEncoder.sparsity reports statistics such as sparsity_ratio (99.84% in the example).
- model.similarity returns the dot-product similarity matrix over the sparse embeddings.
- encode_query and encode_document are available on this class too.

### MultiVectorEncoder (late interaction)
Keeps a matrix of token or patch vectors per text instead of a single vector, and scores with MaxSim. Use it for fine-grained retrieval, including page-image retrieval without OCR, where models such as vidore/colqwen2.5 encode a page into patch vectors that are matched against query token vectors.

```python
from sentence_transformers import MultiVectorEncoder

model = MultiVectorEncoder("lightonai/LateOn")
queries = ["What is the capital of France?"]
documents = ["Paris is the capital of France."]

q_embeddings = model.encode_query(queries)
d_embeddings = model.encode_document(documents)

scores = model.similarity(q_embeddings, d_embeddings)
```
- MultiVectorEncoder("...") loads a late-interaction model.
- encode_query returns a 2D array of shape (num_query_tokens, dim) per query.
- encode_document returns a 2D array of shape (num_doc_tokens, dim) per document.
- model.similarity scores each pair with MaxSim.

### Choosing a model class

| Class | What it does | Pick it when |
|---|---|---|
| SentenceTransformer | One dense vector per text or media item | Fast candidate retrieval over large corpora, symmetric similarity |
| CrossEncoder | Scores a query-document pair jointly | Reranking a small candidate set, for example 50 to 100 items |
| SparseEncoder | Vocabulary-sized sparse vector | Lexical-semantic search, inverted-index setups, interpretable retrieval |
| MultiVectorEncoder | Matrix of token or patch vectors, scored with MaxSim | High-precision late-interaction retrieval, visual document pages without OCR |

### Other workflows covered under Usage
- Input formats: text, images, audio, video, chat messages and combined text-plus-image dicts, passed as strings, URLs, file paths or {"text": ..., "image": ...}.
- Computing embeddings: batching, prompt templates, max_seq_length, and multi-GPU or multi-process encoding for large corpora.
- Semantic textual similarity and search: model.similarity() for pairwise scores, util.semantic_search() for top-k lookup.
- Retrieve and rerank: a bi-encoder for speed over millions of documents, a cross-encoder for accuracy on the top candidates.
- Clustering and paraphrase mining: k-Means, agglomerative clustering and fast clustering for topic discovery. util.paraphrase_mining() finds duplicate or near-duplicate sentence pairs in a large collection.
- Embedding quantization: compressing embeddings to binary or int8 to reduce index memory and speed up comparison.

## Common mistakes
- Confusing predict and rank. predict returns raw scores for pairs you supply. rank returns sorted dicts for one query.
- Treating multi-vector output as a single vector. Each text yields a matrix, scored with MaxSim through model.similarity.

## Self-test
1. What is the output difference between CrossEncoder.predict() and CrossEncoder.rank()?
   Answer: predict returns a 1D array of raw scores for the given pairs. rank returns a sorted list of dicts with corpus_id, score and text for one query.
2. Which class retrieves visual document pages without an OCR step?
   Answer: MultiVectorEncoder, with a model such as vidore/colqwen2.5. It matches query tokens against image patch vectors using MaxSim.
3. What does a sparsity ratio of 99.84% mean for a SparseEncoder embedding?
   Answer: almost every entry in the vocabulary-sized vector is zero. Only about 0.16% of the tokens carry weight.