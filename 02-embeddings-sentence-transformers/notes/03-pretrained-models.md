# Pretrained models
Status: cleaned   Source: sbert.net (SentenceTransformers documentation, Pretrained Models section), via NotebookLM

## TL;DR
- Pretrained models are loaded by their Hugging Face model ID with SentenceTransformer("model-id"). The Hub hosts over 25,000 of them.
- The MTEB leaderboard ranks models on retrieval, clustering, classification and similarity tasks, so use it to shortlist candidates.
- Pick the model family by task: general baselines, question-to-passage search, multilingual text, multimodal media, instruction-guided embeddings, scientific papers.
- Rerankers, sparse encoders and multi-vector encoders also come as pretrained checkpoints.

## Key terms
- Hugging Face Hub: the online repository that hosts pretrained models. Each has a model ID such as "Qwen/Qwen3-Embedding-0.6B".
- MTEB (Massive Text Embedding Benchmark): a benchmark and public leaderboard that scores embedding models across retrieval, clustering, classification and similarity tasks.
- Bitext mining: finding sentences in different languages that are translations of each other.
- Instruction-tuned embedding model: a model that takes a natural-language task instruction together with the text and adapts the embedding to that task (INSTRUCTOR).
- Cross-modal retrieval: searching one kind of media with another, for example finding images with a text query.

## Explanation
### Finding and loading models
Browse the Hugging Face Hub, compare candidates on the MTEB leaderboard, then load the winner by its ID. The checkpoint is downloaded from the Hub when the model is first loaded.

### Model families at a glance

| Family | Example model IDs | What it does | Pick it when |
|---|---|---|---|
| Original general-purpose | all-MiniLM-L6-v2, all-mpnet-base-v2 | One dense vector per text (384 or 768 numbers) | Fast baselines, symmetric sentence similarity, simple clustering |
| Semantic search | multi-qa-MiniLM-L6-cos-v1, msmarco-distilbert-base-v4 | Trained on question-answer pairs and passage retrieval data such as MS MARCO | Short queries searched over longer passages or notes |
| Multilingual | paraphrase-multilingual-mpnet-base-v2, LaBSE | Places a sentence and its translations near each other, across 50 to 100+ languages | Multilingual search, bitext mining |
| Multimodal | clip-ViT-B-32 | Maps text and images, audio or video into one vector space | Text-to-image or text-to-video retrieval |
| INSTRUCTOR | hkunlp/instructor-large | Embeddings steered by a task instruction | Task-specific or domain-specific embeddings |
| Scientific | sentence-transformers/allenai-specter | Fine-tuned on citation graphs so papers that cite each other sit close together | Paper search, citation recommendation, paper clustering |
| Cross-encoder rerankers | cross-encoder/ms-marco-MiniLM-L6-v2 | Scores a query and passage jointly. Fine-tuned on MS MARCO, SQuAD, STSbenchmark, Quora, NLI and multimodal reranking data | Reranking the top 50 to 100 candidates from a bi-encoder |
| Sparse encoders | naver/splade-cocondenser-ensembledistil | Vocabulary-sized sparse vectors with term expansion | Keyword-enhanced hybrid search, inverted-index databases |
| Multi-vector encoders | lightonai/LateOn (text), vidore/colqwen2.5-v0.2 (visual documents) | Token or patch vector matrices scored with MaxSim | Token-level matching, PDF page images without OCR |

### Original models
Early general-purpose bi-encoders. Small and fast, so they make good baselines. They do not specialise in question-to-passage retrieval.

### Semantic search models
Fine-tuned so that a short question lands near the long passage that answers it. Use encode_query for the question and encode_document for the passages.

### Multilingual models
A sentence and its translation map to nearly the same position, for example "Good morning" and "Buenos días". This supports searching notes written in several languages and mining translation pairs.

### Multimodal models
Text descriptions and media files share one vector space, so a text query can retrieve images or video.

### INSTRUCTOR models
Pass an instruction through the prompt parameter and the embedding adapts to that task, so one model serves several tasks without separate fine-tuning.

### Rerankers, sparse and multi-vector models
Covered with runnable examples in 02-usage.md. The table above lists the pretrained checkpoints.

## Code
All snippets assume this import.
```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(["Hello world", "Hi there"])
```
- Loads the general-purpose all-MiniLM-L6-v2 bi-encoder.
- encode turns both texts into 384-dimensional dense vectors.

```python
model = SentenceTransformer("multi-qa-MiniLM-L6-cos-v1")
q_emb = model.encode_query("What is RAG?")
doc_embs = model.encode_document(["RAG combines retrieval with LLM generation."])
```
- Loads a semantic search model trained on question-answer pairs.
- encode_query encodes the question.
- encode_document encodes the passages into the same vector space.

```python
model = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")
vec_en = model.encode("Good morning")
vec_es = model.encode("Buenos días")
```
- Loads a multilingual embedding model.
- The English and Spanish sentences are encoded into one aligned space, so their vectors are close.

```python
model = SentenceTransformer("hkunlp/instructor-large")
emb = model.encode(
    ["Medication guidelines"],
    prompt="Represent the medical note for retrieval: ",
)
```
- Loads an INSTRUCTOR checkpoint.
- The prompt argument supplies the task instruction that shapes the embedding.

## Common mistakes
- Using a general-purpose model such as all-MiniLM-L6-v2 for question-to-passage search. Use a semantic search model for that task.
- Using an INSTRUCTOR model without a task prompt. The instruction is what adapts the embedding to the task.

## Self-test
1. What is the main advantage of an INSTRUCTOR model over a standard bi-encoder?
   Answer: you pass a natural-language task instruction through the prompt parameter, so the embedding adapts to the task without a separate fine-tuned model.
2. What does the MTEB leaderboard measure, and how do you use it?
   Answer: it scores models on retrieval, clustering, classification and similarity tasks. Use it to shortlist models before loading them by ID.
3. Which family would you choose to search markdown notes with short questions?
   Answer: a semantic search model such as multi-qa-MiniLM-L6-cos-v1, with encode_query for questions and encode_document for the notes.