# Chunking strategies
Status: cleaned   Source: Pinecone, "Chunking Strategies for LLM Applications" (article)

## TL;DR
- Chunking splits long text into smaller segments before embedding. It is a preprocessing step that comes before indexing in a RAG pipeline.
- It is needed for two reasons. Embedding models have a context window, and tokens beyond it are cut off. Each chunk must also make sense on its own, or search will not surface it.
- Start with fixed-size chunking and switch methods only after it proves insufficient.
- There is no universal best chunk size. Test several on your own queries.

## Key terms
- Chunk: a segment of a larger text, sized to be meaningful on its own and to fit the embedding model.
- Embedding context window: the most tokens a model can turn into one vector. Extra tokens are truncated.
- Fixed-size chunking: splitting by a set number of tokens.
- Content-aware chunking: splitting along the structure of the text, such as sentences, paragraphs or headings.
- Semantic chunking: placing chunk boundaries where the meaning of the text shifts.
- Contextual chunking: adding an LLM-written description of the chunk's place in the document before embedding.
- Chunk expansion: fetching the neighbours of a retrieved chunk to give the LLM more context.
- Lost in the middle: relevant information buried inside a long context gets missed even when it is included.

## Explanation
### Why chunk
- Truncation removes information from the vector, so important context may never be searchable.
- A useful rule of thumb: if a chunk makes sense to a human without the surrounding text, it makes sense to the model.
- Even when a whole document fits in a long-context LLM, large inputs raise latency and cost, and they suffer from the lost-in-the-middle problem.
- Agents and RAG add retrieved chunks to the context. Chunks without enough context lead to hallucinations or wrong tool calls.

### Short vs long content
- A sentence embedding captures that sentence's specific meaning. It suits sentence-level search and classification. If each sentence is its own document, no chunking is needed.
- A paragraph or document embedding captures broader themes but can dilute single sentences, so precise matches get harder. It suits question answering. Longer documents almost always need chunking.

### Four questions before choosing a strategy
1. What kind of data is it? Long documents with headings, or short items such as chat messages?
2. Which embedding model will you use? Check its token limit and the domain it was trained on.
3. How long and complex will user queries be?
4. How will the results be used: search, question answering, RAG or agents?

### Chunking methods

| Method | How it works | Notes |
|---|---|---|
| Fixed-size | Split by a set token count, usually up to the embedding model's maximum window | Simplest and the recommended starting point. Tokenisers differ between models, so count tokens with the model's own tokeniser |
| Sentence and paragraph splitting | Naive split on periods or newlines, or use the NLTK or spaCy sentence tokenisers | Use when sentence-level units are needed |
| Recursive character | LangChain's RecursiveCharacterTextSplitter tries the separators "\n\n", "\n", " " and "" in order until chunks fit the size | A middle ground between a fixed split and a semantic one |
| Document structure-based | Split along PDF structure, HTML tags, Markdown headings, LaTeX sections or a code file's syntax tree | Keeps the original structure, so chunks stay coherent |
| Semantic | Embed each sentence together with its neighbours, compare each group with the one before, and start a new chunk where the meaning shifts | Experimental, and it needs embedding calls |
| Contextual (LLM) | An LLM sees the whole document and a chunk, writes a short description of how the chunk fits, and that text is appended to the chunk before embedding | Anthropic's contextual retrieval (2024). For long documents that change topic often |

### Finding the best chunk size
1. Pick a range. Smaller chunks (128 or 256 tokens) capture finer meaning. Larger ones (512 or 1024) keep more context.
2. Embed a representative dataset at each size and store each in its own index or namespace.
3. Run a set of test queries and compare result quality across sizes. Repeat until one size clearly wins.

### Chunk expansion
After retrieval, fetch the neighbouring chunks within a window around each hit. The window can grow to a paragraph, a page or the whole document. Searches stay fast and precise, and the LLM still gets context.

## Common mistakes
- Chunks that are too small or too large. Both lead to imprecise results or missed matches.
- Ignoring the embedding model's token limit. The overflow is truncated and its information is lost.
- Choosing a chunk size by guess. Compare several sizes on real queries.

## Self-test
1. Why must long documents be chunked before embedding?
   Answer: tokens beyond the model's context window are truncated, and chunks must also be self-contained to be found by search.
2. Which method should you try first, and when do you move on?
   Answer: fixed-size chunking. Move to another method only after it proves insufficient.
3. What is chunk expansion?
   Answer: after retrieval, fetching the neighbouring chunks around each hit so the LLM gets more context.