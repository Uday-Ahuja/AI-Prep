# Dataset overview
Status: cleaned   Source: sbert.net (SentenceTransformers documentation, Dataset Overview section), via NotebookLM

## TL;DR
- Training data is a Hugging Face Dataset whose column layout matches the chosen loss function.
- Three ways to get one: build it yourself from your own data, load a ready-made dataset from the Hub with load_dataset(), or use the older Sentence Transformers helper classes.
- Multimodal datasets mix text with images, audio or video in named columns. The trainer preprocesses them automatically.
- For fine-tuning on your own notes, a custom Dataset is the usual choice.

## Key terms
- Dataset: the Hugging Face object that holds the training data as named columns.
- load_dataset(): downloads a dataset from the Hugging Face Hub as a ready-to-use Dataset object.
- all-nli: a Hub dataset of natural language inference pairs. Its "pair" subset is already formatted for training.
- Multimodal dataset: a dataset whose columns include non-text media such as images, audio or video.
- Cross-modal dataset: a dataset that pairs one modality with another, for example a text query with a document image.

## Explanation
### Dataset sources

| Option | What it does | Pick it when |
|---|---|---|
| Custom datasets.Dataset | Builds an in-memory dataset from your own Python dicts, CSV or JSON data | Fine-tuning on your own markdown notes or private data |
| Hub dataset (load_dataset) | Downloads a community-maintained, pre-formatted dataset | Training or benchmarking on open data such as NLI, STS or MS MARCO |
| Helper classes in sentence_transformers.datasets | Older wrappers for specialised data: ParallelSentencesDataset (translation pairs), SentenceLabelDataset (label-based sentences), DenoisingAutoEncoderDataset (unsupervised denoising) | Translation mining, label-based data, unsupervised auto-encoding |

### Multimodal datasets
- Used when fine-tuning multimodal embedding or reranker models, for example for visual document retrieval or image-text search.
- A column can hold text strings, PIL images, image file paths or URLs, audio files or video files.
- For cross-modal tasks, pair a text column ("anchor") with an image column ("positive").
- Preprocessing is automatic. SentenceTransformerTrainer detects the modality of each column and applies the model's processor, so you do not write tokenisation or image-resizing code yourself.

### Hub datasets
The Hub hosts thousands of datasets already formatted for sentence-transformers training. Loading one takes a single line, and the second argument selects the subset.

## Code
### Cross-modal dataset
```python
from datasets import Dataset

dataset = Dataset.from_dict({
    "anchor": ["A green car parked outside"],
    "positive": ["https://example.com/car.jpg"],
})
```
- Dataset.from_dict builds the dataset from a dictionary.
- The "anchor" column holds the text query and the "positive" column holds the URL of the matching image.

### Dataset from the Hub
```python
from datasets import load_dataset

dataset = load_dataset("sentence-transformers/all-nli", "pair")
```
- load_dataset downloads the data from the Hugging Face Hub.
- "sentence-transformers/all-nli" is the dataset and "pair" is the subset, already in the pair format used for training.

## Common mistakes
- Training on a dataset whose columns do not match the loss. Check the column names before building the trainer (dataset.column_names).

## Self-test
1. Which media types can a multimodal dataset column hold?
   Answer: text strings, PIL images, image paths or URLs, audio files and video files.
2. How does the trainer handle tokenisation and image resizing?
   Answer: it detects each column's modality and applies the model's processor automatically.
3. Which function loads an open benchmark dataset from the Hub?
   Answer: datasets.load_dataset().