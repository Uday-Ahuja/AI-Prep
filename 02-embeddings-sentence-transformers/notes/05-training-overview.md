# Training overview
Status: cleaned   Source: sbert.net (SentenceTransformers documentation, Training Overview section), via NotebookLM

## TL;DR
- Fine-tuning adapts a pretrained embedding model to a specific domain, language or task format. It helps most when a general model handles specialist vocabulary poorly (legal, medical, code).
- A training run has six parts: model, dataset, loss function, training arguments, evaluator and trainer.
- The dataset's column layout must match what the chosen loss expects.
- Use SentenceTransformerTrainer for bi-encoders and CrossEncoderTrainer for rerankers. The old model.fit() is deprecated.
- Start from a strong base checkpoint from the MTEB leaderboard. It needs fewer steps and less data.

## Key terms
- Fine-tuning: continuing to train a pretrained model on task-specific examples so that domain-relevant texts end up closer together in vector space.
- Domain adaptation: fine-tuning for a particular subject area.
- Anchor, positive, negative: the columns of a training triplet. The anchor is the reference text, the positive is a matching text and the negative is a non-matching one.
- Loss function: the rule that measures how wrong the embeddings are and drives the weight updates. Lives in sentence_transformers.losses.
- MultipleNegativesRankingLoss: a ranking loss where the other examples in the same batch act as negatives.
- SentenceTransformerTrainingArguments: the hyperparameter configuration class. It extends Hugging Face TrainingArguments.
- Evaluator: a module in sentence_transformers.evaluation that measures model quality on validation data during training.
- SentenceTransformerTrainer: the class that runs the training loop, evaluation, logging and checkpointing.
- TrainerCallback: a hook that runs custom code at points in the training loop.

## Explanation
### Training components

| Component | What it is | Key class or name |
|---|---|---|
| Model | The base checkpoint that supplies the starting weights | SentenceTransformer, CrossEncoder, SparseEncoder, MultiVectorEncoder |
| Dataset | A Hugging Face Dataset with columns the loss expects | datasets.Dataset |
| Loss function | Defines how embedding errors are penalised | MultipleNegativesRankingLoss, CosineSimilarityLoss, CoSENTLoss, BatchAllTripletLoss |
| Training arguments | Hyperparameters and output settings | SentenceTransformerTrainingArguments |
| Evaluator | Validation metrics during training | EmbeddingSimilarityEvaluator, InformationRetrievalEvaluator, BinaryClassificationEvaluator, NanoBEIREvaluator |
| Trainer | Runs the whole loop | SentenceTransformerTrainer |

The same structure applies to bi-encoder, cross-encoder, sparse and multi-vector training.

### Model
The base checkpoint, loaded from the Hugging Face Hub or a local path. Pick a strong one from the MTEB leaderboard, such as mpnet-base, bge-base or Qwen3-Embedding. A better starting point needs fewer fine-tuning steps and less data.

### Dataset
Columns must match the loss function:
- MultipleNegativesRankingLoss: ["anchor", "positive"], or ["anchor", "positive", "negative"].
- CosineSimilarityLoss: ["sentence1", "sentence2", "score"].
- Multimodal samples (text plus image) follow the same column rules.

### Loss function
Computes the error between embeddings of text pairs and returns one scalar that the optimiser uses to update the weights. The right loss depends on the data you have: pairs, triplets or scored pairs.

### Training arguments
Control output directory, number of epochs, batch size, learning rate, logging and when evaluation runs (eval_strategy).

### Evaluator
Encodes validation data at set intervals and computes metrics. EmbeddingSimilarityEvaluator reports cosine Pearson and Spearman correlation against ground-truth similarity scores. InformationRetrievalEvaluator scores retrieval quality, BinaryClassificationEvaluator scores pair classification and NanoBEIREvaluator scores retrieval on the NanoBEIR benchmark.

### Trainer
SentenceTransformerTrainer takes the model, arguments, dataset, loss and evaluator, then handles gradient steps, optimiser updates, validation checks and checkpoint saving. It integrates with the Hugging Face Hub.

### Multi-dataset training
One model can train on several datasets in a single run, each with its own loss, for example STS pairs next to NLI pairs. Give the trainer a dictionary of datasets and a matching dictionary of losses. A multi-dataset batch sampler (MultiDatasetBatchSamplers) draws batches from the different datasets and applies the matching loss at each step.

### Bi-encoder vs cross-encoder training

| | Bi-encoder | Cross-encoder |
|---|---|---|
| Trainer | SentenceTransformerTrainer | CrossEncoderTrainer |
| Arguments | SentenceTransformerTrainingArguments | CrossEncoderTrainingArguments |
| What is trained | Separate vector representations compared by a loss | Concatenated text pairs through joint attention |
| Losses | Embedding losses such as MultipleNegativesRankingLoss | Cross-entropy or regression losses |

### Deprecated: model.fit()
The v2.x training API, a manual PyTorch DataLoader loop. Deprecated since v3.0 and replaced by SentenceTransformerTrainer. Do not use it.

### Pipeline order
1. Load the model.
2. Build the dataset.
3. Choose the loss.
4. Set the training arguments.
5. Build the evaluator.
6. Pass everything to the trainer and call trainer.train().
7. Save the result with model.save_pretrained().

## Code
### Model
```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("microsoft/mpnet-base")
```
- Loads the base checkpoint that fine-tuning starts from.

### Dataset
```python
from datasets import Dataset

train_dataset = Dataset.from_dict({
    "anchor": ["What is RAG?", "Define vector search."],
    "positive": [
        "RAG combines retrieval with LLM generation.",
        "Vector search compares high-dimensional embeddings.",
    ],
})
```
- Dataset.from_dict builds a Hugging Face dataset from a dictionary.
- The "anchor" and "positive" columns hold matching pairs, which is the layout MultipleNegativesRankingLoss expects.

### Loss
```python
from sentence_transformers import losses

loss = losses.MultipleNegativesRankingLoss(model)
```
- Creates the in-batch negative ranking loss for the base model.

### Training arguments
```python
from sentence_transformers import SentenceTransformerTrainingArguments

args = SentenceTransformerTrainingArguments(
    output_dir="models/my_finetuned_model",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    learning_rate=2e-5,
)
```
- output_dir is where checkpoints are saved.
- The run uses 3 epochs, a batch size of 16 per device and a learning rate of 2e-5.

### Evaluator
```python
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator

evaluator = EmbeddingSimilarityEvaluator(
    sentences1=["Question A"],
    sentences2=["Question B"],
    scores=[0.9],
)
```
- sentences1 and sentences2 are the validation pairs.
- scores holds the ground-truth similarity for each pair.

### Trainer
```python
from sentence_transformers import SentenceTransformerTrainer

trainer = SentenceTransformerTrainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    loss=loss,
    evaluator=evaluator,
)
trainer.train()
```
- The constructor connects the model, arguments, dataset, loss and evaluator.
- trainer.train() starts fine-tuning.

### Multi-dataset
```python
train_datasets = {"sts": sts_dataset, "nli": nli_dataset}
losses_dict = {"sts": loss_sts, "nli": loss_nli}
```
- The first dictionary names each dataset.
- The second maps each name to its loss. Pass them to the trainer as train_dataset and loss.

## Common mistakes
- Pairing a dataset with the wrong loss. Each loss expects a fixed column layout, so check it before training.
- Using an outdated training API. Tutorials still show model.fit(). Use SentenceTransformerTrainer for bi-encoders and CrossEncoderTrainer for rerankers.

## Self-test
1. Name the components of a training run.
   Answer: model, dataset, loss function, training arguments, evaluator and trainer.
2. Which columns does MultipleNegativesRankingLoss need, and which does CosineSimilarityLoss need?
   Answer: ["anchor", "positive"] (optionally with "negative") for MultipleNegativesRankingLoss. ["sentence1", "sentence2", "score"] for CosineSimilarityLoss.
3. How does training a cross-encoder differ from training a bi-encoder?
   Answer: a bi-encoder learns separate embeddings and is trained with SentenceTransformerTrainer. A cross-encoder reads concatenated text pairs through joint attention and uses CrossEncoderTrainer.