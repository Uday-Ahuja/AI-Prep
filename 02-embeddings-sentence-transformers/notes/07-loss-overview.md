# Loss overview
Status: cleaned   Source: sbert.net (SentenceTransformers documentation, Loss Overview section), via NotebookLM

## TL;DR
- A loss function measures the error between the model's embedding distances or similarities and the target labels. The data format decides which loss you can use.
- For positive pairs only (query and relevant passage), MultipleNegativesRankingLoss (MNRL) is the default choice. It uses the other positives in the batch as negatives.
- Wrapper losses add properties to a base loss: MatryoshkaLoss makes vectors truncatable, AdaptiveLayerLoss allows early exit from transformer layers.
- Distillation losses train a small, fast student to mimic a large teacher.
- Cross-encoders, sparse encoders and multi-vector encoders each have their own loss families.

## Key terms
- Loss function: the scalar error that the optimiser minimises. Lives in sentence_transformers.losses.
- In-batch negatives: other examples in the same batch treated as non-matching texts for each anchor.
- Hard negative: a non-matching text that looks similar to the anchor and is therefore difficult to separate.
- Margin: the minimum gap a loss enforces between positive and negative distances.
- Loss modifier (wrapper): a loss that wraps a base loss and adds a structural property to the embeddings.
- Matryoshka embedding: a vector whose first N dimensions already hold the most important information, so it can be cut to a shorter length.
- Distillation: training a smaller student model to reproduce the scores or embeddings of a larger teacher.
- GradCache: a technique that computes gradients in mini-batches so that a very large effective batch fits in GPU memory.

## Explanation
### Choosing a loss by data format

| Your data | Loss to consider |
|---|---|
| (anchor, positive) pairs | MultipleNegativesRankingLoss |
| (anchor, positive, negative) triplets | MultipleNegativesRankingLoss, TripletLoss |
| (sentence1, sentence2, score) with scores from 0.0 to 1.0 | CosineSimilarityLoss, CoSENTLoss, AnglELoss |
| (sentence1, sentence2, label) with label 0 or 1 | ContrastiveLoss, OnlineContrastiveLoss |
| Pairs with multi-class labels (for example NLI) | SoftmaxLoss |
| Unlabelled sentences | DenoisingAutoEncoderLoss (TSDAE) |
| Teacher scores to copy | MarginMSELoss, MSELoss |

### Bi-encoder losses
Pairwise distance and similarity:
- CosineSimilarityLoss: minimises the mean squared error between the cosine similarity of a pair and its target score.
- CoSENTLoss and AnglELoss: take pairs with continuous scores and use a soft-margin formulation to rank pairs by their scores.
- ContrastiveLoss and OnlineContrastiveLoss: pull positive pairs together and push negative pairs apart beyond a distance margin.

Ranking with in-batch negatives:
- MultipleNegativesRankingLoss: takes (anchor, positive) or (anchor, positive, negative) and treats every other positive in the batch as an implicit negative.
- CachedMultipleNegativesRankingLoss: the same loss with GradCache, which allows very large effective batch sizes without running out of GPU memory.
- MultipleNegativesSymmetricRankingLoss: scores both directions, anchor to positive and positive to anchor.

Triplet:
- TripletLoss: requires d(anchor, positive) + margin < d(anchor, negative).
- BatchAllTripletLoss, BatchHardTripletLoss and BatchSemiHardTripletLoss: mine triplets inside each batch, with the hard and semi-hard variants focusing on difficult negatives.

Classification and unsupervised:
- SoftmaxLoss: fits a classification head on the concatenated vectors [u, v, |u-v|] for multi-class labelled pairs.
- DenoisingAutoEncoderLoss (TSDAE): trains the encoder to rebuild the original sentence from a noisy version with deleted tokens.
- GISTEmbedLoss and MegaBatchMarginLoss: advanced ranking losses that use a guide model or very large batches to find hard negatives.

### Loss modifiers
- MatryoshkaLoss (and Matryoshka2dLoss): forces the model to pack the key information into the first N dimensions. Vectors can then be truncated, for example from 768 to 256 or 128 dimensions, which saves storage and search memory while keeping most of the retrieval accuracy.
- AdaptiveLayerLoss: trains intermediate transformer layers so inference can stop early. This trades a small accuracy drop for speed.

Both wrap a base loss and need one passed in.

### Distillation losses
- MSELoss and MarginMSELoss: compare the student's scores or distance margins with the teacher's scores. Use them to train a fast bi-encoder to imitate a strong cross-encoder.
- DistillKLDivLoss and EmbedDistillLoss: transfer the teacher's probability distributions (Kullback-Leibler divergence) or its embedding space to the student.

### Losses for other encoder types
- Cross-encoder: CrossEntropyLoss and BinaryCrossEntropyLoss for classification of a query-passage pair. RankNetLoss, LambdaLoss, ListMLELoss and ListNetLoss for learning to rank a list of passages per query.
- Sparse encoder: SpladeLoss and CachedSpladeLoss combine a ranking loss with a sparsity (FLOPs) penalty so that over 99% of entries stay zero. CSRLoss and CSRReconstructionLoss train compressed sparse representations.
- Multi-vector encoder: MultiVectorMultipleNegativesRankingLoss is the in-batch negative ranking loss with MaxSim scoring. MultiVectorTokenPoolingLoss trains models that pool tokens to store fewer vectors per document.

### Custom losses
For a non-standard distance or a multi-task objective, write a PyTorch nn.Module. Its forward(sentence_features, labels) receives the feature dicts from SentenceTransformerTrainer and returns a scalar loss tensor.

### Primary options compared

| Loss | Expected columns | Best use |
|---|---|---|
| MultipleNegativesRankingLoss | (anchor, positive) or (anchor, positive, negative) | Retrieval and RAG search over notes |
| CosineSimilarityLoss | (sentence1, sentence2, score) | Continuous similarity data such as STS |
| MatryoshkaLoss (wrapper) | Same as the wrapped loss | Shrinking vectors, for example 768 to 128 dimensions |
| MarginMSELoss | (query, positive, negative) plus teacher scores | Distilling a cross-encoder into a bi-encoder |
| SpladeLoss | (anchor, positive) | Training sparse encoders with term expansion |

## Code
### MatryoshkaLoss
```python
from sentence_transformers import losses

base_loss = losses.MultipleNegativesRankingLoss(model)
loss = losses.MatryoshkaLoss(
    model, base_loss, matryoshka_dims=[768, 512, 256, 128]
)
```
- base_loss is the ordinary in-batch negative ranking loss.
- MatryoshkaLoss wraps it and computes the loss at each listed dimension at once, so the leading dimensions learn to carry the most information.

### AdaptiveLayerLoss
```python
loss = losses.AdaptiveLayerLoss(model, base_loss)
```
- Wraps the base loss and also trains intermediate layers, so layers can be skipped later for speed.

### MarginMSELoss
```python
loss = losses.MarginMSELoss(model)
```
- Penalises the difference between the student's score margin (positive minus negative) and the teacher's margin.

## Common mistakes
- Using MatryoshkaLoss or AdaptiveLayerLoss alone. They are wrappers and need a base loss.
- Truncating the vectors of a model that was not trained with MatryoshkaLoss. Only a Matryoshka-trained model keeps its accuracy when shortened.

## Self-test
1. Which loss is the default for RAG retrieval when you only have positive query-document pairs, and why?
   Answer: MultipleNegativesRankingLoss, because it uses all other positives in the batch as negatives.
2. What does wrapping a base loss in MatryoshkaLoss achieve?
   Answer: the model stores the most important information in the first N dimensions, so vectors can be truncated (for example 768 to 256 or 128) with little accuracy loss.
3. How does CachedMultipleNegativesRankingLoss avoid running out of GPU memory?
   Answer: it uses GradCache, which computes the loss over a very large effective batch in mini-batches.