
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer import losses

# Load a pretrained model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create a base loss
base_loss = losses.MultipleNegativesRankingLoss(model)

# Matryoshka loss: train embeddings at multiple dimensions
matryoshka_loss = losses.MatryoshkaLoss(
    model,
    base_loss,
    matryoshka_dims=[384, 256, 128]
)

print("Matryoshka loss:", matryoshka_loss)

# Adaptive layer loss: train intermediate layers
adaptive_loss = losses.AdaptiveLayerLoss(model, base_loss)

print("Adaptive layer loss:", adaptive_loss)
