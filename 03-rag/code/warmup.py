from sentence_transformers import SentenceTransformer
import numpy as np

model=SentenceTransformer("all-MiniLM-L6-v2")

print("Max Seq Length: ",model.max_seq_length)

sentences = [
    # Regression (0-9)
    "Linear regression predicts a continuous value from input features.",
    "Gradient descent updates parameters in the direction that lowers the cost.",
    "Ridge regression shrinks coefficients using an L2 penalty.",
    "Lasso can set some coefficients exactly to zero.",
    "Polynomial regression fits curved relationships in data.",
    "Kernel regression gives nearby points more weight when predicting.",
    "A large learning rate can make training diverge.",
    "R-squared measures how much variance the model explains.",
    "Cross-validation helps choose the regularization strength.",
    "Overfitting happens when a model memorizes noise in the training data.",

    # Classification (10-19)
    "Logistic regression estimates the probability that an example belongs to a class.",
    "A decision tree splits data using questions about features.",
    "A random forest combines the votes of many trees.",
    "Bagging trains models on bootstrap samples of the data.",
    "Boosting makes each new learner focus on earlier mistakes.",
    "Naive Bayes assumes features are independent given the class.",
    "A support vector machine finds the boundary with the widest margin.",
    "Precision is the fraction of predicted positives that are correct.",
    "Recall is the fraction of actual positives that the model finds.",
    "K-nearest neighbours assigns the most common label among nearby points.",

    # Programming and tech (20-29)
    "Python is a programming language.",
    "Java is widely used to build enterprise applications.",
    "Git tracks changes in source code.",
    "A kernel manages memory and processes in an operating system.",
    "A binary tree stores at most two children per node.",
    "The developer fixed a bug that crashed the server.",
    "APIs let different programs communicate with each other.",
    "A hash table finds values quickly using keys.",
    "Docker packages an application with its dependencies.",
    "The cloud provider hosts our database.",

    # Animals and nature (30-39)
    "A python swallowed a goat.",
    "The oak tree shed its leaves in autumn.",
    "Many animals live in the random patches of forest near the river.",
    "The hikers walked along a narrow mountain ridge.",
    "Each corn kernel can grow into a new plant.",
    "The cobra raised its hood when threatened.",
    "Elephants remember water sources for many years.",
    "Heavy clouds gathered before the storm.",
    "A monkey leapt from one branch to another.",
    "Java is an island with several active volcanoes.",

    # Everyday life (40-49)
    "I drank a strong cup of Java this morning.",
    "The cashier was bagging the groceries.",
    "The cowboy threw his lasso around the calf.",
    "The company issued a recall for faulty heaters.",
    "New shoes gave my confidence a boost.",
    "The family tree goes back six generations.",
    "The tailor measured the margin of the fabric before cutting.",
    "The judge spoke with great precision.",
    "House prices in the city rose sharply this year.",
    "The student memorized the whole textbook the night before the exam.",
]
embeddings =model.encode_document(sentences)

query = "How can I stop my model from overfitting?"

qembed=model.encode_query(query)
#cosine_sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
#cosine_similarity= np.dot(query,sentences)/(np.linalg.norm(a)*np.linalg.norm(b))

from sentence_transformers import util   # better at the top of the file
import torch

scores = util.cos_sim(qembed, embeddings)[0]
top = torch.topk(scores, k=5)

for score, idx in zip(top.values, top.indices):
    print(f"{score:.3f}  {sentences[idx]}")
