# CBES

---

This repository is for the CBES Algorithm, this algorithm is a Dynamic Ensemble Selection Algorithm that plans to be fast and efficient.
Whilst also not taking too much memory.

# Documentation

---

## Installation

To install and use this library you may install it using:

```
pip install des-cbes
```

## Usage

The CBES Classifier implements the basic `scikit-learn` estimator functions.

```py
from cbes import CBES

# Define a list of classifiers, or a singular classifier with many replicas
classifiers = [Perceptron(max_iter=1000, tol=1e-3)]

cbes = CBES(classifiers, n_replicas=100)
cbes.fit(X_train, y_train)

y_pred = cbes.predict(X_in)
```

## Parameters

```
base_classifier:     list of BaseEstimators, these are the initial models used for dynamic selection.
n_clusters:          number of cluster passed to KMeans.
n_replicas:          how many times we replicate the BaseEstimators, as to not make large arrays.
background_weight:   percentage of the fitting dataset for each expert that'll be from outside its local region
competence_margin:   threshold to accept a cross-cluster expert
graph_temperature:   the amount of graph smoothing that'll be done by distance
random_state:        Random State
```

## Methods

- `fit(X,y)`: fit the classifier + pool on the data.
- `predict(X)`: predict a label y
- `oracle_accuracy(X,y)`: returns the accuracy of the hypothetical oracle on the fitted pool of estimator

# Algorithm

---

This Library Implements the **Clustering Based Experts Selection** Algorithm, this DES algorithm works as follows:

CBES is made into 3 parts:

1. Cluster the feature space
2. Train **many** experts, each trained on an entire cluster and some outside-of-cluster data
3. **Select** the experts for each cluster, based on a smoothed out competence matrix that encodes both cluster distances and competence.

## Detailed explanation

### Training / Fitting

1. Split the data into a 75/25 fitting / competence datasets.
2. Fit a `KMeans` classifier on the fitting dataset
3. For each expert (cluster x template x replica):
   1. build the training data for that expert `training = cluster + outside_cluster * background_weight`
   2. build seed for that exact expert `seed = base + #experts`
   3. fit the expert on this data
   4. **total experts**: `n_clusters * n_replicas * len(estimators)`
4. Build the similarity graph:
   1. get the centroid matrix `(n_cluster, n_features)`
   2. creates the `distances` matrix, which is a pair-wise euclidean distance matrix from each centroid to the others `(n_clusters, n_clusters)`
   3. create the `affinity` matrix, which is based on `exp(- distance / scale)` with scale being the off-diagonals \* the graph temperature. a cluster is still most similar to itself
   4. Each row is then normalized to sum to 1. each element `graph[c,e]` says how much cluster `b` contributes when estimating competence in `c`
5. Build the competence graph:
   1. Cluster the competence dataset
   2. Every expert will predict every sample, in or out of its cluster giving output `(n_samples, n_experts)`
   3. we compute `overall` which is the accuracy over the entire competence dataset
   4. we build `competence[a,b]` which is expert `a`'s accuracy on competence samples of cluster `b`. (n_experts, n_clusters)`
6. Build the selection mask:
   1. Created a smoothed out competence graph using `smooth = competence @ affinity.T` of shape `(n_experts, n_clusters)`
   2. for each cluster `best` is highest accuracy in that cluster (the best expert)
   3. the `selected` matrix is boolean mask where we see each expert is selected for which clusters
   4. `selected_mask` is the transpose to be of shape `(n_clusters, n_experts)`
   5. `vote_weights` is then equal to the `smoothed` where _true_ and 0 elsewhere.
   6. this final matrix tells us the weight of each expert for any new clustered datapoint X.

### Inference / Predicting

We'll work on the example of 1 prediction. although the function can predict for multiple X at a time:

1. compute the cluster for the input X.
2. for the cluster that X is in. (we'll skip all other clusters since this is the 1 case) we get:
   1. we get only the experts that are selected via the `selection_mask`
   2. each prediction is then turned into an array with the `vote_weight` of that expert at the index of the predicted class
3. we then return the class with the most votes via `classes_[argmax(votes)]`.

# Code Structure

---

```
src/
   |- article/                          # Code for the associated CBES Article
   |         |
   |         |- download_openml.py      # Download OpenML Datasets
   |         |- evaluate.py             # Helper functions to evaluate a given dataset, method and pool combo
   |         |- preprocess_summary.py   # Generates results of preprocessing the databases, features, rows lost, etc.
   |         |- preprocess.py           # Preprocessing pipeline done on every tested dataset
   |         |- results.py              # Final Article Aggregate Results and Graphs
   |
   |
   |- cbes/                             # Code for the implementation
          |- CBES.py                    # Implementation of CBES
```

# Article

---

This repository is linked to the following article, the method proposed and tested is novel to this implementation as of 30-12-2026.

If you use CBES in a research paper, please consider citing:

== CITATION TEXT GOES HERE ==
