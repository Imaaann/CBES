from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


@dataclass
class CBExpert:
    model: BaseEstimator
    cluster: int
    template: int
    replica: int
    competence: float | None = None


class CBES(ClassifierMixin, BaseEstimator):

    def __init__(
        self,
        base_estimators: list[BaseEstimator] | None = None,
        n_clusters=5,
        n_replicas=10,
        background_weight=0.1,
        competence_margin=0.05,
        graph_temperature=1.0,
        random_state=None,
    ):
        self.base_estimators = base_estimators
        self.n_clusters = n_clusters
        self.background_weight = background_weight
        self.random_state = random_state
        self.n_replicas = n_replicas
        self.competence_margin = competence_margin
        self.graph_temperature = graph_temperature

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        templates = self.base_estimators or [Perceptron(max_iter=1000, tol=1e-3)]
        X_fit, X_competence, y_fit, y_competence = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=self.random_state
        )
        seed = self.random_state

        km = KMeans(n_clusters=self.n_clusters, n_init="auto", random_state=seed)
        labels = km.fit_predict(X_fit)

        rng = np.random.default_rng(seed)

        self.experts_: list[CBExpert] = []
        for cluster in range(self.n_clusters):
            inside_index = np.flatnonzero(labels == cluster)
            outside_index = np.flatnonzero(labels != cluster)
            number_background = int(self.background_weight * len(outside_index))

            for replica in range(self.n_replicas):
                background_index = rng.choice(
                    outside_index, size=number_background, replace=False
                )
                training_index = np.concatenate([inside_index, background_index])
                training_labels = y_fit[training_index]

                for m, template in enumerate(templates):
                    if len(np.unique(training_labels)) < 2:
                        expert = DummyClassifier(strategy="most_frequent")
                    else:
                        expert = clone(template)

                        if "random_state" in expert.get_params():  # pyright: ignore[reportAttributeAccessIssue]
                            expert_seed = (
                                None
                                if self.random_state is None
                                else self.random_state + len(self.experts_)
                            )
                            expert.set_params(random_state=expert_seed)  # pyright: ignore[reportAttributeAccessIssue]

                    expert.fit(X_fit[training_index], training_labels)  # pyright: ignore[reportAttributeAccessIssue]
                    self.experts_.append(
                        CBExpert(
                            model=expert,  # pyright: ignore[reportArgumentType]
                            cluster=cluster,
                            template=m,
                            replica=replica,  # pyright: ignore[reportArgumentType]
                        )
                    )

        self.kmeans_ = km
        self.X_competence_ = X_competence
        self.y_competence_ = y_competence

        self._build_graph()
        self._build_competence()
        self._build_selection()

        return self

    def _build_graph(self):
        centers = self.kmeans_.cluster_centers_
        distances = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)

        off_diagonal = distances[~np.eye(self.n_clusters, dtype=bool)]
        scale = np.median(off_diagonal) if off_diagonal.size else 1.0
        scale = max(scale, 1e-12) * self.graph_temperature

        affinity = np.exp(-distances / scale)
        self.graph_ = affinity / affinity.sum(axis=1, keepdims=True)

    def _build_competence(self):
        sample_clusters = self.kmeans_.predict(self.X_competence_)
        predictions = self._expert_predictions(self.X_competence_)
        correct = predictions == self.y_competence_[:, None]  # pyright: ignore[reportCallIssue, reportArgumentType]

        overall = correct.mean(axis=0)
        competence = np.repeat(overall[:, None], self.n_clusters, axis=1)
        for cluster in range(self.n_clusters):
            members = sample_clusters == cluster
            if members.any():  # pyright: ignore[reportAttributeAccessIssue]
                competence[:, cluster] = correct[members].mean(axis=0)

        for expert, score in zip(self.experts_, overall):
            expert.competence = float(score)

        self.competence_ = competence

    def _build_selection(self):
        smoothed = self.competence_ @ self.graph_.T
        best = smoothed.max(axis=0)
        selected = smoothed >= best - self.competence_margin

        self.smoothed_competence_ = smoothed
        self.selection_mask_ = selected.T
        self.vote_weights_ = np.where(selected, np.maximum(smoothed, 1e-6), 0.0).T

    def _expert_predictions(self, X):
        return np.column_stack([expert.model.predict(X) for expert in self.experts_])  # type: ignore

    def predict(self, X):
        check_is_fitted(self)
        X = check_array(X)
        query_clusters = self.kmeans_.predict(X)

        votes = np.zeros((len(X), len(self.classes_)))
        for cluster in range(self.n_clusters):
            query_index = np.flatnonzero(query_clusters == cluster)
            if len(query_index) == 0:
                continue

            for expert_index in np.flatnonzero(self.selection_mask_[cluster]):
                predictions = self.experts_[expert_index].model.predict(X[query_index])  # type: ignore
                class_index = np.searchsorted(self.classes_, predictions)
                votes[query_index, class_index] += self.vote_weights_[
                    cluster, expert_index
                ]

        self._selected_sizes = self.selection_mask_.sum(axis=1)[query_clusters]
        return self.classes_[votes.argmax(axis=1)]

    def oracle_accuracy(self, X, y):
        check_is_fitted(self)
        X, y = check_X_y(X, y)
        correct = self._expert_predictions(X) == y[:, None]
        return float(correct.any(axis=1).mean())

    @property
    def mean_selected_experts(self):
        sizes = getattr(self, "_selected_sizes", None)
        return float("nan") if sizes is None else float(sizes.mean())
