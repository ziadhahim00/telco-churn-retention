"""K-Means segments with neutral names derived from the centroids, not from the arbitrary cluster numbers."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .preprocessing import clustering_features

NAMES = {"SH": "Shorter tenure, higher charges", "SL": "Shorter tenure, lower charges",
         "LH": "Longer tenure, higher charges", "LL": "Longer tenure, lower charges"}
ORDER = list(NAMES)


class Segmenter:
    def fit(self, X, n_clusters=4, seed=42):
        U = clustering_features(X)
        self.scaler = StandardScaler().fit(U)
        self.km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(self.scaler.transform(U))
        c = self.km.cluster_centers_          # standardised, so 0 is the average customer
        self.codes = np.array([("L" if t > 0 else "S") + ("H" if m > 0 else "L") for t, m, _ in c])
        if n_clusters == 4 and len(set(self.codes)) != 4:
            raise ValueError(f"segment names are not unique: {self.codes}")
        return self

    def predict(self, X):
        return self.codes[self.km.predict(self.scaler.transform(clustering_features(X)))]
