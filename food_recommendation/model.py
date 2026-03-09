from sklearn.neighbors import NearestNeighbors

def train_knn(X):

    knn = NearestNeighbors(n_neighbors=5, metric="cosine")
    knn.fit(X)

    return knn
