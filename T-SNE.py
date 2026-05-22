import numpy as np
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt

def grid_search(diff_i, i, perplexity):
    result = np.inf
    norm = np.linalg.norm(diff_i, axis=1)
    std_norm = np.std(norm) if np.std(norm) > 0 else 1
    for sigma_search in np.linspace(0.01 * std_norm, 5 * std_norm, 200):
        p = np.exp(-(norm ** 2) / (2 * sigma_search ** 2))
        p[i] = 0
        epsilon = np.nextafter(0, 1)
        p_sum = np.sum(p)
        if p_sum == 0:
            continue
        p_new = np.maximum(p / p_sum, epsilon)
        H = -np.sum(p_new * np.log2(p_new))
        if np.abs(np.log2(perplexity) - H) < np.abs(result):
            result = np.log2(perplexity) - H
            sigma = sigma_search
    return sigma

def get_original_pairwise_affinities(X, perplexity=30):
    n = len(X)
    print("Computing Pairwise Affinities....")
    p_ij = np.zeros((n, n))
    for i in range(n):
        diff = X[i] - X
        sigma_i = grid_search(diff, i, perplexity)
        norm = np.linalg.norm(diff, axis=1)
        p_ij[i, :] = np.exp(-(norm ** 2) / (2 * sigma_i ** 2))
        np.fill_diagonal(p_ij, 0)
        p_sum = np.sum(p_ij[i, :])
        if p_sum > 0:
            p_ij[i, :] /= p_sum
        epsilon = np.nextafter(0, 1)
        p_ij = np.maximum(p_ij, epsilon)
    print("Completed Pairwise Affinities Matrix.\n")
    return p_ij

def get_symmetric_p_ij(p_ij):
    print("Computing Symmetric p_ij matrix....")
    n = len(p_ij)
    p_ij_symmetric = (p_ij + p_ij.T) / (2 * n)
    epsilon = np.nextafter(0, 1)
    p_ij_symmetric = np.maximum(p_ij_symmetric, epsilon)
    print("Completed Symmetric p_ij Matrix.\n")
    return p_ij_symmetric

def initialization(X, n_dimensions=2):
    return np.random.normal(loc=0, scale=1e-4, size=(len(X), n_dimensions))

def get_low_dimensional_affinities(Y):
    n = len(Y)
    q_ij = np.zeros((n, n))
    for i in range(n):
        diff = Y[i] - Y
        norm_sq = np.sum(diff**2, axis=1)
        q_ij[i, :] = 1 / (1 + norm_sq)
        q_ij[i, i] = 0
    q_ij /= np.sum(q_ij)
    epsilon = np.nextafter(0, 1)
    q_ij = np.maximum(q_ij, epsilon)
    return q_ij

def get_gradient(p_ij, q_ij, Y):
    n, d = Y.shape
    gradient = np.zeros((n, d))
    for i in range(n):
        diff = Y[i] - Y
        pq_diff = (p_ij[i, :] - q_ij[i, :])[:, np.newaxis]
        denom = (1 + np.sum(diff**2, axis=1))[:, np.newaxis]
        factor = pq_diff / denom
        gradient[i] = 4 * np.sum(factor * diff, axis=0)
    return gradient

def tsne(X, perplexity=30, T=1000, learning_rate=200.0, early_exaggeration=12, n_dimensions=2):
    n = X.shape[0]
    p_ij = get_original_pairwise_affinities(X, perplexity)
    p_ij_symmetric = get_symmetric_p_ij(p_ij)
    Y = np.zeros((T, n, n_dimensions))
    Y[1] = initialization(X, n_dimensions)
    print("Optimizing Low Dimensional Embedding....")
    for t in range(1, T-1):
        if t < 250:
            momentum = 0.5
            exaggeration = early_exaggeration
        else:
            momentum = 0.8
            exaggeration = 1.0
        q_ij = get_low_dimensional_affinities(Y[t])
        gradient = get_gradient(exaggeration * p_ij_symmetric, q_ij, Y[t])
        Y[t+1] = Y[t] - learning_rate * gradient + momentum * (Y[t] - Y[t-1])
        if t % 50 == 0 or t == 1:
            cost = np.sum(p_ij_symmetric * np.log(p_ij_symmetric / q_ij))
            print(f"Iteration {t}: Cost = {cost:.4f}")
    print("Optimization Completed!\n")
    return Y[-1]

iris = load_iris()
X = iris.data
y = iris.target

np.random.seed(42)

solution = tsne(X, perplexity=30, T=1000, learning_rate=200, early_exaggeration=12, n_dimensions=2)

plt.figure(figsize=(8, 6))
scatter = plt.scatter(solution[:, 0], solution[:, 1], c=y, cmap='viridis')
plt.colorbar(scatter, ticks=[0, 1, 2], format=plt.FuncFormatter(lambda val, loc: iris.target_names[int(val)]))
plt.title('t-SNE on Iris Dataset (Random Initialization)')
plt.xlabel('Component 1')
plt.ylabel('Component 2')
plt.show()