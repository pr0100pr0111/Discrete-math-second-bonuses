import random
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

N, M = 10000, 49960
A = N * (N - 1)
results = []
for seed in range(20):
    rng = random.Random(seed)
    t = np.array(rng.sample(range(A), M), dtype=np.int64)
    u, j = divmod(t, N - 1)
    v = j + (j >= u)
    graph = coo_matrix((np.ones(M, dtype=np.int32), (u, v)), shape=(N, N)).tocsr()
    graph = (graph + graph.T).tocsr()
    c, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    roots = rng.sample(range(N), 100)
    dist = shortest_path(graph, method='D', directed=False, unweighted=True, indices=roots)
    dist[np.arange(len(roots)), roots] = np.inf
    p3 = np.count_nonzero(dist <= 3) / (len(roots) * (N - 1))
    p6 = np.count_nonzero(dist <= 6) / (len(roots) * (N - 1))
    max_d = int(dist[np.isfinite(dist)].max())
    results.append((c, sizes.max()/N, p3, p6, max_d))
    print(seed, *results[-1])
print('mean:', np.mean(results, axis=0))
print('min: ', np.min(results, axis=0))
print('max: ', np.max(results, axis=0))