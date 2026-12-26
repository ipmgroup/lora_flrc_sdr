import numpy as np

words = np.array(
    [[int(v & g).bit_count() % 2 for g in (0o155, 0o117)] for v in range(128)]
)
prev = np.arange(64) // 2 + np.array([[0], [32]])
brcode = words[2 * prev + np.arange(64) % 2] @ np.array([2, 1])


def viterbi(ll):
    a, b = ll.reshape(-1, 2).T
    scores = np.stack([a * 0, b, a, a + b], 1)[:, brcode]
    path = np.full(64, -np.inf)
    path[0] = 0
    trace = []
    for score in scores:
        v, u = path[prev] + score
        trace.append(u > v)
        path = np.maximum(u, v)
    state = 0
    bits = []
    for t in reversed(trace):
        bits.append(state & 1)
        state = state // 2 + 32 * int(t[state])
    return np.packbits(bits[::-1][:-6]).tobytes()
