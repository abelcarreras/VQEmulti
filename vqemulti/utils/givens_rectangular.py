"""
Rectangular (Clements-style) Givens decomposition with the same interface and conventions as
openfermion.linalg.givens_decomposition_square, so the two functions can be swapped:

    from openfermion import givens_decomposition_square          # 2N-3 parallel layers
    from givens_rectangular import givens_decomposition_rectangular  # N parallel layers

Convention (identical to OpenFermion):

    Q = D G_k ... G_1

D = diag(diagonal), and each G_l acts on adjacent coordinates (i, j = i + 1) as

    [[cos(theta), -exp(i phi) sin(theta)],
     [sin(theta),  exp(i phi) cos(theta)]]

`decomposition` lists the rotations in application order (G_1 first), grouped into tuples of
rotations on disjoint pairs that can be applied in parallel: [(G_1, ...), (G_2, ...), ...].

Both functions use N(N-1)/2 rotations; OpenFermion arranges them in 2N-3 layers, the
rectangular arrangement (Clements et al., Optica 3, 1460 (2016)) in N layers.
"""
import numpy as np

EQ_TOLERANCE = 1e-8


def _givens(theta, phi):
    c, s, e = np.cos(theta), np.sin(theta), np.exp(1j * phi)
    return np.array([[c, -e * s], [s, e * c]])


def _wrap(angle):
    return float(np.angle(np.exp(1j * angle)))


def _zero_left_entry(x, y):
    """(theta, phi) of G such that (x, y) G^dag = (0, r); None if x is already zero"""
    if abs(x) <= EQ_TOLERANCE:
        return None
    if abs(y) <= EQ_TOLERANCE:
        return np.pi / 2, 0.0
    return float(np.arctan2(abs(x), abs(y))), _wrap(np.angle(y) - np.angle(x))


def _zero_lower_entry(x, y):
    """(theta, phi) of G such that G (x, y)^T = (r, 0); None if y is already zero"""
    if abs(y) <= EQ_TOLERANCE:
        return None
    if abs(x) <= EQ_TOLERANCE:
        return np.pi / 2, 0.0
    return float(np.arctan2(abs(y), abs(x))), _wrap(np.angle(-x) - np.angle(y))


def givens_decomposition_rectangular(unitary_matrix, always_insert=False):
    r"""Decompose a square unitary matrix into Givens rotations in a rectangular arrangement.

    Same arguments and return values as openfermion's givens_decomposition_square.

    Args:
        unitary_matrix: (n, n) unitary matrix Q.
        always_insert: if True, also insert identity rotations (elements that are already zero).

    Returns:
        decomposition (list[tuple]): [(G_1, ...), (G_2, ...), ...]; each G is (i, j, theta, phi) with
            j = i + 1, and the rotations inside a tuple act on disjoint pairs (parallel layer).
        diagonal (ndarray): the diagonal entries of D.
    """
    M = np.array(unitary_matrix, dtype=complex)
    n = M.shape[0]
    if M.shape != (n, n):
        raise ValueError('unitary_matrix must be square')

    right_ops = []  # M <- M G^dag   (these are G_1, G_2, ... directly)
    left_ops = []   # M <- G M       (moved to the right of D at the end)

    # Clements nulling order: alternate diagonals nulled from the right (columns) and the left (rows)
    for k in range(1, n):
        if k % 2 == 1:
            for t in range(k):
                c, r = k - t - 1, n - t - 1           # zero M[r, c] using columns (c, c + 1)
                angles = _zero_left_entry(M[r, c], M[r, c + 1])
                if angles is None:
                    if not always_insert:
                        continue
                    angles = (0.0, 0.0)
                G = _givens(*angles)
                M[:, [c, c + 1]] = M[:, [c, c + 1]] @ G.conj().T
                right_ops.append((c, c + 1) + angles)
        else:
            for t in range(1, k + 1):
                a, c = n + t - k - 2, t - 1           # zero M[a + 1, c] using rows (a, a + 1)
                angles = _zero_lower_entry(M[a, c], M[a + 1, c])
                if angles is None:
                    if not always_insert:
                        continue
                    angles = (0.0, 0.0)
                G = _givens(*angles)
                M[[a, a + 1], :] = G @ M[[a, a + 1], :]
                left_ops.append((a, a + 1) + angles)

    # Q = L_1^dag ... L_m^dag D R_n ... R_1. Move each L^dag to the right of D:
    #   G(theta, phi)^dag diag(d_a, d_b) = diag(d_a, e^{-i phi} d_a) G(-theta, arg d_b - arg d_a)
    diagonal = np.diag(M).copy()
    moved = []
    for a, b, theta, phi in reversed(left_ops):
        d_a, d_b = diagonal[a], diagonal[b]
        moved.append((a, b, -theta, _wrap(np.angle(d_b) - np.angle(d_a))))
        diagonal[b] = np.exp(-1j * phi) * d_a

    # application order: R_1 ... R_n, then the moved rotations (L_m first, ..., L_1 last)
    layers, front = [], [0] * n
    for i, j, theta, phi in right_ops + moved:
        layer = max(front[i], front[j])
        if layer == len(layers):
            layers.append([])
        layers[layer].append((i, j, theta, phi))
        front[i] = front[j] = layer + 1

    return [tuple(layer) for layer in layers], diagonal
