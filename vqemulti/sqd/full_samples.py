from collections.abc import Mapping
import numpy as np


class FullSamples(Mapping):
    """All (alpha, beta) combinations, computed on demand instead of stored.

    FullSamples(alpha, beta) behaves like the dict returned by the original
    generate_full_samples: one entry per (alpha, beta) pair, with value
    alpha[a] * beta[b] and key = beta and alpha interleaved.

    Several of them can be added together with +. The result holds every key
    of every block, and a key that appears in more than one block gets the sum
    of its values, like adding them with += into a defaultdict(int).

    Nothing of size len(alpha) x len(beta) is stored. Values must be positive.
    """

    def __init__(self, orbital_sample_alpha, orbital_sample_beta):
        self.blocks = [(orbital_sample_alpha, orbital_sample_beta)]

    # --- combining ---
    def __add__(self, other):
        new = FullSamples.__new__(FullSamples)
        new.blocks = self.blocks + other.blocks
        return new

    def copy(self):
        new = FullSamples.__new__(FullSamples)
        new.blocks = [(alpha.copy(), beta.copy()) for alpha, beta in self.blocks]
        return new

    # --- mapping protocol ---
    def __getitem__(self, conf):
        # conf interleaves beta (even positions) and alpha (odd positions)
        a, b = conf[1::2], conf[0::2]
        value = 0.0
        found = False
        for alpha, beta in self.blocks:
            if a in alpha and b in beta:
                value += alpha[a] * beta[b]
                found = True
        if not found:
            raise KeyError(conf)
        return value

    def __contains__(self, conf):
        a, b = conf[1::2], conf[0::2]
        return any(a in alpha and b in beta for alpha, beta in self.blocks)

    def __len__(self):
        _, weights = self._raw_histogram()
        return int(weights.sum())

    def __iter__(self):
        for conf, _ in self.items():
            yield conf

    # --- internal: every alpha (beta) string with its value in each block ---
    def _signatures(self, side):
        # side 0 = alpha, 1 = beta. Returns the strings (in order of first
        # appearance) and a matrix S with S[i, j] = value of string i in block j
        keys = list(dict.fromkeys(key for block in self.blocks for key in block[side]))
        index = {key: i for i, key in enumerate(keys)}
        S = np.zeros((len(keys), len(self.blocks)))
        for j, block in enumerate(self.blocks):
            for key, value in block[side].items():
                S[index[key], j] = value
        return keys, S

    @staticmethod
    def _grid(Sa, Sb):
        # values[i, k] = sum over blocks j of Sa[i, j] * Sb[k, j]
        values = np.zeros((len(Sa), len(Sb)))
        for j in range(Sa.shape[1]):
            values += np.multiply.outer(Sa[:, j], Sb[:, j])
        return values

    def _raw_histogram(self):
        # Distinct (unnormalised) values and how many entries have each
        _, Sa = self._signatures(0)
        _, Sb = self._signatures(1)
        ua, na = np.unique(Sa, axis=0, return_counts=True)
        ub, nb = np.unique(Sb, axis=0, return_counts=True)

        chunk = max(1, 5_000_000 // max(1, len(ub)))
        all_values, all_weights = [], []
        for start in range(0, len(ua), chunk):
            values = self._grid(ua[start:start + chunk], ub)
            weights = np.multiply.outer(na[start:start + chunk], nb).astype(float)
            exists = values > 0
            v, inverse = np.unique(values[exists], return_inverse=True)
            all_values.append(v)
            all_weights.append(np.bincount(inverse, weights=weights[exists]))

        values, inverse = np.unique(np.concatenate(all_values), return_inverse=True)
        weights = np.bincount(inverse, weights=np.concatenate(all_weights))
        return values, weights

    # --- compact distribution ---
    def probability_histogram(self):
        """Distinct normalised probabilities and how many entries have each.

        Equivalent to np.unique(values / values.sum(), return_counts=True),
        without building the full array of values.
        """
        values, weights = self._raw_histogram()
        return values / np.dot(values, weights), weights

    # --- iteration ---
    def items(self):
        alpha_keys, Sa = self._signatures(0)
        beta_keys, Sb = self._signatures(1)
        n = len(alpha_keys[0])
        buf = bytearray(2 * n)
        betas = [beta.encode() for beta in beta_keys]

        for i, alpha in enumerate(alpha_keys):
            row = self._grid(Sa[i:i + 1], Sb)[0]
            buf[1::2] = alpha.encode()
            for k in np.flatnonzero(row > 0):
                buf[0::2] = betas[k]
                yield buf.decode(), row[k].item()

    def values(self):
        """All values as a NumPy array, in the same order as items().

        Builds one float per entry: only use it when that fits in memory.
        """
        _, Sa = self._signatures(0)
        _, Sb = self._signatures(1)
        values = self._grid(Sa, Sb).ravel()
        return values[values > 0]

    # --- fast top-k ---
    def top(self, k):
        """The k largest (conf, value) pairs, largest first.

        Same result as heapq.nlargest(k, self.items(), key=lambda kv: kv[1]),
        ties included, without building the full array of values.
        """
        values, weights = self._raw_histogram()
        k = min(int(k), int(weights.sum()))
        if k <= 0:
            return []

        # k-th largest value, and how many entries are strictly larger
        order = np.argsort(values)[::-1]
        cumulative = np.cumsum(weights[order])
        kth = values[order][np.searchsorted(cumulative, k)]
        n_equal_needed = k - int(weights[values > kth].sum())

        alpha_keys, Sa = self._signatures(0)
        beta_keys, Sb = self._signatures(1)
        n_beta = len(beta_keys)

        # Upper bound of each alpha row, to skip rows that cannot reach kth
        row_bound = Sa @ Sb.max(axis=0)

        positions, selected_values = [], []
        chunk = max(1, 5_000_000 // max(1, n_beta))
        for start in range(0, len(alpha_keys), chunk):
            rows = np.arange(start, min(start + chunk, len(alpha_keys)))
            rows = rows[row_bound[rows] >= kth]
            if len(rows) == 0:
                continue
            grid = self._grid(Sa[rows], Sb)

            # Positions in items() order: alpha index * n_beta + beta index
            r, c = np.nonzero(grid > kth)
            positions.append(rows[r] * n_beta + c)
            selected_values.append(grid[r, c])

            if n_equal_needed > 0:
                r, c = np.nonzero(grid == kth)
                r, c = r[:n_equal_needed], c[:n_equal_needed]
                positions.append(rows[r] * n_beta + c)
                selected_values.append(grid[r, c])
                n_equal_needed -= len(r)

        positions = np.concatenate(positions)
        selected_values = np.concatenate(selected_values)
        order = np.lexsort((positions, -selected_values))

        result = []
        for i in order:
            alpha = alpha_keys[positions[i] // n_beta]
            beta = beta_keys[positions[i] % n_beta]
            conf = ''.join(b + a for a, b in zip(alpha, beta))
            result.append((conf, selected_values[i].item()))
        return result
