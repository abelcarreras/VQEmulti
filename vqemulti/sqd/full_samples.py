from collections.abc import Mapping
from itertools import combinations
import numpy as np
import heapq


class FullSamples(Mapping):
    """All (alpha, beta) combinations, computed on demand instead of stored.

    FullSamples(alpha, beta) behaves like the dict returned by the original
    generate_full_samples: one entry per (alpha, beta) pair, with value
    alpha[a] * beta[b] and key = beta and alpha interleaved.

    Several of them can be added together with +. The result holds every key
    of every block, and a key that appears in more than one block gets the sum
    of its values, like adding them with += into a defaultdict(int).

    Nothing of size len(alpha) x len(beta) is stored. Values must be positive.

    With spin_complete=True, top(k) also returns the missing spin partners of
    the selected configurations, so the returned set is closed under S^2.
    """

    def __init__(self, orbital_sample_alpha, orbital_sample_beta, spin_complete=False):
        self.blocks = [(orbital_sample_alpha, orbital_sample_beta)]
        self.spin_complete = spin_complete

    # --- combining ---
    def __add__(self, other):
        new = FullSamples.__new__(FullSamples)
        new.blocks = self.blocks + other.blocks
        new.spin_complete = self.spin_complete or other.spin_complete
        return new

    def copy(self):
        new = FullSamples.__new__(FullSamples)
        new.blocks = [(alpha.copy(), beta.copy()) for alpha, beta in self.blocks]
        new.spin_complete = self.spin_complete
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

        With spin_complete=True, the missing spin partners of each selected
        configuration are inserted right after it (value from this mapping,
        or 0.0 if it is not in it), so the result can be longer than k.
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

        if self.spin_complete:
            result = self._add_spin_partners(result)
        return result

    # --- spin completion ---
    @staticmethod
    def _spin_partners(conf):
        # All configurations with the same doubly occupied and singly occupied
        # orbitals and the same number of alpha electrons (conf itself included)
        alpha, beta = conf[1::2], conf[0::2]
        open_shells = [i for i in range(len(alpha)) if alpha[i] != beta[i]]
        n_open_alpha = sum(alpha[i] == '1' for i in open_shells)

        partners = []
        for alpha_open in combinations(open_shells, n_open_alpha):
            new_alpha, new_beta = list(alpha), list(beta)
            for i in open_shells:
                new_alpha[i] = '1' if i in alpha_open else '0'
                new_beta[i] = '0' if i in alpha_open else '1'
            partners.append(''.join(b + a for a, b in zip(new_alpha, new_beta)))
        return partners

    def _add_spin_partners(self, selected):
        seen = set()
        completed = []
        for conf, value in selected:
            for new in [conf] + self._spin_partners(conf):
                if new not in seen:
                    seen.add(new)
                    completed.append((new, value if new == conf else self.get(new, 0.0)))
        return completed

