from collections.abc import MutableMapping

import numpy as np


class FullSamples(MutableMapping):
    """All (alpha, beta) combinations, computed on demand instead of stored.

    Behaves like the defaultdict(int) returned by the original
    generate_full_samples. Writes are kept in a small dict (self.changes),
    so memory grows only with the number of modified or added entries.
    """

    def __init__(self, orbital_sample_alpha, orbital_sample_beta):
        self.alpha = orbital_sample_alpha
        self.beta = orbital_sample_beta
        self.changes = {}     # new keys, and base keys with a changed value
        self.deleted = set()  # base keys that were deleted

    # --- helpers ---
    def _in_base(self, conf):
        # conf interleaves beta (even positions) and alpha (odd positions)
        return conf[1::2] in self.alpha and conf[0::2] in self.beta

    def _base_value(self, conf):
        return self.alpha[conf[1::2]] * self.beta[conf[0::2]]

    def _lookup(self, conf):
        # Plain lookup that never inserts
        if conf in self.changes:
            return self.changes[conf]
        if conf not in self.deleted and self._in_base(conf):
            return self._base_value(conf)
        raise KeyError(conf)

    # --- mapping protocol ---
    def __getitem__(self, conf):
        try:
            return self._lookup(conf)
        except KeyError:
            return self.__missing__(conf)

    def __missing__(self, conf):
        # defaultdict(int) behaviour
        self[conf] = 0
        return 0

    def __setitem__(self, conf, value):
        self.changes[conf] = value
        self.deleted.discard(conf)

    def __delitem__(self, conf):
        found = False
        if conf in self.changes:
            del self.changes[conf]
            found = True
        if conf not in self.deleted and self._in_base(conf):
            self.deleted.add(conf)
            found = True
        if not found:
            raise KeyError(conf)

    def __contains__(self, conf):
        return conf in self.changes or (
            conf not in self.deleted and self._in_base(conf)
        )

    def __len__(self):
        n_base = len(self.alpha) * len(self.beta) - len(self.deleted)
        n_new = sum(1 for conf in self.changes if not self._in_base(conf))
        return n_base + n_new

    def __iter__(self):
        for conf, _ in self.items():
            yield conf

    # --- methods that must NOT insert defaults (same as defaultdict) ---
    def get(self, conf, default=None):
        try:
            return self._lookup(conf)
        except KeyError:
            return default

    def pop(self, conf, *default):
        if conf in self:
            value = self._lookup(conf)
            del self[conf]
            return value
        if default:
            return default[0]
        raise KeyError(conf)

    def setdefault(self, conf, default=None):
        if conf not in self:
            self[conf] = default
        return self._lookup(conf)

    def items(self):
        # Base combinations, with changes applied
        n = len(next(iter(self.alpha)))
        buf = bytearray(2 * n)
        betas = [(beta.encode(), cb) for beta, cb in self.beta.items()]

        for alpha, ca in self.alpha.items():
            buf[1::2] = alpha.encode()
            for beta, cb in betas:
                buf[0::2] = beta
                conf = buf.decode()
                if conf in self.changes:
                    yield conf, self.changes[conf]
                elif conf not in self.deleted:
                    yield conf, ca * cb

        # Keys that are not combinations of alpha and beta
        for conf, value in self.changes.items():
            if not self._in_base(conf):
                yield conf, value

    def values(self):
        # All values as a NumPy array (same order as items())
        ca = np.array(list(self.alpha.values()))
        cb = np.array(list(self.beta.values()))
        values = np.outer(ca, cb).ravel()

        if not self.changes and not self.deleted:
            return values

        alpha_index = {alpha: i for i, alpha in enumerate(self.alpha)}
        beta_index = {beta: j for j, beta in enumerate(self.beta)}
        n_beta = len(self.beta)

        def position(conf):
            return alpha_index[conf[1::2]] * n_beta + beta_index[conf[0::2]]

        values = values.astype(np.result_type(values, *self.changes.values()))
        new_values = []
        for conf, value in self.changes.items():
            if self._in_base(conf):
                values[position(conf)] = value
            else:
                new_values.append(value)

        keep = np.ones(len(values), dtype=bool)
        for conf in self.deleted:
            keep[position(conf)] = False

        return np.concatenate([values[keep], np.array(new_values, dtype=values.dtype)])

    def probability_histogram(self):
        """Distinct normalized probabilities and how many entries have each.

        Equivalent to np.unique(values / values.sum(), return_counts=True),
        without building the len(alpha) x len(beta) array of values.
        """
        ua, na = np.unique(np.array(list(self.alpha.values()), dtype=float), return_counts=True)
        ub, nb = np.unique(np.array(list(self.beta.values()), dtype=float), return_counts=True)

        # Every distinct (p_alpha, p_beta) product, with how often it occurs
        values = [np.outer(ua, ub).ravel()]
        weights = [np.outer(na, nb).ravel().astype(float)]

        # Undo the base value of changed or deleted entries...
        removed = [self._base_value(c) for c in self.changes if self._in_base(c)]
        removed += [self._base_value(c) for c in self.deleted]
        values.append(np.array(removed, dtype=float))
        weights.append(-np.ones(len(removed)))

        # ...and add the values they have now (plus new keys)
        values.append(np.array(list(self.changes.values()), dtype=float))
        weights.append(np.ones(len(self.changes)))

        # Merge equal values
        values, inverse = np.unique(np.concatenate(values), return_inverse=True)
        weights = np.bincount(inverse, weights=np.concatenate(weights))

        keep = weights > 0.5
        values, weights = values[keep], np.rint(weights[keep])

        return values / np.dot(values, weights), weights

    def top(self, k):
        """The k largest (conf, value) pairs, largest first.

        Same result as heapq.nlargest(k, self.items(), key=lambda kv: kv[1]),
        ties included, but only builds the bitstrings of the selected entries.
        """
        k = min(int(k), len(self))
        if k <= 0:
            return []

        alpha_keys = list(self.alpha)
        beta_keys = list(self.beta)
        n_beta = len(beta_keys)

        # Values and positions of the base combinations that still exist
        ca = np.array(list(self.alpha.values()))
        cb = np.array(list(self.beta.values()))
        values = np.outer(ca, cb).ravel()

        new_keys = []
        new_values = []
        if self.changes or self.deleted:
            alpha_index = {alpha: i for i, alpha in enumerate(alpha_keys)}
            beta_index = {beta: j for j, beta in enumerate(beta_keys)}

            def position(conf):
                return alpha_index[conf[1::2]] * n_beta + beta_index[conf[0::2]]

            values = values.astype(np.result_type(values, *self.changes.values()))
            for conf, value in self.changes.items():
                if self._in_base(conf):
                    values[position(conf)] = value
                else:
                    new_keys.append(conf)
                    new_values.append(value)

            keep = np.ones(len(values), dtype=bool)
            for conf in self.deleted:
                keep[position(conf)] = False
            base_positions = np.flatnonzero(keep)
            values = values[keep]
        else:
            base_positions = None

        values = np.concatenate([values, np.array(new_values, dtype=values.dtype)])
        n_base = len(values) - len(new_keys)

        # Everything above the k-th largest value, plus the first entries equal
        # to it (in iteration order), which is how nlargest breaks ties
        kth = np.partition(values, len(values) - k)[len(values) - k]
        above = np.flatnonzero(values > kth)
        equal = np.flatnonzero(values == kth)[:k - len(above)]
        selected = np.concatenate([above, equal])
        selected = selected[np.lexsort((selected, -values[selected]))]

        def key_at(i):
            if i >= n_base:
                return new_keys[i - n_base]
            pos = i if base_positions is None else base_positions[i]
            alpha = alpha_keys[pos // n_beta]
            beta = beta_keys[pos % n_beta]
            return ''.join(b + a for a, b in zip(alpha, beta))

        return [(key_at(i), values[i].item()) for i in selected]

    def copy(self):
        new = FullSamples(self.alpha.copy(), self.beta.copy())
        new.changes = self.changes.copy()
        new.deleted = self.deleted.copy()
        return new