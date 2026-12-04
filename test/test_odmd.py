"""
 General testset for ODMD
 Test 1: noise-free signals. ODMD should be exact to round-off.
 Test 2: Gaussian noise: signals with additive white Gaussian noise.
 Test 3: signals with no coherent oscillations (negative controls).
 Test 4: Physically motivated signals (damped oscillations, quantum overlaps).
 Test 5: Limits of ODMD, and the guard that should catch it.
 Test 6: Time handling and forecasting
"""
from vqemulti.utils.odmd import ODMD
import unittest
import numpy as np
#*******************************************************************************
# Synthetic signals with known ground truth for validating ODMD.
#*******************************************************************************
def time_grid(n=400, dt=0.1, t0=0.0):
    return t0 + dt * np.arange(n), dt
# ---------------------------------------------------------------------------
# Exact signals
# ---------------------------------------------------------------------------
def sin_cos(w1=1.3, w2=0.4, a1=1.0, a2=0.5, n=400, dt=0.1):
    """a1 sin(w1 t) + a2 cos(w2 t): real, so each frequency appears as +/- pair."""
    t, dt = time_grid(n, dt)
    sig = a1 * np.sin(w1 * t) + a2 * np.cos(w2 * t)
    return t, sig, {"omegas": np.array([w1, -w1, w2, -w2]), "rank": 4, "dt": dt}

def complex_exponentials(energies=(-1.1, -0.4, 0.7), weights=(0.6, 0.3, 0.1),
                         n=400, dt=0.1):
    """s(t) = sum_j c_j exp(-i E_j t): one eigenvalue per energy."""
    t, dt = time_grid(n, dt)
    E = np.asarray(energies, float)
    c = np.asarray(weights, complex)
    sig = np.exp(-1j * np.outer(t, E)) @ c
    return t, sig, {"energies": E, "omegas": -E, "rank": E.size, "dt": dt}

def damped(omegas=(1.3, 0.4), gammas=(0.05, 0.2), amps=(1.0, 0.7), n=400, dt=0.1):
    """sum_j a_j exp((-gamma_j + i omega_j) t): complex, decaying modes."""
    t, dt = time_grid(n, dt)
    w = np.asarray(omegas, float)
    g = np.asarray(gammas, float)
    a = np.asarray(amps, complex)
    sig = np.exp(np.outer(t, -g + 1j * w)) @ a
    return t, sig, {"omegas": w, "gammas": g, "rank": w.size, "dt": dt}


def quantum_overlap(n_levels=4, n=400, dt=0.1, energy_scale=2.0, seed=1):
    """
    s(t) = <psi0| exp(-i H t) |psi0> for a random Hermitian H.
    Mimics a quantum overlap signal. |E| * dt is kept below pi (no aliasing).
    """
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n_levels, n_levels)) + 1j * rng.standard_normal((n_levels, n_levels))
    H = (M + M.conj().T) / 2
    H *= energy_scale / np.max(np.abs(np.linalg.eigvalsh(H)))
    E, V = np.linalg.eigh(H)

    psi0 = rng.standard_normal(n_levels) + 1j * rng.standard_normal(n_levels)
    psi0 /= np.linalg.norm(psi0)
    weights = np.abs(V.conj().T @ psi0) ** 2  # |<E_j|psi0>|^2

    t, dt = time_grid(n, dt)
    sig = np.exp(-1j * np.outer(t, E)) @ weights
    return t, sig, {"energies": E, "weights": weights, "omegas": -E,
                    "rank": n_levels, "dt": dt, "H": H}

# ---------------------------------------------------------------------------
# Perturbations
# ---------------------------------------------------------------------------
def add_noise(sig, snr_db, seed=0):
    """Add white Gaussian noise at a given SNR (dB). Complex noise for complex signals."""
    rng = np.random.default_rng(seed)
    p_sig = np.mean(np.abs(sig) ** 2)
    p_noise = p_sig / 10 ** (snr_db / 10)
    if np.iscomplexobj(sig):
        noise = np.sqrt(p_noise / 2) * (rng.standard_normal(sig.shape)
                                        + 1j * rng.standard_normal(sig.shape))
    else:
        noise = np.sqrt(p_noise) * rng.standard_normal(sig.shape)
    return sig + noise


def random_signal(n=400, dt=0.1, kind="gaussian", seed=1000):
    """Signal with no coherent structure: white Gaussian noise or a random walk."""
    rng = np.random.default_rng(seed)
    t, dt = time_grid(n, dt)
    if kind == "gaussian":
        sig = rng.standard_normal(n)
    elif kind == "walk":
        sig = np.cumsum(rng.standard_normal(n))
    else:
        raise ValueError(kind)
    return t, sig, {"rank": None, "dt": dt}

#*******************************************************************************
# Helpers
#*******************************************************************************
# Metrics
def omegas(model, dt):
    """Angular frequencies: omega_k = arg(lambda_k) / dt."""
    return np.angle(model.eigs) / dt


def decays(model, dt):
    """Continuous-time growth rates: Re(log lambda_k) / dt (negative = decay)."""
    return np.log(np.abs(model.eigs)) / dt


def match_error(found, expected):
    """
    For every expected value, distance to the nearest found value.
    Returns the worst case (max over expected).
    """
    found = np.asarray(found)
    expected = np.asarray(expected)
    if found.size == 0:
        return np.inf
    return float(max(np.min(np.abs(found - e)) for e in expected))


def recon_error(model, sig):
    """Relative L2 error of the reconstructed signal (row 0 of reconstructed_data)."""
    rec = model.reconstructed_data[0]
    return float(np.linalg.norm(rec - sig) / np.linalg.norm(sig))

def median_error(gen, snr, **cfg):
    SEEDS = range(5) # some seeds to average over
    _, sig, truth = gen()
    errs, ranks = [], []
    for seed in SEEDS:
        m = ODMD(**cfg).fit(add_noise(sig, snr, seed))
        errs.append(match_error(omegas(m, truth["dt"]), truth["omegas"]))
        ranks.append(m.operator.rank)
    return float(np.median(errs)), int(np.median(ranks))

def spectrum_ratio(model):
    sv = model.singular_values
    return float(sv[0] / np.median(sv))


#Output
def log(msg):
    """Diagnostic print; silenced with ODMD_VERBOSE=0."""
    print(f"    {msg}")


def report(name, model, dt, sig=None):
    """One-line summary plus the eigenvalue table (silenced with ODMD_VERBOSE=0)."""
    line = f"{name}: rank={model.operator.rank}, n_eigs={model.eigs.size}"
    if sig is not None:
        line += f", recon_err={recon_error(model, sig):.2e}"
    print(f"\n    {line}")
    for k, lam in enumerate(model.eigs):
        print(f"      {k}: |lambda|={abs(lam):.6f}  omega={np.angle(lam) / dt:+.6f}"
              f"  decay={np.log(abs(lam)) / dt:+.2e}")

#*******************************************************************************
# Base TestCase with ODMD-specific assertions
#*******************************************************************************
class ODMDTestCase(unittest.TestCase):
    """Subclass this instead of unittest.TestCase to get the assertions below."""

    def assertMatches(self, found, expected, tol, what="values"):
        """Every expected value has a found value within tol (order-independent)."""
        err = match_error(found, expected)
        self.assertLess(
            err, tol,
            f"{what}: max mismatch {err:.2e} >= {tol:.0e}\n"
            f"  found    = {np.round(np.sort_complex(np.asarray(found, complex)), 8)}\n"
            f"  expected = {np.round(np.sort_complex(np.asarray(expected, complex)), 8)}",
        )
        return err

    def assertSameSpectrum(self, a, b, tol):
        """Same set of eigenvalues, regardless of order (robust to near-ties)."""
        a, b = np.asarray(a), np.asarray(b)
        self.assertEqual(a.size, b.size, f"{a.size} vs {b.size} eigenvalues")
        self.assertMatches(a, b, tol, "spectrum a -> b")
        self.assertMatches(b, a, tol, "spectrum b -> a")

    def assertOnUnitCircle(self, eigs, atol):
        dev = float(np.max(np.abs(np.abs(eigs) - 1.0)))
        self.assertLess(dev, atol, f"max ||lambda| - 1| = {dev:.2e} >= {atol:.0e}")

    def assertRank(self, model, expected):
        self.assertEqual(model.operator.rank, expected,
                         f"selected rank {model.operator.rank}, expected {expected}")

# ---------------------------------------------------------------------------------
# Test 1: noise-free signals. ODMD should be exact to round-off.
# On exact data using a relative cutoff (tol) for rank selection:
# svd_rank=0: Gavish-Donoho - estimates the noise floor from the median singular value and assumes there IS noise.
# General testing of ODMD on exact signals.
# ----------------------------------------------------------------------------------
class TestSinCos(ODMDTestCase):
    """Real signal: 2 frequencies -> 4 eigenvalues (+/- pairs) on the unit circle."""

    @classmethod
    def setUpClass(cls):
        cls.t, cls.sig, cls.truth = sin_cos()
        cls.dt = cls.truth["dt"]
        cls.model = ODMD(d=200, tol=1e-8, svd_rank=0, sorted_eigs="abs",
                         reduced=True).fit(cls.sig)
        report("sin+cos", cls.model, cls.dt, cls.sig)

    def test_rank(self):
        self.assertRank(self.model, self.truth["rank"])

    def test_frequencies(self):
        self.assertMatches(omegas(self.model, self.dt), self.truth["omegas"], 1e-8, "omega")

    def test_unit_circle(self):
        self.assertOnUnitCircle(self.model.eigs, 1e-10)

    def test_reconstruction(self):
        self.assertLess(recon_error(self.model, self.sig), 1e-8)

class TestComplexExponentials(ODMDTestCase):
    """Complex overlap: one eigenvalue per energy; signs are recovered."""

    @classmethod
    def setUpClass(cls):
        cls.t, cls.sig, cls.truth = complex_exponentials()
        cls.dt = cls.truth["dt"]
        cls.model = ODMD(d=200, tol=1e-8, svd_rank=-1, reduced=True).fit(cls.sig)
        report("complex exp", cls.model, cls.dt, cls.sig)

    def test_rank(self):
        self.assertRank(self.model, self.truth["rank"])

    def test_energies(self):
        self.assertMatches(-omegas(self.model, self.dt), self.truth["energies"], 1e-8, "E")

    def test_ground_phase(self):
        """ground_phase() = E_min * dt (lowest energy has the largest phase)."""
        self.assertAlmostEqual(self.model.ground_phase() / self.dt,
                               self.truth["energies"].min(), delta=1e-8)


class TestRankSelection(ODMDTestCase):

    def test_rank_criteria_agree(self):
        """On clean data, every rank-selection strategy should give the same answer."""
        _, sig, truth = sin_cos()
        configs = [dict(svd_rank=4, tol=None),
                   dict(svd_rank=-1, tol=1e-6),
                   dict(svd_rank=0.999999, tol=None)]
        for cfg in configs:
            with self.subTest(**cfg):
                m = ODMD(d=25, **cfg).fit(sig)
                log(f"{cfg} -> rank {m.operator.rank}")
                self.assertRank(m, truth["rank"])

    def test_gavish_donoho_on_exact_data(self):
        """
        svd_rank=0 on noise-free data can over-estimate the rank (round-off is
        taken as noise). Adding tol, or any realistic noise, fixes it. The true
        eigenvalues are present either way.
        """
        _, sig, truth = complex_exponentials()

        raw = ODMD(d=100, svd_rank=0, tol=None).fit(sig)
        log(f"exact data, svd_rank=0 only   -> rank {raw.operator.rank} (true {truth['rank']})")
        self.assertMatches(-omegas(raw, truth["dt"]), truth["energies"], 1e-8, "E")

        with self.subTest("svd_rank=0 + tol"):
            combined = ODMD(d=100, svd_rank=0, tol=1e-8).fit(sig)
            log(f"exact data, svd_rank=0 + tol  -> rank {combined.operator.rank}")
            self.assertRank(combined, truth["rank"])

        with self.subTest("svd_rank=0 + 120 dB noise"):
            noisy = ODMD(d=100, svd_rank=0, tol=None).fit(add_noise(sig, 120))
            log(f"120 dB noise, svd_rank=0 only -> rank {noisy.operator.rank}")
            self.assertRank(noisy, truth["rank"])


class TestInterface(ODMDTestCase):

    def test_input_shapes(self):
        """(n,), (1, n) and (n, 1) inputs must give identical results."""
        _, sig, _ = sin_cos()
        ref = ODMD(d=200, tol=1e-8).fit(sig).eigs
        for shape in ((1, -1), (-1, 1)):
            with self.subTest(shape=shape):
                e = ODMD(d=200, tol=1e-8).fit(sig.reshape(shape)).eigs
                self.assertSameSpectrum(e, ref, 1e-10)

# ---------------------------------------------------------------------------------------
# Test 2: Gaussian noise: signals with additive white Gaussian noise.
# Checks: accuracy, delay dimension (larger d averages noise over more Hankel rows)
# Under noise, svd_rank=0 dapts to the noise floor, while a fixed relative tol can let noise
# directions through.
# ---------------------------------------------------------------------------------------
class TestSNRSweep(ODMDTestCase):
    """Frequency error vs SNR with automatic rank selection (svd_rank=0)."""

    LIMITS = {60: 1e-4, 40: 1e-3, 20: 1e-2, 10: 3e-2}

    def _sweep(self, gen, min_snr=10):
        for snr, lim in self.LIMITS.items():
            if snr < min_snr:
                continue
            with self.subTest(signal=gen.__name__, snr=snr):
                err, rank = median_error(gen, snr, d=100, svd_rank=0, tol=None)
                log(f"{gen.__name__:22s} {snr:3d} dB: rank={rank}, omega_err={err:.1e}")
                self.assertLess(err, lim)

    def test_sin_cos(self):
        self._sweep(sin_cos)

    def test_complex_exponentials(self):
        self._sweep(complex_exponentials)

    def test_quantum_overlap(self):
        # Its least-populated state (weight ~0.026) drops below the noise at
        # 10 dB and is correctly discarded, so the sweep stops at 20 dB.
        self._sweep(quantum_overlap, min_snr=20)


class TestNoiseHandling(ODMDTestCase):

    def test_weak_component_detection(self):
        """A component is recoverable only while it stands out from the noise (30 dB)."""
        results = {}
        for w in (0.1, 0.03, 0.01, 0.003):
            _, sig, truth = complex_exponentials(weights=(0.6, 0.3, w))
            m = ODMD(d=100, svd_rank=0, tol=None).fit(add_noise(sig, 30, seed=0))
            err = np.min(np.abs(-omegas(m, truth["dt"]) - truth["energies"][2]))
            results[w] = (m.operator.rank, err)
            log(f"weight={w:<6} rank={m.operator.rank}  error on weak energy={err:.1e}")

        self.assertEqual(results[0.1][0], 3)
        self.assertLess(results[0.1][1], 1e-2)
        self.assertLess(results[0.003][0], 3, "component far below noise should be dropped")

    def test_delay_dimension_helps(self):
        e25, _ = median_error(sin_cos, 20, d=25, svd_rank=4, tol=None)
        e100, _ = median_error(sin_cos, 20, d=100, svd_rank=4, tol=None)
        log(f"20 dB: d=25 err={e25:.1e}, d=100 err={e100:.1e}")
        self.assertLess(e100, 0.1 * e25)

    def test_rank_selection_under_noise(self):
        _, sig, truth = complex_exponentials()
        noisy = add_noise(sig, 20, seed=0)
        gd = ODMD(d=100, svd_rank=0, tol=None).fit(noisy)
        lt = ODMD(d=100, svd_rank=-1, tol=0.01).fit(noisy)
        log(f"20 dB: svd_rank=0 -> {gd.operator.rank}; tol=0.01 -> {lt.operator.rank}")
        self.assertRank(gd, truth["rank"])
        self.assertGreater(lt.operator.rank, truth["rank"])

    def test_noise_modes_are_damped(self):
        t, sig, truth = complex_exponentials()
        noisy = add_noise(sig, 20, seed=0)
        m = ODMD(d=100, svd_rank=20, tol=None).fit(noisy)

        w = omegas(m, truth["dt"])
        phys = [int(np.argmin(np.abs(w - wt))) for wt in truth["omegas"]]
        other = np.setdiff1d(np.arange(m.eigs.size), phys)
        r_phys, r_other = np.abs(m.eigs[phys]), np.abs(m.eigs[other])
        log(f"|lambda| physical {np.round(r_phys, 4)}, noise median {np.median(r_other):.4f}")

        self.assertOnUnitCircle(m.eigs[phys], 2e-3)
        self.assertLess(np.median(r_other), r_phys.min())

    def test_reconstruction_denoises(self):
        t, sig, _ = complex_exponentials()
        noisy = add_noise(sig, 20, seed=0)
        m = ODMD(d=100, svd_rank=0, tol=None).fit(noisy)
        err_data = np.linalg.norm(noisy - sig) / np.linalg.norm(sig)
        err_model = recon_error(m, sig)
        log(f"data vs clean {err_data:.3f}, ODMD vs clean {err_model:.3f}")
        self.assertLess(err_model, err_data)

# ----------------------------------------------------------------------------
# Test 3: signals with no coherent oscillations (negative controls).
# ODMD will always return some eigenvalues.
# However these might not be the desired ones. The following tests check
# the diagnostics that tell result's meaningless:
#   * flat singular-value spectrum (s_1 / median(s) close to 1),
#   * Gavish-Donoho rank collapses to 0 (white noise),
#   * eigenvalues away from the unit circle,
#   * frequencies not stable when d changes (red noise / random walk).
# ----------------------------------------------------------------------------
class TestRandomSignals(ODMDTestCase):

    def test_white_noise_rank_collapses(self):
        for seed in range(3):
            with self.subTest(seed=seed):
                t, sig, _ = random_signal(kind="gaussian", seed=seed)
                # Passes only if the warning is actually emitted inside the block.
                with self.assertWarnsRegex(UserWarning, "Optimal rank is 0"):
                    m = ODMD(d=200, svd_rank=0, tol=None).fit(sig)
                log(f"seed {seed}: rank={m.operator.rank}, |lambda|={np.abs(m.eigs).round(3)}")
                self.assertRank(m, 1)
                self.assertTrue(np.all(np.abs(m.eigs) < 0.95),
                                "white noise mode should not look unitary")

    def test_spectrum_flatness_diagnostic(self):
        """s_1/median(s): ~1-2 for white noise, >> 10 for a coherent signal even at 20 dB."""
        _, white, _ = random_signal(kind="gaussian", seed=0)
        _, coh, _ = complex_exponentials()
        coh = add_noise(coh, 20, seed=0)
        r_white = spectrum_ratio(ODMD(d=200, svd_rank=-1, tol=None).fit(white))
        r_coh = spectrum_ratio(ODMD(d=200, svd_rank=-1, tol=None).fit(coh))
        log(f"s1/median(s): white noise {r_white:.2f}, coherent @20dB {r_coh:.1f}")
        self.assertLess(r_white, 3)
        self.assertGreater(r_coh, 20)

    def test_modes_unstable_under_delay_change(self):
        """
        Physical modes do not depend on d; fitted noise does. Compare frequencies
        found with d=60 and d=120.
        """
        def instability(sig, dt=0.1):
            a = ODMD(d=60, svd_rank=0, tol=None, reduced=True).fit(sig)
            b = ODMD(d=120, svd_rank=0, tol=None, reduced=True).fit(sig)
            return a.operator.rank, b.operator.rank, match_error(omegas(b, dt), omegas(a, dt))

        _, coh, _ = complex_exponentials()
        ra, rb, e_coh = instability(add_noise(coh, 20, seed=0))
        log(f"coherent @20dB: ranks {ra}/{rb}, max omega shift {e_coh:.1e}")
        self.assertEqual(ra, rb)
        self.assertLess(e_coh, 1e-2)

        _, walk, _ = random_signal(kind="walk", seed=0)
        ra, rb, e_walk = instability(walk)
        log(f"random walk:    ranks {ra}/{rb}, max omega shift {e_walk:.1e}")
        self.assertNotEqual(ra, rb)
        self.assertGreater(e_walk, 10 * e_coh)

# ----------------------------------------------------------------------------
# Test 4: Physically motivated signals (damped oscillations, quantum overlaps).
# DMD must recover damped oscillations profiles: omega and the decay rate gamma, not only the phase.
# The quantum overlap uses a random Hermitian Hamiltonian: recovered energies must match the eigenvalues of H.
# and the amplitudes must reproduce the populations |<E_j|psi0>|^2.
# ----------------------------------------------------------------------------
class TestDamped(ODMDTestCase):

    def test_damped_modes(self):
        t, sig, truth = damped()
        dt = truth["dt"]
        m = ODMD(d=100, svd_rank=-1, tol=1e-8, sorted_eigs="abs").fit(sig)
        report("damped", m, dt, sig)

        self.assertRank(m, truth["rank"])
        self.assertMatches(omegas(m, dt), truth["omegas"], 1e-8, "omega")
        self.assertMatches(-decays(m, dt), truth["gammas"], 1e-8, "gamma")


    def test_damped_with_noise(self):
        t, sig, truth = damped()
        dt = truth["dt"]
        m = ODMD(d=100, svd_rank=0, tol=None).fit(add_noise(sig, 30, seed=0))
        e_w = match_error(omegas(m, dt), truth["omegas"])
        e_g = match_error(-decays(m, dt), truth["gammas"])
        log(f"30 dB: rank={m.operator.rank}, omega err={e_w:.1e}, gamma err={e_g:.1e}")
        # A decaying signal has a falling SNR along the record, so the automatic
        # rank can keep one extra (noise) mode; the physical modes must still be
        # accurate.
        self.assertGreaterEqual(m.operator.rank, truth["rank"])
        self.assertLessEqual(m.operator.rank, truth["rank"] + 1)
        self.assertLess(e_w, 1e-2)
        self.assertLess(e_g, 1e-2)


class TestQuantumOverlap(ODMDTestCase):
    """s(t) = <psi0|exp(-iHt)|psi0>; one shared fit checked from several angles."""

    @classmethod
    def setUpClass(cls):
        cls.t, cls.sig, cls.truth = quantum_overlap()
        cls.dt = cls.truth["dt"]
        cls.model = ODMD(d=100, svd_rank=0, tol=1e-8, reduced=True).fit(cls.sig)

    def test_energies(self):
        energies = np.sort(-omegas(self.model, self.dt))
        log(f"eig(H):  {np.round(self.truth['energies'], 6)}")
        log(f"ODMD:    {np.round(energies, 6)}")
        self.assertEqual(energies.shape, self.truth["energies"].shape)
        np.testing.assert_allclose(energies, self.truth["energies"], atol=1e-8)

    def test_ground_state(self):
        E0 = self.model.ground_phase() / self.dt
        log(f"E0 from ground_phase(): {E0:.8f}")
        self.assertAlmostEqual(E0, self.truth["energies"].min(), delta=1e-8)

    def test_unitary(self):
        """Unitary evolution -> |lambda| = 1."""
        self.assertOnUnitCircle(self.model.eigs, 1e-10)

    def test_populations(self):
        """
        For s_k = sum_j w_j lambda_j^k, row 0 of the modes times the amplitudes
        gives back the populations w_j.
        """
        pops = self.model.modes[0] * self.model.amplitudes
        order = np.argsort(-omegas(self.model, self.dt))      # sort by energy
        pops = pops[order].real
        log(f"true weights: {np.round(self.truth['weights'], 6)}")
        log(f"ODMD weights: {np.round(pops, 6)}")
        np.testing.assert_allclose(pops, self.truth["weights"], atol=1e-8)

    def test_real_part_loses_energy_sign(self):
        """Using only Re s(t) duplicates each energy as +/-E: the sign is lost."""
        m = ODMD(d=100, svd_rank=0, tol=1e-8, reduced=True).fit(self.sig.real)
        found = np.sort(-omegas(m, self.dt))
        expected = np.sort(np.concatenate([self.truth["energies"], -self.truth["energies"]]))
        log(f"Re-only rank={m.operator.rank} (complex rank {self.truth['rank']})")
        self.assertRank(m, 2 * self.truth["rank"])
        np.testing.assert_allclose(found, expected, atol=1e-8)

# ------------------------------------------------------------------------------------
#  Test 5: Limits of ODMD, and the guard that should catch it.
#  - delay dimension (d) mist be at least the number of modes (rank) to be recovered. If d < rank, ODMD will fail.
#  - Close frequencies: exact data resolves them, noise sets a resolution limit.
#  - Aliasing: |omega| * dt must stay below pi. Otherwise the frequency folds.
#  - Invalid input raises a clear error.
# ------------------------------------------------------------------------------------

class TestLimits(ODMDTestCase):

    def test_delay_dimension_too_small(self):
        _, sig, truth = complex_exponentials()     # 3 components
        for d, should_work in ((2, False), (3, True), (4, True)):
            with self.subTest(d=d):
                m = ODMD(d=d, svd_rank=-1, tol=1e-8).fit(sig)
                err = match_error(-omegas(m, truth["dt"]), truth["energies"])
                log(f"d={d}: rank={m.operator.rank}, energy err={err:.1e}")
                self.assertEqual(err < 1e-8, should_work)

    def test_close_frequencies(self):
        """
        Exact data resolves separations far below the Fourier limit 2*pi/T
        (=0.157 here). With 40 dB noise, 0.05 is still resolved but 0.02 is not:
        the two energies collapse into one (error ~ sep/2). That is the practical
        resolution limit for this record length and noise level.
        """
        for sep, resolvable in ((0.1, True), (0.05, True), (0.02, False)):
            with self.subTest(sep=sep):
                _, sig, truth = complex_exponentials(energies=(0.5, 0.5 + sep),
                                                             weights=(0.5, 0.5))
                exact = ODMD(d=100, svd_rank=2, tol=None).fit(sig)
                noisy = ODMD(d=100, svd_rank=2, tol=None).fit(
                    add_noise(sig, 40, seed=0))
                e_no = match_error(-omegas(noisy, 0.1), truth["energies"])
                log(f"separation {sep:<5}: 40 dB err={e_no:.1e} ({e_no / sep:.1%} of sep)")
                self.assertMatches(-omegas(exact, 0.1), truth["energies"], 1e-8, "E exact")
                if resolvable:
                    self.assertLess(e_no, 0.1 * sep,
                                    "the two energies should be distinguishable")

    def test_aliasing(self):
        """
        E*dt > pi: the recovered energy is folded to E - 2*pi/dt.

        With svd_rank=0 and tol=None on exact data, Gavish-Donoho also keeps
        round-off modes (rank 5 here), so the folded energy is searched for
        among all eigenvalues instead of assuming it is eigs[0].
        """
        dt, E = 0.1, 40.0
        _, sig, _ = complex_exponentials(energies=(E,), weights=(1.0,), dt=dt)
        m = ODMD(d=10, svd_rank=0, tol=None, reduced=True).fit(sig)

        aliased = E - 2 * np.pi / dt
        log(f"true E={E}, expected alias {aliased:.6f}, rank={m.operator.rank}; "
            f"Nyquist limit (max resolvable |E|) = {np.pi / dt:.6f}")
        self.assertMatches(-omegas(m, dt), [aliased], 1e-8, "aliased E")


class TestInvalidInput(unittest.TestCase):
    """Each bad input must raise a clear error (one test per case)."""

    @classmethod
    def setUpClass(cls):
        _, cls.sig, _ = sin_cos(n=30)

    def test_d_too_large(self):
        with self.assertRaisesRegex(ValueError, "len"):
            ODMD(d=30).fit(self.sig)

    def test_empty_input(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            ODMD(d=5).fit(np.array([]))

    def test_nan_input(self):
        with self.assertRaisesRegex(ValueError, "NaN"):
            ODMD(d=5).fit(np.r_[self.sig[:-1], np.nan])

    def test_multirow_input(self):
        with self.assertRaisesRegex(ValueError, "single sequence"):
            ODMD(d=5).fit(np.vstack([self.sig, self.sig, self.sig]))

    def test_bad_svd_rank(self):
        with self.assertRaisesRegex(ValueError, "svd_rank"):
            ODMD(d=5, svd_rank=2.5).fit(self.sig)

    def test_results_before_fit(self):
        with self.assertRaisesRegex(RuntimeError, "fit"):
            ODMD(d=5).eigs

# -----------------------------------------------------------------------------------
#  Test 6: Time handling and forecasting
#  - The method fit(..., t0, t1, dt) puts frequencies/growth rates in physical units.
#  - dmd_time can be extended past the data to forecast.
#  - A model fitted on a short window should predict the rest of the signal.
# -----------------------------------------------------------------------------------

class TestTimeUnits(ODMDTestCase):

    def test_physical_time_units(self):
        t, sig, truth = complex_exponentials(dt=0.05)
        m = ODMD(d=100, tol=1e-8, reduced=True).fit(sig, t0=t[0], dt=truth["dt"])
        # frequency (cycles per unit time) = omega / (2 pi) = -E / (2 pi)
        np.testing.assert_allclose(np.sort(m.frequency),
                                   np.sort(-truth["energies"] / (2 * np.pi)), atol=1e-8)
        np.testing.assert_allclose(m.growth_rate, 0, atol=1e-8)
        np.testing.assert_allclose(m.original_timesteps, t)


class TestForecast(ODMDTestCase):
    """Fit on the first 300 steps, predict the remaining 500."""

    N_TRAIN = 300
    LIMITS = {None: 1e-6, 40: 5e-2, 20: 0.3}

    @classmethod
    def setUpClass(cls):
        cls.t, cls.sig, cls.truth = quantum_overlap(n=800)

    def _forecast(self, snr):
        """Returns (model, data, prediction, relative error on the unseen part)."""
        t, sig, dt = self.t, self.sig, self.truth["dt"]
        data = sig if snr is None else add_noise(sig, snr, seed=0)
        # Each call builds its own model: the shared class data is never modified.
        m = ODMD(d=100, svd_rank=0, tol=None if snr else 1e-8)
        m.fit(data[: self.N_TRAIN], t0=t[0], dt=dt)
        m.dmd_time = {"tend": t[-1]}                    # extend to the full record

        pred = m.reconstructed_data[0]
        future = slice(self.N_TRAIN, None)
        err = np.linalg.norm(pred[future] - sig[future]) / np.linalg.norm(sig[future])
        label = "exact" if snr is None else f"{snr} dB"
        log(f"{label:6s}: forecast of {sig.size - self.N_TRAIN} unseen steps, "
            f"rel. error {err:.1e}")
        return m, data, pred, err

    def test_forecast(self):
        for snr, limit in self.LIMITS.items():
            with self.subTest(snr=snr):
                _, _, pred, err = self._forecast(snr)
                self.assertEqual(pred.size, self.sig.size)
                self.assertLess(err, limit)

if __name__ == "__main__":
    unittest.main(verbosity=2)
