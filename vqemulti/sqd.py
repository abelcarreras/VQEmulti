from vqemulti.utils import log_message, log_section
# from collections import defaultdict
from vqemulti.utils.disc_dict import DiskDefaultDict as defaultdict
from vqemulti.utils import get_fock_space_vector, get_selected_ci_energy_dice, get_selected_ci_energy_qiskit
from vqemulti.preferences import Configuration
import numpy as np


def simulate_energy_sqd(ansatz, hamiltonian, simulator, n_electrons,
                        multiplicity=1,
                        max_configurations=None,
                        add_hf_configuration=False,
                        generate_random=False,
                        backend='dice',
                        return_extra=False,
                        compute_variance=False,
                        recovery_type=2,
                        orbital_order=None,
                        n_max_diff=4):
    """
    Obtain the hamiltonian expectation value with SQD using a given adaptVQE state as reference.
    Only compatible with JW mapping!!

    :param ansatz: ansatz object
    :param hamiltonian: hamiltonian in InteractionOperator
    :param simulator: simulation object
    :param n_electrons: number of electrons
    :param multiplicity: multiplicity
    :param max_configurations: maximum number of configurations to diagonalize
    :param add_hf_configuration: add HF configuration to Selected-CI
    :param generate_random: generate random configuration distribution instead of simulation
    :param backend: backend to use for selected-CI  (dice, qiskit)
    :param compute_variance: compute projected variance of the state
    :param return_extra: return extra computed information
    :param orbital_order: orbital - qubit mapping
    :param recovery_type: select recovery function (1: test recovery 2: qiskit-like recovery 3: deep recovery, 0: No recovery)
    :return: the expectation value of the Hamiltonian in the current state (HF ref + ansatz)
    """

    from vqemulti.utils import get_dmrg_energy

    delta = multiplicity - 1
    alpha_electrons = (n_electrons + delta)//2
    beta_electrons = (n_electrons - delta)//2

    # print('electrons: ', alpha_electrons, beta_electrons)


    log_message('start sampling ({})'.format(simulator), log_level=1)
    if generate_random:
        from qiskit_addon_sqd.counts import generate_counts_uniform
        samples = generate_counts_uniform(simulator._shots, ansatz.n_qubits)
    else:
        samples = ansatz.get_sampling(simulator)

    log_message('# samples: {}'.format(len(samples)), log_level=1)

    if log_section(log_level=1):
        print('\noriginal sample list')
        sorted_configurations = sorted(samples.items(),
                                       key=lambda item: item[1],
                                       reverse=True)
        for k, v in sorted_configurations:
            print('{} {}'.format(k, v))


    # configurations = get_dmrg_energy(hamiltonian, n_electrons, max_bond_dimension=2, sample=0.01)[1]
    log_message('# configurations: {}'.format(len(samples)), log_level=1)

    if recovery_type == 1:
        rec_samples = configuration_recovery(samples, hamiltonian, n_electrons,
                                             multiplicity=multiplicity,
                                             n_iter=4,
                                             n_max_diff=n_max_diff,
                                             regularization_factor=0.7,
                                             max_configurations=max_configurations,
                                             orbital_order=orbital_order)

    elif recovery_type == 2:
        rec_samples = configuration_recovery_all(samples, hamiltonian, n_electrons,
                                                 multiplicity=multiplicity,
                                                 n_iter=4,
                                                 regularization_factor=0.7,
                                                 max_configurations=max_configurations,
                                                 orbital_order=orbital_order)
    elif recovery_type == 3:
        rec_samples = configuration_recovery_2rdm(samples, hamiltonian, n_electrons,
                                                 multiplicity=multiplicity,
                                                 n_iter=4,
                                                 regularization_factor=0.7,
                                                 max_configurations=max_configurations)

    else:
        rec_samples = simple_filtering(samples, n_electrons,
                                       multiplicity=multiplicity)

    if log_section(log_level=1):
        print('\nrecovered sample list')
        sorted_configurations = sorted(rec_samples.items(),
                                       key=lambda item: item[1],
                                       reverse=True)
        for k, v in sorted_configurations:
            print('{} {}'.format(k, v))

    log_message('# recovery conf: {}'.format(len(rec_samples)), log_level=1)
    log_message('start diagonalization ({})'.format(backend.lower()), log_level=1)

    configurations = get_subspace_configurations(rec_samples, max_configurations,
                                                 add_hf_configuration=add_hf_configuration)

    extra = {'variance': None, 'configurations': configurations, 'rec_samples': rec_samples}
    if backend.lower() == 'dice':
        if compute_variance:
            sqd_energy, extra_dice = get_selected_ci_energy_dice(configurations, hamiltonian, compute_variance=True)
            extra.update(extra_dice)
        else:
            sqd_energy = get_selected_ci_energy_dice(configurations, hamiltonian, compute_variance=False)
    else:
        sqd_energy = get_selected_ci_energy_qiskit(configurations, hamiltonian)

    if return_extra:
        return sqd_energy, extra

    return sqd_energy


def simple_filtering(samples, n_electrons, multiplicity=1):

    orbital_conf_good, orbital_conf_bad = filter_configurations_by_particles(samples, n_electrons, multiplicity)

    total = sum(samples.values())
    good_conf = sum(orbital_conf_good["alpha"].values()) + sum(orbital_conf_good["beta"].values())
    discarded_conf = total - good_conf

    log_message('configurations: Good {:.2f}% Discarded {:.2f}%'.format(good_conf/total * 100, discarded_conf/total * 100), log_level=1)

    return generate_full_samples(orbital_conf_good['alpha'], orbital_conf_good['beta'])

def get_subspace_configurations(samples, max_configurations, add_hf_configuration=False):
    import heapq

    # Only works for JW
    assert Configuration().mapping == 'jw'

    # Select the most frequent configurations
    if max_configurations is None:
        selected_samples = samples.items()
    else:
        selected_samples = heapq.nlargest(max_configurations, samples.items(), key=lambda item: item[1])

    # Convert selected bitstrings to Fock-space vectors
    configurations = [get_fock_space_vector([int(b) for b in bitstring[::-1]])
                      for bitstring, _ in selected_samples]

    if max_configurations is not None and len(samples) > max_configurations:
        log_message('Max conf. exceeded. Sampling conf.: {}'.format(max_configurations), log_level=1)

    if add_hf_configuration and configurations:
        log_message('Adding HF configuration', log_level=1)

        n_qubits = len(configurations[0])
        n_electrons = sum(configurations[0])

        hf_conf = [1] * n_electrons + [0] * (n_qubits - n_electrons)

        if hf_conf not in configurations:
            configurations.append(hf_conf)

    return configurations

def generate_full_samples(orbital_sample_alpha, orbital_sample_beta):

    class FullSamples:
        def __init__(self, orbital_sample_alpha, orbital_sample_beta):
            self.alpha = orbital_sample_alpha
            self.beta = orbital_sample_beta
            self.changes = {}     # new keys, and base keys with a changed value
            self.deleted = set()  # base keys that were deleted

        def __getitem__(self, conf):
            return self.alpha[conf[1::2]] * self.beta[conf[0::2]]

        def __len__(self):
            return len(self.alpha) * len(self.beta)

        def _lookup(self, conf):
            if conf in self.changes:
                return self.changes[conf]
            if conf not in self.deleted and self._in_base(conf):
                return self._base_value(conf)
            raise KeyError(conf)

        def __setitem__(self, conf, value):
            self.changes[conf] = value
            self.deleted.discard(conf)

        def items(self):
            for alpha, ca in self.alpha.items():
                for beta, cb in self.beta.items():
                    yield ''.join(b + a for a, b in zip(alpha, beta)), ca * cb

        def values(self):
            # All products at once as a NumPy array (same order as items())
            ca = np.array(list(self.alpha.values()))
            cb = np.array(list(self.beta.values()))
            return np.outer(ca, cb).ravel()

        def copy(self):
            return FullSamples(self.alpha.copy(), self.beta.copy())

    return FullSamples(orbital_sample_alpha, orbital_sample_beta)


def scale_probability(prob_vector, n_occupied, strength=1.0):
    """
    scale probability density by a sigmoid function to favor lower energy configurations

    :param prob_vector: probability vector
    :param n_occupied: number of occupied orbitals
    :param strength: parameter to adjust the strength of HF-close configurations
    :return: new probability vector
    """
    def sigmoid(x, position=0, k=1.0):
        return 1.0 / (1.0 + np.exp(-k*(x-position)))

    def exponential(x, position=0.0, k=1.0):
        return np.exp(k * (x - position))

    n_orb = len(prob_vector)
    prob_vector_b = [float(sigmoid(i+0.5, position=n_occupied, k=strength)) for i in range(n_orb)]

    prob_vector = np.multiply(prob_vector, prob_vector_b)
    # prob_vector = np.convolve(prob_vector, prob_vector_b, mode='same')
    prob_vector = prob_vector / np.sum(prob_vector)

    return prob_vector

def get_prob_diff(conf, prob_vec_bistring):
    return np.abs(np.subtract(prob_vec_bistring, [int(i) for i in conf]))

def regularization(prob_vect, factor=0.7):
    return np.array([x if x > factor else 0 for x in prob_vect])

def get_indices(bitstring, index):
        return [i for i, bit in enumerate(bitstring) if bit == str(index)]

def configuration_recovery(samples,
                           hamiltonian,
                           n_electrons,
                           multiplicity=1,
                           n_max_diff=4,
                           n_iter=1,
                           max_configurations=None,
                           regularization_factor=0.7,
                           orbital_order=None):

    """
    configuration recovery implementation.
    Only correct most obvious configurations according to n_max_diff factor

    :param samples: original sample dict
    :param hamiltonian: hamiltonian
    :param n_electrons: number of electrons
    :param multiplicity: multiplicity
    :param n_max_diff: maximum number of electrons difference to correct
    :param n_iter: number of iterations
    :param max_configurations: maximum number of configurations to diagonalize
    :param regularization_factor: regularization factor
    :return: samples dict
    """

    delta = multiplicity - 1
    alpha_electrons = (n_electrons + delta)//2
    beta_electrons = (n_electrons - delta)//2

    orbital_conf_good, orbital_conf_bad = filter_configurations_by_particles(samples, n_electrons, multiplicity)

    full_samples_original = generate_full_samples(orbital_conf_good['alpha'], orbital_conf_good['beta'])

    log_message('# original total unique conf: {}'.format(len(full_samples_original)), log_level=1)

    def set_bit(bitstring, position, bit):
        return bitstring[:position] + bit + bitstring[position + 1:]

    new_conf_dict = None
    full_samples = full_samples_original.copy()
    for i_iter in range(n_iter):
        sampled_configurations = get_subspace_configurations(full_samples, max_configurations,
                                                             add_hf_configuration=True)

        results = get_selected_ci_energy_dice(sampled_configurations, hamiltonian, compute_density_matrix=True)[1]
        prob_vec = np.diag(results['1rdm'])/n_electrons
        log_message('SCI orbital occupancy: {}'.format(prob_vec), log_level=1)

        if orbital_order is not None:
            prob_vec = prob_vec[orbital_order]

        prob_vec_bistring = prob_vec[::-1] # set in bistring order

        n_orbitals = len(prob_vec_bistring)

        def fix_configurations(orbital_conf, n_particles):
            new_conf_dict = defaultdict(int)

            for conf, c in orbital_conf.items():
                prob_diff = get_prob_diff(conf, prob_vec_bistring)
                prob_diff = regularization(prob_diff, factor=regularization_factor)

                if np.sum(prob_diff) == 0:
                    continue

                new_conf = str(conf)

                # avoid issues with zero values
                n_iter = np.min([n_max_diff, np.count_nonzero(prob_diff)])
                for _ in range(n_iter):

                    prob_diff = prob_diff / np.sum(prob_diff)  # normalize

                    choice = np.random.choice(list(range(n_orbitals)), p=prob_diff)
                    if conf[choice] == "0":
                        new_conf = set_bit(new_conf, choice, "1")
                        prob_diff[choice] = 0

                        if new_conf.count("1") == n_particles:
                            new_conf_dict[new_conf] += c
                            break
                    else:
                        new_conf = set_bit(new_conf, choice, "0")
                        prob_diff[choice] = 0

                        if new_conf.count("1") == n_particles:
                            new_conf_dict[new_conf] += c
                            break
            return new_conf_dict

        new_conf_dict = {'alpha': fix_configurations(orbital_conf_bad['alpha'], alpha_electrons),
                         'beta': fix_configurations(orbital_conf_bad['beta'], beta_electrons)}

        # log_message('# iter {} recovery half conf: {}'.format(i_iter, len(new_conf_list)), log_level=1)

        recovered_full_samples = generate_full_samples(new_conf_dict['alpha'], new_conf_dict['beta'])

        log_message('# iter {} recovery conf: {}'.format(i_iter, len(recovered_full_samples)), log_level=1)

        # add recovered samples to full_samples
        full_samples = full_samples_original.copy()
        for key, value in recovered_full_samples.items():
            full_samples[key] += value

        log_message('# iter {} total unique conf: {}'.format(i_iter, len(full_samples)), log_level=1)

    # counts analysis
    total = sum(samples.values())
    good_conf = sum(orbital_conf_good["alpha"].values()) + sum(orbital_conf_good["beta"].values())
    # bad_conf = sum(orbital_conf_bad["alpha"].values()) + sum(orbital_conf_bad["beta"].values())
    fixed_conf = sum(new_conf_dict["alpha"].values()) + sum(new_conf_dict["beta"].values()) \
        if new_conf_dict is not None else 0

    discarded_conf = total - good_conf - fixed_conf

    log_message('configurations: Good {:.2f}% Fixed {:.2f}% Discarded {:.2f}%'.format(
        good_conf / total * 100, fixed_conf / total * 100, discarded_conf / total * 100),
        log_level=1)

    return full_samples


def configuration_recovery_all(samples,
                              hamiltonian,
                              n_electrons,
                              multiplicity=1,
                              n_iter=1,
                              max_configurations=None,
                              regularization_factor=0.7,
                              orbital_order=None):
    """
    emulate original qiskit recovery implementation
    correct all samples

    :param samples: original sample dict
    :param hamiltonian: hamiltonian
    :param n_electrons: number of electrons
    :param multiplicity: multiplicity
    :param n_iter: number of iterations
    :param max_configurations: maximum number of configurations to diagonalize
    :param regularization_factor: regularization factor
    :return: samples dict
    """

    delta = multiplicity - 1
    alpha_electrons = (n_electrons + delta)//2
    beta_electrons = (n_electrons - delta)//2

    orbital_conf_good, orbital_conf_bad = filter_configurations_by_particles(samples, n_electrons, multiplicity)

    full_samples_original = generate_full_samples(orbital_conf_good['alpha'], orbital_conf_good['beta'])
    log_message('# original total unique conf: {}'.format(len(full_samples_original)), log_level=1)

    def set_bit(bitstring, position, bit):
        return bitstring[:position] + bit + bitstring[position + 1:]

    new_conf_dict = None
    full_samples = full_samples_original.copy()
    for i_iter in range(n_iter):
        sampled_configurations = get_subspace_configurations(full_samples, max_configurations,
                                                             add_hf_configuration=True)

        results = get_selected_ci_energy_dice(sampled_configurations, hamiltonian, compute_density_matrix=True)[1]
        prob_vec = np.diag(results['1rdm'])/2
        # prob_vec = np.random.random(len(prob_vec))

        # prob_vec = [1, 1, 1, 0, 0, 0]
        log_message('SCI orbital occupancy: {}'.format(prob_vec), log_level=1)

        if orbital_order is not None:
            prob_vec = prob_vec[orbital_order]

        prob_vec_bistring = prob_vec[::-1] # set in bistring order

        def fix_configurations(orbital_conf, n_particles):

            new_conf_dict = defaultdict(int)

            for conf, c in orbital_conf.items():
                diff = n_particles - conf.count("1")
                prob_diff = get_prob_diff(conf, prob_vec_bistring)
                prob_diff = regularization(prob_diff, factor=regularization_factor)

                new_conf = str(conf)
                if diff > 0:
                    indices_occupied = get_indices(new_conf, 0)
                    p_choice = prob_diff[indices_occupied]
                    if np.sum(p_choice) == 0:
                        # set uniform distribution
                        p_choice = np.ones(len(p_choice))

                    p_choice = p_choice/np.sum(p_choice)

                    try:
                        indices_to_flip = np.random.choice(indices_occupied, size=abs(diff), replace=False, p=p_choice)
                    except ValueError:
                        continue

                    for choice in indices_to_flip:
                        new_conf = set_bit(new_conf, choice, "1")

                else:
                    indices_occupied = get_indices(new_conf, 1)
                    p_choice = prob_diff[indices_occupied]

                    if np.sum(p_choice) == 0:
                        # set uniform distribution
                        p_choice = np.ones(len(p_choice))

                    p_choice = p_choice/np.sum(p_choice)
                    try:
                        indices_to_flip = np.random.choice(indices_occupied, size=abs(diff), replace=False, p=p_choice)
                    except ValueError:
                        continue

                    for choice in indices_to_flip:
                        new_conf = set_bit(new_conf, choice, "0")

                if new_conf.count("1") == n_particles:
                    new_conf_dict[new_conf] += c
                else:
                    print('cannot fix configuration {}'.format(new_conf))

            return new_conf_dict

        new_conf_dict = {'alpha': fix_configurations(orbital_conf_bad['alpha'], alpha_electrons),
                         'beta': fix_configurations(orbital_conf_bad['beta'], beta_electrons)}

        # log_message('# iter {} recovery half conf: {}'.format(i_iter, len(new_conf_list)), log_level=1)

        recovered_full_samples = generate_full_samples(new_conf_dict['alpha'], new_conf_dict['beta'])

        log_message('# iter {} recovery conf: {}'.format(i_iter, len(recovered_full_samples)), log_level=1)

        # add recovered samples to full_samples
        # full_samples = defaultdict(int)
        full_samples = full_samples_original.copy()
        for key, value in recovered_full_samples.items():
            full_samples[key] += value

        log_message('# iter {} total unique conf: {}'.format(i_iter, len(full_samples)), log_level=1)

    # counts analysis
    total = sum(samples.values())
    good_conf = sum(orbital_conf_good["alpha"].values()) + sum(orbital_conf_good["beta"].values())
    # bad_conf = sum(orbital_conf_bad["alpha"].values()) + sum(orbital_conf_bad["beta"].values())
    fixed_conf = sum(new_conf_dict["alpha"].values()) + sum(new_conf_dict["beta"].values()) \
        if new_conf_dict is not None else 0

    discarded_conf = total - good_conf - fixed_conf

    log_message('configurations: Good {:.2f}% Fixed {:.2f}% Discarded {:.2f}%'.format(
        good_conf / total * 100, fixed_conf / total * 100, discarded_conf / total * 100),
        log_level=1)

    return full_samples


def configuration_recovery_2rdm(samples,
                                hamiltonian,
                                n_electrons,
                                multiplicity=1,
                                n_max_diff=4,
                                n_iter=1,
                                max_configurations=None,
                                regularization_factor=0.7):

    """
    configuration recovery implementation based on 2-rdm.
    Only correct most obvious configurations according to n_max_diff factor

    :param samples: original sample dict
    :param hamiltonian: hamiltonian
    :param n_electrons: number of electrons
    :param multiplicity: multiplicity
    :param n_max_diff: maximum number of electrons difference to correct
    :param n_iter: number of iterations
    :param max_configurations: maximum number of configurations to diagonalize
    :param regularization_factor: regularization factor
    :return: samples dict
    """

    delta = multiplicity - 1
    alpha_electrons = (n_electrons + delta)//2
    beta_electrons = (n_electrons - delta)//2

    orbital_conf_good, orbital_conf_bad = filter_configurations_by_particles(samples, n_electrons, multiplicity)

    full_samples_original = generate_full_samples(orbital_conf_good['alpha'], orbital_conf_good['beta'])

    log_message('# original total unique conf: {}'.format(len(full_samples_original)), log_level=1)

    def set_bit(bitstring, position, bit):
        return bitstring[:position] + bit + bitstring[position + 1:]

    new_conf_dict = None
    full_samples = full_samples_original.copy()
    for i_iter in range(n_iter):
        sampled_configurations = get_subspace_configurations(full_samples, max_configurations,
                                                             add_hf_configuration=True)

        results = get_selected_ci_energy_dice(sampled_configurations, hamiltonian, compute_density_matrix=True)[1]

        rdm1 = results['1rdm']
        rdm2 = results['2rdm']

        def get_prob_vector(bistring):

            bistring = bistring[::-1]
            prob_vec = []
            n_bits = len(bistring)
            for k in range(n_bits):

                prod = 1
                for i in range(n_bits):
                    if bistring[i] == '0':
                        continue

                    prod *= rdm2[k, k, i, i]/(rdm1[i, i] * rdm1[k, k])

                score = rdm1[k, k] * prod
                prob_vec.append(score)

            prob_vec = np.array(prob_vec)
            # prob_vec = np.random.random(n_bits)

            #print(prob_vec)
            return prob_vec

        # log_message('SCI orbital occupancy: {}'.format(prob_vec), log_level=1)

        n_orbitals = len(rdm1)

        def fix_configurations(orbital_conf, n_particles):
            new_conf_dict = defaultdict(int)

            for conf, c in orbital_conf.items():

                prob_vec_bistring = get_prob_vector(conf)

                prob_diff = get_prob_diff(conf, prob_vec_bistring)
                prob_diff = regularization(prob_diff, factor=regularization_factor)

                if np.sum(prob_diff) == 0:
                    continue

                new_conf = str(conf)

                # avoid issues with zero values
                n_iter = np.min([n_max_diff, np.count_nonzero(prob_diff)])
                for _ in range(n_iter):

                    if new_conf.count("1") == n_particles:
                        new_conf_dict[new_conf] += c
                        break

                    prob_diff = prob_diff / np.sum(prob_diff)  # normalize

                    choice = np.random.choice(list(range(n_orbitals)), p=prob_diff)
                    if conf[choice] == "0":
                        new_conf = set_bit(new_conf, choice, "1")
                        prob_diff[choice] = 0

                        if new_conf.count("1") == n_particles:
                            new_conf_dict[new_conf] += c
                            break
                    else:
                        new_conf = set_bit(new_conf, choice, "0")
                        prob_diff[choice] = 0

                        if new_conf.count("1") == n_particles:
                            new_conf_dict[new_conf] += c
                            break
            return new_conf_dict

        new_conf_dict = {'alpha': fix_configurations(orbital_conf_bad['alpha'], alpha_electrons),
                         'beta': fix_configurations(orbital_conf_bad['beta'], beta_electrons)}

        # log_message('# iter {} recovery half conf: {}'.format(i_iter, len(new_conf_list)), log_level=1)

        recovered_full_samples = generate_full_samples(new_conf_dict['alpha'], new_conf_dict['beta'])

        log_message('# iter {} recovery conf: {}'.format(i_iter, len(recovered_full_samples)), log_level=1)

        # add recovered samples to full_samples
        full_samples = full_samples_original.copy()
        for key, value in recovered_full_samples.items():
            full_samples[key] += value

        log_message('# iter {} total unique conf: {}'.format(i_iter, len(full_samples)), log_level=1)

    # counts analysis
    total = sum(samples.values())
    good_conf = sum(orbital_conf_good["alpha"].values()) + sum(orbital_conf_good["beta"].values())
    # bad_conf = sum(orbital_conf_bad["alpha"].values()) + sum(orbital_conf_bad["beta"].values())
    fixed_conf = sum(new_conf_dict["alpha"].values()) + sum(new_conf_dict["beta"].values()) \
        if new_conf_dict is not None else 0

    discarded_conf = total - good_conf - fixed_conf

    log_message('configurations: Good {:.2f}% Fixed {:.2f}% Discarded {:.2f}%'.format(
        good_conf / total * 100, fixed_conf / total * 100, discarded_conf / total * 100),
        log_level=1)

    return full_samples


def add_noise(counts_dict, probability=0.1, rng=None):
    """
    add noise to counts_dict

    :param counts_dict: samples dictionary
    :param probability: flip probability
    :param rng: random seed number
    :return: noise dictionary
    """

    if rng is None:
        rng = np.random.default_rng()

    noisy_counts = defaultdict(int)

    for bitstring, counts in counts_dict.items():

        bits = np.fromiter(bitstring, dtype=np.uint8)
        flips = rng.random((counts, len(bits))) < probability
        noisy = np.logical_xor(bits, flips).astype(np.uint8)

        for row in noisy:
            noisy_counts["".join(row.astype(str))] += 1

    return dict(noisy_counts)


def filter_configurations_by_particles(samples, n_electrons, multiplicity=1):
    delta = multiplicity - 1
    alpha_electrons = (n_electrons + delta)//2
    beta_electrons = (n_electrons - delta)//2

    orbital_conf_good = {'alpha': defaultdict(int), 'beta': defaultdict(int)}
    orbital_conf_bad = {'alpha': defaultdict(int), 'beta': defaultdict(int)}

    for bistring, count in samples.items():

        alpha = bistring[1::2]
        beta = bistring[::2]

        if alpha.count("1") == alpha_electrons:
            orbital_conf_good['alpha'][alpha] += count / 2
        else:
            orbital_conf_bad['alpha'][alpha] += count / 2

        if beta.count("1") == beta_electrons:
            orbital_conf_good['beta'][beta] += count / 2
        else:
            orbital_conf_bad['beta'][beta] += count / 2

    return orbital_conf_good, orbital_conf_bad


if __name__ == '__main__':

    with open('/Users/abel/PycharmProjects/VQEmulti/examples/configurations.dat', 'r') as f:
        raw_data = f.read().split('\n')

    configurations_bit = {}
    configurations = []
    for line in raw_data:#[:5]:
        conf, count = line.split()
        configurations_bit[conf] = int(count)
        configurations.append([int(c) for c in conf][::-1])


    #configuration_recovery(configurations, 10)

    a = configuration_recovery(configurations, None, 10)
    print(a)
