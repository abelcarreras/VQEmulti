from openfermion.utils import count_qubits
from openfermion.ops.representations import InteractionOperator
from openfermion.transforms import jordan_wigner, bravyi_kitaev, parity_code, binary_code_transform
from openfermion.transforms import reorder, get_interaction_operator, get_fermion_operator
from openfermion import get_sparse_operator as get_sparse_operator_openfermion
from openfermion import FermionOperator, QubitOperator, normal_ordered
from openfermion.chem import molecular_data
from vqemulti.preferences import Configuration
from subprocess import Popen, PIPE, STDOUT
import os, pathlib, warnings
import openfermion
import numpy as np
import scipy
import sys

from vqemulti.utils.reorder import *
_fcidump_cache = {}


def string_to_matrix(pauli_string):
    """
    Converts a Pauli string to its matrix form

    :param pauli_string: the Pauli string (e.g. 'IXYIZ')
    :return: the corresponding matrix, in the computational basis
    """

    # Define necessary Pauli operators (two-dimensional) as matrices
    pauli_x = np.array([[0, 1],
                       [1, 0]],
                      dtype=complex)
    pauli_z = np.array([[1, 0],
                       [0, -1]],
                      dtype=complex)
    pauli_y = np.array([[0, -1j],
                       [1j, 0]],
                      dtype=complex)

    matrix = np.array([1])

    # Iteratively construct the matrix, going through each single qubit Pauli term
    for pauli in pauli_string:
        if pauli == "I":
            matrix = np.kron(matrix, np.identity(2))
        elif pauli == "X":
            matrix = np.kron(matrix, pauli_x)
        elif pauli == "Y":
            matrix = np.kron(matrix, pauli_y)
        elif pauli == "Z":
            matrix = np.kron(matrix, pauli_z)

    return matrix


def ansatz_to_matrix(ansatz, n_qubits):
    """
    generate a matrix representation of the operator that corresponds to ansatz

    :param ansatz: list of operators
    :param n_qubits: number of quibits
    :return: the matrix
    """

    identity = scipy.sparse.identity(2, format='csc', dtype=complex)
    matrix = identity

    for _ in range(n_qubits - 1):
        matrix = scipy.sparse.kron(identity, matrix, 'csc')

    for operator in ansatz:
        # Get corresponding the operator matrix (exponent)
        operator_matrix = get_sparse_operator(operator, n_qubits)

        # Add unitary operator to matrix as exp(operator_matrix)
        matrix = scipy.sparse.linalg.expm(operator_matrix) * matrix

    return matrix


def operator_to_matrix_list(generators_list, n_qubits):
    """
    generate a list of matrix representations of the exponential of operators from the generators_list


    :param generators_list: list of operators
    :param n_qubits: number of quibits
    :return: list of matrix representations
    """

    matrix_list = []
    for operator in generators_list:
        # Get corresponding the operator matrix
        operator_matrix = get_sparse_operator(operator, n_qubits)

        # Add unitary operator to matrix as exp(operator_matrix)
        matrix_list.append(scipy.sparse.linalg.expm(operator_matrix))

    return matrix_list


def should_include_in_parity(qubit_idx, fermion_idx):
    """
    Determine if fermion_idx should be included in the parity calculation for qubit_idx.
    This implements the Fenwick tree structure for BK transformation.
    """
    # Convert to 1-indexed for easier bit manipulation
    i = qubit_idx + 1
    j = fermion_idx + 1

    # Check if j is in the "update set" of i in Fenwick tree
    # This happens when j is in the subtree rooted at i

    # First check: j must be <= i
    if j > i:
        return False

    # Get the binary representations
    # For BK transformation, we need to check if j is in the Fenwick update set of i

    # Find the rightmost set bit of i (this determines the range)
    rightmost_bit = i & (-i)  # LSB operation

    # j is included if it's in the range [i - rightmost_bit + 1, i]
    return (i - rightmost_bit + 1) <= j <= i


def fock_to_bk(fock_vector):
    """
    Convert Fock state vector to Bravyi-Kitaev encoded vector.

    The BK transformation uses a Fenwick tree structure where:
    - Some qubits store occupation numbers directly
    - Others store parities of specific subsets determined by binary tree structure

    :param fock_vector: List of occupation numbers (0 or 1)
    :return: List representing BK encoded state
    """
    n = len(fock_vector)
    bk_vector = [0] * n

    for i in range(n):
        # Calculate the parity for qubit i
        parity = 0

        # Get the set of fermionic modes that contribute to qubit i
        # This follows the Fenwick tree structure
        for j in range(n):
            if should_include_in_parity(i, j):
                parity ^= fock_vector[j]

        bk_vector[i] = parity

    return bk_vector




def bk_to_fock(bk_vector):
    """
    Convert Bravyi-Kitaev encoded vector back to Fock state vector.

    This is the inverse of the BK transformation. We reconstruct the original
    occupation numbers by using the Fenwick tree structure in reverse.

    :param bk_vector: List representing BK encoded state
    :return: List of occupation numbers (0 or 1) in Fock basis
    """
    n = len(bk_vector)
    fock_vector = [0] * n

    # Process from left to right (lowest to highest index)
    for i in range(n):
        # To find fock_vector[i], we need to determine what value
        # would produce the observed bk_vector[i] given the current
        # partial fock_vector

        # Calculate what the parity should be at position i
        # based on the already determined fock values
        current_parity = 0

        # Calculate parity from fermionic modes that contribute to qubit i
        # but exclude the current mode i itself
        for j in range(i):  # Only consider already processed modes
            if should_include_in_parity(i, j):
                current_parity ^= fock_vector[j]

        # The occupation at position i is determined by:
        # bk_vector[i] = current_parity XOR fock_vector[i]
        # Therefore: fock_vector[i] = bk_vector[i] XOR current_parity
        fock_vector[i] = bk_vector[i] ^ current_parity

    return fock_vector


def fock_to_parity(fock_vector):
    parity_vector = []
    for i, occ in enumerate(fock_vector):
        parity_vector.append(int(np.mod(np.sum(fock_vector[:i + 1]), 2)))

    return parity_vector


def parity_to_fock(parity_vector):
    parity_vector = np.array(parity_vector, dtype=int)
    fock_vector = np.zeros_like(parity_vector)

    fock_vector[0] = parity_vector[0]
    fock_vector[1:] = np.bitwise_xor(parity_vector[1:], parity_vector[:-1])

    return fock_vector.tolist()


def get_sparse_ket_from_fock(fock_vector):
    """
    Transforms a state represented in Fock space to sparse vector.

    :param fock_vector: a list representing the Fock vector
    :return: the corresponding sparse vector
    """

    state_vector = [1]

    # Iterate through the ket, calculating the tensor product of the qubit states
    for i in fock_vector:
        qubit_vector = [not i, i]
        state_vector = np.kron(state_vector, qubit_vector)

    return scipy.sparse.csc_matrix(state_vector, dtype=complex).transpose()


def get_hf_reference_in_fock_space(n_electrons, qubit_number, multiplicity=1, frozen_core=0):
    """
    Get the Hartree Fock reference in Fock space vector
    The order is: [orbital_1-alpha, orbital_1-beta, orbital_2-alpha, orbital_2-beta, orbital_3-alpha.. ]

    :param n_electrons: number of electrons
    :param qubit_number: the number of qubits necessary to represent the molecule
    :param multiplicity: multiplicity of the electrons
    :param frozen_core: number of orbitals that are frozen and not explicitly defined in Fock space
    :param mapping: mapping of fermions to qubits (jw: Jordan-Wigner, bk: Bravyi-Kitaev)
    :return: the vector in the Fock space
    """

    delta = multiplicity - 1
    alpha_electrons = (n_electrons + delta)//2
    beta_electrons = (n_electrons - delta)//2

    # This considers occupied the lower energy orbitals
    hf_reference = np.zeros(qubit_number, dtype=int)

    # alpha
    for i in range(alpha_electrons - frozen_core * 2):
        hf_reference[2*i] = 1
    # beta
    for i in range(beta_electrons - frozen_core * 2):
        hf_reference[2*i+1] = 1


    if Configuration().mapping == 'bk':
        hf_reference = fock_to_bk(hf_reference)
    if Configuration().mapping == 'pc':
        hf_reference = fock_to_parity(hf_reference)

    hf_reference = np.array(hf_reference)
    return hf_reference.tolist()


def get_fock_space_vector(vector):
    """
    get vector in Fock space from mapped vector

    :param vector: mapped vector
    :return: vector in Fock space
    """

    if Configuration().mapping == 'bk':
        vector = bk_to_fock(vector)
    if Configuration().mapping == 'pc':
        vector = parity_to_fock(vector)

    return list(vector)


def find_sub_strings(mainString, hamiltonian, checked=()):
    """
    Finds and groups all the strings in a Hamiltonian that only differ from
    mainString by identity operators.

    :param mainString: a Pauli string (e.g. "XZ)
    :param hamiltonian: a Hamiltonian (with Pauli strings as keys and their coefficients as values)
    :param checked: a list of the strings in the Hamiltonian that have already been inserted in another group
    :return: groupedOperators (dict): a dictionary whose keys are boolean strings
             representing substrings of the mainString (e.g. if mainString = "XZ",
             "IZ" would be represented as "01"). It includes all the strings in the
             hamiltonian that can be written in this form (because they only differ
             from mainString by identities), except for those that were in checked
             (because they are already part of another group of strings).
             checked (list):  the same list passed as an argument, with extra values
             (the strings that were grouped in this function call).
    """
    grouped_operators = {}

    # Go through the keys in the dictionary representing the Hamiltonian that
    # haven't been grouped yet, and find those that only differ from mainString
    # by identities
    for pauliString in hamiltonian:

        if pauliString not in checked:
            # The string hasn't been grouped yet

            if all((op1 == op2 or op2 == "I") for op1, op2 in zip(mainString, pauliString)):
                # The string only differs from mainString by identities

                # Represent the string as a substring of the main one
                booleanString = "".join([str(int(op1 == op2)) for op1, op2 in \
                                         zip(mainString, pauliString)])

                # Add the boolean string representing this string as a key to
                # the dictionary of grouped operators, and associate its
                # coefficient as its value
                grouped_operators[booleanString] = hamiltonian[pauliString]

                # Mark the string as grouped, so that it's not added to any
                # other group
                checked.append(pauliString)

    return (grouped_operators, checked)


def group_hamiltonian(hamiltonian):
    """
    Organizes a Hamiltonian into Abelian commutative groups where strings only differ from
    identities, so that the expectation values of all the strings in each
    group can be calculated from the same measurement array.

    :param hamiltonian: a dictionary representing a Hamiltonian, with Pauli strings as keys and their coefficients as values
    :return: grouped_hamiltonian (dict): a dictionary of subhamiltonians, each of
             which includes Pauli strings that only differ from each other by
             identities.
             The keys of grouped_hamiltonian are the main strings of each group: the
             ones with least identity terms. The value associated to a main string is
             a dictionary, whose keys are boolean strings representing substrings of
             the respective main string (with 1 where the Pauli is the same, and 0
             where it's identity instead). The values are their coefficients
    """
    grouped_hamiltonian = {}
    checked = []

    # Go through the hamiltonian, starting by the terms that have less
    # identity operators
    for main_string in sorted(hamiltonian, key=lambda pauliString: pauliString.count("I")):

        # Call findSubStrings to find all the strings in the dictionary that
        # only differ from main_string by identities, and organize them as a
        # dictionary (grouped_operators)
        grouped_operators, checked = find_sub_strings(main_string, hamiltonian, checked)

        # Use the dictionary as a value for the main_string key in the
        # grouped_hamiltonian dictionary
        if len(grouped_operators) > 0:
            grouped_hamiltonian[main_string] = grouped_operators

        # If all the strings have been grouped, exit the for cycle
        if len(checked) == len(hamiltonian.keys()):
            break

    return grouped_hamiltonian


def convert_hamiltonian(qubit_hamiltonian):
    """
    Separates a qubit Hamiltonian in dictionary entries, so that it's a suitable
    argument for functions such as measure_expectation_estimation.

    :param qubit_hamiltonian: hamiltonian in qubits
    :return: formatted hamiltonian
    """

    formatted_hamiltonian = {}
    qubit_number = count_qubits(qubit_hamiltonian)

    # Iterate through the terms in the Hamiltonian
    for term in qubit_hamiltonian.get_operators():

        operators = []
        coefficient = list(term.terms.values())[0]
        pauli_string = list(term.terms.keys())[0]
        previous_qubit = -1

        for (qubit, operator) in pauli_string:

            # If there are qubits in which no operations are performed, add identities
            # as necessary, to make sure that the length of the string will match the
            # number of qubits
            identities = (qubit - previous_qubit - 1)

            if identities > 0:
                operators.append('I' * identities)

            operators.append(operator)
            previous_qubit = qubit

        # Add final identity operators if the string still doesn't have the
        # correct length (because no operations are performed in the last qubits)
        operators.append('I' * (qubit_number - previous_qubit - 1))

        formatted_hamiltonian["".join(operators)] = coefficient

    return formatted_hamiltonian


def generate_reduced_hamiltonian(hamiltonian, n_orbitals, frozen_core=0):
    """
    get truncated hamiltonian given a number of orbitals

    :param hamiltonian: hamiltonian in fermionic operators
    :param n_orbitals: number of orbitals to keep
    :param frozen_core: number of orbitals to freeze
    :return: truncated hamiltonian in fermionic operators
    """
    frozen_spin_orbitals = frozen_core * 2
    n_spin_orbitals = n_orbitals * 2

    print('n_orbitals: ', n_orbitals)
    print('n_spin_orbitals: ', n_spin_orbitals)

    reduced_one = hamiltonian.one_body_tensor[frozen_spin_orbitals: n_spin_orbitals,
                                              frozen_spin_orbitals: n_spin_orbitals]
    reduced_two = hamiltonian.two_body_tensor[frozen_spin_orbitals: n_spin_orbitals,
                                              frozen_spin_orbitals: n_spin_orbitals,
                                              frozen_spin_orbitals: n_spin_orbitals,
                                              frozen_spin_orbitals: n_spin_orbitals]

    energy_inactive = 0
    if frozen_core > 0:
        # compute the core energy
        for j in range(frozen_spin_orbitals):
            energy_inactive += hamiltonian.one_body_tensor[j, j]

        for j in range(frozen_spin_orbitals):
            for i in range(frozen_spin_orbitals):
               energy_inactive += hamiltonian.two_body_tensor[j, i, i, j] - hamiltonian.two_body_tensor[j, j, i, i]

        # print('inactive Ham', energy_inactive)

        # construct effective hamiltonian
        def core_effective(p, q):

            effective_energy = 0
            pp = p + frozen_spin_orbitals
            qq = q + frozen_spin_orbitals

            for i in range(frozen_spin_orbitals):
                effective_energy += hamiltonian.two_body_tensor[i, qq, pp, i] - hamiltonian.two_body_tensor[i, i, pp, qq]
            return effective_energy*2

        for i in range(n_spin_orbitals - frozen_spin_orbitals):
            for j in range(n_spin_orbitals - frozen_spin_orbitals):
                reduced_one[i, j] += core_effective(i, j)

    return InteractionOperator(hamiltonian.constant + energy_inactive, reduced_one, reduced_two)


def get_uccsd_operators(n_electrons, n_orbitals, frozen_core=0):
    """
    get all UCCSD operators with coefficients as ones

    :param n_electrons: number of electrons
    :param n_orbitals: number of orbitals
    :param frozen_core: number of orbitals to freeze
    :return: UCCSD operators in fermion representation
    """
    warnings.warn('To be deprecated. Use pool singlet_sd')

    n_occupied = int(np.ceil(n_electrons / 2)) - frozen_core
    n_virtual = n_orbitals - n_occupied - frozen_core

    # print('UCCSD info: ', n_occupied, n_virtual)

    singles = []
    doubles_1 = []
    doubles_2 = []
    import itertools
    for p, q in itertools.product(range(n_virtual), range(n_occupied)):
        singles.append(1)
        doubles_1.append(1)
    for (p, q), (r, s) in itertools.combinations(
            itertools.product(range(n_virtual), range(n_occupied)), 2):
        doubles_2.append(1)

    packed_amplitudes = singles + doubles_1 + doubles_2

    return -openfermion.uccsd_singlet_generator(packed_amplitudes,
                                               (n_occupied + n_virtual) * 2,
                                               n_occupied * 2)


def get_hf_energy_core(mol_h2, n_core_orb=0):
    from pyscf import ao2mo

    nuclear = mol_h2.nuclear_repulsion
    hf_orb = mol_h2.n_electrons//2
    print('hf_orb: ', hf_orb)

    rhf_h2 = mol_h2._pyscf_data['scf']
    mol_h2 = mol_h2._pyscf_data['mol']

    #rhf_h2 = mol_h2.RHF()
    #e_rhf_h2 = rhf_h2.kernel()

    Fao = rhf_h2.get_fock()
    Fmo = rhf_h2.mo_coeff.T @ Fao @ rhf_h2.mo_coeff

    print('Fock matrix (MO)')
    print(Fmo)

    Jao = rhf_h2.get_j()
    Jmo = rhf_h2.mo_coeff.T @ Jao @ rhf_h2.mo_coeff
    print('J matrix (MO)')
    print(Jmo)
    #print(Jao)

    Kao = rhf_h2.get_k()
    Kmo = rhf_h2.mo_coeff.T @ Kao @ rhf_h2.mo_coeff
    print('K matrix (MO)')
    print(Kmo)
    # print(Kao)

    print('Overlap')
    eri = mol_h2.intor('int1e_ovlp', aosym='s1')
    print(eri)

    print('Bi-electronic (MO)')
    eri = mol_h2.intor('int2e', aosym='s1')
    eri_mo = ao2mo.kernel(eri, rhf_h2.mo_coeff, aosym='s1')
    print(eri_mo)

    print('Mono-electronic (MO)')
    eri = mol_h2.intor('int1e_nuc', aosym='s1') + \
          mol_h2.intor('int1e_kin', aosym='s1')
    h_mo = rhf_h2.mo_coeff.T @ eri @ rhf_h2.mo_coeff
    print(h_mo)

    d_mo = np.zeros_like(h_mo)
    for i in range(n_core_orb):
        d_mo[i, i] = 2.0
    print('Density matrix (mo)')
    print(d_mo)

    h_energy = np.sum(d_mo * h_mo)
    coulomb_energy = np.sum(d_mo * Jmo / 2)
    exchange_energy = -0.5 * np.sum(d_mo * Kmo / 2)

    print('Computed Properties\n')
    print('1e energy:', h_energy)
    print('Total Coulomb:', coulomb_energy)
    print('HF Exchange:', exchange_energy)
    print('HF Total Electronic: {:12.8f}'.format(h_energy + coulomb_energy + exchange_energy))
    print('HF Total:', h_energy + coulomb_energy + exchange_energy + nuclear)
    print('--------------------')

    energy = 0
    for i in range(n_core_orb):
        energy += 2*h_mo[i, i]

    def F_effect(p, q):
        tot_j = 0
        for i in range(n_core_orb):
            tot_j += 2*eri_mo[i, i, p, q] - eri_mo[i, q, p, i]

        return tot_j

    for i in range(n_core_orb):
        # energy += Jmo[i, i] - 0.5*Kmo[i, i]
        energy += F_effect(i, i)

    print('HF Test  Electronic (base): {:12.8f}'.format(energy))

    def F_effect_2(p, q):
        tot_j = 0
        for i in range(n_core_orb, hf_orb):
            tot_j += 2*eri_mo[i, i, p, q] - eri_mo[i, q, p, i]

        return tot_j
    for i in range(n_core_orb):
        # energy += Jmo[i, i] - 0.5*Kmo[i, i]
        energy += F_effect_2(i, i)

    print('HF Test  Electronic (effective): {:12.8f}'.format(energy))


def get_norm_operator(operator):

    coeff = 0
    for t in operator.terms:
        coeff_t = operator.terms[t]
        coeff += np.conj(coeff_t) * coeff_t

    return np.sqrt(coeff)


def normalize_operator(operator, phase_sign=False):
    """
    normalize an operator

    :param operator:
    :param phase_sign:
    :return: the normalized operator
    """

    coeff = 0
    sum_coeff = 0
    for t in operator.terms:
        coeff_t = operator.terms[t]
        coeff += np.conj(coeff_t) * coeff_t
        sum_coeff += coeff_t

    if phase_sign:
        sign = np.sign(sum_coeff).imag
    else:
        sign = 1

    if operator.many_body_order() > 0:
        return operator / np.sqrt(coeff)*sign

    raise Exception('Cannot normalize 0 operator')


def fermion_to_qubit(operator):
    """
    transform fermions to qubits.
    QubitOperators are ignored and returned as is

    :param operator: FermionOperator or InteractionOperator
    :return: QubitOperator
    """
    if isinstance(operator, QubitOperator):
        # warnings.warn('Already Qubit operator. Returning as is')
        return operator

    if Configuration().mapping == 'jw':
        return jordan_wigner(operator)
    elif Configuration().mapping == 'bk':
        return bravyi_kitaev(operator)
    elif Configuration().mapping == 'pc':
        if isinstance(operator, InteractionOperator):
            operator = get_fermion_operator(operator)

        # hack to solve type bug in openfermion
        import sympy
        import openfermion.ops.operators.symbolic_operator as so
        so.COEFFICIENT_TYPES = (int, float, complex, np.int64, sympy.Expr)

        return binary_code_transform(operator, parity_code(count_qubits(operator)))

    raise Exception('{} mapping not implemented'.format(Configuration().mapping))


def sort_tuples(tuples):
    """
    auxilar function to order a list of tuples of 2 items along the first index.
    To be used in sorting fermion operators

    :param tuples: list of tuples. Ex. ((3, 1), (4, 1), (2, 0), (1, 0))
    :return: ordered tuples
    """
    tuples = list(tuples)
    count = 1

    for index in range(len(tuples)):
        idx = np.argmax(np.array(tuples).T[0][index:])

        if index != idx + index:
            tuples[index], tuples[idx + index] = tuples[idx + index], tuples[index]
            count *= -1

    return tuple(tuples), count


def proper_order(ansatz):
    """
    reorder fermions to proper order (from higher to lower orbital)

    :param ansatz: Fermion operators
    :return: ordered Fermion operators
    """

    total = FermionOperator()
    for term in ansatz:
        for i, v in term.terms.items():
            t, c = sort_tuples(i)
            total += c*v*openfermion.FermionOperator(t)

    return normal_ordered(total)


def cache_operator(func):
    cache_dict = {}

    def wrapper_cache(*args, **kwargs):

        operator = args[0]
        if isinstance(operator, openfermion.InteractionOperator):
            operator = openfermion.get_fermion_operator(operator)

        hash_key = frozenset(operator.terms.items())
        if len(args) > 1:
            hash_key = (hash_key, args[1])

        if len(kwargs) > 1:
            hash_key = (hash_key, frozenset(kwargs.items()))

        #if hash_key in cache_dict:
        #    return cache_dict[hash_key]

        cache_dict[hash_key] = func(*args, **kwargs)
        return cache_dict[hash_key]

    return wrapper_cache


@cache_operator
def get_sparse_operator(operator, n_qubits=None, trunc=None, hbar=1.):
    r"""
    wrapper over openfermion's get_sparse_operator for convenience

    :param operator: Currently supported operators include: FermionOperator,
                     QubitOperator, DiagonalCoulombHamiltonian, PolynomialTensor, BosonOperator, QuadOperator.
    :param n_qubits: Number qubits in the system Hilbert space. Applicable only to fermionic systems.
    :param trunc: The size at which the Fock space should be truncated. Applicable only to bosonic systems.
    :param hbar: the value of hbar to use in the definition of the canonical commutation
                  relation [q_i, p_j] = \delta_{ij} i hbar. Applicable only to the QuadOperator.

    :return: scipy sparse operator
    """
    if n_qubits is None:
        n_qubits = count_qubits(operator)
        warnings.warn('n_qubits not specified. Using {}'.format(n_qubits))

    if Configuration().mapping == 'bk':
        if isinstance(operator, (openfermion.FermionOperator, openfermion.InteractionOperator)):
            operator = bravyi_kitaev(operator)
    if Configuration().mapping == 'pc':
        if isinstance(operator, openfermion.InteractionOperator):
            operator = get_fermion_operator(operator)
            operator = binary_code_transform(operator, parity_code(count_qubits(operator)))
        if isinstance(operator, openfermion.FermionOperator):
            operator = binary_code_transform(operator, parity_code(count_qubits(operator)))

    if isinstance(operator, openfermion.InteractionOperator):
        operator = get_fermion_operator(operator)

    return get_sparse_operator_openfermion(operator, n_qubits, trunc, hbar)


def get_string_from_fermionic_operator(operator):
    """
    return a string representation of a fermionic unitary operator

    :param operator: operator
    :return: string
    """
    operator_string = ''
    total_spins_string = ''
    for term, coefficient in operator.terms.items():

        spins_term = ''
        operator_string = '('
        for ti in term:
            operator_string += str(int(ti[0] / 2))
            if ti[1] == 0:
                operator_string += "  "
            elif ti[1] == 1:
                operator_string += "' "

            spins_term += str(ti[0] % 2)

        operator_string += ')'
        if np.linalg.norm(coefficient) > 0:
            total_spins_string += spins_term + ' '
        else:
            total_spins_string += '[' + spins_term + '] '

    return ' {:>18} : {}'.format(operator_string, total_spins_string)


def store_hamiltonian(hamiltonian, file='hamiltonian.npz'):
    """
    store the hamiltonian in a file

    :param hamiltonian: Hamiltonian as InteractionOperator object
    :param file: filename
    :return:
    """

    one_body = hamiltonian.one_body_tensor
    two_body = hamiltonian.two_body_tensor
    constant = hamiltonian.constant

    np.savez(file, one_body, two_body, constant)


def load_hamiltonian(file='hamiltonian.npz'):
    """
    load Hamiltonian from a file

    :param file: filename
    :return: Hamiltonian as InteractionOperator object
    """

    npzfile = np.load(file)

    one_body = npzfile['arr_0']
    two_body = npzfile['arr_1']
    constant = float(npzfile['arr_2'])

    return InteractionOperator(constant, one_body, two_body)


def store_wave_function(coefficients, ansatz, filename='wf.yml'):
    """
    store the hamiltonian in a file

    :param coefficients: list of coefficients
    :param ansatz: list of operators
    :param filename: filename
    :return:
    """

    import yaml

    total_terms = []
    for op in ansatz:
        total_terms.append(op.terms)

    total_terms.append(list(coefficients))

    with open(filename, 'w') as f:
        yaml.dump(total_terms, f)


def load_wave_function(filename='wf.yml', qubit_op=False):
    """
    load wave function from file

    :param filename: file name
    :param qubit_op: True if loading QubitOperators, False if loading FermionOperators
    :return: coefficients, ansatz(list of operators)
    """

    import yaml
    from vqemulti.pool.tools import OperatorList

    op_list = []
    with open(filename, 'r') as f:

        dump = yaml.load(f, yaml.Loader)
        coefficients = dump[-1]
        op_data = dump[:-1]

        for op_dict in op_data:
            op_single = QubitOperator() if qubit_op else FermionOperator()
            for k, v in op_dict.items():
                if qubit_op:
                    op_single += v * QubitOperator(k)
                else:
                    op_single += v * FermionOperator(k)

            op_list.append(op_single)

    return coefficients, OperatorList(op_list)




def build_interaction_matrix(hamiltonian, show_plot=False):
    n_spatial_orbitals = count_qubits(hamiltonian)//2

    # hamiltonian = get_fermion_operator(hamiltonian)
    # get Interaction hamiltonian
    if not isinstance(hamiltonian, InteractionOperator):
        hamiltonian = get_interaction_operator(hamiltonian)

    interaction_matrix = np.zeros((n_spatial_orbitals, n_spatial_orbitals))

    # For spin orbitals indexing: 2*i + spin (0=alpha,1=beta)
    for i in range(n_spatial_orbitals):
        for j in range(n_spatial_orbitals):
            # Sum over spins
            for spin_i in [0,1]:
                for spin_j in [0,1]:
                    p = 2 * i + spin_i
                    q = 2 * j + spin_j

                    # One-body terms h_{pq}
                    interaction_matrix[i,j] += abs(hamiltonian.one_body_tensor[p, q])

                    # Two-body terms h_{pqrs} - simplified summation (example)
                    for r in range(2*n_spatial_orbitals):
                        for s in range(2*n_spatial_orbitals):
                             interaction_matrix[i,j] += abs(hamiltonian.two_body_tensor[p, q, r, s])
    if show_plot:
        # plot interaction matrix
        import matplotlib.pyplot as plt
        plt.imshow(interaction_matrix, cmap='hot', interpolation='nearest')
        plt.colorbar(label='Interaction strength')
        plt.xlabel('Orbital index')
        plt.ylabel('Orbital index')
        plt.title('Interaction matrix heatmap')
        plt.show()

    return interaction_matrix


def get_clustering_order(interaction_matrix, show_plot=False):

    from scipy.spatial.distance import squareform
    from scipy.cluster.hierarchy import linkage, leaves_list, dendrogram

    d_condensed = squareform(np.max(interaction_matrix) - interaction_matrix, checks=False)

    Z = linkage(d_condensed, method='average')
    order = leaves_list(Z)

    print("Optimal clustering order:", order)

    if show_plot:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6,4))
        dendrogram(Z, labels=np.arange(len(interaction_matrix)))
        plt.title('Orbital clustering dendrogram')
        plt.xlabel('Orbital')
        plt.ylabel('Distance')
        plt.show()


def spinorbital_to_spatial_1e(h1_spin):
    n_spin = h1_spin.shape[0]
    n_orb = n_spin // 2
    h1_spatial = np.zeros((n_orb, n_orb))
    for i in range(n_orb):
        for j in range(n_orb):
            # average over spin blocks (alpha-alpha and beta-beta)
            h1_spatial[i, j] = 0.5 * (h1_spin[2*i, 2*j] + h1_spin[2*i+1, 2*j+1])
    return h1_spatial


def spinorbital_to_spatial_2e(two_body_spin, n_orb):
    """
    Convert two-electron integrals from spin-orbitals to spatial orbitals.

    Args:
        two_body_spin (np.ndarray): (2n, 2n, 2n, 2n) tensor of integrals in spin-orbital basis.
        n_orb (int): number of spatial orbitals (n).

    Returns:
        np.ndarray: (n, n, n, n) tensor of integrals in spatial orbital basis.
    """
    two_body_spatial = np.zeros((n_orb, n_orb, n_orb, n_orb))

    for i in range(n_orb):
        for j in range(n_orb):
            for k in range(n_orb):
                for l in range(n_orb):
                    # Sum over spin indices: s_p, s_q, s_r, s_s ∈ {0,1}
                    # delta(sp, sr) and delta(sq, ss) => s_p == s_r and s_q == s_s
                    val = 0.0
                    for sp in (0, 1):
                        for sq in (0, 1):
                            sr = sp
                            ss = sq
                            p = 2 * i + sp
                            q = 2 * j + sq
                            r = 2 * k + sr
                            s = 2 * l + ss
                            val += two_body_spin[p, q, r, s]
                    two_body_spatial[i, j, k, l] = val
    # Optional: divide by 2 to average over spins, depèn de la definició
    # Per la majoria dels formats FCIDUMP es fa així:
    return two_body_spatial / 2


def get_hamiltonian_from_fcidump(filename='FCIDUMP'):
    """
    read hamiltonian from a FCIDUMP file.

    :param filename: FCIDUMP filename
    :return: hamiltonian as openfermion InteractionOperator
    """

    from pyscf import ao2mo
    from pyscf.tools import fcidump

    # Load fcidump
    fci_dict = fcidump.read(filename)
    onebody_int_mo = fci_dict['H1']
    twobody_int_mo = fci_dict['H2']
    core_energy = fci_dict['ECORE']

    # Convert to full 4-index array
    twobody_int_full_mo = ao2mo.restore(1, twobody_int_mo, onebody_int_mo.shape[0])

    # The key correction: Reorder indices to match OpenFermion's expectation
    # PySCF gives (pq|rs) but OpenFermion's spinorb_from_spatial expects proper chemist ordering
    twobody_int_ordered = twobody_int_full_mo.transpose(0, 2, 3, 1)

    # Use spinorb_from_spatial
    onebody_coeffs, twobody_coeffs = molecular_data.spinorb_from_spatial(
        onebody_int_mo, twobody_int_ordered
    )

    # Apply the 1/2 factor
    twobody_coeffs = twobody_coeffs / 2

    op_ham_secq = openfermion.ops.InteractionOperator(core_energy, onebody_coeffs, twobody_coeffs)
    return op_ham_secq


def create_fcidump_file(hamiltonian, n_elec, filename='FCIDUMP', overwrite=True):
    """
    write FCIDUMP file from an openFermion Hamiltonian using pyscf tools

    :param hamiltonian: InterationOperator
    :param filename: custom file name for FCIDUMP file
    :param overwrite: overwrite existing file
    """
    import os
    global _fcidump_cache

    key = pathlib.Path(filename).absolute()
    if key in _fcidump_cache and _fcidump_cache[key] == id(hamiltonian):
        return

    if os.path.exists(filename) and not overwrite:
        return

    _fcidump_cache[key] = id(hamiltonian)

    if isinstance(hamiltonian, FermionOperator):
        create_fcidump_file_fermion(hamiltonian, n_elec, filename=filename)
        return

    from pyscf.tools import fcidump

    # 1-e integrals
    h1 = hamiltonian.one_body_tensor
    h1 = spinorbital_to_spatial_1e(h1)

    norb = h1.shape[0]

    # 2-e integrals
    inv = np.argsort((0, 2, 3, 1))
    # Hamiltonian absorbs 1/2 into the coefficients. To recover 2e integrals should be multiplied by 2
    h2 = hamiltonian.two_body_tensor.transpose(inv)*2
    h2 = spinorbital_to_spatial_2e(h2, norb)
    norb = h1.shape[0]

    # effective nuclear potential (nuc-nuc + effective core electrons)
    nuc = hamiltonian.constant

    fcidump.from_integrals(
        filename,
        h1,
        h2,
        norb,
        nelec=n_elec,  # total electrons
        ms=0,          # spin multiplicity
        # orbsym=None,
        # tol=1e-8,
        nuc=nuc,
    )


def create_fcidump_file_fermion(ferm_op, n_elec, filename='FCIDUMP'):


    # Assuming real orbitals so 8-fold and 4-fold symmetries are applied
    # We need to read (((n*(n+1))/2)*(((n*(n+1))/2)+1))/2 elements for the two electron integrals

    # Create empty array with (((n*(n+1))/2)*(((n*(n+1))/2)+1))/2 elements for later populating
    # n_spatial_orbs = 4

    n_spatial_orbs = count_qubits(ferm_op) // 2

    m = n_spatial_orbs * (n_spatial_orbs + 1) // 2
    size = m * (m + 1) // 2
    twobody_int_8fold_mo = np.zeros(size, dtype=float)

    # Create empty array with shape (n_orb, n_orb) for later populating
    onebody_int_mo = np.zeros((n_spatial_orbs, n_spatial_orbs), dtype=float)

    # Create the labels ijkl for the fcidump file
    pairs = []
    for i in range(1, n_spatial_orbs+1):
        for j in range(1, n_spatial_orbs+1):
            if i>=j:
                pairs.append((i, j))
    eri_labels = []
    for p, (i, j) in enumerate(pairs):
        for q in range(p + 1):
            k, l = pairs[q]
            eri_labels.append(f"{k}{l}{i}{j}")
    # print('Labels for two-body terms created')
    # print(eri_labels)
    # print('-----------------------------')


    # Create the labels ij for the fcidump file
    onebody_labels = []
    for i in range(1, n_spatial_orbs+1):
        for j in range(1, n_spatial_orbs+1):
            onebody_labels.append(f'{i}{j}{0}{0}')
    # print('Labels for one-body terms created')
    # print(onebody_labels)
    # print('-----------------------------')

    core_energy = 0.0
    # Convert ferm_op to a dictionary for faster lookup
    coeff_dict = {}
    for term, coeff in ferm_op.terms.items():

        if len(term) == 4:  # Two-body term
            a, a_type = term[0]
            b, b_type = term[1]
            c, c_type = term[2]
            d, d_type = term[3]

            if a_type == 1 and b_type == 1 and c_type == 0 and d_type == 0: # Ensure normal order (tho it is always like that)
                coeff_dict[(a, d, c, b)] = coeff # Correct here openfermion ordering

        if len(term) == 2:  # One-body term
            a, a_type = term[0]
            b, b_type = term[1]
            if a_type == 1 and b_type == 0: # Ensure normal order (tho it is always like that)
                coeff_dict[(a, b)] = coeff # Correct here openfermion ordering
            # print(coeff_dict[(a, b)], a,b)

        if len(term) == 0:
            core_energy = coeff

    # Populate the array elements, look for the coefficient checking the label
    for idx, label in enumerate(eri_labels):
        i, j, k, l = int(label[0]), int(label[1]), int(label[2]), int(label[3])

        # Transform from spatial to spin
        i_spinalpha = 2 * i -2
        j_spinalpha = 2 * j - 2
        k_spinalpha = 2 * k - 2
        l_spinalpha = 2 * l - 2

        # Create the key to look for in the dictionary
        dict_term = (i_spinalpha, j_spinalpha, k_spinalpha, l_spinalpha)
        coeff = coeff_dict.get(dict_term, 0.0)
        twobody_int_8fold_mo[idx] = 2*coeff
    # print('8-fold symmetry eri populated')
    # print(twobody_int_8fold_mo)
    # print('-----------------------------')


    for idx, label in enumerate(onebody_labels):
        i, j = int(label[0]), int(label[1])

        # Transform from spatial to spin
        i_spinalpha = 2 * i - 2
        j_spinalpha = 2 * j - 2

        # Create the key to look for in the dictionary
        dict_term = (i_spinalpha, j_spinalpha)
        coeff = coeff_dict.get(dict_term, 0.0)
        onebody_int_mo[i-1][j-1] = coeff
    # print('one-body terms populated')
    # print(onebody_int_mo)
    # print('-----------------------------')

    from pyscf.tools import fcidump

    fcidump.from_integrals(filename,
                           onebody_int_mo,
                           twobody_int_8fold_mo,
                           n_spatial_orbs,
                           n_elec,
                           core_energy,
                           ms=0 )


def create_input_file_dice(configuration_list,
                           davidson_tol=1e-8,
                           variational_tol=1e-10,
                           schedule=None,
                           epsilon2=1e-8,
                           max_iterations=1,
                           n_samples=200,
                           calc_rdm=False,
                           calc_ci_vect=False,
                           nPTiter=0,
                           n_roots=1,
                           filename='input.dat'):
    """
    create input for DICE software

    :param configuration_list: list of initial guess configurations
    :param davidson_tol: energy tolerance for Davidson algorithm (last step)
    :param variational_tol: energy tolerance for the HCI variational part
    :param schedule: None or [(step_1, tolerance_1), (step_2, tolerance_2)]
    :param epsilon2: tolerance for perturbation part
    :param max_iterations: maximum number of iterations in the variational part (HCI)
    :param n_samples: number of stochastic samples for SHCI
    :param calc_rdm: whether to calculate RDM
    :param calc_ci_vect: whether to calculate CI vector
    :param nPTiter: number of iterations for perturbation
    :param n_roots: number of roots to compute
    :param filename: input filename
    :return:
    """
    n_orbs = len(configuration_list[0]) // 2
    n_electrons = np.sum(configuration_list[0])

    def get_num_conf(conf):
        final_conf = []
        for i, c in enumerate(conf):
            if c == 1:
                final_conf.append(str(i))
        return final_conf

    with open(filename, 'w') as f:
        #f.write(f"orbitals FCIDUMP\n")

        # diagonalization parameters
        f.write(f"davidsontol {davidson_tol}\n")
        f.write(f"dE {variational_tol}\n")
        f.write(f"nroots {n_roots}\n")
        f.write(f"noio\n")  # no intermediate files

        # active orbital range
        f.write(f"ncore 0\n")
        f.write(f"nact {n_orbs}\n")

        # schedule
        # schedule = [(0, 1e-3), (100, 1e-6)]
        f.write(f"schedule\n")
        if schedule is None:
            f.write(f"0 1e20\n")
        else:
            for i, line in enumerate(schedule):
                f.write(f"{' '.join([str(s) for s in line])}\n")
                if line[0] > max_iterations:
                    max_iterations = line[0]

        f.write(f"end\n")
        f.write(f"writebestdeterminants 1000000\n")
        if calc_ci_vect:
            f.write(f"printbestdeterminants 1000000\n")
            # f.write(f"printalldeterminants\n")

        # perturbation
        f.write(f"maxiter {max_iterations}\n")
        f.write(f"epsilon2 {epsilon2}\n")
        f.write(f"nPTiter {nPTiter}\n")
        f.write(f"sampleN {n_samples}\n")

        if calc_rdm:
            f.write(f"DoRDM\n")

        # configurations
        # f.write(f"sampleN 200\n")
        f.write(f"nocc {n_electrons}\n")
        for configuration in configuration_list:
            f.write(' '.join(get_num_conf(configuration)) + '\n')
        f.write(f"end\n")


def get_variance_from_ci(ci_vector, hamiltonian: openfermion.InteractionOperator, n_qubits, exact=False):

    hamiltonian_fermion = get_fermion_operator(hamiltonian)
    if exact:
        # use JW transformation to compute the exact variance
        print('n_qubits: ', n_qubits)
        h_sparse = get_sparse_operator(hamiltonian_fermion, n_qubits=n_qubits)
        ci_sparse = get_sparse_operator(ci_vector, n_qubits=n_qubits)[:, 0]
        psih = h_sparse @ ci_sparse
        val_e = ci_sparse.getH() @ psih
        val_e2 = psih.getH() @ psih

        print('E1_jw: ', val_e[0, 0])
        print('E2_jw: ', val_e2[0, 0])

        variance = val_e2[0, 0] - val_e[0, 0] ** 2

    else:

        def get_label_from_det(det, n_orbitlas):
            initial = ['0'] * n_orbitlas
            vec = [0] * n_orbitlas * 2
            for op in det:
                if op[1] == 0:
                    raise Exception('This should not happen')
                vec[op[0]] = 1

            for i in range(n_orbitlas):
                if vec[2 * i] + vec[2 * i + 1] == 2:
                    initial[i] = '2'
                elif vec[2 * i] == 1:
                    initial[i] = 'a'
                elif vec[2 * i + 1] == 1:
                    initial[i] = 'b'

            return ''.join(initial)

        # compute the projected variance
        psi_h = normal_ordered(hamiltonian_fermion * ci_vector)

        variance = 0
        for det, ampl in psi_h.terms.items():
            if not det in ci_vector.terms and det[-1][1] == 1: # check operators that kill the vacuum
                # print('det: ', get_label_from_det(det, n_qubits//2), ampl)
                variance += ampl**2
            #elif det[-1][1] == 1:
            #    print('IN WF det: ', get_label_from_det(det, n_qubits//2), ampl)
            #else:
            #    print('OUT WF det: ', det, ampl)
    return variance


def read_dice_rdms(data_path, n_roots, nelec=None, two_rdm=True):
    """
    Read Dice spin-summed spatial RDMs for roots 0..n_roots-1.

    Returns (rdm1_list, rdm2_list). The 2-RDMs are converted from Dice order,
    D[p,q,r,s] = <a+_p a+_q a_s a_r>, to B[p,q,r,s] = <a+_p a+_q a_r a_s>.
    If nelec is given, traces are checked: tr(dm1) = N, sum B[i,j,j,i] = N(N-1).
    """

    def _read_dice_rdm(filename, rank):
        """Read a Dice spatial RDM text file (first line n_orb, then 0-based
        'i j [k l] value' lines) into a dense array."""
        with open(filename) as f:
            n_orb = int(f.readline().split()[0])
            data = np.loadtxt(f, ndmin=2)
        rdm = np.zeros((n_orb,) * rank)
        if data.size:
            idx = tuple(data[:, a].astype(int) for a in range(rank))
            rdm[idx] = data[:, rank]
        return rdm

    data_path = pathlib.Path(data_path)
    rdm1s, rdm2s = [], []
    for r in range(n_roots):
        f1 = data_path / f"spatial1RDM.{r}.{r}.txt"
        if not f1.is_file():
            raise FileNotFoundError(f1)
        rdm1s.append(_read_dice_rdm(f1, 2))

        if two_rdm:
            f2 = data_path / f"spatialRDM.{r}.{r}.txt"
            if not f2.is_file():
                raise FileNotFoundError(f2)
            rdm2s.append(_read_dice_rdm(f2, 4).transpose(0, 1, 3, 2))

        if nelec is not None:
            tr1 = np.trace(rdm1s[-1])
            if abs(tr1 - nelec) > 1e-4 * nelec:
                raise ValueError(f"root {r}: tr(1-RDM) = {tr1:.6f}, expected {nelec}")
            if two_rdm:
                tr2 = np.einsum("ijji->", rdm2s[-1])
                if abs(tr2 - nelec * (nelec - 1)) > 1e-4 * nelec ** 2:
                    raise ValueError(f"root {r}: 2-RDM trace {tr2:.6f}, "
                                     f"expected N(N-1) = {nelec * (nelec - 1)}")
    return rdm1s, rdm2s


def get_selected_ci_energy_dice(configuration_list, hamiltonian,
                                stream_output=False,
                                hci_schedule=None,
                                compute_density_matrix=False,
                                compute_variance=False,
                                compute_ci_state=False,
                                include_PT=False,
                                n_iter_PT=10000,
                                n_roots=1,
                                ):
    """
    get selected CI energy using Dice software.
    Use $DICE_PATH to define the path to Dice binary

    :param configuration_list: list of configurations
    :param hamiltonian: hamiltonian in openFermion InterationOperator form
    :param stream_output: if True stream output on screen
    :param return_density_matrix: compute and return 1-RDM
    :param parse_2rdm: parse and return 1-RDM and 2-RDM
    :param hci_schedule: perform HCI with given schedule, if None only use provided subspace (for SQD)
    :param compute_variance: compute variance (very expensive!)
    :param compute_ci_state: compute CI state
    :param include_PT: include perturbation theory (PT) calculation
    :param n_iter_PT: number of iterations for PT
    :param n_roots: number of roots to compute
    :return: SCI energy
    """

    data_path = pathlib.Path(Configuration().temp_dir)

    # get path of dice executable
    dice_path = os.environ.get('DICE_PATH')
    if dice_path is None:
        dice_path = 'Dice'

    # create dir and input files
    data_path.mkdir(parents=True, exist_ok=True)

    if len(configuration_list) == 0:
        raise Exception('No configurations provided for selected CI')

    # create input files
    n_electrons = np.sum(configuration_list[0])

    create_fcidump_file(hamiltonian, n_electrons, filename=str(data_path / 'FCIDUMP'))
    create_input_file_dice(configuration_list, filename=str(data_path / 'input.dat'),
                           calc_rdm=compute_density_matrix,
                           calc_ci_vect=compute_ci_state,
                           schedule=hci_schedule,
                           nPTiter=n_iter_PT if include_PT else 0,
                           n_roots=n_roots,
                           )

    # run Dice
    mpirun_options = Configuration().mpirun_options
    if mpirun_options:
        if isinstance(mpirun_options, str):
            mpirun_options = mpirun_options.split()
        dice_call = list(mpirun_options) + [dice_path]
    else:
        dice_call = [dice_path]

    if stream_output:
        qchem_process = Popen(dice_call, stdout=PIPE, stdin=PIPE, stderr=STDOUT, cwd=data_path, text=True, bufsize=1)
        output = ''
        for line in qchem_process.stdout:
            print(line, end='')  # Print output as generated
            output += line
        return_code = qchem_process.wait()
    else:
        qchem_process = Popen(dice_call, stdout=PIPE, stdin=PIPE, stderr=PIPE, cwd=data_path)
        (output, err) = qchem_process.communicate()
        return_code = qchem_process.wait()
        output = output.decode(errors='replace')
        err = err.decode()
        print(err, file=sys.stderr)

    if return_code != 0:
        raise RuntimeError(
            f'DICE failed with return code {return_code}.\n'
            f'Last output:\n{output[-3000:]}'
        )

    enum = output.find('Variational calculation result')
    enum2 = output.find('Writing energy')

    energies = []
    try:
        sci_energy = float(output[enum: enum2].split()[7])
        for i in range(n_roots):
            energies.append(float(output[enum: enum2].split()[3*i+7]))

    except (ValueError, IndexError):
        print(output)
        raise Exception('Error parsing SCI energy')

    log_message('SCI variational energy: ', sci_energy, log_level=1)

    extra_data = {}

    # PT
    enum = output.find('Stochastic calculation')
    if enum > 0:

        # warning about convergence
        if output[enum:].find('Semistochastic PT calculation converged') < 0:
            warnings.warn('PT not converged in {} iterations'.format(n_iter_PT))

        pt_section = output[enum:].split('\n')[2:]
        pt_energy = sci_energy
        for line in pt_section:
            try:
                pt_energy = float(line.split()[1])
            except (ValueError, IndexError):
                break

        log_message('PT energy: ', sci_energy - pt_energy, log_level=1)
        extra_data['PT_energy'] = sci_energy - pt_energy

        if pt_energy < sci_energy:
            sci_energy = pt_energy


    # add energies
    if len(energies) > 1:
        extra_data['energies'] = energies

    # careful! this may take a very long time
    if compute_variance:

        dicevar_call = [dice_path + 'Var']
        qchem_process = Popen(dicevar_call, stdout=PIPE, stdin=PIPE, stderr=PIPE, cwd=data_path)
        (output_var, err) = qchem_process.communicate()
        qchem_process.wait()
        output_var = output_var.decode(errors='ignore')
        variance = float(output_var[-50:].split()[-1])
        extra_data['variance'] = variance
        log_message('Variance: ', variance, log_level=1)

    if compute_ci_state:
        # parse CI vector
        enum_ini = output.find('Printing most important determinants')
        enum_end = output.find('Returning without error')

        def get_conf(conf):
            vec = []
            for c in conf:
                if c == '0':
                    vec += [0, 0]
                elif c == '2':
                    vec += [1, 1]
                if c == 'a':
                    vec += [1, 0]
                if c == 'b':
                    vec += [0, 1]
            return tuple(vec)

        det_section = output[enum_ini:enum_end].split('\n')[3:-4]

        norm_ci = 0
        ci_state = FermionOperator()
        for line_det in det_section:
            # print('---------')
            line_vec = line_det.split()
            amplitude = float(line_vec[1])
            det = get_conf(line_vec[2:])
            # print(''.join(line_vec[2:]))
            ci_state += amplitude * FermionOperator([(k, 1) for k, v in enumerate(det) if v][::-1])
            # print(line_vec[2:], amplitude * FermionOperator([(k, 1) for k, v in enumerate(det) if v]))
            norm_ci += amplitude ** 2
        log_message('norm CI:', norm_ci, log_level=1)
        extra_data['ci_state'] = ci_state

    # read density matrix
    if compute_density_matrix:

        rdm1s, rdm2s = read_dice_rdms(data_path, n_roots, nelec=n_electrons, two_rdm=True)

        extra_data['1rdm'] = rdm1s[0]
        extra_data['2rdm'] = rdm2s[0]
        if n_roots > 1:
            extra_data['1rdm_multi'] = rdm1s
            extra_data['2rdm_multi'] = rdm2s

    if extra_data:
        return sci_energy, extra_data

    return sci_energy


def get_selected_ci_energy_qiskit_alternative(configuration_list, hamiltonian):
    """
    get selected-CI energy using qiskit modules (Alternative version using spinorbital hamiltonian)

    :param configuration_list: configuration list
    :param hamiltonian: hamiltonian in openFermion InteractionOperator
    :return: SCI energy
    """

    from qiskit_addon_sqd.fermion import solve_fermion

    up_list = []
    down_list = []
    for fock_vector in configuration_list:
        # print(fock_vector)
        bitstring = ''.join(str(bit) for bit in fock_vector[::-1])

        up_str = ''.join(
            '0' if i % 2 == 0 else bit
            for i, bit in enumerate(bitstring)
        )

        down_str = ''.join(
            bit if i % 2 == 0 else '0'
            for i, bit in enumerate(bitstring)
        )

        # if up_str.count('1') == alpha_electrons and down_str.count('1') == beta_electrons:
        up_list.append(int(up_str, 2))
        down_list.append(int(down_str, 2))

    up = np.array(up_list, dtype=np.uint32)
    down = np.array(down_list, dtype=np.uint32)

    inv = np.argsort((0, 2, 3, 1))
    # Hamiltonian absorbs 1/2 into the coefficients. To recover 2e integrals should be multiplied by 2
    two_body_tensor_restored = hamiltonian.two_body_tensor.transpose(inv) * 2

    if Configuration().verbose:
        print('Number of SQD configurations:', len(up))

    energy_sci, coeffs_sci, avg_occs, spin = solve_fermion((up, down),
                                                           hamiltonian.one_body_tensor,
                                                           two_body_tensor_restored,
                                                           open_shell=True,
                                                           # spin_sq=0,
                                                           )

    return energy_sci + hamiltonian.constant


def get_selected_ci_energy_qiskit(configuration_list, hamiltonian):
    """
    get selected-CI energy using qiskit modules

    :param configuration_list: configuration list
    :param hamiltonian: hamiltonian in openFermion InteractionOperator
    :return: SCI energy
    """

    from qiskit_addon_sqd.fermion import solve_fermion

    # 1-e integrals
    h1 = hamiltonian.one_body_tensor
    h1 = spinorbital_to_spatial_1e(h1)

    norb = h1.shape[0]

    # 2-e integrals
    inv = np.argsort((0, 2, 3, 1))
    # Hamiltonian absorbs 1/2 into the coefficients. To recover 2e integrals should be multiplied by 2
    h2 = hamiltonian.two_body_tensor.transpose(inv)*2
    h2 = spinorbital_to_spatial_2e(h2, norb)

    # setup configurations
    up_list = []
    down_list = []
    for fock_vector in configuration_list:
        bitstring = ''.join(str(bit) for bit in fock_vector[::-1])
        up_list.append(int(bitstring[::2], 2))
        down_list.append(int(bitstring[1::2], 2))

    up = np.array(up_list, dtype=np.uint32)
    down = np.array(down_list, dtype=np.uint32)

    if Configuration().verbose:
        print('Number of SQD configurations:', len(up))

    energy_sci, coeffs_sci, avg_occs, spin = solve_fermion((up, down),
                                                           h1,
                                                           h2,
                                                           open_shell=False,
                                                           # spin_sq=0,
                                                           )

    return energy_sci + hamiltonian.constant


def get_dmrg_energy(hamiltonian,
                    n_electrons,
                    symmetry=None,
                    spin=None,  # 0
                    occupations=None,
                    reorder_sites=True,
                    start_bond_dimension=250,
                    max_bond_dimension=500,
                    schedule='default',
                    max_solver_iterations=200,
                    sample=None,  # 0.02
                    compute_density_matrix=False,
                    stream_output=False,
                    n_roots=1
                    ):
    """
    get energy from DMRG computed with BLOCK2.
    Use BLOCK2_PATH to define the path to block2 binary (block2main)

    :param hamiltonian: OpenFermion InteractionOperator
    :param n_electrons: number of electrons
    :param symmetry: symmetry group
    :param spin: state spin (if None use DET else CSF)
    :param occupations: initial guess occupations
    :param reorder_sites: reorder sites using Fiedler method
    :param max_bond_dimension: maximum local bond dimension
    :param schedule: convergence schedule list [(iteration_n_1, tolerance_1, 2), (iteration_n_2, tolerance_1, 2)]
    :param max_solver_iterations: maximum number of Davidson steps
    :param sample: if not None compute and return sampled configurations from MPS
    :param stream_output: if True stream output on screen
    :return: energy, [configurations list]
    """

    data_path = pathlib.Path(Configuration().temp_dir)
    block2_path = os.environ.get('BLOCK2_PATH')
    if block2_path is None:
        block2_path = 'block2main'

    # create dir and input files
    data_path.mkdir(parents=True, exist_ok=True)

    create_fcidump_file(hamiltonian, n_electrons, filename=str(data_path / 'FCIDUMP'))

    # schedule_example = [(100, 1e-4, 2), (200, 1e-5, 2)]
    with (data_path / 'dmrg.conf').open('w') as f:

        if symmetry is not None:
            f.write(f"sym {symmetry}\n")

        f.write(f"orbitals FCIDUMP\n")
        f.write(f"nelec {n_electrons}\n")
        if spin is None:
            f.write(f"nonspinadapted\n")
        else:
            f.write(f"spin {spin}\n")

        # f.write(f"irrep 1\n")
        # f.write(f"hf_occ integral\n") # compatibility with stackblock (old version)

        if not reorder_sites:
            f.write(f"noreorder\n")

        if occupations is not None:
            f.write(f"warmup occ\n")
            f.write(f"occ {' '.join([str(s) for s in occupations])}\n")

        # schedule
        if isinstance(schedule, str):
            f.write(f"schedule {schedule}\n")
        else:
            f.write(f"schedule\n")
            for i, line in enumerate(schedule):
                f.write(f" {i} {' '.join([str(s) for s in line])}\n")
            f.write(f"end\n")

        # bond dimension
        if start_bond_dimension > max_bond_dimension:
            start_bond_dimension = max_bond_dimension

        f.write(f"startM {start_bond_dimension}\n")
        f.write(f"maxM {max_bond_dimension}\n")
        #f.write(f"irrep 1\n")
        #f.write(f"sym c1\n")

        # multi.roots
        if n_roots > 1:
            f.write(f"nroots {n_roots}\n")

        # perturbation
        f.write(f"maxiter {max_solver_iterations}\n")

        if compute_density_matrix:
            # 1PDM
            f.write(f"onepdm\n")
            # 2PDM
            f.write(f"twopdm\n")

        # f.write(f"irrep_reorder\n")  # reorder sites acording to irrep

        if sample is not None:
            f.write(f"sample {sample}\n")

    # run block2
    mpirun_options = Configuration().mpirun_options
    if mpirun_options:
        if isinstance(mpirun_options, str):
            mpirun_options = mpirun_options.split()
        block2_call = list(mpirun_options) + [block2_path, 'dmrg.conf']
    else:
        block2_call = [block2_path, 'dmrg.conf']

    if stream_output:
        qchem_process = Popen(block2_call, stdout=PIPE, stdin=PIPE, stderr=STDOUT, cwd=data_path, text=True, bufsize=1)
        output = ''
        for line in qchem_process.stdout:
            print(line, end='')  # Print output as generated
            output += line
        qchem_process.wait()
    else:
        qchem_process = Popen(block2_call, stdout=PIPE, stdin=PIPE, stderr=PIPE, cwd=data_path)
        (output, err) = qchem_process.communicate()
        qchem_process.wait()
        output = output.decode(errors='ignore')
        # err = err.decode()
        # print(err)

    enum = output.find('DMRG Energy')
    try:
        sci_energy = float(output[enum: enum+100].split()[3])
    except IndexError:
        raise Exception('Block2 {}'.format(output.split('\n')[-2]))

    extra_data = {}
    if n_roots > 1:
        energies = np.load(str(data_path / 'nodex' / 'sweep_energies.npy'))
        extra_data['energies'] = energies[-1]

    if compute_density_matrix:
        if n_roots > 1:
            matrices = []
            for i in range(n_roots):
                pdm1 = np.load(str(data_path / 'nodex' / f'1pdm-{i}-{i}.npy'))
                matrices.append(pdm1)

            extra_data['1rdm'] = matrices[0][0] + matrices[0][1]
            extra_data['1rdm_a'] = matrices[0][0]
            extra_data['1rdm_b'] = matrices[0][1]

            extra_data['1rdm_multi'] = [m[0] + m[1] for m in matrices]
            extra_data['1rdm_a_multi'] = [m[0] for m in matrices]
            extra_data['1rdm_b_multi'] = [m[1] for m in matrices]

            matrices = []
            for i in range(n_roots):
                aa, ab, bb = np.load(str(data_path / 'nodex' / f'2pdm-{i}-{i}.npy'))
                matrices.append([aa, ab, bb])


            extra_data['2rdm_multi'] = [m[0] + m[2] + m[1] + m[1].transpose(1, 0, 3, 2)
                                        for m in matrices]

            extra_data['2rdm_aa_multi'] = [m[0] for m in matrices]
            extra_data['2rdm_ab_multi'] = [m[1] for m in matrices]
            extra_data['2rdm_bb_multi'] = [m[2] for m in matrices]

            extra_data['2rdm'] = extra_data['2rdm_multi'][0]

            extra_data['2rdm_aa'] = extra_data['2rdm_aa_multi'][0]
            extra_data['2rdm_ab'] = extra_data['2rdm_ab_multi'][0]
            extra_data['2rdm_bb'] = extra_data['2rdm_bb_multi'][0]

        else:
            pdm1 = np.load(str(data_path / 'nodex' / '1pdm.npy'))
            extra_data['1rdm'] = pdm1[0] + pdm1[1]
            extra_data['1rdm_a'] = pdm1[0]
            extra_data['1rdm_b'] = pdm1[1]


            pdm2 = np.load(str(data_path / 'nodex' / '2pdm.npy'))
            extra_data['2rdm'] = pdm2[0] + pdm2[2] + pdm2[1] + pdm2[1].transpose(1, 0, 3, 2)
            extra_data['2rdm_a'] = pdm2[0]
            extra_data['2rdm_b'] = pdm2[1]

    if sample is not None:

        # get site order
        order = np.load(str(data_path / 'nodex' / 'orbital_reorder.npy'))
        permutation = np.argsort(order)
        log_message('permutation DMRG', permutation, log_level=2)

        # get amplitudes
        amplitude_array = np.load(str(data_path / 'nodex' / 'sample-vals.npy'), allow_pickle=False)

        # configurations
        conf_array = np.load(str(data_path / 'nodex' / 'sample-dets.npy'), allow_pickle=False)

        configurations = {}
        for conf_vect, amplitude in zip(conf_array, amplitude_array):
            configuration = []
            for orbital in conf_vect[permutation]:
                if orbital == 0:
                    configuration += [0, 0]
                elif orbital == 1:
                    configuration += [1, 0]
                elif orbital == 2:
                    configuration += [0, 1]
                elif orbital == 3:
                    configuration += [1, 1]

            configurations[tuple(configuration)] = float(amplitude)

        if spin is not None:
            import warnings
            warnings.warn('Returned CSF are written as determinants')

        extra_data['configurations'] = configurations


    if len(extra_data) > 0:
        return sci_energy, extra_data

    return sci_energy


def commutativity_value(A, B):
    """
    Return a numeric measure of non-commutativity between two operators A and B

    :arg A: operator A
    :arg B: operator A
    :return norm of the commutator
    """

    comm = A * B - B * A
    # Euclidian norm
    norm = np.sqrt(sum(abs(c)**2 for c in comm.terms.values()))
    return norm


def configuration_generator(n, k):
    """
    generates configuration vectors of length n and k occupations

    :param n: number of sites (orbitals)
    :param k: number of occupied sites (electrons)
    :return: vector (in Fock space) of 1 and 0
    """
    import itertools
    for positions in itertools.combinations(range(n), k):
        vector = [0] * n
        for pos in positions:
            vector[pos] = 1
        yield vector


def get_operators_order(operator_list, ordering_type='hungarian'):

    n_operators = len(operator_list)

    if n_operators == 1:
        return [0]

    comm_matrix = np.zeros((n_operators, n_operators))
    for i in range(n_operators):
        for j in range(i, n_operators):
            comm_matrix[i, j] = comm_matrix[j, i] = commutativity_value(operator_list[i], operator_list[j])

    def spectral_ordering(similarity_matrix):
        # Build Laplacian L = D - W
        W = (similarity_matrix + similarity_matrix.T) / 2.0
        degree = np.sum(W, axis=1)
        L = np.diag(degree) - W
        # compute smallest nontrivial eigenvector (second smallest eigenvalue)
        # use np.linalg.eigh on small matrices
        vals, vecs = np.linalg.eigh(L)
        # eigenvectors sorted ascending; take second (index 1)
        fiedler = vecs[:, 1]
        ordering = np.argsort(fiedler)
        return list(ordering)

    def hungarian_ordering(comm_matrix):

        from scipy.optimize import linear_sum_assignment

        # permutation algorithms functions
        def hungarian_algorithm(sub_matrix):
            row_ind, col_ind = linear_sum_assignment(sub_matrix)
            perm = np.zeros_like(row_ind)
            perm[row_ind] = col_ind
            return perm

        return hungarian_algorithm(-comm_matrix)

    # print(np.round(comm_matrix, decimals=1))

    if ordering_type == 'spectral':
        order = spectral_ordering(comm_matrix)
    elif ordering_type == 'hungarian':
        order = hungarian_ordering(comm_matrix)
    else:
        raise Exception('Error in ordering type')

    # comm_matrix_ord = comm_matrix[order,:][:, order]
    # print(np.round(comm_matrix_ord, decimals=1))

    return order#[::-1]


def break_qubit_operator(operator):
    return [QubitOperator(term)*coef for term, coef in operator.terms.items()]


def get_truncated_fermion_operators(op, max_orbital, max_mb=None):
    """
    remove terms of the hamiltonian according to orbital number and number of operators in term

    :param op: hamiltonian operator
    :param max_orbital: max number of orbitals
    :param max_mb: max number of operators in terms
    :return:
    """
    max_mode = max_orbital*2
    if max_mb is None:
        max_mb = max_mode

    new_op = FermionOperator()
    for term, coeff in op.terms.items():
        if all(mode <= max_mode for mode, action in term) and len(term) <= max_mb:
            new_op += FermionOperator(term, coeff)
    return new_op


def log_message(*args, log_level=-1):

    if log_level <= 0:
        print(*args)

    elif Configuration().verbose is False:
        return

    elif Configuration().verbose >= log_level:
        print(*args)


def log_section(log_level=-1):

    if log_level <= 0:
        return True

    elif Configuration().verbose is False:
        return False

    elif Configuration().verbose >= log_level:
        return True

    return False


def get_ci_amplitudes(ansatz, n_electrons, tolerance=0.01):
    from vqemulti.operators import configuration_projector_operator

    n_qubits = ansatz.n_qubits
    print('\nAmplitudes square')
    amplitudes_square = []
    for configuration in configuration_generator(n_qubits, n_electrons):
        amplitude2 = ansatz.get_energy(ansatz.parameters, configuration_projector_operator(configuration), None)

        amplitudes_square.append(amplitude2)

        if abs(amplitude2) > tolerance:
            print('{} {:8.5f} '.format(''.join([str(s) for s in configuration]), amplitude2.real))

    print('sum amplitudes square: ', np.sum(amplitudes_square))
    return amplitudes_square


def print_tensor_4d(matrix, tol=1e-2, order=None, spin_notation=False, title=False):

    if title is not None:
        print(title)

    if order is not None:
        matrix = matrix.transpose(order)

    ni, nj, nk, nl = matrix.shape

    for i in range(ni):
        for j in range(nj):
            for k in range(nk):
                for l in range(nl):
                    if abs(matrix[i, j, k, l]) > tol:
                        if spin_notation is False:
                            print('{:3}  {:3}  {:3}  {:3}: {:10.5e}'.format(i, j, k, l, matrix[i, j, k, l]))
                        else:
                            spin = lambda i: 'a' if np.mod(i, 2) == 0 else 'b'
                            print('{:3}{:1} {:3}{:1} {:3}{:1} {:3}{:1}: {:10.5e}'.format(i//2, spin(i),
                                                                                         j//2, spin(j),
                                                                                         k//2, spin(k),
                                                                                         l//2, spin(l),
                                                                                         matrix[i, j, k, l]))
