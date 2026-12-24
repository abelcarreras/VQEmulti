import numpy as np


def calculate_s2(rdm2, nelec, spin=0):
    """
    Calculate <S^2> from the spatial spin-summed 2-RDM.
    assume <a+_p a+_q a_r a_s> order
    :param rdm2: spatial spin-summed 2-RDM
    :param nelec: number of electrons
    :param spin: spin (pyscf convention spin = 2 * ms)
    :return: S^2
    """

    n_alpha = (nelec + spin) / 2
    n_beta = (nelec - spin) / 2

    if not n_alpha.is_integer() or not n_beta.is_integer():
        raise ValueError("n_alpha and n_beta must be integer.")

    n_alpha = int(n_alpha)
    n_beta = int(n_beta)

    contraction = np.einsum("ijij->", rdm2, optimize=True)

    return (spin / 2) ** 2 + nelec / 2 - 0.5 * (contraction + n_alpha * (n_alpha - 1) + n_beta * (n_beta - 1))


def natural_orbitals(rdm1):
    """
    Compute natural orbitals from the 1-RDM.

    :param rdm1: spatial spin-summed 1-RDM (N,N)
    :return: occupations, coefficients
    """
    rdm1 = np.asarray(rdm1)

    if rdm1.ndim != 2 or rdm1.shape[0] != rdm1.shape[1]:
        raise ValueError("rdm1 must be a square matrix.")

    # Ensure Hermiticity
    rdm1 = 0.5 * (rdm1 + rdm1.conj().T)

    # Diagonalize the 1-RDM
    occupations, coefficients = np.linalg.eigh(rdm1)

    # Sort occupations in descending order
    idx = np.argsort(occupations)[::-1]
    occupations = occupations[idx]
    coefficients = coefficients[:, idx]

    return occupations, coefficients


def shannon_entropy(rdm1, base=np.e):
    """
    Compute the Shannon entropy of the normalized 1-RDM diagonal.

    :param rdm1: spatial spin-summed 1-RDM (N,N)
    :param base: logarithm base
    :return: Shannon entropy
    """

    occupations = np.real(np.diag(rdm1))
    probabilities = occupations / np.sum(occupations)
    probabilities = probabilities[probabilities > 0]

    return -np.sum(probabilities * np.log(probabilities)) / np.log(base)


def von_neumann_entropy(rdm1, base=np.e):
    """
    Compute the von Neumann entropy of the normalized 1-RDM.

    :param rdm1: spatial spin-summed 1-RDM (N,N)
    :param base: logarithm base
    :return: von Neumann entropy
    """
    occupations, coefficients = natural_orbitals(rdm1)
    rdm1_no = coefficients.conj().T @ rdm1 @ coefficients

    return shannon_entropy(rdm1_no, base=base)