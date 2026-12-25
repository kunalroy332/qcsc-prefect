"""Small pure helpers shared by the hardware scripts (no qiskit / ffsim imports, so they are unit-testable anywhere).
pack_bits(bitstring, norb)            Qiskit bitstring (little-endian, beta register above alpha) -> (alpha_int, beta_int)
reset_filter(meas_bits, test_bits)    reset mitigation: keep shots whose 'test' register (measured right after initialisation) is all zeros
in_sector(alpha, beta, na, nb)        boolean mask of shots with the right electron numbers in both spin sectors
find_mu_star(mus, N, target, deg)     chemical potential at which a polynomial fit of N(mu) reaches the target electron number
mu_grid(mu_star, step, n)             symmetric grid of n chemical potentials around mu_star, rounded to the step
"""

import numpy as np


def pack_bits(bits, norb):
    """Qiskit prints qubit 0 on the right. Qubits 0..norb-1 are the alpha orbitals, norb..2norb-1 the beta orbitals."""
    s = bits[::-1]
    a = sum(1 << i for i in range(norb) if s[i] == "1")
    b = sum(1 << i for i in range(norb) if s[norb + i] == "1")
    return a, b


def reset_filter(meas_bits, test_bits):
    """Both arguments: sequences of equal length (one bitstring per shot). Returns the measured bitstrings of the shots whose test bitstring has no '1'."""
    if len(meas_bits) != len(test_bits):
        raise ValueError("meas and test must have one entry per shot")
    return [m for m, t in zip(meas_bits, test_bits) if "1" not in t]


def in_sector(alpha, beta, na, nb):
    alpha = np.asarray(alpha, dtype=np.int64)
    beta = np.asarray(beta, dtype=np.int64)
    pc = np.vectorize(lambda x: bin(int(x)).count("1"))
    return (pc(alpha) == na) & (pc(beta) == nb)


def find_mu_star(mus, N, target, deg=2, window=0.05):
    """Fit N(mu) with a polynomial of degree `deg` through the points and return the real root of N(mu) = target closest to the point where N is nearest the target."""
    mus = np.asarray(mus, dtype=float)
    N = np.asarray(N, dtype=float)
    if len(mus) < deg + 1:
        raise ValueError("need at least deg+1 points")
    p = np.polyfit(mus, N, deg)
    roots = np.roots(np.polyadd(p, [-target]))
    roots = roots[np.isreal(roots)].real
    near = mus[np.argmin(np.abs(N - target))]
    roots = roots[np.abs(roots - near) <= window]
    if len(roots) == 0:
        raise ValueError("no real root of N(mu) = target within the window")
    return float(roots[np.argmin(np.abs(roots - near))])


def mu_grid(mu_star, step=0.002, n=3):
    """n chemical potentials centred on mu_star, spaced by `step`, rounded to 4 decimals (n odd puts mu_star in the middle)."""
    k = np.arange(n) - (n - 1) / 2
    return [round(float(mu_star + step * x), 4) for x in k]
