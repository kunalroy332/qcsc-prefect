"""Regression: femoco/linear_functional.py reproduces the production result of the Roquo script (lf_block.py) for the exactly solved fragment block m32 of the
t1384 cover at mu = 0.006 (projected correlation energy -17.813 mHa, unprojected cluster -37.588 mHa, reference-row identity -0.0376910 Ha)."""

import os
import sys

import numpy as np
from pyscf import fci
from pyscf.fci import cistring

from dmet_sqd.assembly import linear_functional as LF


def test_m32_mu0006():
    f = np.load(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "frame_m32_mu0.006.npz")
    )
    n, na, nb, nf = f["h1a"].shape[0], int(f["ne_a"]), int(f["ne_b"]), int(f["n_frag"])
    h1a, h1b, eaa, eab, ebb = f["h1a"], f["h1b"], f["eaa"], f["eab"], f["ebb"]
    e, ci = fci.direct_uhf.kernel((h1a, h1b), (eaa, eab, ebb), n, (na, nb), conv_tol=1e-12)
    fr = LF.Frame(
        cistring.make_strings(range(n), na),
        cistring.make_strings(range(n), nb),
        n,
        na,
        nb,
        "alphafirst",
    )
    t = LF.extract_amplitudes(np.asarray(ci).reshape(len(fr.sa), len(fr.sb)), fr)
    # identity (mu-containing Hamiltonian)
    ident = LF.correlation_energy(t, LF.integral_blocks(h1a, h1b, eaa, eab, ebb, na, nb))
    assert (
        abs(ident - (e - LF.reference_energy(h1a, h1b, eaa, eab, ebb, na, nb))) < 1e-7
        and abs(ident + 0.0376910) < 1e-6
    )
    # mu-free energies
    Ma, Mb = f["mo_a"], f["mo_b"]
    h0a, h0b = Ma.T @ f["emb_h1a"] @ Ma, Mb.T @ f["emb_h1b"] @ Mb
    blocks0 = LF.integral_blocks(h0a, h0b, eaa, eab, ebb, na, nb)
    Pa, Pb = LF.fragment_projector(Ma, nf, na), LF.fragment_projector(Mb, nf, nb)
    proj = LF.correlation_energy(LF.project_amplitudes(t, Pa, Pb), blocks0)
    clus = LF.correlation_energy(t, blocks0)
    assert abs(proj - (-0.017813)) < 2e-6, proj
    assert abs(clus - (-0.037588)) < 2e-6, clus


if __name__ == "__main__":
    test_m32_mu0006()
    print("regression passed")
