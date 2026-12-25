import os

import numpy as np

from dmet_sqd.embedding import schmidt as dmet

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "..", "examples", "dmet_sqd_fe4s4_tutorial", "data", "fe4s4_bs1_uhf.npz")
GROUPS = [[2, 3, 4, 5, 6], [7, 8, 9, 10, 11], [24, 25, 26, 27, 28], [29, 30, 31, 32, 33], [12, 13, 16], [14, 15, 17], [18, 20, 21], [19, 22, 23], [0, 1], [34, 35]]


def test_embedding_is_exact_at_mean_field_level():
    d = np.load(DATA)
    na, nb = int(d["na"]), int(d["nb"])
    P = dmet.Problem(d["h1"], d["eri"], float(d["ecore"]), na + nb, na - nb, d["mo_a"], d["mo_b"], float(d["e_uhf"]))
    embs = [dmet.embed(P, g) for g in GROUPS]
    gates = dmet.check_gates(P, embs)
    assert max(abs(x) for x in gates["g0"]) < 1e-9
    assert abs(gates["g1"]) < 1e-9
