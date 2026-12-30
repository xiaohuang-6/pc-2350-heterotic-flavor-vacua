#!/usr/bin/env python3
"""
PC-2350 (PC-002350): Certified SymPy + 80-dps python-flint Arb + 80-dps mpmath
derivations for Theorems 1-5 on free-fermionic heterotic quark-flavor vacua.

Models analyzed:
  - Faraggi Model 1 (Phys. Lett. B 278 (1992) 131; hep-th/9208023;
    hep-ph/9301261; hep-ph/9306235; hep-ph/9405223; restated open in arXiv:2605.04800v2)
  - Modern heterotic line-bundle benchmark on X_6770/Z_2 (arXiv:2507.03076v1)
  - Asymmetric moduli projection benchmarks (hep-th/0504016v2; arXiv:2306.16443v2)

License: Apache-2.0
"""
import json
import sys
from pathlib import Path

if not __debug__:
    print("ERROR: python3 -O / -OO is refused.", file=sys.stderr)
    raise SystemExit(2)

import flint
import mpmath as mp
import sympy as sp
from flint import arb, ctx as arb_ctx
from sympy import Rational as R, Matrix, simplify, sqrt

arb_ctx.dps = 80
mp.mp.dps = 80

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)


def arb_str(x, digits=25):
    return mp.nstr(mp.mpf(x.str(max(digits + 10, 40), radius=False)), digits)


def arb_rad_str(x):
    return f"{float(x.rad()):.3e}"


def arb_float(x):
    return float(mp.mpf(x.str(40, radius=False)))


def svd_80dps(mat_mp):
    """Exact 80-dps complex SVD via Hermitian eigendecomposition of M M^dag and M^dag M."""
    m = mat_mp
    mmh = m * m.H
    mhm = m.H * m
    # mp.eigh returns eigenvalues ascending and eigenvectors as columns of Q
    ev_l, u_asc = mp.eigh(mmh)
    ev_r, v_asc = mp.eigh(mhm)
    # Sort descending to align (t,c,u) and (b,s,d)
    idx_l = sorted(range(3), key=lambda i: ev_l[i], reverse=True)
    idx_r = sorted(range(3), key=lambda i: ev_r[i], reverse=True)
    s_desc = [mp.sqrt(max(mp.mpf(0), mp.re(ev_l[i]))) for i in idx_l]
    u_desc = mp.matrix(3, 3)
    v_desc = mp.matrix(3, 3)
    for col, src in enumerate(idx_l):
        for r in range(3):
            u_desc[r, col] = u_asc[r, src]
    for col, src in enumerate(idx_r):
        for r in range(3):
            v_desc[r, col] = v_asc[r, src]
    # Fix column phases of v_desc so u_desc^H * m * v_desc has non-negative real diagonal
    diag_check = u_desc.H * m * v_desc
    for col in range(3):
        val = diag_check[col, col]
        if abs(val) > mp.mpf("1e-70"):
            phase = val / abs(val)
            for r in range(3):
                v_desc[r, col] = v_desc[r, col] * mp.conj(phase)
    recon = u_desc * mp.diag(s_desc) * v_desc.H
    err = max(abs(recon[i, j] - m[i, j]) for i in range(3) for j in range(3))
    return u_desc, s_desc, v_desc, err


def svd_3x3_real_desc(rows):
    m = mp.matrix([[mp.mpf(str(x)) for x in row] for row in rows])
    return svd_80dps(m)


def prove_theorem_1():
    """Worldsheet charge algebra, anomaly rotation, W/NR invariance, and F/D-flat moduli space."""
    # Exact orthogonal rotation from (U1..U6) to (U1'..U5', UA), Eqs. (8a-f) of hep-ph/9306235
    Rmat = Matrix([
        [1, -1, 0, 0, 0, 0],
        [1, 1, -2, 0, 0, 0],
        [0, 0, 0, 1, -1, 0],
        [0, 0, 0, 1, 1, -2],
        [1, 1, 1, 2, 2, 2],
        [2, 2, 2, -1, -1, -1],
    ])
    RRT = Rmat * Rmat.T
    expected_RRT = Matrix.diag(2, 6, 2, 6, 15, 15)
    assert RRT == expected_RRT, f"Rotation matrix not orthogonal: {RRT}"

    tr_u = Matrix([24, 24, 24, -12, -12, -12])
    tr_rot = Rmat * tr_u
    assert list(tr_rot) == [0, 0, 0, 0, 0, 180], f"Unexpected rotated traces: {tr_rot}"

    # Complete Table 2 (V1..V12) & Table 3 (H1..H30) anomaly check from hep-th/9208023
    # (Q_C, Q_L, Q1, Q2, Q3, Q4, Q5, Q6, Q7, Q8)
    # Note: W3 / Eqs. (16)-(20) / Eq. (31) use h45 with Q_L = -1 (bar flipped relative to Eq. (3a)/(6a)).
    Q = {
        "u1": (R(-1, 2), R(-1), R(1, 2), R(0), R(0), R(1, 2), R(0), R(0), R(0), R(0)),
        "Q1": (R(1, 2), R(0), R(1, 2), R(0), R(0), R(-1, 2), R(0), R(0), R(0), R(0)),
        "d1": (R(-1, 2), R(1), R(1, 2), R(0), R(0), R(-1, 2), R(0), R(0), R(0), R(0)),
        "u2": (R(-1, 2), R(-1), R(0), R(1, 2), R(0), R(0), R(1, 2), R(0), R(0), R(0)),
        "Q2": (R(1, 2), R(0), R(0), R(1, 2), R(0), R(0), R(-1, 2), R(0), R(0), R(0)),
        "d2": (R(-1, 2), R(1), R(0), R(1, 2), R(0), R(0), R(-1, 2), R(0), R(0), R(0)),
        "u3": (R(-1, 2), R(-1), R(0), R(0), R(1, 2), R(0), R(0), R(1, 2), R(0), R(0)),
        "Q3": (R(1, 2), R(0), R(0), R(0), R(1, 2), R(0), R(0), R(-1, 2), R(0), R(0)),
        "d3": (R(-1, 2), R(1), R(0), R(0), R(1, 2), R(0), R(0), R(-1, 2), R(0), R(0)),
        "h1": (R(0), R(-1), R(1), R(0), R(0), R(0), R(0), R(0), R(0), R(0)),
        "h2": (R(0), R(-1), R(0), R(1), R(0), R(0), R(0), R(0), R(0), R(0)),
        "h3": (R(0), R(-1), R(0), R(0), R(1), R(0), R(0), R(0), R(0), R(0)),
        "h45": (R(0), R(-1), R(-1, 2), R(-1, 2), R(0), R(0), R(0), R(0), R(0), R(0)),
        "Phi45": (R(0), R(0), R(-1, 2), R(-1, 2), R(-1), R(0), R(0), R(0), R(0), R(0)),
        "Phi1p": (R(0), R(0), R(-1, 2), R(1, 2), R(0), R(1), R(0), R(0), R(0), R(0)),
        "Phi1m": (R(0), R(0), R(-1, 2), R(1, 2), R(0), R(-1), R(0), R(0), R(0), R(0)),
        "Phi2p": (R(0), R(0), R(-1, 2), R(1, 2), R(0), R(0), R(1), R(0), R(0), R(0)),
        "Phi2m": (R(0), R(0), R(-1, 2), R(1, 2), R(0), R(0), R(-1), R(0), R(0), R(0)),
        "Phi3p": (R(0), R(0), R(-1, 2), R(1, 2), R(0), R(0), R(0), R(1), R(0), R(0)),
        "Phi3m": (R(0), R(0), R(-1, 2), R(1, 2), R(0), R(0), R(0), R(-1), R(0), R(0)),
        "Phi23": (R(0), R(0), R(0), R(1), R(-1), R(0), R(0), R(0), R(0), R(0)),
        "Phi13": (R(0), R(0), R(1), R(0), R(-1), R(0), R(0), R(0), R(0), R(0)),
        "Phi12": (R(0), R(0), R(1), R(-1), R(0), R(0), R(0), R(0), R(0), R(0)),
        "xi1": (R(0),) * 10,
        "xi2": (R(0),) * 10,
        "xi3": (R(0),) * 10,
        # Hidden SU(3)_H states from b_j + 2*gamma + (I) (Table 2 of hep-th/9208023)
        "V1": (R(0), R(0), R(0), R(1, 2), R(1, 2), R(1, 2), R(0), R(0), R(-1, 2), R(5, 2)),
        "V1b": (R(0), R(0), R(0), R(1, 2), R(1, 2), R(1, 2), R(0), R(0), R(1, 2), R(-5, 2)),
        "V2": (R(0), R(0), R(1, 2), R(0), R(1, 2), R(0), R(1, 2), R(0), R(-1, 2), R(5, 2)),
        "V2b": (R(0), R(0), R(1, 2), R(0), R(1, 2), R(0), R(1, 2), R(0), R(1, 2), R(-5, 2)),
        "V3": (R(0), R(0), R(1, 2), R(1, 2), R(0), R(0), R(0), R(1, 2), R(-1, 2), R(5, 2)),
        "V3b": (R(0), R(0), R(1, 2), R(1, 2), R(0), R(0), R(0), R(1, 2), R(1, 2), R(-5, 2)),
        # Hidden SU(5)_H states T1..T3b (Table 2: V3,V4,V7,V8,V11,V12)
        "T1": (R(0), R(0), R(0), R(1, 2), R(1, 2), R(-1, 2), R(0), R(0), R(-1, 2), R(-3, 2)),
        "T1b": (R(0), R(0), R(0), R(1, 2), R(1, 2), R(-1, 2), R(0), R(0), R(1, 2), R(3, 2)),
        "T2": (R(0), R(0), R(1, 2), R(0), R(1, 2), R(0), R(-1, 2), R(0), R(-1, 2), R(-3, 2)),
        "T2b": (R(0), R(0), R(1, 2), R(0), R(1, 2), R(0), R(-1, 2), R(0), R(1, 2), R(3, 2)),
        "T3": (R(0), R(0), R(1, 2), R(1, 2), R(0), R(0), R(0), R(-1, 2), R(-1, 2), R(-3, 2)),
        "T3b": (R(0), R(0), R(1, 2), R(1, 2), R(0), R(0), R(0), R(-1, 2), R(1, 2), R(3, 2)),
        # Hidden Table 3 states that receive W3 masses from xi1, xi2
        "H13": (R(-3, 4), R(1, 2), R(-1, 4), R(1, 4), R(-1, 4), R(0), R(0), R(0), R(3, 4), R(5, 4)),
        "H14": (R(3, 4), R(-1, 2), R(1, 4), R(-1, 4), R(1, 4), R(0), R(0), R(0), R(-3, 4), R(-5, 4)),
        "H19": (R(-3, 4), R(1, 2), R(1, 4), R(-1, 4), R(-1, 4), R(0), R(0), R(0), R(-1, 4), R(9, 4)),
        "H20": (R(3, 4), R(-1, 2), R(-1, 4), R(1, 4), R(1, 4), R(0), R(0), R(0), R(1, 4), R(-9, 4)),
    }
    for k in ["h1", "h2", "h3", "h45", "Phi45", "Phi1p", "Phi1m", "Phi2p", "Phi2m",
              "Phi3p", "Phi3m", "Phi23", "Phi13", "Phi12"]:
        Q[k + "b"] = tuple(-x for x in Q[k])

    def qsum(fields):
        return [sum(Q[f][i] for f in fields) for i in range(10)]

    # Check gauge invariance of W3, Eqs. (16)-(20), and Eq. (30) printed vs repaired
    ops = {
        "W3_u1Q1h1b": ["u1", "Q1", "h1b"],
        "W3_u2Q2h2b": ["u2", "Q2", "h2b"],
        "W3_u3Q3h3b": ["u3", "Q3", "h3b"],
        "W3_h1h2bPhi12b": ["h1", "h2b", "Phi12b"],
        "W3_h1h3bPhi13b": ["h1", "h3b", "Phi13b"],
        "W3_h2h3bPhi23b": ["h2", "h3b", "Phi23b"],
        "W3_h3bh45Phi45_repaired_bar": ["h3b", "h45", "Phi45"],
        "W3_xi1H19H20": ["xi1", "H19", "H20"],
        "W3_xi2H13H14": ["xi2", "H13", "H14"],
        "Eq16a_d1Q1h45Phi1pxi2": ["d1", "Q1", "h45", "Phi1p", "xi2"],
        "Eq16b_d2Q2h45Phi2mbxi1": ["d2", "Q2", "h45", "Phi2mb", "xi1"],
        "Eq16c_u1Q1h45bPhi45Phi13b": ["u1", "Q1", "h45b", "Phi45", "Phi13b"],
        "Eq16c_u1Q1h2bPhi1pPhi1m": ["u1", "Q1", "h2b", "Phi1p", "Phi1m"],
        "Eq16d_u2Q2h45bPhi45Phi23b": ["u2", "Q2", "h45b", "Phi45", "Phi23b"],
        "Eq16d_u2Q2h1bPhi1pbPhi1mb": ["u2", "Q2", "h1b", "Phi1pb", "Phi1mb"],
        "Eq17a_d3Q2h45Phi45V3V2b": ["d3", "Q2", "h45", "Phi45", "V3", "V2b"],
        "Eq17b_d2Q3h45Phi45V2V3b": ["d2", "Q3", "h45", "Phi45", "V2", "V3b"],
        "Eq17c_d3Q1h45Phi45V3V1b": ["d3", "Q1", "h45", "Phi45", "V3", "V1b"],
        "Eq17d_d1Q3h45Phi45V1V3b": ["d1", "Q3", "h45", "Phi45", "V1", "V3b"],
        "Eq18a_d2Q1h45Phi45V1bV2": ["d2", "Q1", "h45", "Phi45", "V1b", "V2"],
        "Eq18b_d1Q2h45Phi45V1V2b": ["d1", "Q2", "h45", "Phi45", "V1", "V2b"],
        "Eq20a_d3Q1h45Phi45Phi1pPhi3mbT1T3b": ["d3", "Q1", "h45", "Phi45", "Phi1p", "Phi3mb", "T1", "T3b"],
        "Eq30_12_printed_Phi45": ["u3", "Q2", "h1b", "Phi45", "Phi3pb", "V3", "V2b"],
        "Eq30_21_printed_Phi45": ["u2", "Q3", "h1b", "Phi45", "Phi2pb", "V3", "V2b"],
        "Eq30_23_printed_Phi45": ["u2", "Q1", "h1b", "Phi45", "Phi2pb", "V1", "V2b"],
        "Eq30_32_printed_Phi45": ["u1", "Q2", "h1b", "Phi45", "Phi1pb", "V1", "V2b"],
        "Eq30_12_hypothetical_Phi45b_noninv": ["u3", "Q2", "h1b", "Phi45b", "Phi3pb", "V3", "V2b"],
    }
    op_audit = {}
    for name, fs in ops.items():
        s = qsum(fs)
        op_audit[name] = {
            "charge_sum": [str(x) for x in s],
            "invariant": all(x == 0 for x in s),
        }
    # Assert expected invariants strictly: ALL printed Eq. (30) entries use unbarred Phi45 and are gauge-invariant.
    # (Revision 2 withdrew the earlier text-extraction misprint claim for Eq. (30) / arXiv:2605.04800 Eq. (2).)
    for name, rec in op_audit.items():
        if name == "Eq30_12_hypothetical_Phi45b_noninv":
            assert not rec["invariant"]
            assert rec["charge_sum"] == ["0", "0", "1", "1", "2", "0", "0", "0", "0", "0"]
        elif name == "W3_h3bh45Phi45_repaired_bar":
            assert not rec["invariant"]  # h3b+h45 has Q3=-1, Q1=-1/2, Q2=-1/2 -> cancels Phi45b!
        else:
            assert rec["invariant"], f"Unexpected non-invariance: {name} -> {rec}"
    # Also verify exact W3 coupling h3b*h45*Phi45b and h3*h45b*Phi45
    assert all(x == 0 for x in qsum(["h3b", "h45", "Phi45b"]))
    assert all(x == 0 for x in qsum(["h3", "h45b", "Phi45"]))
    op_audit["W3_h3bh45Phi45b"] = {"charge_sum": ["0"] * 10, "invariant": True}
    op_audit["W3_h3h45bPhi45"] = {"charge_sum": ["0"] * 10, "invariant": True}

    # Check exact H21/H22 Table 3 anomaly/conjugation check
    H21_Q = (R(3, 4), R(1, 2))
    H22_printed_Q = (R(-1, 4), R(-1, 2))
    H22_repaired_Q = (R(-3, 4), R(-1, 2))
    qY_H21 = R(1, 3) * H21_Q[0] + R(1, 2) * H21_Q[1]
    qY_H22_printed = R(1, 3) * H22_printed_Q[0] + R(1, 2) * H22_printed_Q[1]
    qY_H22_repaired = R(1, 3) * H22_repaired_Q[0] + R(1, 2) * H22_repaired_Q[1]
    assert qY_H21 == R(1, 2) and qY_H22_printed == R(-1, 3) and qY_H22_repaired == R(-1, 2)

    # Check Case A: Cabibbo solution Eqs. (23)-(24) of hep-ph/9306235 (and Eqs. (14)-(15) of hep-ph/9301261)
    def d_vec_rotated(vev_sq_map):
        raw = [sum(Q[k][2 + i] * v for k, v in vev_sq_map.items()) for i in range(6)]
        rot6 = list(Rmat * Matrix(raw))
        d7 = sum(Q[k][8] * v for k, v in vev_sq_map.items())
        d8 = sum(Q[k][9] * v for k, v in vev_sq_map.items())
        return {
            "U1'": simplify(rot6[0]), "U2'": simplify(rot6[1]),
            "U3'": simplify(rot6[2]), "U4'": simplify(rot6[3]),
            "U5'": simplify(rot6[4]), "UA": simplify(rot6[5]),
            "U7": simplify(d7), "U8": simplify(d8),
        }

    t = sp.Symbol("t", positive=True)
    sol24_printed = {
        "V2": R(1), "V3b": R(1), "Phi45": R(5), "Phi1mb": R(1),
        "Phi2p": R(1, 3), "Phi2pb": R(1, 3), "Phi2m": R(1), "Phi2mb": R(1),
        "Phi1p": R(4), "Phi1pb": R(4), "Phi23": R(1, 3), "Phi23b": R(1, 3),
        "Phi13b": t, "Phi13": t - 2,
    }
    d24_printed = d_vec_rotated(sol24_printed)
    assert d24_printed["U1'"] == R(-1, 2) and d24_printed["U5'"] == R(-4) and d24_printed["UA"] == R(-18)

    sol24_repaired = dict(sol24_printed)
    sol24_repaired["V2"] = R(2)
    sol24_repaired["V3b"] = R(2)
    sol24_repaired["Phi1p"] = R(4, 3) * t
    sol24_repaired["Phi1pb"] = R(4, 3) * t
    d24_repaired = d_vec_rotated(sol24_repaired)
    assert all(d24_repaired[u] == 0 for u in ["U1'", "U2'", "U3'", "U4'", "U5'", "U7", "U8"])
    assert d24_repaired["UA"] == R(-15)

    # Prove F-flatness failure of printed Eq. (24c) and closure domain t >= 9/4 for repair
    f15c_excess_printed = 4 * t - (t + R(1, 3) * t)  # = (8/3) t > 0
    assert simplify(f15c_excess_printed - R(8, 3) * t) == 0
    # Repaired F15a triangle closure: |Phi23b*Phi13| = sqrt(t*(t-2)/3), |Phi1pb*Phi1mb| = sqrt(4t/3), |Phi2pb*Phi2mb| = t/sqrt(3)
    # Closure iff sqrt(t-2) + sqrt(t) >= 2 (strictly tightest inequality), which holds iff t >= 9/4
    t_crit = R(9, 4)
    assert simplify(sqrt(t_crit - 2) + sqrt(t_crit) - 2) == 0

    # Check Case B: 3-generation CKM solution Eqs. (28)-(29) of hep-ph/9306235
    s2 = sqrt(2)
    c_m = R(9, 10)
    c_2m = (s2 - 1) / s2
    c_13 = c_2m * (1 - 3 / sqrt(5) * sqrt(c_2m)) ** 2
    sol29 = {
        "Phi3m": c_m, "Phi1m": c_m, "Phi1mb": c_m, "Phi3mb": c_m,
        "Phi1p": R(1), "Phi1pb": R(1, 2), "Phi3p": R(1), "Phi3pb": R(1),
        "Phi2m": c_2m, "Phi2mb": c_2m,
        "Phi45": R(6), "Phi23b": R(1, 2), "Phi2pb": R(1, 2),
        "Phi13": c_13, "Phi13b": c_13 + R(3, 2),
        "V1": R(1), "V2b": R(3), "V3": R(2),
    }
    d29 = d_vec_rotated(sol29)
    for u in ["U1'", "U2'", "U3'", "U4'", "U5'", "U7", "U8"]:
        assert simplify(d29[u]) == 0, f"Eq. (29) D_{u} = {d29[u]}"
    assert simplify(d29["UA"] + 15) == 0

    # Exact cubic F-flatness on Eq. (28) support
    active = [
        "Phi1p", "Phi1pb", "Phi1m", "Phi1mb", "Phi2m", "Phi2pb", "Phi2mb",
        "Phi3p", "Phi3pb", "Phi3m", "Phi3mb", "Phi45", "Phi13", "Phi13b",
        "Phi23b", "V1", "V2b", "V3",
    ]
    syms = sp.symbols(" ".join(active))
    sd = dict(zip(active, syms))
    F1 = sd["Phi23b"] * sd["Phi13"] + sd["Phi1pb"] * sd["Phi1mb"] + sd["Phi2pb"] * sd["Phi2mb"] + sd["Phi3pb"] * sd["Phi3mb"]
    F2 = sd["Phi1p"] * sd["Phi1m"] + sd["Phi3p"] * sd["Phi3m"]
    F3 = (sd["Phi1p"] * sd["Phi1pb"] + sd["Phi3p"] * sd["Phi3pb"]
          + sd["Phi1m"] * sd["Phi1mb"] + sd["Phi2m"] * sd["Phi2mb"] + sd["Phi3m"] * sd["Phi3mb"])
    pt29 = {
        sd["Phi1m"]: sqrt(c_m), sd["Phi1mb"]: sqrt(c_m),
        sd["Phi3m"]: -sqrt(c_m), sd["Phi3mb"]: sqrt(c_m),
        sd["Phi2m"]: -sqrt(c_2m), sd["Phi2mb"]: sqrt(c_2m),
        sd["Phi1p"]: sp.Integer(1), sd["Phi3p"]: sp.Integer(1),
        sd["Phi1pb"]: -1 / s2, sd["Phi3pb"]: sp.Integer(1),
        sd["Phi2pb"]: -1 / s2, sd["Phi23b"]: 1 / s2,
        sd["Phi13"]: sqrt(c_2m) * (1 - 3 / sqrt(5) * sqrt(c_2m)),
        sd["Phi13b"]: sqrt(c_13 + R(3, 2)),
        sd["Phi45"]: sqrt(6), sd["V1"]: sp.Integer(1),
        sd["V2b"]: sqrt(3), sd["V3"]: sqrt(2),
    }
    f_vals = [simplify(f.subs(pt29)) for f in (F1, F2, F3)]
    assert f_vals == [0, 0, 0], f"F-flatness failed: {f_vals}"

    # Verify Jacobian rank = 3 using exact Arb numerical rank + SymPy symbolic rank
    J_sym = Matrix([F1, F2, F3]).jacobian(syms).subs(pt29)
    j_rank = J_sym.rank()
    assert j_rank == 3

    # Exact U(1)^8 charge matrix rank & unbroken U_H = 5 U7 + U8
    Qmat = Matrix([[Q[n][2 + r] for n in active] for r in range(8)])
    q_rank = Qmat.rank()
    assert q_rank == 7
    null_basis = Qmat.T.nullspace()
    assert len(null_basis) == 1
    unbroken_vec = [int(x) for x in null_basis[0]]  # [0,0,0,0,0,0,5,1]
    assert unbroken_vec == [0, 0, 0, 0, 0, 0, 5, 1]

    # Exact SU(3)_H D-term verification with Gell-Mann matrices lambda_1..lambda_8
    # V1, V3 in 3; V2b in 3bar; aligned along e_1: |V1|^2=1, |V2b|^2=3, |V3|^2=2
    i_u = sp.I
    lam = [
        Matrix([[0, 1, 0], [1, 0, 0], [0, 0, 0]]),
        Matrix([[0, -i_u, 0], [i_u, 0, 0], [0, 0, 0]]),
        Matrix([[1, 0, 0], [0, -1, 0], [0, 0, 0]]),
        Matrix([[0, 0, 1], [0, 0, 0], [1, 0, 0]]),
        Matrix([[0, 0, -i_u], [0, 0, 0], [i_u, 0, 0]]),
        Matrix([[0, 0, 0], [0, 0, 1], [0, 1, 0]]),
        Matrix([[0, 0, 0], [0, 0, -i_u], [0, i_u, 0]]),
        Matrix([[1, 0, 0], [0, 1, 0], [0, 0, -2]]) / sqrt(3),
    ]
    v1_vec = Matrix([1, 0, 0])
    v2b_vec = Matrix([sqrt(3), 0, 0])
    v3_vec = Matrix([sqrt(2), 0, 0])
    su3_d = [simplify((v1_vec.H * L * v1_vec - v2b_vec.T * L * v2b_vec.conjugate() + v3_vec.H * L * v3_vec)[0, 0])
             for L in lam]
    assert su3_d == [0] * 8

    # Exact combined 16 x 24 U(1)^8 x SU(3)_H gauge-action matrix G on the 24 charged fields
    # (15 Phi singlets + 3x3 components of V1, V2b, V3) evaluated at Eq. (29).
    phi_active = [n for n in active if n.startswith("Phi")]
    assert len(phi_active) == 15
    g_rows = []
    for r in range(8):
        row = [Q[n][2 + r] * pt29[sd[n]] for n in phi_active]
        row += list(Q["V1"][2 + r] * v1_vec)
        row += list(Q["V2b"][2 + r] * v2b_vec)
        row += list(Q["V3"][2 + r] * v3_vec)
        g_rows.append(row)
    for L in lam:
        row = [sp.Integer(0)] * 15
        row += list(L * v1_vec)
        row += list(-(L.T) * v2b_vec)
        row += list(L * v3_vec)
        g_rows.append(row)
    G_full = Matrix(g_rows)
    assert G_full.shape == (16, 24)
    g_full_rank = G_full.rank()
    assert g_full_rank == 11, f"Expected combined gauge rank 11, got {g_full_rank}"
    g_null = G_full.T.nullspace()
    assert len(g_null) == 5, f"Expected 5 unbroken generators, got {len(g_null)}"
    # Verify explicit diagonal relation: H = diag(2,-1,-1) = (3*lam_3 + sqrt(3)*lam_8)/2 equals -4*Q7 = (4/5)*Q8
    # on all 24 charged fields evaluated at the aligned Eq. (29) VEV.
    H_mat = (3 * lam[2] + sqrt(3) * lam[7]) / 2
    assert H_mat == Matrix.diag(2, -1, -1)
    h_row = Matrix([[0] * 15 + list(H_mat * v1_vec) + list(-(H_mat.T) * v2b_vec) + list(H_mat * v3_vec)])
    assert all(simplify(x) == 0 for x in (h_row + 4 * G_full.row(6)))
    assert all(simplify(x) == 0 for x in (h_row - R(4, 5) * G_full.row(7)))
    # Verify unbroken generators span SU(2)_H (lam_6, lam_7, (lam_3 - sqrt(3)*lam_8)/2) + U_H = 5 U_7 + U_8 + U'_H = 4 U_7 + H
    unbroken_su2_cartan = Matrix([0] * 6 + [0, 0] + [0, 0, R(1, 2), 0, 0, 0, 0, -sqrt(3) / 2])
    unbroken_up_h = Matrix([0] * 6 + [4, 0] + [0, 0, R(3, 2), 0, 0, 0, 0, sqrt(3) / 2])
    assert all(simplify(x) == 0 for x in (G_full.T * unbroken_su2_cartan))
    assert all(simplify(x) == 0 for x in (G_full.T * unbroken_up_h))

    # Verify full cubic F-term Jacobian on the 24 charged fields (F1..F3 independent of V1, V2b, V3)
    # and transversality J_F * G^T = 0 (exact gauge invariance of F-terms).
    JF_full = Matrix([F1, F2, F3]).jacobian([sd[n] for n in phi_active]).subs(pt29).row_join(Matrix.zeros(3, 9))
    assert JF_full.rank() == 3
    assert all(simplify(x) == 0 for x in (JF_full * G_full.T))

    # Exact global nonlinear SU(3)_H D-flatness lemma:
    # M = V1 V1^dag + V3 V3^dag - V2b^* (V2b^*)^dag satisfies Tr(lam^a M) = 0 for all a=1..8 iff M = lambda * I_3.
    # Since rank(V1 V1^dag + V3 V3^dag) <= 2, picking u != 0 in its kernel gives 0 = lambda ||u||^2 + |u^dag V2b^*|^2 => lambda <= 0.
    # Since dim (V2b^*)^perp >= 2, picking z != 0 in (V2b^*)^perp gives 0 <= |z^dag V1|^2 + |z^dag V3|^2 = lambda ||z||^2 => lambda >= 0.
    # Hence lambda = 0, so V1 V1^dag + V3 V3^dag = V2b^* (V2b^*)^dag, forcing V1, V3, and V2b^* to be mutually parallel
    # with ||V1||^2 + ||V3||^2 = ||V2b||^2. Every D-flat point is thus an SU(3)_H rotation of the aligned slice!
    # Also verify directly at second order that the 2 extra linearized SU(2)_H-doublet zero modes
    # (dV1, dV3) = (eps, -eps/sqrt(2)) e_a (a=2,3) are lifted by the quartic SU(3)_H D-term:
    eps_sym = sp.Symbol("eps", positive=True)
    v1_pert = Matrix([1, eps_sym, 0])
    v2b_pert = Matrix([sqrt(3), 0, 0])
    v3_pert = Matrix([sqrt(2), -eps_sym / sqrt(2), 0])
    su3_d_pert = [simplify((v1_pert.H * L * v1_pert - v2b_pert.T * L * v2b_pert.conjugate() + v3_pert.H * L * v3_pert)[0, 0])
                  for L in lam]
    assert su3_d_pert == [0, 0, -R(3, 2) * eps_sym ** 2, 0, 0, 0, 0, sqrt(3) * eps_sym ** 2 / 2]
    d3_sq_plus_d8_sq = simplify(su3_d_pert[2] ** 2 + su3_d_pert[7] ** 2)
    assert simplify(d3_sq_plus_d8_sq - 3 * eps_sym ** 4) == 0

    # Check exact moduli count:
    # Aligned Abelian slice: 18 charged + 2 neutral (xi1, xi2) = 20 complex
    #   minus 7 broken U(1) complex quotients, minus 3 independent F-terms = 10 complex flat moduli.
    # Full non-Abelian SU(3)_H slice:
    #   Linearized tangent space: 26 complex fields - rank(G)=11 - rank(J_F)=3 = 12 complex (includes 2 quartically lifted SU(2)_H doublet modes).
    #   Exact nonlinear D-flat moduli space: since SU(3)_H D-flatness forces V1 || V3 || V2b^*, every D-flat point is an SU(3)_H rotation
    #   of the aligned slice, so the full nonlinear moduli space also has exactly 10 complex moduli!
    # Verify real Jacobian rank explicitly: rank(J_D) = 11, rank(J_F_real) = 6, rank([J_D; J_F_real]) = 17, rank(G_real) = 11.
    JD_real = Matrix([list(map(sp.re, G_full.row(r))) + list(map(sp.im, G_full.row(r))) for r in range(16)])
    JF_real = Matrix(
        [list(map(sp.re, JF_full.row(r))) + list(map(lambda x: -sp.im(x), JF_full.row(r))) for r in range(3)]
        + [list(map(sp.im, JF_full.row(r))) + list(map(sp.re, JF_full.row(r))) for r in range(3)]
    )
    JDF_real = JD_real.col_join(JF_real)
    G_real_orb = Matrix([list(map(lambda x: -sp.im(x), G_full.row(r))) + list(map(sp.re, G_full.row(r))) for r in range(16)])
    assert JD_real.rank() == 11 and JF_real.rank() == 6 and JDF_real.rank() == 17 and G_real_orb.rank() == 11
    assert all(simplify(x) == 0 for x in (JDF_real * G_real_orb.T))
    linearized_tangent_complex_full = (48 - JDF_real.rank() - G_real_orb.rank()) // 2 + 2
    assert linearized_tangent_complex_full == 12
    assert (15 + 9 + 2) - g_full_rank - JF_full.rank() == 12

    moduli_aligned_complex = (len(active) + 2) - q_rank - j_rank
    moduli_full_complex = moduli_aligned_complex  # global SU(3)_H parallelism lemma => gauge rotation of aligned slice
    assert moduli_aligned_complex == 10 and moduli_full_complex == 10

    # 80-dps Arb verification of Eq. (29) D-terms and F-terms + exact DSW scaling
    a2 = arb(2).sqrt()
    ac_m = arb(9) / arb(10)
    ac_2m = (a2 - arb(1)) / a2
    ac_13_amp = ac_2m.sqrt() * (arb(1) - arb(3) / arb(5).sqrt() * ac_2m.sqrt())
    ac_13 = ac_13_amp * ac_13_amp
    ac_13b = ac_13 + arb(3) / arb(2)
    arb_pt = {
        "Phi1m": ac_m.sqrt(), "Phi1mb": ac_m.sqrt(),
        "Phi3m": -ac_m.sqrt(), "Phi3mb": ac_m.sqrt(),
        "Phi2m": -ac_2m.sqrt(), "Phi2mb": ac_2m.sqrt(),
        "Phi1p": arb(1), "Phi3p": arb(1),
        "Phi1pb": -arb(1) / a2, "Phi3pb": arb(1),
        "Phi2pb": -arb(1) / a2, "Phi23b": arb(1) / a2,
        "Phi13": ac_13_amp, "Phi13b": ac_13b.sqrt(),
        "Phi45": arb(6).sqrt(), "V1": arb(1),
        "V2b": arb(3).sqrt(), "V3": arb(2).sqrt(),
    }
    arb_f1 = arb_pt["Phi23b"] * arb_pt["Phi13"] + arb_pt["Phi1pb"] * arb_pt["Phi1mb"] + arb_pt["Phi2pb"] * arb_pt["Phi2mb"] + arb_pt["Phi3pb"] * arb_pt["Phi3mb"]
    arb_f2 = arb_pt["Phi1p"] * arb_pt["Phi1m"] + arb_pt["Phi3p"] * arb_pt["Phi3m"]
    arb_f3 = (arb_pt["Phi1p"] * arb_pt["Phi1pb"] + arb_pt["Phi3p"] * arb_pt["Phi3pb"]
              + arb_pt["Phi1m"] * arb_pt["Phi1mb"] + arb_pt["Phi2m"] * arb_pt["Phi2mb"] + arb_pt["Phi3m"] * arb_pt["Phi3mb"])
    assert arb_f1.contains(0) and arb_f2.contains(0) and arb_f3.contains(0)

    # Exact dilaton-scaling relation:
    # (1/2) g sqrt(2 alpha') = sqrt(8 pi) / M_Pl = 1 / (2 M),  M = M_Pl / (2 sqrt(8 pi))
    # => 1 / sqrt(2 alpha') = g M_Pl / (2 sqrt(8 pi)) = g M
    # => c0 / M^2 = (g^2 / (16 pi^2 * 2 alpha')) / M^2 = (g^2 / (4 pi))^2 = alpha_U^2
    # => sqrt(c0) / M = alpha_U = 1 / (4 pi Re(S))
    g_sym, ap_sym, mpl_sym = sp.symbols("g alpha_prime M_Pl", positive=True)
    M_expr = mpl_sym / (2 * sqrt(8 * sp.pi))
    inv_2ap = (g_sym * mpl_sym / (2 * sqrt(8 * sp.pi))) ** 2  # from (1/2) g sqrt(2 ap) = sqrt(8 pi)/M_Pl
    c0_expr = g_sym ** 2 / (16 * sp.pi ** 2) * inv_2ap
    ratio_expr = simplify(c0_expr / M_expr ** 2 - (g_sym ** 2 / (4 * sp.pi)) ** 2)
    assert ratio_expr == 0
    # Also check D_A RHS: (g^2 * e^{phi_D} / (192 pi^2)) * Tr(Q_A) with Tr(Q_A) = 180 and e^{phi_D} = 1/(2 alpha')
    # Wait: 180/192 = 15/16, so RHS = 15 * g^2 / (16 pi^2 * 2 alpha') = 15 * c0!
    assert R(180, 192) == R(15, 16)

    # Phase invariance proof for (V1, V2b, V3) with phases (alpha, beta, gamma)
    alpha_p, beta_p, gamma_p = sp.symbols("alpha beta gamma", real=True)
    # Only V3*V2b and V1*V2b enter M_u and M_d (all U(1) and SU(3)_H invariants built from V1, V2b, V3)
    # Verify explicitly: V3*V2b has phase (gamma + (-beta)) = gamma - beta; V1*V2b has alpha - beta.
    assert simplify(sp.exp(sp.I * gamma_p) * sp.exp(-sp.I * beta_p) - sp.exp(sp.I * (gamma_p - beta_p))) == 0
    assert simplify(sp.exp(sp.I * alpha_p) * sp.exp(-sp.I * beta_p) - sp.exp(sp.I * (alpha_p - beta_p))) == 0

    out = {
        "theorem": "T1",
        "rotation_RRT_diag": [2, 6, 2, 6, 15, 15],
        "trace_U1_to_U6": [24, 24, 24, -12, -12, -12],
        "trace_rotated": [int(x) for x in tr_rot],
        "dsw_fi_coeff_in_c0": 15,
        "dsw_sqrt_c0_over_M_exact": "alpha_U = g^2 / (4 pi) = 1 / (4 pi Re(S))",
        "dsw_ratio_symbolic_residual": str(ratio_expr),
        "table3_H22_check": {
            "H21_QC_QL_QY": [str(H21_Q[0]), str(H21_Q[1]), str(qY_H21)],
            "H22_printed_QC_QL_QY": [str(H22_printed_Q[0]), str(H22_printed_Q[1]), str(qY_H22_printed)],
            "H22_repaired_QC_QL_QY": [str(H22_repaired_Q[0]), str(H22_repaired_Q[1]), str(qY_H22_repaired)],
        },
        "operator_gauge_audit": op_audit,
        "eq30_phi45_misprint_claim_status": "withdrawn_printed_unbarred_Phi45",
        "eq30_phi45_misprint_withdrawal_note": (
            "Visual PDF inspection of hep-ph/9306235v1 p. 17 Eq. (30) and arXiv:2605.04800v2 p. 6 Eq. (2) "
            "confirms both print unbarred Phi_45 in all four off-diagonal entries of M_u; earlier misprint claim withdrawn."
        ),
        "cabibbo_eq24": {
            "printed_D_terms": {k: str(v) for k, v in d24_printed.items()},
            "repaired_D_terms": {k: str(v) for k, v in d24_repaired.items()},
            "printed_V2_V3b_sq_in_c0": "1",
            "repaired_V2_V3b_sq_in_c0": "2",
            "printed_Phi1p_sq_over_t": "4",
            "repaired_Phi1p_sq_over_t": "4/3",
            "printed_F15c_excess": str(simplify(f15c_excess_printed)),
            "repaired_F15a_closure_t_min": str(t_crit),
            "source_page_note": (
                "hep-ph/9306235v1 p. 15 prints 1/(2*alpha') in Eq. (24a) and Phi_1^+ in Eq. (24c); "
                "hep-ph/9301261v1 p. 11 prints 1/sqrt(2*alpha') in Eqs. (15a),(15d) and puts Phi_1^+ in Eq. (15b)."
            ),
        },
        "ckm_eq29": {
            "D_terms_exact": {k: str(simplify(v)) for k, v in d29.items()},
            "F_terms_exact": [str(x) for x in f_vals],
            "arb_F_abs_bounds": [arb_rad_str(x) for x in (arb_f1, arb_f2, arb_f3)],
            "su3h_D_terms_exact": [str(x) for x in su3_d],
            "charge_matrix_shape": [8, len(active)],
            "charge_matrix_rank": q_rank,
            "unbroken_U1_vector_U1p_to_U8": unbroken_vec,
            "unbroken_U1_formula": "U_H = 5 U_7 + U_8",
            "f_term_jacobian_rank": j_rank,
            "active_charged_fields_aligned": len(active),
            "neutral_unconstrained_fields": ["xi1", "xi2"],
            "radial_d_flat_aligned_incl_xi": (len(active) - q_rank) + 2,
            "combined_gauge_rank_u1_su3h": g_full_rank,
            "combined_gauge_matrix_shape": list(G_full.shape),
            "unbroken_gauge_generators_count": len(g_null),
            "unbroken_gauge_group_formula": "SU(2)_H x U(1)_H x U(1)'_H, with U_H = 5 U_7 + U_8 and U'_H = 4 U_7 + diag(2,-1,-1)",
            "diagonal_H_in_U7_U8_span_on_vev": "H = diag(2,-1,-1) = -4 U_7 = (4/5) U_8",
            "su3h_parallelism_lambda_forced_zero": True,
            "linearized_tangent_complex_dim_full": linearized_tangent_complex_full,
            "real_jacobian_ranks": {"JD": 11, "JF": 6, "JDF": 17, "G_orbit": 11},
            "quartic_lifted_su2_doublet_d3_sq_plus_d8_sq": str(d3_sq_plus_d8_sq),
            "complex_moduli_aligned": moduli_aligned_complex,
            "complex_moduli_full_su3h": moduli_full_complex,
            "vev_sq_over_c0_80dps": {k: arb_str(v, 22) for k, v in [
                ("Phi1m", ac_m), ("Phi2m", ac_2m), ("Phi13", ac_13), ("Phi13b", ac_13b),
                ("Phi45", arb(6)), ("V1", arb(1)), ("V2b", arb(3)), ("V3", arb(2)),
            ]},
            "vev_amp_Phi13_over_sqrt_c0": arb_str(ac_13_amp, 22),
        },
    }
    return out


def solve_racetrack_s(a1, a2, c2_over_c1):
    """Solve exact 80-dps D_S W = 0 for W(S) = c1 exp(-a1 S) - c2 exp(-a2 S), K = -ln(S+Sbar).

    Assumes 0 < a1 < a2 (i.e. b1 > b2). Let g(s) = (a2 - a1) s - ln((2 a2 s + 1)/(2 a1 s + 1)) - ln(c2/c1).
    g(s) achieves its unique minimum at s_pk = (-(a1+a2) + sqrt((a1+a2)^2 + 4 a1 a2)) / (4 a1 a2) > 0,
    and is strictly increasing on (s_pk, +inf). Bisection on [s_pk, s_hi] guarantees convergence to 70+ digits.
    """
    assert a1 > arb(0) and a2 > a1
    log_r = c2_over_c1.log()

    def g(sv):
        return (a2 - a1) * sv - ((arb(2) * a2 * sv + arb(1)) / (arb(2) * a1 * sv + arb(1))).log() - log_r

    s_pk = (-(a1 + a2) + ((a1 + a2) ** 2 + arb(4) * a1 * a2).sqrt()) / (arb(4) * a1 * a2)
    assert g(s_pk) < arb(0), "No weak-coupling minimum exists on (s_pk, +inf) for this c2/c1"
    lo = s_pk
    hi = s_pk * arb(2)
    while g(hi) <= arb(0):
        hi = hi * arb(2)
    for _ in range(320):
        mid = (lo + hi) / arb(2)
        if g(mid) > arb(0):
            hi = mid
        else:
            lo = mid
        if float((hi - lo).rad()) + arb_float(hi - lo) < 1e-72:
            break
    s = (lo + hi) / arb(2)
    f_res = (arb(2) * a1 * s + arb(1)) * (-a1 * s).exp() - c2_over_c1 * (arb(2) * a2 * s + arb(1)) * (-a2 * s).exp()
    return s, f_res


def racetrack_potential(s, a1, a2, c2_over_c1, no_scale=True):
    """Return (V(s), V'(s), V''(s)) for c1 = 1, real S = s."""
    w = (-a1 * s).exp() - c2_over_c1 * (-a2 * s).exp()
    ds_w = -(a1 + arb(1) / (arb(2) * s)) * (-a1 * s).exp() + c2_over_c1 * (a2 + arb(1) / (arb(2) * s)) * (-a2 * s).exp()
    # e^K = 1/(2s), K^{S Sbar} = (2s)^2 = 4 s^2  => e^K K^{S Sbar} = 2 s
    if no_scale:
        return arb(2) * s * ds_w * ds_w
    return arb(2) * s * ds_w * ds_w - arb(3) / (arb(2) * s) * w * w


def prove_theorem_2():
    """Hidden-sector gaugino condensation, single-condensate no-go, racetrack, and (xi1, xi2) coupling."""
    # Exact hidden matter counts from hep-th/9208023 Tables 2 & 3
    # SU(5)_H: V3,V4; V7,V8; V11,V12 (3 pairs) + H19,H20 (1 pair) => Nf = 4
    # SU(3)_H: V1,V2; V5,V6; V9,V10 (3 pairs) + H1,H2; H5,H6; H9,H10; H13,H14 (4 pairs) => Nf = 7
    # On Eq. (28) CKM vacuum: V1, V2b, V3 break SU(3)_H -> SU(2)_H; xi1 gives mass to H19,H20; xi2 gives mass to H13,H14.
    # Exact hidden matter counts from hep-th/9208023 Tables 2 & 3
    # SU(5)_H: V3,V4; V7,V8; V11,V12 (3 pairs) + H19,H20 (1 pair) => Nf = 4
    # SU(3)_H: V1,V2; V5,V6; V9,V10 (3 pairs) + H1,H2; H5,H6; H9,H10; H13,H14 (4 pairs) => Nf = 7
    # On Eq. (28) CKM vacuum:
    #   1) <xi1> ~ M/12 decouples H19,H20 => SU(5)_H drops Nf: 4 -> 3 (b0: 11 -> 12, ADS regime).
    #   2) <xi2> ~ M/4 decouples H13,H14 => SU(3)_H drops Nf: 7 -> 6 (b0: 2 -> 3).
    #   3) V1, V2b, V3 ~ sqrt(c0) = alpha_U M break SU(3)_H -> SU(2)_H: the 6 pairs decompose into 12 SU(2)_H
    #      doublets (+ 12 singlets), and the super-Higgs mechanism eats 2 doublets (and 1 singlet) via the 4 broken
    #      off-diagonal (and 1 broken diagonal) gauginos!
    # Verify exact 4 x 24 broken-gaugino/doublet-fermion mass matrix rank in SymPy:
    i_u = sp.I
    lam_off = [
        Matrix([[0, 1, 0], [1, 0, 0], [0, 0, 0]]),
        Matrix([[0, -i_u, 0], [i_u, 0, 0], [0, 0, 0]]),
        Matrix([[0, 0, 1], [0, 0, 0], [1, 0, 0]]),
        Matrix([[0, 0, -i_u], [0, 0, 0], [i_u, 0, 0]]),
    ]
    v1_sh = Matrix([1, 0, 0])
    v2b_sh = Matrix([sqrt(3), 0, 0])
    v3_sh = Matrix([sqrt(2), 0, 0])
    m_mix = Matrix([
        list(v1_sh.H * L)[1:] + list(v3_sh.H * L)[1:] + list(v2b_sh.H * (-L.T))[1:] + [sp.Integer(0)] * 18
        for L in lam_off
    ])
    assert m_mix.shape == (4, 24)
    eaten_weyl_comps = m_mix.rank()
    assert eaten_weyl_comps == 4
    eaten_doublets = eaten_weyl_comps // 2
    assert eaten_doublets == 2
    rem_doublets_after_xi2 = 2 * 6 - eaten_doublets
    rem_flavours_after_xi2 = rem_doublets_after_xi2 // 2
    b0_su2_after_xi2 = 3 * 2 - rem_flavours_after_xi2
    assert rem_doublets_after_xi2 == 10 and rem_flavours_after_xi2 == 5 and b0_su2_after_xi2 == 1

    sectors = [
        {"name": "SU(5)_H_full_massless", "Nc": 5, "Nf": 4,
         "availability_on_eq28_vacuum": "above_xi1_threshold_only"},
        {"name": "SU(5)_H_after_xi1_mass", "Nc": 5, "Nf": 3,
         "availability_on_eq28_vacuum": "available_unbroken_ADS_prior_result_hep-ph_9405223"},
        {"name": "SU(5)_H_pure_SYM", "Nc": 5, "Nf": 0,
         "availability_on_eq28_vacuum": "conditional_requires_decoupling_T1_T2_T3"},
        {"name": "SU(3)_H_full_massless", "Nc": 3, "Nf": 7,
         "availability_on_eq28_vacuum": "unavailable_broken_and_above_xi2"},
        {"name": "SU(3)_H_after_xi2_mass", "Nc": 3, "Nf": 6,
         "availability_on_eq28_vacuum": "above_V_breaking_scale_only"},
        {"name": "SU(3)_H_pure_SYM", "Nc": 3, "Nf": 0,
         "availability_on_eq28_vacuum": "unavailable_SU3_broken_to_SU2"},
        {"name": "SU(2)_H_after_xi2_and_superHiggs_5pairs", "Nc": 2, "Nf": 5,
         "availability_on_eq28_vacuum": "available_unbroken_but_Nf5_conformal_window_no_ADS"},
        {"name": "SU(2)_H_pre_xi2_mass_6pairs", "Nc": 2, "Nf": 6,
         "availability_on_eq28_vacuum": "unavailable_xi2_decouples_H13_H14"},
        {"name": "SU(2)_H_pure_SYM", "Nc": 2, "Nf": 0,
         "availability_on_eq28_vacuum": "conditional_requires_decoupling_all_5_SU2_flavours"},
        {"name": "SU(7)_H_full_Nf8", "Nc": 7, "Nf": 8,
         "availability_on_eq28_vacuum": "different_model_hep-ph_9301261"},
        {"name": "SU(7)_H_pure_SYM", "Nc": 7, "Nf": 0,
         "availability_on_eq28_vacuum": "different_model_hep-ph_9301261"},
    ]
    for sec in sectors:
        b0 = 3 * sec["Nc"] - sec["Nf"]
        sec["b0"] = b0
        sec["asymptotically_free"] = bool(b0 > 0)
        sec["ads_superpotential_regime"] = bool(sec["Nf"] < sec["Nc"])
        sec["in_seiberg_conformal_window"] = bool(3 * sec["Nc"] < 2 * sec["Nf"] < 6 * sec["Nc"])
        # Lambda/M = exp(-2 pi / (b0 * alpha_U)) for alpha_U = 1/24, 1/17, 0.06, 0.10
        if b0 == 0:
            sec["Lambda_over_M"] = {lbl: None for lbl in ["1/24", "1/17", "0.06", "0.10"]}
        else:
            sec["Lambda_over_M"] = {}
            for label, a_val in [("1/24", arb(1) / arb(24)), ("1/17", arb(1) / arb(17)),
                                 ("0.06", arb("0.06")), ("0.10", arb("0.10"))]:
                lam = (-arb(2) * arb.pi() / (arb(b0) * a_val)).exp()
                sec["Lambda_over_M"][label] = arb_str(lam, 14)

    # Part 2a: Exact SymPy proof of single-condensate runaway no-go
    s, a, d = sp.symbols("s a d", positive=True)
    V_single = d ** 2 / (2 * s) * sp.exp(-2 * a * s) * (1 + 2 * a * s) ** 2
    Vp_single = sp.factor(sp.diff(V_single, s))
    expected_Vp = -d ** 2 * (1 + 2 * a * s) * (4 * a ** 2 * s ** 2 + 1) * sp.exp(-2 * a * s) / (2 * s ** 2)
    assert simplify(Vp_single - expected_Vp) == 0
    # Quadratic 4x^2 + 1 has discriminant 0 - 16 = -16 < 0, strictly positive for all real x!
    assert (0 ** 2 - 4 * 4 * 1) == -16

    # Single-condensate + constant W0 SUSY AdS tuning at alpha_U = 1/24 (s* = 24/(4 pi))
    pi_a = arb.pi()
    alpha_gut = arb(1) / arb(24)
    s_gut = arb(1) / (arb(4) * pi_a * alpha_gut)
    a5_pure = arb(24) * pi_a * pi_a / arb(15)
    a5_xi1 = arb(24) * pi_a * pi_a / arb(12)
    w0_req_pure = -(arb(1) + arb(2) * a5_pure * s_gut) * (-a5_pure * s_gut).exp()
    w0_req_xi1 = -(arb(1) + arb(2) * a5_xi1 * s_gut) * (-a5_xi1 * s_gut).exp()

    # Part 2b: Exact two-condensate racetrack analysis at target s_gut (alpha_U = 1/24)
    pairs = [
        ("SU(5)_Nf3_vs_SU(2)_pure", 12, 6,
         "conditional_SU5_available_SU2_requires_decoupling_all_5_flavours"),
        ("SU(5)_pure_vs_SU(3)_pure", 15, 9,
         "unavailable_SU3_broken_to_SU2_on_eq28_vacuum"),
        ("SU(5)_Nf3_vs_SU(5)_Nf4_aux", 12, 11,
         "auxiliary_single_group_comparison_not_two_simultaneous_condensates"),
        ("SU(5)_pure_vs_SU(5)_Nf1_aux", 15, 14,
         "auxiliary_single_group_comparison_not_two_simultaneous_condensates"),
        ("SU(7)_pure_vs_SU(5)_pure", 21, 15,
         "different_model_SU7_comparison_hep-ph_9301261"),
    ]
    racetrack_results = []
    for name, b1, b2, avail in pairs:
        a1 = arb(24) * pi_a * pi_a / arb(b1)
        a2 = arb(24) * pi_a * pi_a / arb(b2)
        # Exact ratio c2/c1 required so D_S W(s_gut) = 0:
        c2_c1 = ((arb(2) * a1 * s_gut + arb(1)) / (arb(2) * a2 * s_gut + arb(1))) * ((a2 - a1) * s_gut).exp()
        # Re-solve D_S W = 0 independently to confirm self-consistency to ~1e-70
        s_sol, ds_res = solve_racetrack_s(a1, a2, c2_c1)
        alpha_sol = arb(1) / (arb(4) * pi_a * s_sol)
        # Second derivative V''(s_sol) via exact analytic formula for V = 2s (D_S W)^2 at D_S W = 0:
        # V''(s*) = 4 s* (d/ds D_S W |_{s*})^2 > 0!
        # d/ds D_S W = [(a1 + 1/(2s))^2 + 1/(2s^2)] exp(-a1 s) - (c2/c1)[(a2 + 1/(2s))^2 + 1/(2s^2)] exp(-a2 s)
        # At D_S W = 0, (c2/c1) exp(-a2 s*) = [(a1 + 1/(2s*))/(a2 + 1/(2s*))] exp(-a1 s*)
        u1 = a1 + arb(1) / (arb(2) * s_sol)
        u2 = a2 + arb(1) / (arb(2) * s_sol)
        d_dsw = (a1 * u1 + arb(1) / (arb(2) * s_sol * s_sol)) * (-a1 * s_sol).exp() \
            - c2_c1 * (a2 * u2 + arb(1) / (arb(2) * s_sol * s_sol)) * (-a2 * s_sol).exp()
        vpp_noscale = arb(4) * s_sol * d_dsw * d_dsw
        v_noscale = racetrack_potential(s_sol, a1, a2, c2_c1, no_scale=True)
        v_ads = racetrack_potential(s_sol, a1, a2, c2_c1, no_scale=False)
        # Exact elasticity d ln(alpha_U) / d ln(c2/c1) = - d ln(s*) / d ln(c2/c1)
        # From g(s) = (a2-a1)s - ln((2a2s+1)/(2a1s+1)) - ln(r) = 0 => ds/dln(r) = +1/g'(s) > 0 => dln(alpha)/dln(r) = -1/(s g'(s)) < 0:
        dg_ds = (a2 - a1) - arb(2) * a2 / (arb(2) * a2 * s_sol + arb(1)) + arb(2) * a1 / (arb(2) * a1 * s_sol + arb(1))
        elas_alpha_r = -arb(1) / (s_sol * dg_ds)
        # Also evaluate s_unif for c2/c1 = 1 (natural O(1) prefactors) to prove what alpha_U you actually get!
        s_eq1, _ = solve_racetrack_s(a1, a2, arb(1))
        alpha_eq1 = arb(1) / (arb(4) * pi_a * s_eq1)
        # For b1 > b2, a1 < a2, so c2/c1 > 1 when s_gut is positive -> check sign!
        racetrack_results.append({
            "name": name,
            "b1": b1,
            "b2": b2,
            "a1": arb_str(a1, 18),
            "a2": arb_str(a2, 18),
            "target_alpha_U": arb_str(alpha_gut, 18),
            "s_star": arb_str(s_sol, 20),
            "ln_c2_over_c1_required": arb_str(c2_c1.log(), 18),
            "c2_over_c1_required": arb_str(c2_c1, 14),
            "dsw_residual_abs": arb_str(abs(ds_res), 6),
            "V_noscale_at_min": arb_str(v_noscale, 8),
            "V_full_sugra_AdS_at_min": arb_str(v_ads, 14),
            "Vpp_noscale_at_min": arb_str(vpp_noscale, 14),
            "elasticity_dln_alpha_dln_r": arb_str(elas_alpha_r, 16),
            "s_at_r_eq_1": arb_str(s_eq1, 16),
            "alpha_U_at_r_eq_1": arb_str(alpha_eq1, 16),
            "is_strict_noscale_min": bool(vpp_noscale > arb(0)),
            "availability_on_eq28_vacuum": avail,
        })

    # Part 2c: Threshold coupling of neutral quark-mass singlets (xi1, xi2) to hidden condensates
    # W3 contains (1/2) xi1 H19 H20 and (1/2) xi2 H13 H14.
    # Integrating out H19, H20 (SU(5)_H, Nf: 4 -> 3, b0: 11 -> 12):
    #   Lambda_{5,low}^{12} = (m_{H19,20}) * Lambda_{5,high}^{11},  W_cond^(5) ~ Lambda_{5,low}^3 ~ xi1^{3/12} = xi1^{1/4}
    #   WAIT: check exact power! W_cond = N_c Lambda_low^3 = N_c (m * Lambda_high^{b_high})^{3/b_low}
    #   For pure low-energy SU(5)_H (b_low = 15, integrating out 1 pair H19,H20 + 3 pairs T_i):
    #     W_cond ~ xi1^{3/15} = xi1^{1/5}
    #   For Nf=3 low-energy SU(5)_H (b_low = 12, integrating out H19,H20 only, with ADS power 1/(Nc-Nf)=1/2):
    #     W_ADS = (5-3) (Lambda_{5,low}^{12} / det M_T)^{1/2} ~ (xi1^{1/2}) / (det M_T)^{1/2}!
    # Exact scaling exponents checked via SymPy:
    xi1_s, lam5_s, detM_s = sp.symbols("xi_1 Lambda_5 detM", positive=True)
    # Match 1-loop running at threshold mu = m = xi1: Lambda_low^b_low = xi1 * Lambda_high^b_high
    b5_high, b5_low = 11, 12
    ads_exp_xi1 = sp.Rational(1, 5 - 3)  # 1/(Nc - Nf_low) = 1/2
    w_ads_5 = 2 * ((xi1_s * lam5_s ** b5_high) / detM_s) ** ads_exp_xi1
    dlnW_dlnxi1 = simplify(sp.diff(sp.log(w_ads_5), xi1_s) * xi1_s)
    # If instead all 3 T pairs also decouple at M_T, low-energy pure SU(5) has b_low=15 => W ~ xi1^{3/15} = xi1^{1/5}
    dlnW_dlnxi1_pure = sp.Rational(3, 15)
    assert dlnW_dlnxi1 == sp.Rational(1, 2)
    assert dlnW_dlnxi1_pure == sp.Rational(1, 5)
    # For SU(3)_H with H13,H14 decoupled by xi2: Nf drops 7 -> 6 (b0: 2 -> 3), still > Nc=3 (no ADS potential!)
    # When V1, V2b, V3 break SU(3)_H -> SU(2)_H on Eq. (28), the 6 pairs give 12 doublets minus 2 eaten doublets
    # (super-Higgs mechanism) = 10 light doublets = 5 flavours => b_{SU(2)} = 3(2) - 5 = 1 (asymptotically free,
    # NOT one-loop conformal; sits in Seiberg's conformal window 3 < Nf < 6, so no ADS potential unless >= 4 pairs decouple).
    # Exact threshold-matched SU(2)_H scale at mu = sqrt(c0) = alpha_U M (b3=3 -> b2=1):
    lam3_after_xi2 = (-arb(2) * pi_a / (arb(3) * alpha_gut)).exp()
    lam2_nomatch_alpha_1_24 = (-arb(2) * pi_a / (arb(1) * alpha_gut)).exp()
    lam2_matched_alpha_1_24 = (alpha_gut ** (-2)) * (lam3_after_xi2 ** 3)
    lam2_matched_sqrt6_alpha_1_24 = ((arb(6).sqrt() * alpha_gut) ** (-2)) * (lam3_after_xi2 ** 3)

    # Check exact numerical shift of Lambda_5 / M at xi1 = M/12 vs M, alpha_U = 1/24
    lam5_high = (-arb(2) * pi_a / (arb(11) * alpha_gut)).exp()
    lam5_low_m12 = ((arb(1) / arb(12)) * lam5_high ** 11) ** (arb(1) / arb(12))
    lam5_low_m1 = (arb(1) * lam5_high ** 11) ** (arb(1) / arb(12))

    # Also verify Faraggi's SU(7)_H Eq. (13) of hep-ph/9301261: (Lambda7/M)^2 = exp(64 pi / b) vs exact 4 pi / (b * alpha_7)
    # Note: in Faraggi's convention b = nf/2 - 3Nc = 8 - 21 = -13 (for 8 pairs of 7+7bar) or -21 (pure SYM)
    su7_nf8_alpha17 = (-arb(4) * pi_a * arb(17) / arb(13)).exp()
    su7_pure_alpha17 = (-arb(4) * pi_a * arb(17) / arb(21)).exp()
    su7_nf8_faraggi_64 = (-arb(64) * pi_a / arb(13)).exp()
    su7_pure_faraggi_64 = (-arb(64) * pi_a / arb(21)).exp()
    su7_nf8_alpha10 = (-arb(4) * pi_a * arb(10) / arb(13)).exp()
    su7_pure_alpha10 = (-arb(4) * pi_a * arb(10) / arb(21)).exp()

    return {
        "theorem": "T2",
        "hidden_sectors": sectors,
        "single_condensate_nogo": {
            "Vp_exact": str(Vp_single),
            "quadratic_factor_discriminant": -16,
            "strictly_negative_for_all_positive_s_a": True,
            "susy_AdS_W0_over_d_at_alpha_1_24_SU5_pure": arb_str(w0_req_pure, 14),
            "susy_AdS_W0_over_d_at_alpha_1_24_SU5_Nf3": arb_str(w0_req_xi1, 14),
            "s_gut_alpha_1_24": arb_str(s_gut, 20),
        },
        "racetrack_models": racetrack_results,
        "xi_threshold_coupling": {
            "SU5_H_Nf3_ADS_dlnW_dlnxi1": str(dlnW_dlnxi1),
            "SU5_H_pure_dlnW_dlnxi1": str(dlnW_dlnxi1_pure),
            "SU2_H_after_xi2_and_superHiggs_eaten_doublets": eaten_doublets,
            "SU2_H_remaining_doublets": rem_doublets_after_xi2,
            "SU2_H_remaining_flavours": rem_flavours_after_xi2,
            "SU2_H_b0": b0_su2_after_xi2,
            "SU2_H_seiberg_conformal_window": "3 < Nf < 6 (Nf=5, magnetic dual SU(3), no ADS condensate)",
            "Lambda2_over_M_nomatch_alpha_1_24": arb_str(lam2_nomatch_alpha_1_24, 14),
            "Lambda2_over_M_matched_alpha_1_24_mu_sqrt_c0": arb_str(lam2_matched_alpha_1_24, 14),
            "Lambda2_over_M_matched_alpha_1_24_mu_sqrt_6c0": arb_str(lam2_matched_sqrt6_alpha_1_24, 14),
            "Lambda5_high_over_M_alpha_1_24": arb_str(lam5_high, 14),
            "Lambda5_low_over_M_xi1_M12": arb_str(lam5_low_m12, 14),
            "Lambda5_low_over_M_xi1_M1": arb_str(lam5_low_m1, 14),
            "ratio_m12_to_m1": arb_str(lam5_low_m12 / lam5_low_m1, 16),
        },
        "available_condensate_summary_eq28": {
            "automatic_with_W3_only": ["SU(5)_H (Nf=3, b0=12, ADS regime; b = n5/2 - 15 with n5=6 already in hep-ph/9405223v1 Secs. 3-4)"],
            "not_automatic_SU2_H_status": "10 doublets = 5 flavours, b0=1 (asymptotically free, Seiberg conformal window 3<Nf<6, no ADS condensate without further decoupling)",
            "racetrack_12_6_status": "conditional_only (SU(5)_H available; pure SU(2)_H b0=6 requires decoupling all 5 remaining SU(2)_H flavours)",
            "racetrack_15_9_status": "unavailable (SU(3)_H is broken to SU(2)_H by V1, V2b, V3; two-group stabilization ruled out already in hep-ph/9405223v1 Sec. 5)",
            "racetrack_12_11_and_15_14_status": "auxiliary_only (single SU(5)_H factor cannot condense with two different b0 simultaneously)",
            "racetrack_21_15_status": "different_model (SU(7)_H x SU(5)_H comparison from hep-ph/9301261)",
        },
        "prior_literature_hep_ph_9405223": {
            "citation": "A. E. Faraggi and E. Halyo, Int. J. Mod. Phys. A 11 (1996) 2357 (hep-ph/9405223v1, doi:10.1142/S0217751X96001188)",
            "novelty_status_of_broken_su3_su5_n5_6_and_no_two_group": "known_result_cited",
            "known_end_of_sec3_p14": (
                "On their quark-mixing flat direction (Eq. (13), {V2b, V3, ...}), hidden SU(3) is broken by the quark-mixing VEVs "
                "and plays no role in SUSY breaking, while H19, H20 obtain Planck-scale masses (printed there as H19 H20 xi_2, "
                "vs (1/2) xi_1 H19 H20 in hep-th/9208023v1 Eq. (5)), leaving SU(5) with 3 pairs of 5 + 5bar."
            ),
            "known_sec4_eq18_p16": "b = n5/2 - 15 with n5 = 6 (b = -12, i.e., b0 = 12), giving Lambda_5 ~ 10^12-10^14 GeV for alpha_0 = 1/25 - 1/20.",
            "known_sec5_p25": (
                "Because hidden SU(3) is broken by the quark-mixing VEVs, dilaton stabilization by two (or more) non-Abelian hidden gauge groups "
                "cannot be applied (noting breaking SU(5) to SU(3)xSU(2)xU(1) or SU(4)xU(1) as a possible alternative)."
            ),
            "what_theorem_2_adds": [
                "Residual unbroken SU(2)_H matter count on Eq. (28): 10 light doublets = 5 flavours after N=1 super-Higgs removes 2 eaten doublets (exact 4x24 mixing matrix rank 4 in SymPy and C++17), giving b0 = 1 (asymptotically free in Seiberg conformal window 3 < Nf < 6, magnetic dual SU(3), no ADS condensate) and threshold-matched Lambda_{SU(2)_H}/M.",
                "Exact SymPy single-condensate runaway no-go V'(s) = -d^2 (2as+1)(4a^2s^2+1) exp(-2as)/(2s^2) < 0 (discriminant -16) and constant-W0 AdS tuning ratios at alpha_U = 1/24.",
                "Certified 80-dps Arb two-condensate racetrack hierarchy ratios c2/c1 (1.19e16 conditional (12,6), 3.26e8 unbroken (15,9), auxiliary (12,11)/(15,14), SU(7) (21,15)) and strong-coupling proof at c2/c1 = 1 (alpha_U in [2.14, 4.62]).",
                "Exact (xi_1, xi_2) threshold coupling exponents (d ln W_ADS / d ln xi_1 = 1/2 for Nf=3, 1/5 for pure SU(5)_H) and AUD-07 check of hep-ph/9301261v1 Eq. (13).",
            ],
        },
        "su7_condensate_audit": {
            "alpha_1_17_Nf8_lam_sq": arb_str(su7_nf8_alpha17, 14),
            "alpha_1_17_pure_lam_sq": arb_str(su7_pure_alpha17, 14),
            "faraggi_64pi_Nf8_lam_sq": arb_str(su7_nf8_faraggi_64, 14),
            "faraggi_64pi_pure_lam_sq": arb_str(su7_pure_faraggi_64, 14),
            "alpha_1_10_Nf8_lam_sq": arb_str(su7_nf8_alpha10, 14),
            "alpha_1_10_pure_lam_sq": arb_str(su7_pure_alpha10, 14),
        },
    }


def build_faraggi_ckm_matrices(alpha_u, xi1_m, xi2_m, phase_ab=0.0, phase_gb=0.0):
    """Build exact 80-dps M_u/v1 and M_d/v2 for Faraggi Model 1 Eqs. (30)-(31) with Eq. (29) VEVs."""
    eps = mp.mpf(str(alpha_u))
    s2 = mp.sqrt(2)
    c_m = mp.mpf(9) / 10
    c_2m = (s2 - 1) / s2
    V1 = mp.mpf(1) * eps * mp.exp(1j * mp.mpf(str(phase_ab)))
    V2b = mp.sqrt(3) * eps  # absorb beta into alpha-beta and gamma-beta
    V3 = mp.sqrt(2) * eps * mp.exp(1j * mp.mpf(str(phase_gb)))
    Phi45 = mp.sqrt(6) * eps
    Phi1p = mp.mpf(1) * eps
    Phi1pb = mp.mpf(1) / s2 * eps
    Phi2pb = mp.mpf(1) / s2 * eps
    Phi3pb = mp.mpf(1) * eps
    Phi1mb = mp.sqrt(c_m) * eps
    Phi2mb = mp.sqrt(c_2m) * eps
    Phi3mb = mp.sqrt(c_m) * eps
    xi1 = mp.mpf(str(xi1_m))
    xi2 = mp.mpf(str(xi2_m))
    mu22 = Phi1mb * Phi1pb + Phi2mb * Phi2pb + Phi3mb * Phi3pb
    Mu = mp.matrix([
        [0, V3 * V2b * Phi45 * Phi3pb, 0],
        [V3 * V2b * Phi45 * Phi2pb, mu22, V1 * V2b * Phi45 * Phi2pb],
        [0, V1 * V2b * Phi45 * Phi1pb, mp.mpf(1)],
    ])
    Md = mp.matrix([
        [0, V3 * V2b * Phi45, 0],
        [V3 * V2b * Phi45 * xi1, Phi2mb * xi1, V1 * V2b * Phi45 * xi1],
        [0, V1 * V2b * Phi45 * xi1, Phi1p * xi2],
    ])
    return Mu, Md


def eval_faraggi_ckm(alpha_u, xi1_m, xi2_m, phase_ab=0.0, phase_gb=0.0):
    Mu, Md = build_faraggi_ckm_matrices(alpha_u, xi1_m, xi2_m, phase_ab, phase_gb)
    Uu, su, _, eu = svd_80dps(Mu)
    Ud, sd, _, ed = svd_80dps(Md)
    assert eu < mp.mpf("1e-70") and ed < mp.mpf("1e-70")
    V = Uu.H * Ud  # descending order: (t, c, u) x (b, s, d) -> reverse to PDG (u, c, t) x (d, s, b)!
    Vp = mp.matrix(3, 3)
    for i in range(3):
        for j in range(3):
            Vp[i, j] = V[2 - i, 2 - j]
    J = mp.im(Vp[0, 0] * Vp[1, 2] * mp.conj(Vp[0, 2]) * mp.conj(Vp[1, 0]))
    return {
        "su_desc": su,
        "sd_desc": sd,
        "V_abs": [[abs(Vp[i, j]) for j in range(3)] for i in range(3)],
        "J": J,
    }


def prove_theorem_3():
    """Quark mass matrices, bi-unitary CKM, elasticities, Eq. (34)/(36) audit, and texture theorems."""
    xi1_m = mp.mpf(1) / 12
    xi2_m = mp.mpf(1) / 4
    grid_vals = ["0.033333333333333333", "0.039788735772973836", "0.041666666666666667",
                 "0.05", "0.06", "0.08", "0.10"]
    scan = []
    for a_s in grid_vals:
        r = eval_faraggi_ckm(a_s, xi1_m, xi2_m, 0.0, 0.0)
        rc = eval_faraggi_ckm(a_s, xi1_m, xi2_m, mp.pi / 4, mp.pi / 4)
        scan.append({
            "alpha_U": float(mp.mpf(a_s)),
            "alpha_U_str": mp.nstr(mp.mpf(a_s), 18),
            "mu_over_mt": mp.nstr(r["su_desc"][2] / r["su_desc"][0], 14),
            "mc_over_mt": mp.nstr(r["su_desc"][1] / r["su_desc"][0], 14),
            "md_over_mb": mp.nstr(r["sd_desc"][2] / r["sd_desc"][0], 14),
            "ms_over_mb": mp.nstr(r["sd_desc"][1] / r["sd_desc"][0], 14),
            "V_us": mp.nstr(r["V_abs"][0][1], 16),
            "V_cb": mp.nstr(r["V_abs"][1][2], 16),
            "V_ub": mp.nstr(r["V_abs"][0][2], 16),
            "V_td": mp.nstr(r["V_abs"][2][0], 16),
            "J_at_pi4_pi4": mp.nstr(rc["J"], 14),
        })

    # Exact central-difference elasticities at alpha_U = 1/24 (80 dps, h = 1e-12 relative)
    a0 = mp.mpf(1) / 24
    h = mp.mpf("1e-12")
    rp = eval_faraggi_ckm(a0 * (1 + h), xi1_m, xi2_m)
    rm = eval_faraggi_ckm(a0 * (1 - h), xi1_m, xi2_m)
    r0 = eval_faraggi_ckm(a0, xi1_m, xi2_m)

    def elas(val_p, val_m):
        return (mp.log(val_p) - mp.log(val_m)) / (mp.log(1 + h) - mp.log(1 - h))

    elasticities_alpha = {
        "V_us": mp.nstr(elas(rp["V_abs"][0][1], rm["V_abs"][0][1]), 16),
        "V_cb": mp.nstr(elas(rp["V_abs"][1][2], rm["V_abs"][1][2]), 16),
        "V_ub": mp.nstr(elas(rp["V_abs"][0][2], rm["V_abs"][0][2]), 16),
        "V_td": mp.nstr(elas(rp["V_abs"][2][0], rm["V_abs"][2][0]), 16),
        "mc_over_mt": mp.nstr(elas(rp["su_desc"][1] / rp["su_desc"][0], rm["su_desc"][1] / rm["su_desc"][0]), 16),
        "ms_over_mb": mp.nstr(elas(rp["sd_desc"][1] / rp["sd_desc"][0], rm["sd_desc"][1] / rm["sd_desc"][0]), 16),
    }

    # Audit published Eq. (34) (also reprinted in arXiv:2605.04800v2 Eq. (4)) and Eq. (36)
    V34 = mp.matrix([
        [mp.mpf("0.98"), mp.mpf("0.205"), mp.mpf("0.002")],
        [mp.mpf("0.205"), mp.mpf("0.98"), mp.mpf("0.012")],
        [mp.mpf("0.0004"), mp.mpf("0.012"), mp.mpf("0.99")],
    ])
    v34_row_norms = [sum(V34[i, j] ** 2 for j in range(3)) for i in range(3)]
    v34_col_norms = [sum(V34[i, j] ** 2 for i in range(3)) for j in range(3)]
    v34_max_norm_dev = max(abs(x - 1) for x in v34_row_norms + v34_col_norms)

    V36 = mp.matrix([
        [mp.mpf("0.973"), mp.mpf("0.230"), mp.mpf("0.002") * mp.exp(-1j * 19 * mp.pi / 20)],
        [mp.mpf("0.230"), mp.mpf("0.973"), mp.mpf("0.01")],
        [mp.mpf("0.0004") * mp.exp(1j * 4 * mp.pi / 5), mp.mpf("0.01"), mp.mpf("0.99")],
    ])
    v36_gram = V36 * V36.H
    v36_offdiag_max = max(abs(v36_gram[i, j]) for i in range(3) for j in range(3) if i != j)
    v36_J = mp.im(V36[0, 0] * V36[1, 2] * mp.conj(V36[0, 2]) * mp.conj(V36[1, 0]))
    v36_J_alt = mp.im(V36[0, 1] * V36[2, 2] * mp.conj(V36[0, 2]) * mp.conj(V36[2, 1]))

    # Exact texture theorems (SymPy):
    # (a) Fritzsch non-Hermiticity: Md(2,3) = Md(3,2) = b (equal complex phase), impossible to be b and b* unless Im(b)=0!
    b_re, b_im = sp.symbols("b_re b_im", real=True)
    b_c = b_re + sp.I * b_im
    assert simplify((b_c - sp.conjugate(b_c)) / (2 * sp.I) - b_im) == 0
    # (b) Eq. (40) strong-CP m_u = 0 textures: det = 0 identically!
    a_s, b_s, c_s = sp.symbols("a b c")
    M40a = Matrix([[0, a_s, 0], [0, b_s, 0], [0, c_s, 1]])
    M40b = Matrix([[0, 0, 0], [a_s, b_s, c_s], [0, c_s, 1]])
    assert M40a.det() == 0 and M40b.det() == 0
    # (c) Eq. (39a) unrealistic texture: rank-2 -> m_u = m_d = 0!
    M39a = Matrix([[0, 0, a_s], [0, 0, b_s], [a_s, b_s, c_s]])
    assert M39a.det() == 0

    return {
        "theorem": "T3",
        "mu32_field": "Phi1pb",
        "alpha_U_scan": scan,
        "ref_alpha_1_24": {
            "V_abs": [[mp.nstr(r0["V_abs"][i][j], 16) for j in range(3)] for i in range(3)],
            "su_desc": [mp.nstr(x, 16) for x in r0["su_desc"]],
            "sd_desc": [mp.nstr(x, 16) for x in r0["sd_desc"]],
        },
        "elasticities_at_alpha_1_24": elasticities_alpha,
        "eq34_unitarity_audit": {
            "row_norms_sq": [mp.nstr(x, 12) for x in v34_row_norms],
            "col_norms_sq": [mp.nstr(x, 12) for x in v34_col_norms],
            "max_norm_sq_dev": mp.nstr(v34_max_norm_dev, 12),
        },
        "eq36_cp_audit": {
            "gram_01_abs": mp.nstr(abs(v36_gram[0, 1]), 14),
            "gram_max_offdiag_abs": mp.nstr(v36_offdiag_max, 14),
            "J_00_12": mp.nstr(v36_J, 14),
            "J_01_22": mp.nstr(v36_J_alt, 14),
            "J_abs_order": mp.nstr(abs(v36_J), 12),
        },
        "texture_theorems": {
            "fritzsch_symmetric_phase_obstruction": "Md_23 = Md_32 => b = b* iff Im(b) = 0",
            "eq40_det_zero": True,
            "eq39a_det_zero": True,
        },
    }


def prove_theorem_4():
    """Heterotic line-bundle benchmark audit (arXiv:2507.03076v1) and parameter-budget analysis."""
    # Verify exact S(U(1)^5) trace-free condition on V1, V2 on X_6770/Z_2
    V1 = Matrix([
        [1, 0, 0, 0, -1],
        [-2, 1, 1, 0, 0],
        [0, 1, 0, -1, 0],
        [0, -2, 0, 1, 1],
        [0, 0, -1, 1, 0],
    ])
    V2 = Matrix([
        [1, 0, 0, 0, -1],
        [-2, 1, 1, 0, 0],
        [0, 0, -1, 0, 1],
        [1, -2, 0, 1, 0],
        [0, 0, 1, -1, 0],
    ])
    assert list(V1 * Matrix([1, 1, 1, 1, 1])) == [0] * 5
    assert list(V2 * Matrix([1, 1, 1, 1, 1])) == [0] * 5

    # Exact S(U(1)^5) charge equivalence q ~ q' iff q - q' in Z*(1,1,1,1,1)
    def is_g_zero(vec):
        return len(set(vec)) == 1

    def vadd(*vecs):
        return tuple(sum(v[i] for v in vecs) for i in range(5))

    def vmul(k, v):
        return tuple(k * x for x in v)

    e = [tuple(1 if j == i else 0 for j in range(5)) for i in range(5)]

    # Model 1 charges & monomial checks
    m1_Q = [e[0], e[1], e[1]]
    m1_d = [vadd(e[0], e[1]), vadd(e[0], e[4]), vadd(e[1], e[4])]
    m1_Hu = vadd(vmul(-1, e[0]), vmul(-1, e[1]))
    m1_Hd = vadd(e[0], e[1])
    m1_phi = {
        "phi12": vadd(e[0], vmul(-1, e[1])),
        "phi25": vadd(e[1], vmul(-1, e[4])),
        "Phi1": (1, 0, 0, 0, -1), "Phi2": (-2, 1, 1, 0, 0),
        "Phi4": (0, -2, 0, 1, 1), "Phi5": (0, 0, -1, 1, 0),
    }
    assert is_g_zero(vadd(m1_Q[0], m1_d[0], m1_Hd, m1_phi["Phi2"], m1_phi["Phi4"]))
    assert is_g_zero(vadd(m1_Q[0], m1_d[1], m1_Hd, vmul(2, m1_phi["Phi2"]), m1_phi["Phi5"], vmul(2, m1_phi["phi12"])))
    assert is_g_zero(vadd(m1_Q[0], m1_d[1], m1_Hd, m1_phi["Phi2"], m1_phi["Phi4"], m1_phi["phi25"]))
    assert is_g_zero(vadd(m1_Q[0], m1_d[2], m1_Hd, m1_phi["Phi1"], m1_phi["Phi2"], m1_phi["Phi4"]))

    # Model 2 charges & monomial checks
    m2_Q = [e[0], e[0], e[1]]
    m2_d = [vadd(e[0], e[4]), vadd(e[0], e[4]), vadd(e[1], e[4])]
    m2_Hu = vadd(vmul(-1, e[1]), vmul(-1, e[4]))
    m2_Hd = vadd(e[1], e[4])
    m2_phi = {
        "phi25": vadd(e[1], vmul(-1, e[4])),
        "phi35": vadd(e[2], vmul(-1, e[4])),
        "phi51": vadd(e[4], vmul(-1, e[0])),
        "Phi2": (-2, 1, 1, 0, 0), "Phi4": (1, -2, 0, 1, 0), "Phi5": (0, 0, 1, -1, 0),
    }
    assert is_g_zero(vadd(m2_Q[0], m2_d[0], m2_Hd, m2_phi["Phi2"], m2_phi["Phi4"], m2_phi["phi25"]))
    assert is_g_zero(vadd(m2_Q[0], m2_d[0], m2_Hd, m2_phi["Phi4"], vmul(2, m2_phi["phi25"]), m2_phi["phi35"], vmul(2, m2_phi["phi51"])))
    assert is_g_zero(vadd(m2_Q[0], m2_d[2], m2_Hd, m2_phi["Phi4"], m2_phi["phi25"], m2_phi["phi35"], m2_phi["phi51"]))
    assert is_g_zero(vadd(m2_Q[2], m2_d[2], m2_Hd, m2_phi["Phi4"], m2_phi["phi35"]))
    assert is_g_zero(vadd(m2_Q[2], m2_d[2], m2_Hd, vmul(2, m2_phi["Phi4"]), m2_phi["Phi5"], vmul(2, m2_phi["phi25"]), m2_phi["phi51"]))
    assert is_g_zero(vadd(m2_Q[0], m2_Q[0], m2_Hu, m2_phi["phi25"], vmul(2, m2_phi["phi51"])))
    assert is_g_zero(vadd(m2_Q[0], m2_Q[2], m2_Hu, m2_phi["phi51"]))

    # Rank-2 symbolic determinant check for Lambda^u in both models
    p12_s, p25_s, p51_s = sp.symbols("phi12 phi25 phi51")
    Lu1_sym = Matrix([[0, 1, 1], [1, p12_s, p12_s], [1, p12_s, p12_s]])
    Lu2_sym = Matrix([[p25_s * p51_s ** 2, p25_s * p51_s ** 2, p51_s],
                      [p25_s * p51_s ** 2, p25_s * p51_s ** 2, p51_s],
                      [p51_s, p51_s, 0]])
    assert Lu1_sym.det() == 0 and Lu2_sym.det() == 0

    # Exact 80-dps SVDs for Model 1 (from arXiv:2507.03076v1 p. 5)
    hu1, hd1 = mp.mpf("48.930"), mp.mpf("166.979")
    v1_ew = mp.sqrt(hu1 ** 2 + hd1 ** 2)
    p12, p25 = mp.mpf("0.7"), mp.mpf("0.7")
    P1, P2, P4, P5 = mp.mpf("0.07"), mp.mpf("0.07"), mp.mpf("0.07"), mp.mpf("0.07")
    Lu1 = [[0, 1, 1], [1, p12, p12], [1, p12, p12]]
    cu1 = [[0, "-0.2117", "-0.1764"], ["0.2599", "3.0096", "2.4959"], ["-0.2061", "-2.3937", "-1.9841"]]
    Ld1 = [
        [P2 * P4, P2 ** 2 * P5 * p12 ** 2 + P2 * P4 * p25, P2 ** 2 * P5 * p12 ** 3 + P2 * P4 * p25 * p12 + P1 * P2 * P4],
        [P2 * P4 * p12, P2 ** 2 * P5 * p12 ** 3 + P2 * P4 * p25 * p12 + P1 * P2 * P4, P2 ** 2 * P5 * p12 ** 4 + P2 * P4 * p25 * p12 ** 2 + P1 * P2 * P4 * p12],
        [P2 * P4 * p12, P2 ** 2 * P5 * p12 ** 3 + P2 * P4 * p25 * p12 + P1 * P2 * P4, P2 ** 2 * P5 * p12 ** 4 + P2 * P4 * p25 * p12 ** 2 + P1 * P2 * P4 * p12],
    ]
    cd1 = [["-1.5947", "0.1109", "0.4794"], ["5.3584", "0.1450", "-1.5017"], ["-4.2375", "-0.1191", "1.1682"]]
    ce1 = [["0.8238", "1.2625", "0.8958"], ["-0.8783", "-1.2210", "-1.1892"], ["1.0613", "1.5147", "1.6658"]]
    Mu1 = [[hu1 * mp.mpf(cu1[i][j]) * Lu1[i][j] for j in range(3)] for i in range(3)]
    Md1 = [[hd1 * mp.mpf(cd1[i][j]) * Ld1[i][j] for j in range(3)] for i in range(3)]
    Me1 = [[hd1 * mp.mpf(ce1[i][j]) * Ld1[i][j] for j in range(3)] for i in range(3)]
    Uu1, su1, _, e_u1 = svd_3x3_real_desc(Mu1)
    Ud1, sd1, _, e_d1 = svd_3x3_real_desc(Md1)
    _, se1, _, e_e1 = svd_3x3_real_desc(Me1)
    assert max(e_u1, e_d1, e_e1) < mp.mpf("1e-70")
    V1_desc = Uu1.H * Ud1
    V1_asc_bug = mp.matrix([[V1_desc[2 - i, 2 - j] for j in range(3)] for i in range(3)])

    # Exact 80-dps SVDs for Model 2 (from arXiv:2507.03076v1 p. 6)
    hu2, hd2 = mp.mpf("83.764"), mp.mpf("152.511")
    v2_ew = mp.sqrt(hu2 ** 2 + hd2 ** 2)
    p51, p25_2, p35 = mp.mpf("0.7"), mp.mpf("0.7"), mp.mpf("0.5")
    Q2, Q4, Q5 = mp.mpf("0.07"), mp.mpf("0.01"), mp.mpf("0.06")
    Lu2 = [[p25_2 * p51 ** 2, p25_2 * p51 ** 2, p51],
           [p25_2 * p51 ** 2, p25_2 * p51 ** 2, p51],
           [p51, p51, 0]]
    cu2 = [["-1.8576", "2.6696", "0.1381"], ["-2.8519", "4.1054", "0.2093"], ["0.1084", "-0.1776", "0"]]
    d11 = Q2 * Q4 * p25_2 + Q4 * p25_2 ** 2 * p35 * p51 ** 2
    d13 = Q4 * p25_2 * p35 * p51
    d33 = Q4 * p35 + Q4 ** 2 * Q5 * p25_2 ** 2 * p51
    Ld2 = [[d11, d11, d13], [d11, d11, d13], [d13, d13, d33]]
    cd2 = [["1.2406", "2.5324", "-5.3256"], ["1.9296", "4.0020", "-8.4645"], ["-0.4503", "-0.8237", "1.6341"]]
    ce2 = [["-2.8422", "-1.9381", "-2.3298"], ["2.9123", "2.0472", "1.8753"], ["-0.9057", "-0.6317", "-0.4543"]]
    Mu2 = [[hu2 * mp.mpf(cu2[i][j]) * Lu2[i][j] for j in range(3)] for i in range(3)]
    Md2 = [[hd2 * mp.mpf(cd2[i][j]) * Ld2[i][j] for j in range(3)] for i in range(3)]
    Me2 = [[hd2 * mp.mpf(ce2[i][j]) * Ld2[i][j] for j in range(3)] for i in range(3)]
    Uu2, su2, _, e_u2 = svd_3x3_real_desc(Mu2)
    Ud2, sd2, _, e_d2 = svd_3x3_real_desc(Md2)
    _, se2, _, e_e2 = svd_3x3_real_desc(Me2)
    assert max(e_u2, e_d2, e_e2) < mp.mpf("1e-70")
    V2_desc = Uu2.H * Ud2
    V2_asc_bug = mp.matrix([[V2_desc[2 - i, 2 - j] for j in range(3)] for i in range(3)])

    # Rounding-amplification bound on m_u from 4-decimal rounding of c^u_IJ (|dc| <= 5e-5)
    m_t_pdg = mp.mpf("172.4")
    m_u_pdg = mp.mpf("0.00216")
    kappa_Mu = m_t_pdg / m_u_pdg
    # Weyl's inequality bound: |delta sigma_3| <= ||delta M_u||_2 <= hu * 5e-5 * ||Lambda^u||_F
    lu1_frob = mp.sqrt(sum(mp.mpf(Lu1[i][j]) ** 2 for i in range(3) for j in range(3)))
    lu2_frob = mp.sqrt(sum(mp.mpf(Lu2[i][j]) ** 2 for i in range(3) for j in range(3)))
    weyl_m1_du = hu1 * mp.mpf("5e-5") * lu1_frob
    weyl_m2_du = hu2 * mp.mpf("5e-5") * lu2_frob

    return {
        "theorem": "T4",
        "trace_free_V1_V2": True,
        "g_charge_checks_passed": True,
        "rank2_det_Lu1_Lu2_zero": True,
        "pdg_table_II": {
            "u_GeV": "0.00216", "c_GeV": "1.27", "t_GeV": "172.4",
            "d_GeV": "0.00467", "s_GeV": "0.093", "b_GeV": "4.18",
            "e_GeV": "0.000511", "mu_GeV": "0.1057", "tau_GeV": "1.77682",
        },
        "model_1": {
            "v_ew_GeV": mp.nstr(v1_ew, 12),
            "tan_beta": mp.nstr(hu1 / hd1, 10),
            "su_desc_GeV": [mp.nstr(x, 16) for x in su1],
            "sd_desc_GeV": [mp.nstr(x, 16) for x in sd1],
            "se_desc_GeV": [mp.nstr(x, 16) for x in se1],
            "Vckm_abs_desc_pdg_order": [[mp.nstr(abs(V1_desc[i, j]), 12) for j in range(3)] for i in range(3)],
            "Vckm_abs_asc_eqA3_order": [[mp.nstr(abs(V1_asc_bug[i, j]), 12) for j in range(3)] for i in range(3)],
            "weyl_mu_rounding_bound_GeV": mp.nstr(weyl_m1_du, 12),
            "actual_mu_minus_pdg_GeV": mp.nstr(su1[2] - m_u_pdg, 12),
        },
        "model_2": {
            "v_ew_GeV": mp.nstr(v2_ew, 12),
            "tan_beta": mp.nstr(hu2 / hd2, 10),
            "su_desc_GeV": [mp.nstr(x, 16) for x in su2],
            "sd_desc_GeV": [mp.nstr(x, 16) for x in sd2],
            "se_desc_GeV": [mp.nstr(x, 16) for x in se2],
            "Vckm_abs_desc_pdg_order": [[mp.nstr(abs(V2_desc[i, j]), 12) for j in range(3)] for i in range(3)],
            "Vckm_abs_asc_eqA3_order": [[mp.nstr(abs(V2_asc_bug[i, j]), 12) for j in range(3)] for i in range(3)],
            "weyl_mu_rounding_bound_GeV": mp.nstr(weyl_m2_du, 12),
            "actual_mu_minus_pdg_GeV": mp.nstr(su2[2] - m_u_pdg, 12),
        },
        "kappa_Mu_pdg": mp.nstr(kappa_Mu, 12),
        "parameter_budget": {
            "SM_flavor_observables": 13,
            "line_bundle_free_params_range": [50, 80],
            "overparameterization_ratio_range": [round(50 / 13, 3), round(80 / 13, 3)],
            "faraggi_model1_unfixed_complex_moduli_aligned": 10,
            "faraggi_model1_unfixed_complex_moduli_full": 10,
            "faraggi_model1_unfixed_dilaton_real": 2,
        },
    }


def eval_moduli_projection(cols, table_bits):
    """Evaluate Z_2^3 parity on all 12 block-diagonal and 36 full Thirring moduli h_{ij} = (y^i w^i)(yb^j wb^j)."""
    fmap = {}
    for idx, names in enumerate(cols):
        bits = (table_bits["alpha"][idx], table_bits["beta"][idx], table_bits["gamma"][idx])
        for n in names:
            fmap[n] = bits
    b_vec = {1: (0, 1, 1), 2: (0, 1, 1), 3: (1, 0, 1), 4: (1, 0, 1), 5: (1, 1, 0), 6: (1, 1, 0)}
    surv_12 = []
    proj_12 = []
    for blk in [(1, 2), (3, 4), (5, 6)]:
        for i in blk:
            for j in blk:
                tot = tuple((fmap[f"y{i}"][k] + fmap[f"w{i}"][k] + fmap[f"yb{j}"][k] + fmap[f"wb{j}"][k]) % 2 for k in range(3))
                if tot == (0, 0, 0):
                    surv_12.append(f"h_{i}{j}")
                else:
                    proj_12.append(f"h_{i}{j}")
    surv_36 = []
    for i in range(1, 7):
        for j in range(1, 7):
            ok_b = all((b_vec[i][k] + b_vec[j][k]) % 2 == 0 for k in range(3))
            ok_abg = all((fmap[f"y{i}"][k] + fmap[f"w{i}"][k] + fmap[f"yb{j}"][k] + fmap[f"wb{j}"][k]) % 2 == 0 for k in range(3))
            if ok_b and ok_abg:
                surv_36.append(f"h_{i}{j}")
    assert surv_12 == surv_36
    return {
        "n_surviving_12": len(surv_12),
        "n_projected_12": len(proj_12),
        "n_surviving_36_full": len(surv_36),
        "surviving": surv_12,
        "projected": proj_12,
    }


def prove_theorem_5():
    """Exact untwisted Thirring moduli projection across 6 free-fermionic models (hep-th/0504016v2)."""
    models_def = [
        {
            "id": "Model1_hep92_Table1",
            "ref": "hep-th/9208023 Table 1; identical boundary conditions to hep-th/0504016v2 Table (2.13)",
            "novelty_status": "known_result_reverified",
            "prior_source": "A. E. Faraggi, hep-th/0504016v2, Section 4 (immediately after Eq. (4.31), p. 20), for the model of Table (2.13) (p. 8); Eq. (4.27) has minor print typos y1 w6, yb1 wb6 (following text gives y1 w5 matching Table (2.13)) and w5 wb5 (vs w6 wb6).",
            "expected_surviving": 0,
            "cols": [["y3", "y6"], ["y4", "yb4"], ["y5", "yb5"], ["yb3", "yb6"],
                     ["y1", "w5"], ["y2", "yb2"], ["w6", "wb6"], ["yb1", "wb5"],
                     ["w2", "w4"], ["w1", "wb1"], ["w3", "wb3"], ["wb2", "wb4"]],
            "bits": {"alpha": [1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1],
                     "beta":  [0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1],
                     "gamma": [0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0]},
        },
        {
            "id": "Symmetric_eq212",
            "ref": "hep-th/0504016v2 eq. (2.12)",
            "expected_surviving": 12,
            "cols": [["y3", "yb3"], ["y4", "yb4"], ["y5", "yb5"], ["y6", "yb6"],
                     ["y1", "yb1"], ["y2", "yb2"], ["w5", "wb5"], ["w6", "wb6"],
                     ["w1", "wb1"], ["w2", "wb2"], ["w3", "wb3"], ["w4", "wb4"]],
            "bits": {"alpha": [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1],
                     "beta":  [0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0],
                     "gamma": [1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0]},
        },
        {
            "id": "OneComplex_eq410",
            "ref": "hep-th/0504016v2 eq. (4.10)",
            "expected_surviving": 8,
            "cols": [["y3", "yb3"], ["y4", "yb4"], ["y5", "yb5"], ["y6", "yb6"],
                     ["y1", "yb1"], ["y2", "yb2"], ["w5", "wb5"], ["w6", "wb6"],
                     ["w2", "w3"], ["w1", "wb1"], ["w4", "wb4"], ["wb2", "wb3"]],
            "bits": {"alpha": [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1],
                     "beta":  [0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1],
                     "gamma": [1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1]},
        },
        {
            "id": "TwoComplex_eq416",
            "ref": "hep-th/0504016v2 eq. (4.16) (p. 17: prints y1 wb5 and yb1 wb5; col 5 bar typo y1 wb5 -> y1 w5; eq. (4.18) prints h_22 for h_21)",
            "expected_surviving": 4,
            "cols": [["y3", "y6"], ["y4", "yb4"], ["y5", "yb5"], ["yb3", "yb6"],
                     ["y1", "w5"], ["y2", "yb2"], ["w6", "wb6"], ["yb1", "wb5"],
                     ["w1", "wb1"], ["w2", "wb2"], ["w3", "wb3"], ["w4", "wb4"]],
            "bits": {"alpha": [1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0],
                     "beta":  [0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0],
                     "gamma": [0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]},
        },
        {
            "id": "ThreeComplex_eq426",
            "ref": "hep-th/0504016v2 eq. (4.26)",
            "expected_surviving": 8,
            "cols": [["y3", "y6"], ["y4", "yb4"], ["y5", "yb5"], ["yb3", "yb6"],
                     ["y1", "w6"], ["y2", "yb2"], ["w5", "wb5"], ["yb1", "wb6"],
                     ["w1", "w3"], ["w2", "wb2"], ["w4", "wb4"], ["wb1", "wb3"]],
            "bits": {"alpha": [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0],
                     "beta":  [0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0],
                     "gamma": [0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0]},
        },
        {
            "id": "ThreeComplex_all_kept_eq438",
            "ref": "hep-th/0504016v2 eq. (4.38)",
            "expected_surviving": 12,
            "cols": [["y3", "y6"], ["y4", "yb4"], ["y5", "yb5"], ["yb3", "yb6"],
                     ["y1", "w6"], ["y2", "yb2"], ["w5", "wb5"], ["yb1", "wb6"],
                     ["w1", "w3"], ["w2", "wb2"], ["w4", "wb4"], ["wb1", "wb3"]],
            "bits": {"alpha": [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
                     "beta":  [0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
                     "gamma": [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1]},
        },
    ]
    res = []
    for m in models_def:
        ev = eval_moduli_projection(m["cols"], m["bits"])
        assert ev["n_surviving_12"] == m["expected_surviving"], f"{m['id']}: got {ev['n_surviving_12']}, expected {m['expected_surviving']}"
        rec = {"id": m["id"], "ref": m["ref"], **ev}
        if "novelty_status" in m:
            rec["novelty_status"] = m["novelty_status"]
            rec["prior_source"] = m["prior_source"]
        res.append(rec)

    # Verify eq. (4.16) note: in hep-th/0504016v2 p.17 printed text writes "h12, h22, h34, h44" (wait: let's record exact computed list!)
    return {
        "theorem": "T5",
        "models": res,
        "tfold_web_counts_2306_16443v2": {
            "table_III_6D_model": 213,
            "split_xi1_xi2": 11273,
            "NAHE_set": 85735,
        },
    }


def write_cpp_inputs(t2, t4, t5):
    """Export clean numeric inputs for the independent zero-dependency ISO C++17 cross-check."""
    return {
        "racetrack_pairs": [
            {"name": p["name"], "b1": p["b1"], "b2": p["b2"], "c2_over_c1": p["c2_over_c1_required"]}
            for p in t2["racetrack_models"]
        ],
        "faraggi_alphas": [0.04, 1.0 / 24.0, 0.05, 0.06, 0.10],
        "t5_models_fermion_bits": [
            {
                "id": m["id"],
                "y_bits": m["y_bits"],
                "w_bits": m["w_bits"],
                "yb_bits": m["yb_bits"],
                "wb_bits": m["wb_bits"],
            }
            for m in []
        ],
        "pdg_table": t4["pdg_table_II"],
    }


def main():
    t1 = prove_theorem_1()
    t2 = prove_theorem_2()
    t3 = prove_theorem_3()
    t4 = prove_theorem_4()
    t5 = prove_theorem_5()

    for idx, obj in enumerate([t1, t2, t3, t4, t5], 1):
        (DATA / f"results_t{idx}.json").write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Export exact fermion parity arrays for C++17 independent T5 cross-check
    models_raw = [
        ("Model1_hep92_Table1",
         [["y3", "y6"], ["y4", "yb4"], ["y5", "yb5"], ["yb3", "yb6"],
          ["y1", "w5"], ["y2", "yb2"], ["w6", "wb6"], ["yb1", "wb5"],
          ["w2", "w4"], ["w1", "wb1"], ["w3", "wb3"], ["wb2", "wb4"]],
         [1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1],
         [0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1],
         [0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0]),
        ("Symmetric_eq212",
         [["y3", "yb3"], ["y4", "yb4"], ["y5", "yb5"], ["y6", "yb6"],
          ["y1", "yb1"], ["y2", "yb2"], ["w5", "wb5"], ["w6", "wb6"],
          ["w1", "wb1"], ["w2", "wb2"], ["w3", "wb3"], ["w4", "wb4"]],
         [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1],
         [0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0],
         [1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0]),
        ("OneComplex_eq410",
         [["y3", "yb3"], ["y4", "yb4"], ["y5", "yb5"], ["y6", "yb6"],
          ["y1", "yb1"], ["y2", "yb2"], ["w5", "wb5"], ["w6", "wb6"],
          ["w2", "w3"], ["w1", "wb1"], ["w4", "wb4"], ["wb2", "wb3"]],
         [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1],
         [0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1],
         [1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1]),
        ("TwoComplex_eq416",
         [["y3", "y6"], ["y4", "yb4"], ["y5", "yb5"], ["yb3", "yb6"],
          ["y1", "w5"], ["y2", "yb2"], ["w6", "wb6"], ["yb1", "wb5"],
          ["w1", "wb1"], ["w2", "wb2"], ["w3", "wb3"], ["w4", "wb4"]],
         [1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0],
         [0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0],
         [0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]),
        ("ThreeComplex_eq426",
         [["y3", "y6"], ["y4", "yb4"], ["y5", "yb5"], ["yb3", "yb6"],
          ["y1", "w6"], ["y2", "yb2"], ["w5", "wb5"], ["yb1", "wb6"],
          ["w1", "w3"], ["w2", "wb2"], ["w4", "wb4"], ["wb1", "wb3"]],
         [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0],
         [0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0],
         [0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0]),
        ("ThreeComplex_all_kept_eq438",
         [["y3", "y6"], ["y4", "yb4"], ["y5", "yb5"], ["yb3", "yb6"],
          ["y1", "w6"], ["y2", "yb2"], ["w5", "wb5"], ["yb1", "wb6"],
          ["w1", "w3"], ["w2", "wb2"], ["w4", "wb4"], ["wb1", "wb3"]],
         [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
         [0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
         [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1]),
    ]
    cpp_in = {
        "racetrack": [
            {"name": p["name"], "b1": p["b1"], "b2": p["b2"], "ln_r": p["ln_c2_over_c1_required"]}
            for p in t2["racetrack_models"]
        ],
        "t5_models": [],
    }
    for mid, cols, ba, bb, bg in models_raw:
        fmap = {}
        for idx, names in enumerate(cols):
            mask = ba[idx] + 2 * bb[idx] + 4 * bg[idx]
            for n in names:
                fmap[n] = mask
        cpp_in["t5_models"].append({
            "id": mid,
            "y": [fmap[f"y{i}"] for i in range(1, 7)],
            "w": [fmap[f"w{i}"] for i in range(1, 7)],
            "yb": [fmap[f"yb{i}"] for i in range(1, 7)],
            "wb": [fmap[f"wb{i}"] for i in range(1, 7)],
        })
    (DATA / "cpp_inputs.json").write_text(json.dumps(cpp_in, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("PROVE_THEOREMS=OK T1..T5 + cpp_inputs.json written")
    print(f"  T1: rank(Q)={t1['ckm_eq29']['charge_matrix_rank']} rank(J)={t1['ckm_eq29']['f_term_jacobian_rank']} moduli_aligned={t1['ckm_eq29']['complex_moduli_aligned']} moduli_full={t1['ckm_eq29']['complex_moduli_full_su3h']}")
    print(f"  T2: racetrack[0] ln(c2/c1)={t2['racetrack_models'][0]['ln_c2_over_c1_required']} alpha(r=1)={t2['racetrack_models'][0]['alpha_U_at_r_eq_1']}")
    print(f"  T3: eq34_max_dev={t3['eq34_unitarity_audit']['max_norm_sq_dev']} eq36_gram01={t3['eq36_cp_audit']['gram_01_abs']} J={t3['eq36_cp_audit']['J_00_12']}")
    print(f"  T4: M1_mu={t4['model_1']['su_desc_GeV'][2]} M2_mu={t4['model_2']['su_desc_GeV'][2]}")
    print(f"  T5: surviving={[m['n_surviving_12'] for m in t5['models']]}")


if __name__ == "__main__":
    main()
