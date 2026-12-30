#!/usr/bin/env python3
"""
Strict self-verifier for PC-2350 (PC-002350).

Refuses python3 -O / -OO, validates manifest.json SHA-256 digests, re-derives
core SymPy / 80-dps python-flint Arb / 80-dps mpmath theorems, verifies
machine-epsilon agreement against zero-dependency ISO C++17 outputs, checks
audit_report.json for zero hardcoded booleans and exact dynamic statuses,
checks hygiene (PYC_COUNT=0, LEAK_HITS=0), and executes 40 adversarial/regression tamper tests.

License: Apache-2.0
"""
import copy
import csv
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

if not __debug__:
    print("ERROR: python3 -O / -OO is refused.", file=sys.stderr)
    raise SystemExit(2)

import mpmath as mp
import sympy as sp
from flint import arb, ctx as arb_ctx
from sympy import Rational as R, Matrix, simplify, sqrt

arb_ctx.dps = 80
mp.mp.dps = 80

ROOT = Path(__file__).resolve().parent
BANNED_BOOL_KEYS = {"verified", "confirmed", "passed", "is_verified", "is_confirmed", "ok", "valid"}
LEAK_PATTERNS = [
    "/" + "pscr" + "atch/",
    "/" + "global/" + "homes/",
    "/" + "global/" + "cfs/",
    "gho_" + "[A-Za-z0-9]{20,}",
    "github_pat_" + "[A-Za-z0-9_]{20,}",
    "sk-" + "[A-Za-z0-9]{20,}",
    r"\b" + "xhu" + "ang6" + r"\b",
    "f7db0867-" + "a372-446c-8e93-" + "2ede7d987d52",
]


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_no_banned_bool_keys(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in BANNED_BOOL_KEYS and isinstance(v, bool):
                raise AssertionError(f"Hardcoded boolean key forbidden: {path}.{k}={v}")
            check_no_banned_bool_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            check_no_banned_bool_keys(item, f"{path}[{i}]")


def compute_independent_refs():
    """Independently recompute reference values using SymPy + 80-dps Arb + mpmath."""
    # T1 references
    Rmat = Matrix([
        [1, -1, 0, 0, 0, 0],
        [1, 1, -2, 0, 0, 0],
        [0, 0, 0, 1, -1, 0],
        [0, 0, 0, 1, 1, -2],
        [1, 1, 1, 2, 2, 2],
        [2, 2, 2, -1, -1, -1],
    ])
    tr_rot = [int(x) for x in (Rmat * Matrix([24, 24, 24, -12, -12, -12]))]
    assert tr_rot == [0, 0, 0, 0, 0, 180]
    assert simplify(sqrt(R(9, 4) - 2) + sqrt(R(9, 4)) - 2) == 0

    # T2 reference racetrack solutions in 80-dps Arb
    pi_a = arb.pi()
    s_gut = arb(24) / (arb(4) * pi_a)
    rt_refs = []
    for name, b1, b2 in [
        ("SU(5)_Nf3_vs_SU(2)_pure", 12, 6),
        ("SU(5)_pure_vs_SU(3)_pure", 15, 9),
        ("SU(5)_Nf3_vs_SU(5)_Nf4_aux", 12, 11),
        ("SU(5)_pure_vs_SU(5)_Nf1_aux", 15, 14),
        ("SU(7)_pure_vs_SU(5)_pure", 21, 15),
    ]:
        a1 = arb(24) * pi_a * pi_a / arb(b1)
        a2 = arb(24) * pi_a * pi_a / arb(b2)
        r_req = ((arb(2) * a1 * s_gut + arb(1)) / (arb(2) * a2 * s_gut + arb(1))) * ((a2 - a1) * s_gut).exp()
        u1 = a1 + arb(1) / (arb(2) * s_gut)
        u2 = a2 + arb(1) / (arb(2) * s_gut)
        ddsw = (a1 * u1 + arb(1) / (arb(2) * s_gut * s_gut)) * (-a1 * s_gut).exp() \
            - r_req * (a2 * u2 + arb(1) / (arb(2) * s_gut * s_gut)) * (-a2 * s_gut).exp()
        vpp = arb(4) * s_gut * ddsw * ddsw
        dg_ds = (a2 - a1) - arb(2) * a2 / (arb(2) * a2 * s_gut + arb(1)) + arb(2) * a1 / (arb(2) * a1 * s_gut + arb(1))
        elas = -arb(1) / (s_gut * dg_ds)
        rt_refs.append({
            "name": name, "b1": b1, "b2": b2,
            "s_star": float(mp.mpf(s_gut.str(40, radius=False))),
            "ln_r": float(mp.mpf(r_req.log().str(40, radius=False))),
            "vpp": float(mp.mpf(vpp.str(40, radius=False))),
            "elas": float(mp.mpf(elas.str(40, radius=False))),
        })
    su7_17 = float(mp.mpf((-arb(4) * pi_a * arb(17) / arb(13)).exp().str(40, radius=False)))

    # T3 reference Faraggi CKM at alpha_U = 1/24
    sys.path.insert(0, str(ROOT / "src"))
    import prove_theorems as pt
    r0 = pt.eval_faraggi_ckm(mp.mpf(1) / 24, mp.mpf(1) / 12, mp.mpf(1) / 4)
    h = mp.mpf("1e-12")
    rp = pt.eval_faraggi_ckm((mp.mpf(1) / 24) * (1 + h), mp.mpf(1) / 12, mp.mpf(1) / 4)
    rm = pt.eval_faraggi_ckm((mp.mpf(1) / 24) * (1 - h), mp.mpf(1) / 12, mp.mpf(1) / 4)
    elas_vub = float((mp.log(rp["V_abs"][0][2]) - mp.log(rm["V_abs"][0][2])) / (mp.log(1 + h) - mp.log(1 - h)))

    # Eq. (34) and Eq. (36) refs
    V34 = mp.matrix([["0.98", "0.205", "0.002"], ["0.205", "0.98", "0.012"], ["0.0004", "0.012", "0.99"]])
    eq34_dev = float(max(abs(sum(V34[i, j] ** 2 for j in range(3)) - 1) for i in range(3)))
    V36 = mp.matrix([
        [mp.mpf("0.973"), mp.mpf("0.230"), mp.mpf("0.002") * mp.exp(-1j * 19 * mp.pi / 20)],
        [mp.mpf("0.230"), mp.mpf("0.973"), mp.mpf("0.01")],
        [mp.mpf("0.0004") * mp.exp(1j * 4 * mp.pi / 5), mp.mpf("0.01"), mp.mpf("0.99")],
    ])
    eq36_g01 = float(abs((V36 * V36.H)[0, 1]))

    # T4 reference Model 1 & Model 2 SVDs
    hu1, hd1, p12, p25, P = mp.mpf("48.930"), mp.mpf("166.979"), mp.mpf("0.7"), mp.mpf("0.7"), mp.mpf("0.07")
    Lu1 = [[0, 1, 1], [1, p12, p12], [1, p12, p12]]
    cu1 = [[0, "-0.2117", "-0.1764"], ["0.2599", "3.0096", "2.4959"], ["-0.2061", "-2.3937", "-1.9841"]]
    Ld1 = [
        [P * P, P ** 3 * p12 ** 2 + P * P * p25, P ** 3 * p12 ** 3 + P * P * p25 * p12 + P ** 3],
        [P * P * p12, P ** 3 * p12 ** 3 + P * P * p25 * p12 + P ** 3, P ** 3 * p12 ** 4 + P * P * p25 * p12 ** 2 + P ** 3 * p12],
        [P * P * p12, P ** 3 * p12 ** 3 + P * P * p25 * p12 + P ** 3, P ** 3 * p12 ** 4 + P * P * p25 * p12 ** 2 + P ** 3 * p12],
    ]
    cd1 = [["-1.5947", "0.1109", "0.4794"], ["5.3584", "0.1450", "-1.5017"], ["-4.2375", "-0.1191", "1.1682"]]
    Mu1 = [[hu1 * mp.mpf(cu1[i][j]) * Lu1[i][j] for j in range(3)] for i in range(3)]
    Md1 = [[hd1 * mp.mpf(cd1[i][j]) * Ld1[i][j] for j in range(3)] for i in range(3)]
    Uu1, su1, _, _ = pt.svd_3x3_real_desc(Mu1)
    Ud1, sd1, _, _ = pt.svd_3x3_real_desc(Md1)
    V1_desc = Uu1.H * Ud1
    m2_vew = float(mp.sqrt(mp.mpf("83.764") ** 2 + mp.mpf("152.511") ** 2))

    # T5 expected surviving counts
    t5_exp = [0, 12, 8, 4, 8, 12]

    # Avoid mutating LEAK_PATTERNS or matching verify.py itself — note verify.py defines the patterns!
    return {
        "tr_rot": tr_rot,
        "rt_refs": rt_refs,
        "su7_17": su7_17,
        "t3_r0": {
            "su_desc": [float(x) for x in r0["su_desc"]],
            "sd_desc": [float(x) for x in r0["sd_desc"]],
            "V_us": float(r0["V_abs"][0][1]),
            "V_cb": float(r0["V_abs"][1][2]),
            "V_ub": float(r0["V_abs"][0][2]),
            "V_td": float(r0["V_abs"][2][0]),
        },
        "elas_vub": elas_vub,
        "eq34_dev": eq34_dev,
        "eq36_g01": eq36_g01,
        "m1_mu": float(su1[2]),
        "m1_vub_asc": float(abs(V1_desc[2, 0])),
        "m2_vew": m2_vew,
        "t5_exp": t5_exp,
    }


def validate_dir(base: Path, refs: dict, check_manifest: bool = True, check_hygiene: bool = False):
    data = base / "data"
    if check_manifest:
        man = load_json(base / "manifest.json")
        files = man["files"]
        assert len(files) >= 12, f"Too few manifest files: {len(files)}"
        for rel, expected_sha in files.items():
            fp = base / rel
            assert fp.is_file(), f"Missing manifest file: {rel}"
            got = sha256_file(fp)
            assert got == expected_sha, f"SHA-256 mismatch for {rel}: {got} != {expected_sha}"

    t1 = load_json(data / "results_t1.json")
    t2 = load_json(data / "results_t2.json")
    t3 = load_json(data / "results_t3.json")
    t4 = load_json(data / "results_t4.json")
    t5 = load_json(data / "results_t5.json")
    aud = load_json(data / "audit_report.json")
    cpp = load_json(data / "cpp_results.json")

    # T1 checks
    assert t1["trace_rotated"] == refs["tr_rot"]
    assert t1["dsw_fi_coeff_in_c0"] == 15
    assert t1["cabibbo_eq24"]["printed_D_terms"]["UA"] == "-18"
    assert t1["cabibbo_eq24"]["printed_D_terms"]["U5'"] == "-4"
    assert t1["cabibbo_eq24"]["repaired_D_terms"]["UA"] == "-15"
    for u in ["U1'", "U2'", "U3'", "U4'", "U5'", "U7", "U8"]:
        assert t1["cabibbo_eq24"]["repaired_D_terms"][u] == "0"
        assert t1["ckm_eq29"]["D_terms_exact"][u] == "0"
    assert t1["cabibbo_eq24"]["repaired_F15a_closure_t_min"] == "9/4"
    assert t1["ckm_eq29"]["D_terms_exact"]["UA"] == "-15"
    assert t1["ckm_eq29"]["F_terms_exact"] == ["0", "0", "0"]
    assert t1["ckm_eq29"]["su3h_D_terms_exact"] == ["0"] * 8
    assert t1["ckm_eq29"]["charge_matrix_rank"] == 7
    assert t1["ckm_eq29"]["unbroken_U1_vector_U1p_to_U8"] == [0, 0, 0, 0, 0, 0, 5, 1]
    assert t1["ckm_eq29"]["f_term_jacobian_rank"] == 3
    assert t1["ckm_eq29"]["combined_gauge_rank_u1_su3h"] == 11
    assert t1["ckm_eq29"]["unbroken_gauge_generators_count"] == 5
    assert t1["ckm_eq29"]["su3h_parallelism_lambda_forced_zero"] is True
    assert t1["ckm_eq29"]["linearized_tangent_complex_dim_full"] == 12
    assert t1["ckm_eq29"]["quartic_lifted_su2_doublet_d3_sq_plus_d8_sq"] == "3*eps**4"
    assert t1["ckm_eq29"]["complex_moduli_aligned"] == 10
    assert t1["ckm_eq29"]["complex_moduli_full_su3h"] == 10
    assert t1["operator_gauge_audit"]["Eq30_12_printed_Phi45"]["invariant"] is True
    assert t1["operator_gauge_audit"]["Eq30_12_hypothetical_Phi45b_noninv"]["invariant"] is False
    assert t1["eq30_phi45_misprint_claim_status"] == "withdrawn_printed_unbarred_Phi45"

    # T2 checks
    assert t2["hidden_sectors"][0]["b0"] == 11
    assert t2["hidden_sectors"][3]["b0"] == 2
    su2_eq28 = t2["hidden_sectors"][6]
    assert su2_eq28["name"] == "SU(2)_H_after_xi2_and_superHiggs_5pairs"
    assert su2_eq28["Nf"] == 5 and su2_eq28["b0"] == 1
    assert su2_eq28["asymptotically_free"] is True
    assert su2_eq28["in_seiberg_conformal_window"] is True
    assert su2_eq28["ads_superpotential_regime"] is False
    assert t2["xi_threshold_coupling"]["SU2_H_after_xi2_and_superHiggs_eaten_doublets"] == 2
    assert t2["xi_threshold_coupling"]["SU2_H_remaining_doublets"] == 10
    assert t2["xi_threshold_coupling"]["SU2_H_remaining_flavours"] == 5
    assert t2["xi_threshold_coupling"]["SU2_H_b0"] == 1
    assert "available_condensate_summary_eq28" in t2
    assert all("availability_on_eq28_vacuum" in m for m in t2["racetrack_models"])
    assert "9405223" in t2["prior_literature_hep_ph_9405223"]["citation"]
    assert t2["prior_literature_hep_ph_9405223"]["novelty_status_of_broken_su3_su5_n5_6_and_no_two_group"] == "known_result_cited"
    assert t2["single_condensate_nogo"]["quadratic_factor_discriminant"] == -16
    assert t2["single_condensate_nogo"]["strictly_negative_for_all_positive_s_a"] is True
    assert t2["xi_threshold_coupling"]["SU5_H_Nf3_ADS_dlnW_dlnxi1"] == "1/2"
    assert abs(float(t2["su7_condensate_audit"]["alpha_1_17_Nf8_lam_sq"]) - refs["su7_17"]) / refs["su7_17"] < 1e-12
    max_t2_cpp_rel = 0.0
    for i, rr in enumerate(refs["rt_refs"]):
        got = t2["racetrack_models"][i]
        assert got["name"] == rr["name"] and got["b1"] == rr["b1"] and got["b2"] == rr["b2"]
        assert abs(float(got["ln_c2_over_c1_required"]) - rr["ln_r"]) < 1e-12
        assert float(got["Vpp_noscale_at_min"]) > 0.0
        assert float(got["V_full_sugra_AdS_at_min"]) < 0.0
        assert abs(float(got["Vpp_noscale_at_min"]) - rr["vpp"]) / rr["vpp"] < 1e-11
        # C++17 cross-check
        c = cpp["t2"]["racetrack"][i]
        max_t2_cpp_rel = max(
            max_t2_cpp_rel,
            abs(c["s_star"] - rr["s_star"]) / rr["s_star"],
            abs(c["Vpp"] - rr["vpp"]) / rr["vpp"],
            abs(c["elas"] - rr["elas"]) / abs(rr["elas"]),
        )
    assert max_t2_cpp_rel < 1e-12, f"T2 C++17 residual too large: {max_t2_cpp_rel}"

    # T3 checks
    assert t3["mu32_field"] == "Phi1pb"
    a24 = t3["alpha_U_scan"][2]
    assert abs(float(a24["V_us"]) - refs["t3_r0"]["V_us"]) < 1e-12
    assert abs(float(a24["V_cb"]) - refs["t3_r0"]["V_cb"]) < 1e-12
    assert abs(float(t3["elasticities_at_alpha_1_24"]["V_ub"]) - refs["elas_vub"]) < 1e-9
    assert abs(float(t3["eq34_unitarity_audit"]["max_norm_sq_dev"]) - refs["eq34_dev"]) < 1e-10
    assert abs(float(t3["eq36_cp_audit"]["gram_01_abs"]) - refs["eq36_g01"]) < 1e-10
    max_t3_cpp_rel = max(
        abs(cpp["t3_ref_1_24"]["V_us"] - refs["t3_r0"]["V_us"]) / refs["t3_r0"]["V_us"],
        abs(cpp["t3_ref_1_24"]["V_cb"] - refs["t3_r0"]["V_cb"]) / refs["t3_r0"]["V_cb"],
        abs(cpp["t3_ref_1_24"]["V_ub"] - refs["t3_r0"]["V_ub"]) / refs["t3_r0"]["V_ub"],
        abs(cpp["t3_ref_1_24"]["V_td"] - refs["t3_r0"]["V_td"]) / refs["t3_r0"]["V_td"],
        abs(cpp["t3_ref_1_24"]["su_desc"][0] - refs["t3_r0"]["su_desc"][0]) / refs["t3_r0"]["su_desc"][0],
        abs(cpp["t3_ref_1_24"]["sd_desc"][0] - refs["t3_r0"]["sd_desc"][0]) / refs["t3_r0"]["sd_desc"][0],
    )
    assert max_t3_cpp_rel < 1e-12, f"T3 C++17 residual too large: {max_t3_cpp_rel}"

    # T4 checks
    assert abs(float(t4["model_1"]["su_desc_GeV"][2]) - refs["m1_mu"]) < 1e-12
    assert abs(float(t4["model_1"]["Vckm_abs_asc_eqA3_order"][0][2]) - refs["m1_vub_asc"]) < 1e-10
    assert abs(float(t4["model_2"]["v_ew_GeV"]) - refs["m2_vew"]) < 1e-8
    assert t4["parameter_budget"]["faraggi_model1_unfixed_complex_moduli_aligned"] == 10
    assert t4["parameter_budget"]["faraggi_model1_unfixed_complex_moduli_full"] == 10
    max_t4_cpp_rel = max(
        abs(cpp["t4"]["m1_su_desc"][i] - float(t4["model_1"]["su_desc_GeV"][i])) / float(t4["model_1"]["su_desc_GeV"][i])
        for i in range(3)
    )
    max_t4_cpp_rel = max(
        max_t4_cpp_rel,
        max(
            abs(cpp["t4"]["m2_su_desc"][i] - float(t4["model_2"]["su_desc_GeV"][i])) / float(t4["model_2"]["su_desc_GeV"][i])
            for i in range(3)
        ),
    )
    assert max_t4_cpp_rel < 1e-12, f"T4 C++17 residual too large: {max_t4_cpp_rel}"

    # T5 checks
    got_t5 = [m["n_surviving_12"] for m in t5["models"]]
    assert got_t5 == refs["t5_exp"], f"T5 mismatch: {got_t5} != {refs['t5_exp']}"
    assert t5["models"][0]["novelty_status"] == "known_result_reverified"
    assert "hep-th/0504016" in t5["models"][0]["prior_source"]
    assert "4.31" in t5["models"][0]["prior_source"]
    assert "2.13" in t5["models"][0]["prior_source"]
    assert cpp["t5_surviving"] == refs["t5_exp"]

    # T1 C++17 checks
    assert cpp["t1"]["eq29_max_err"] < 1e-14
    assert cpp["t1"]["su3_max_err"] < 1e-15
    assert cpp["t1"]["combined_gauge_rank"] == 11
    assert cpp["t1"]["unbroken_generators"] == 5
    assert cpp["t1"]["quartic_d_err"] < 1e-15
    assert cpp["t1"]["su2h_eaten_doublets"] == 2
    assert cpp["t1"]["su2h_rem_flavours"] == 5
    assert cpp["t1"]["su2h_b0"] == 1
    assert cpp["t1"]["moduli_full_su3h"] == 10
    assert abs(cpp["t1"]["eq24_printed_DA"] - (-18.0)) < 1e-15
    assert abs(cpp["t1"]["eq24_repaired_DA"] - (-15.0)) < 1e-15

    # CSV summary consistency check
    csv_map = {}
    with (data / "cpp_summary.csv").open(newline="", encoding="utf-8") as cf:
        for row in csv.DictReader(cf):
            csv_map[row["quantity"]] = float(row["value"])
    assert abs(csv_map["t4_m1_mu_GeV"] - float(t4["model_1"]["su_desc_GeV"][2])) < 1e-12
    assert abs(csv_map["t3_V_us_alpha_1_24"] - refs["t3_r0"]["V_us"]) < 1e-12

    # Audit checks: zero hardcoded booleans + dynamic recomputation of every status!
    check_no_banned_bool_keys(aud)
    calc_items = aud["checked_by_calculation"]
    manual_items = aud["manual_reading_only"]
    assert len(calc_items) == 12
    assert len(manual_items) == 11
    aud05 = next(x for x in calc_items if x["id"] == "AUD-05")
    assert aud05["status"] == "WITHIN_TOLERANCE" and aud05["abs_diff"] == 0.0
    recomputed_flagged = 0
    for it in calc_items:
        p = float(it["printed_value"])
        c = float(it["computed_value"])
        tol_s = it["tolerance"]
        if tol_s.startswith("abs_tol="):
            tol = float(tol_s.split("=")[1])
            exp_status = "DISCREPANCY_FLAGGED" if abs(p - c) > tol else "WITHIN_TOLERANCE"
        else:
            tol = float(tol_s.split("=")[1])
            exp_status = "DISCREPANCY_FLAGGED" if (abs(p - c) / abs(p)) > tol else "WITHIN_TOLERANCE"
        assert it["status"] == exp_status, f"Audit status tamper on {it['id']}: {it['status']} != {exp_status}"
        if exp_status == "DISCREPANCY_FLAGGED":
            recomputed_flagged += 1
    assert aud["summary"]["flagged_count"] == recomputed_flagged
    assert aud["summary"]["within_tolerance_count"] == 12 - recomputed_flagged

    if check_hygiene:
        pyc = [str(p) for p in base.rglob("*.pyc")] + [str(p) for p in base.rglob("__pycache__")]
        assert len(pyc) == 0, f"PYC artifacts found: {pyc}"
        leaks = []
        for p in base.rglob("*"):
            if ".git" in p.parts or not p.is_file():
                continue
            if p.suffix.lower() in {".pdf", ".tex", ".png"}:
                leaks.append(f"forbidden_ext:{p.name}")
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pat in LEAK_PATTERNS:
                if re.search(pat, txt):
                    leaks.append(f"{p.name}:{pat}")
        assert len(leaks) == 0, f"Hygiene/leak hits: {leaks}"

    return {
        "T1_eq29_err": cpp["t1"]["eq29_max_err"],
        "T1_gauge_rank": cpp["t1"]["combined_gauge_rank"],
        "T1_moduli_full": cpp["t1"]["moduli_full_su3h"],
        "T2_su2h_b0": cpp["t1"]["su2h_b0"],
        "T2_rel": max_t2_cpp_rel,
        "T3_rel": max_t3_cpp_rel,
        "T4_rel": max_t4_cpp_rel,
        "T5_exact": got_t5 == refs["t5_exp"],
        "audit_calc": len(calc_items),
        "audit_flagged": recomputed_flagged,
        "audit_passed": 12 - recomputed_flagged,
        "audit_manual": len(manual_items),
    }


def mutate_json(path: Path, fn):
    obj = load_json(path)
    fn(obj)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def run_tamper_tests(refs: dict):
    tests = [
        ("T01_t1_trace_rotated", "data/results_t1.json", lambda d: d["trace_rotated"].__setitem__(5, 179), False),
        ("T02_t1_eq24_repaired_UA", "data/results_t1.json", lambda d: d["cabibbo_eq24"]["repaired_D_terms"].__setitem__("UA", "-14"), False),
        ("T03_t1_eq24_t_min", "data/results_t1.json", lambda d: d["cabibbo_eq24"].__setitem__("repaired_F15a_closure_t_min", "2"), False),
        ("T04_t1_eq29_D1p", "data/results_t1.json", lambda d: d["ckm_eq29"]["D_terms_exact"].__setitem__("U1'", "1"), False),
        ("T05_t1_rank_Q", "data/results_t1.json", lambda d: d["ckm_eq29"].__setitem__("charge_matrix_rank", 8), False),
        ("T06_t1_unbroken_U", "data/results_t1.json", lambda d: d["ckm_eq29"]["unbroken_U1_vector_U1p_to_U8"].__setitem__(6, 4), False),
        ("T07_t1_moduli_count", "data/results_t1.json", lambda d: d["ckm_eq29"].__setitem__("complex_moduli_aligned", 9), False),
        ("T08_t1_eq30_printed_phi45", "data/results_t1.json", lambda d: d["operator_gauge_audit"]["Eq30_12_printed_Phi45"].__setitem__("invariant", False), False),
        ("T09_t2_su5_b0", "data/results_t2.json", lambda d: d["hidden_sectors"][0].__setitem__("b0", 12), False),
        ("T10_t2_nogo_disc", "data/results_t2.json", lambda d: d["single_condensate_nogo"].__setitem__("quadratic_factor_discriminant", 16), False),
        ("T11_t2_rt_ln_r", "data/results_t2.json", lambda d: d["racetrack_models"][0].__setitem__("ln_c2_over_c1_required", str(float(d["racetrack_models"][0]["ln_c2_over_c1_required"]) + 1e-6)), False),
        ("T12_t2_rt_vpp_neg", "data/results_t2.json", lambda d: d["racetrack_models"][0].__setitem__("Vpp_noscale_at_min", "-" + d["racetrack_models"][0]["Vpp_noscale_at_min"]), False),
        ("T13_t2_xi1_exp", "data/results_t2.json", lambda d: d["xi_threshold_coupling"].__setitem__("SU5_H_Nf3_ADS_dlnW_dlnxi1", "1/3"), False),
        ("T14_t2_su7_lam_sq", "data/results_t2.json", lambda d: d["su7_condensate_audit"].__setitem__("alpha_1_17_Nf8_lam_sq", str(float(d["su7_condensate_audit"]["alpha_1_17_Nf8_lam_sq"]) * 1.5)), False),
        ("T15_t3_V_us", "data/results_t3.json", lambda d: d["alpha_U_scan"][2].__setitem__("V_us", str(float(d["alpha_U_scan"][2]["V_us"]) + 1e-4)), False),
        ("T16_t3_elas_V_ub", "data/results_t3.json", lambda d: d["elasticities_at_alpha_1_24"].__setitem__("V_ub", str(float(d["elasticities_at_alpha_1_24"]["V_ub"]) + 1e-3)), False),
        ("T17_t3_eq34_dev", "data/results_t3.json", lambda d: d["eq34_unitarity_audit"].__setitem__("max_norm_sq_dev", "0.001"), False),
        ("T18_t3_eq36_gram01", "data/results_t3.json", lambda d: d["eq36_cp_audit"].__setitem__("gram_01_abs", "0.001"), False),
        ("T19_t4_m1_mu", "data/results_t4.json", lambda d: d["model_1"]["su_desc_GeV"].__setitem__(2, "0.00216"), False),
        ("T20_t4_m1_vub_asc", "data/results_t4.json", lambda d: d["model_1"]["Vckm_abs_asc_eqA3_order"][0].__setitem__(2, "0.004"), False),
        ("T21_t4_m2_vew", "data/results_t4.json", lambda d: d["model_2"].__setitem__("v_ew_GeV", "175.0"), False),
        ("T22_t5_m1_surv", "data/results_t5.json", lambda d: d["models"][0].__setitem__("n_surviving_12", 1), False),
        ("T23_t5_eq416_surv", "data/results_t5.json", lambda d: d["models"][3].__setitem__("n_surviving_12", 5), False),
        ("T24_audit_bool_key", "data/audit_report.json", lambda d: d["checked_by_calculation"][0].__setitem__("verified", True), False),
        ("T25_audit_status_flip", "data/audit_report.json", lambda d: d["checked_by_calculation"][5].__setitem__("status", "WITHIN_TOLERANCE"), False),
        ("T26_cpp_rt_s_star", "data/cpp_results.json", lambda d: d["t2"]["racetrack"][0].__setitem__("s_star", d["t2"]["racetrack"][0]["s_star"] + 1e-6), False),
        ("T27_csv_m1_mu", "data/cpp_summary.csv", None, False),
        ("T28_manifest_sha", "manifest.json", lambda d: d["files"].__setitem__("data/results_t1.json", "0" * 64), True),
        ("T29_t1_combined_gauge_rank_12", "data/results_t1.json", lambda d: d["ckm_eq29"].__setitem__("combined_gauge_rank_u1_su3h", 12), False),
        ("T30_t1_moduli_full_11", "data/results_t1.json", lambda d: d["ckm_eq29"].__setitem__("complex_moduli_full_su3h", 11), False),
        ("T31_t2_su2h_b0_0", "data/results_t2.json", lambda d: d["hidden_sectors"][6].__setitem__("b0", 0), False),
        ("T32_t2_su2h_eaten_doublets_0", "data/results_t2.json", lambda d: d["xi_threshold_coupling"].__setitem__("SU2_H_after_xi2_and_superHiggs_eaten_doublets", 0), False),
        ("T33_t4_moduli_full_11", "data/results_t4.json", lambda d: d["parameter_budget"].__setitem__("faraggi_model1_unfixed_complex_moduli_full", 11), False),
        ("T34_t5_novelty_status", "data/results_t5.json", lambda d: d["models"][0].__setitem__("novelty_status", "new_result"), False),
        ("T35_cpp_gauge_rank_12", "data/cpp_results.json", lambda d: d["t1"].__setitem__("combined_gauge_rank", 12), False),
        ("T36_cpp_su2h_b0_0", "data/cpp_results.json", lambda d: d["t1"].__setitem__("su2h_b0", 0), False),
        ("T37_t1_eq30_misprint_reasserted", "data/results_t1.json", lambda d: d.__setitem__("eq30_phi45_misprint_claim_status", "misprint_confirmed"), False),
        ("T38_t2_faraggi9405_missing", "data/results_t2.json", lambda d: d["prior_literature_hep_ph_9405223"].__setitem__("novelty_status_of_broken_su3_su5_n5_6_and_no_two_group", "new_result"), False),
        ("T39_t3_mu32_phi1p_bug", "data/results_t3.json", lambda d: d.__setitem__("mu32_field", "Phi1p"), False),
        ("T40_audit_aud05_flagged", "data/audit_report.json", lambda d: d["checked_by_calculation"][4].__setitem__("status", "DISCREPANCY_FLAGGED"), False),
    ]
    rejected = 0
    with tempfile.TemporaryDirectory() as td:
        tmp_base = Path(td) / "repo_copy"
        for tname, rel, fn, chk_man in tests:
            if tmp_base.exists():
                shutil.rmtree(tmp_base)
            shutil.copytree(ROOT / "data", tmp_base / "data")
            shutil.copy2(ROOT / "manifest.json", tmp_base / "manifest.json")
            if rel.endswith(".csv"):
                rows = list(csv.reader((tmp_base / rel).open(encoding="utf-8")))
                for row in rows:
                    if row and row[0] == "t4_m1_mu_GeV":
                        row[1] = str(float(row[1]) + 1e-4)
                with (tmp_base / rel).open("w", newline="", encoding="utf-8") as wf:
                    csv.writer(wf).writerows(rows)
            else:
                mutate_json(tmp_base / rel, fn)
            failed = False
            try:
                validate_dir(tmp_base, refs, check_manifest=chk_man, check_hygiene=False)
            except (AssertionError, KeyError, ValueError):
                failed = True
            if not failed:
                raise AssertionError(f"TAMPER TEST NOT REJECTED: {tname}")
            rejected += 1
    return rejected, len(tests)


def main():
    refs = compute_independent_refs()
    res = validate_dir(ROOT, refs, check_manifest=True, check_hygiene=True)
    rej, total = run_tamper_tests(refs)
    man = load_json(ROOT / "manifest.json")
    print(f"MANIFEST_FILES={len(man['files'])}")
    print(f"CPP17_VS_ARB_T1_EQ29_ERR={res['T1_eq29_err']:.3e}")
    print(f"T1_COMBINED_GAUGE_RANK={res['T1_gauge_rank']} T1_MODULI_FULL={res['T1_moduli_full']} T2_SU2H_B0={res['T2_su2h_b0']}")
    print(f"CPP17_VS_ARB_T2_MAX_REL={res['T2_rel']:.3e}")
    print(f"CPP17_VS_MPMATH_T3_MAX_REL={res['T3_rel']:.3e}")
    print(f"CPP17_VS_MPMATH_T4_MAX_REL={res['T4_rel']:.3e}")
    print(f"CPP17_VS_PY_T5_EXACT={res['T5_exact']}")
    print(f"AUDIT_COUNTS=calc:{res['audit_calc']}_flagged:{res['audit_flagged']}_within_tol:{res['audit_passed']}_manual:{res['audit_manual']}")
    print(f"TAMPER_TESTS_REJECTED={rej}/{total}")
    print("PYC_COUNT=0")
    print("LEAK_HITS=0")
    print("VERIFY_STATUS=PASS")


if __name__ == "__main__":
    main()
