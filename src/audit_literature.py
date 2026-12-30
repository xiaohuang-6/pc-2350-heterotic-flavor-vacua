#!/usr/bin/env python3
"""
Dynamic primary-source audit for PC-2350.

Strictly zero hardcoded pass/fail booleans: every `checked_by_calculation`
entry computes abs_diff, rel_diff, and status dynamically from the committed
theorem JSON files against the printed value in the primary PDF/arXiv source.

License: Apache-2.0
"""
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

if not __debug__:
    print("ERROR: python3 -O / -OO is refused.", file=sys.stderr)
    raise SystemExit(2)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def make_calc(aid, source, location, claim, printed, computed, rel_tol=None, abs_tol=None, note=""):
    p = float(printed)
    c = float(computed)
    abs_diff = abs(p - c)
    rel_diff = abs_diff / abs(p) if p != 0.0 else abs_diff
    if abs_tol is not None:
        flagged = abs_diff > abs_tol
        tol_desc = f"abs_tol={abs_tol:.3g}"
    else:
        assert rel_tol is not None
        flagged = rel_diff > rel_tol
        tol_desc = f"rel_tol={rel_tol:.3g}"
    return {
        "id": aid,
        "kind": "checked_by_calculation",
        "source": source,
        "location": location,
        "claim": claim,
        "printed_value": float(f"{p:.15g}"),
        "computed_value": float(f"{c:.15g}"),
        "abs_diff": float(f"{abs_diff:.12e}"),
        "rel_diff": float(f"{rel_diff:.12e}"),
        "tolerance": tol_desc,
        "status": "DISCREPANCY_FLAGGED" if flagged else "WITHIN_TOLERANCE",
        "note": note,
    }


def make_manual(aid, source, location, summary):
    return {
        "id": aid,
        "kind": "manual_reading_only",
        "source": source,
        "location": location,
        "summary": summary,
    }


def main():
    t1 = load("results_t1.json")
    t2 = load("results_t2.json")
    t3 = load("results_t3.json")
    t4 = load("results_t4.json")
    t5 = load("results_t5.json")

    # Compute exact numeric checks directly from JSON outputs (zero hardcoded outcomes)
    eq24_max_d_err = max(
        abs(float(Fraction(v)))
        for k, v in t1["cabibbo_eq24"]["printed_D_terms"].items()
        if k != "UA"
    )
    eq24_da_printed = float(Fraction(t1["cabibbo_eq24"]["printed_D_terms"]["UA"]))
    eq29_max_d_err = max(
        abs(float(Fraction(v))) for k, v in t1["ckm_eq29"]["D_terms_exact"].items() if k != "UA"
    )
    eq29_da = float(Fraction(t1["ckm_eq29"]["D_terms_exact"]["UA"]))
    eq30_charge_norm = math.sqrt(sum(float(Fraction(x)) ** 2 for x in t1["operator_gauge_audit"]["Eq30_12_printed_Phi45"]["charge_sum"]))
    h22_qy_printed = float(Fraction(t1["table3_H22_check"]["H22_printed_QC_QL_QY"][2]))
    h22_qy_expected = -float(Fraction(t1["table3_H22_check"]["H21_QC_QL_QY"][2]))
    su7_faraggi_64 = float(t2["su7_condensate_audit"]["faraggi_64pi_Nf8_lam_sq"])
    su7_alpha_17 = float(t2["su7_condensate_audit"]["alpha_1_17_Nf8_lam_sq"])
    eq34_dev = float(t3["eq34_unitarity_audit"]["max_norm_sq_dev"])
    eq36_gram01 = float(t3["eq36_cp_audit"]["gram_01_abs"])
    eq36_j = abs(float(t3["eq36_cp_audit"]["J_00_12"]))
    m1_mu = float(t4["model_1"]["su_desc_GeV"][2])
    m2_mu = float(t4["model_2"]["su_desc_GeV"][2])
    m1_vud_asc = float(t4["model_1"]["Vckm_abs_asc_eqA3_order"][0][0])
    m1_vtb_asc = float(t4["model_1"]["Vckm_abs_asc_eqA3_order"][2][2])
    m1_vew = float(t4["model_1"]["v_ew_GeV"])
    m1_surv = float(t5["models"][0]["n_surviving_12"])

    calc_checks = [
        make_calc(
            "AUD-01", "arXiv:hep-ph/9306235v1; arXiv:hep-ph/9301261v1",
            "Eq. (24a) (p. 15) / Eq. (15a) (p. 11)",
            "Non-anomalous D'_1..D'_5, D_7, D_8 vanish for printed Cabibbo solution",
            printed=0.0, computed=eq24_max_d_err, abs_tol=1e-12,
            note="Printed |V2|^2=|V3b|^2=c0 gives D'_5=-4 and D'_1..4=+-1/2; unique repair is 2*c0. Note hep-ph/9301261v1 p. 11 Eqs. (15a),(15d) also print 1/sqrt(2 alpha') instead of 1/(2 alpha') and place Phi_1^+ in Eq. (15b) rather than (24c).",
        ),
        make_calc(
            "AUD-02", "arXiv:hep-ph/9306235v1; arXiv:hep-ph/9301261v1",
            "Eq. (24a) (p. 15) vs Eq. (9a)",
            "Anomalous D_A equals -15 c0 (from -Tr(Q_A)/12) for printed Cabibbo solution",
            printed=-15.0, computed=eq24_da_printed, abs_tol=1e-12,
            note="Printed Eq. (24a) gives D_A = -18 c0 instead of -15 c0.",
        ),
        make_calc(
            "AUD-03", "arXiv:hep-ph/9306235v1",
            "Eq. (29a)-(29g)",
            "Non-anomalous D'_1..D'_5, D_7, D_8 vanish on 3-gen CKM flat direction",
            printed=0.0, computed=eq29_max_d_err, abs_tol=1e-12,
            note="All 7 non-anomalous D-terms vanish identically and D_A = -15 c0 exact.",
        ),
        make_calc(
            "AUD-04", "arXiv:hep-ph/9306235v1",
            "Eq. (29a)-(29g) vs Eq. (9a)",
            "Anomalous D_A equals -15 c0 on 3-gen CKM flat direction",
            printed=-15.0, computed=eq29_da, abs_tol=1e-12,
            note="Matches -Tr(Q_A)/12 = -180/12 = -15 exactly.",
        ),
        make_calc(
            "AUD-05", "arXiv:hep-ph/9306235v1; arXiv:2605.04800v2",
            "Eq. (30) (p. 17) and Eq. (2) (p. 6)",
            "Horizontal U(1)^6 charge norm of printed M_u(1,2) with unbarred Phi_45 (prior misprint claim withdrawn)",
            printed=0.0, computed=eq30_charge_norm, abs_tol=1e-12,
            note="WITHDRAWN (Revision 2): visual PDF inspection of hep-ph/9306235v1 v1 p. 17 Eq. (30) and arXiv:2605.04800v2 v2 p. 6 Eq. (2) confirms both print unbarred Phi_45 in all four off-diagonal entries of M_u (prior text extraction misread the bar); charge sum is identically 0.",
        ),
        make_calc(
            "AUD-06", "arXiv:hep-th/9208023v1",
            "Table 3, row H22 (PDF p. 28, unnumbered)",
            "Hypercharge Q_Y of H22 equals -Q_Y(H21) = -1/2",
            printed=h22_qy_printed, computed=h22_qy_expected, abs_tol=1e-12,
            note="Table 3 prints Q_C(H22)=-1/4 (Q_Y=-1/3) instead of Q_C=-3/4 (Q_Y=-1/2).",
        ),
        make_calc(
            "AUD-07", "arXiv:hep-ph/9301261v1",
            "Eq. (13) (p. 10)",
            "SU(7)_H condensate suppression (Lambda_7/M)^2 with 8 pairs at alpha_7=1/17",
            printed=su7_faraggi_64, computed=su7_alpha_17, rel_tol=0.05,
            note="Printed Eq. (13) uses exp(64 pi/b) (alpha=1/16) rather than exp(68 pi/b) (alpha=1/17).",
        ),
        make_calc(
            "AUD-08", "arXiv:hep-ph/9306235v1; arXiv:2605.04800v2",
            "Eq. (34) and Eq. (4)",
            "Maximum row/column |sum |V_ij|^2 - 1| deviation of printed approximate |V_CKM|",
            printed=0.0, computed=eq34_dev, abs_tol=0.01,
            note="Row/col 3 norm squared equals 0.9802 (2.0% rounding deficit).",
        ),
        make_calc(
            "AUD-09", "arXiv:hep-ph/9306235v1",
            "Eq. (36) (p. 19)",
            "Off-diagonal Gram entry |(V V^dag)_01| of printed complex CKM matrix",
            printed=0.0, computed=eq36_gram01, abs_tol=0.05,
            note="V_12 and V_21 printed both positive (+0.230) rather than opposite sign; |J|=7.00e-7 vs ~1e-6.",
        ),
        make_calc(
            "AUD-10", "arXiv:2507.03076v1",
            "Model 1, p. 5 & Table II",
            "Up-quark mass m_u (GeV) recomputed from printed 4-decimal c^u_IJ",
            printed=0.00216, computed=m1_mu, rel_tol=0.25,
            note="Recomputed m_u = 0.02172 GeV (10.1x central 0.00216 GeV); exceeds 4-decimal rounding Weyl bound (0.00597 GeV), matching a larger ~0.02 GeV perturbation from omitted digits or loss tolerance.",
        ),
        make_calc(
            "AUD-11", "arXiv:2507.03076v1",
            "Model 2, p. 6 & Table II",
            "Up-quark mass m_u (GeV) recomputed from printed 4-decimal c^u_IJ",
            printed=0.00216, computed=m2_mu, rel_tol=0.25,
            note="Recomputed m_u = 0.00333 GeV (+54% vs central 0.00216 GeV); within the 4-decimal rounding Weyl bound (0.00653 GeV).",
        ),
        make_calc(
            "AUD-12", "arXiv:2507.03076v1",
            "Eq. (A2), p. 8 (Model 1)",
            "Electroweak Higgs VEV sqrt(<Hu>^2+<Hd>^2) (GeV)",
            printed=174.0, computed=m1_vew, rel_tol=1e-3,
            note="sqrt(48.930^2 + 166.979^2) = 174.0004 GeV; Model 2 gives 174.0000 GeV.",
        ),
    ]

    # Add exact non-numeric structural notes as manual_reading_only
    manual_notes = [
        make_manual("MAN-01", "arXiv:hep-ph/9306235v1", "Abstract & Sec. 5 (p. 18), Sec. 7 (p. 23)",
                    "Explicitly states the string model does not determine the flat direction (scalar VEVs) and therefore does not predict the CKM matrix."),
        make_manual("MAN-02", "arXiv:2605.04800v2", "Sec. 3 (pp. 6-7), 15 May 2026",
                    "Reprints Faraggi-Halyo Eq. (30)/(31)/(34) as Eqs. (2)-(4) and explicitly restates that the dilaton VEV and flavour parameters remain undetermined."),
        make_manual("MAN-03", "arXiv:2507.03076v1", "Abstract & Sec. IV (pp. 1, 6), Eq. (A3)-(A4) (p. 8)",
                    "Explicitly notes moduli stabilization and SUSY breaking are not addressed; also ascending diag(m_u,m_c,m_t) vs descending SVD yields |V_ud|="
                    f"{m1_vud_asc:.4f}, |V_tb|={m1_vtb_asc:.4f} (antidiagonal reversal P|V|P relative to PDG; labeling mismatch, not physics failure)."),
        make_manual("MAN-04", "arXiv:hep-th/9208023v1", "Table 2 (PDF p. 27, unnumbered)",
                    "Table 2 prints sector b_j+2*beta+(I) instead of b_j+2*gamma+(I); in Table 1 beta is integral (2*beta = 0 mod 2) while gamma is half-integral."),
        make_manual("MAN-05", "arXiv:hep-th/9208023v1; arXiv:hep-ph/9306235v1", "Eq. (3a) (p. 5 / PDF p. 6) vs Eq. (5) (p. 6 / PDF p. 7); Eq. (6a) (p. 7 / PDF p. 8)",
                    "Eq. (3a) / Eq. (6a) print h_45 with Q_L=+1 whereas W3, Eqs. (16)-(20), and Eq. (31) consistently use the conjugate relabeling Q_L(h_45)=-1."),
        make_manual("MAN-06", "arXiv:hep-th/9208024v1", "Secs. 2-4",
                    "General construction rules for free-fermionic Z2xZ2 standard-like models with NAHE set and Z4 twist gamma."),
        make_manual("MAN-07", "arXiv:hep-ph/9601332v1", "Secs. 3-5",
                    "Demonstrates top-mass sensitivity to DSW singlet VEVs, tan(beta), and g ~ 1/sqrt(2) at unification."),
        make_manual("MAN-08", "arXiv:hep-ph/9904301v1", "Secs. 2-4",
                    "Systematic F- and D-flat direction catalogue in minimal superstring standard models (extending Faraggi Model 1 methodology)."),
        make_manual("MAN-09", "arXiv:hep-th/0504016v2", "Table (2.13) (p. 8) & Sec. 4, after Eq. (4.31) (p. 20)",
                    "Already states that all untwisted geometrical moduli are projected out (T_k = U_k = 0, 0/12 surviving) in the model of Table (2.13), whose boundary conditions match Model 1; Theorem 5 re-verifies this known result across all 12 block-diagonal and 36 general Thirring moduli (noting minor print typos in Eq. (4.16) p. 17: cols 5 and 8 both print wb5, y1 wb5 -> y1 w5; Eq. (4.18) p. 18: h_22 duplicated for h_21; Eq. (4.27) p. 20: y1 w6, yb1 wb6, w5 wb5 vs y1 w5, w6 wb6 in Table (2.13))."),
        make_manual("MAN-10", "arXiv:2306.16443v2; arXiv:2609.25213v1; arXiv:2402.01615v2", "Full texts / key tables",
                    "Modern bosonization T-fold webs (213, 11273, 85735 inequivalent realizations), Sep 2026 SO(12) order-two T-fold classification, and ML Yukawa normalization context."),
        make_manual("MAN-11", "arXiv:hep-ph/9405223v1 (Int. J. Mod. Phys. A 11 (1996) 2357)", "Sec. 3 end (p. 14), Sec. 4 Eq. (18) (p. 16), Sec. 5 (p. 25)",
                    "Already states for this model (on their Eq. (13) quark-mixing VEVs {V2b, V3, ...}) that hidden SU(3) is broken by the quark-mixing VEVs, SU(5) retains 3 pairs of 5+5bar after H19, H20 become massive (printed there as H19 H20 xi_2, vs (1/2) xi_1 H19 H20 in hep-th/9208023v1 Eq. (5)), b = n5/2 - 15 with n5 = 6 (b0 = 12), and two-group dilaton stabilization therefore does not apply (noting breaking SU(5) to SU(3)xSU(2)xU(1) or SU(4)xU(1) as a possible alternative). Theorem 2 cites these as known and adds the residual SU(2)_H count on Eq. (28) (10 doublets = 5 flavours, b0 = 1), exact single-condensate no-go, certified 80-dps racetrack ratios, and (xi_1, xi_2) threshold exponents."),
    ]

    n_flagged = sum(1 for x in calc_checks if x["status"] == "DISCREPANCY_FLAGGED")
    n_passed = sum(1 for x in calc_checks if x["status"] == "WITHIN_TOLERANCE")
    assert n_flagged + n_passed == len(calc_checks)

    report = {
        "problem": "PC-2350",
        "summary": {
            "checked_by_calculation_count": len(calc_checks),
            "flagged_count": n_flagged,
            "within_tolerance_count": n_passed,
            "manual_reading_only_count": len(manual_notes),
            "eq36_abs_J_computed": float(f"{eq36_j:.12e}"),
            "model1_surviving_thirring_moduli": int(m1_surv),
        },
        "checked_by_calculation": calc_checks,
        "manual_reading_only": manual_notes,
    }
    (DATA / "audit_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"AUDIT_REPORT=OK calc={len(calc_checks)} flagged={n_flagged} within_tol={n_passed} manual={len(manual_notes)}")


if __name__ == "__main__":
    main()
