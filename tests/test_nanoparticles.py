"""Checked against crystallographic constants and distributions built from
known parameters."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import nanoparticles as n


def test_lattice_parameter_of_silver_matches_the_literature():
    # Face-centred cubic silver, a = 4.0862 A. Its (111) reflection with
    # Cu K-alpha sits at 38.12 deg 2-theta.
    a = n.lattice_parameter_cubic(38.12, (1, 1, 1))
    assert abs(a - 4.0862) < 0.01, a


def test_silver_reflections_all_give_the_same_lattice_parameter():
    peaks = {(1, 1, 1): 38.12, (2, 0, 0): 44.30, (2, 2, 0): 64.45,
             (3, 1, 1): 77.40}
    values = [n.lattice_parameter_cubic(tt, hkl) for hkl, tt in peaks.items()]
    assert max(values) - min(values) < 0.02, values


def test_bragg_law_round_trip():
    d = n.d_spacing(38.12)
    two_theta = 2.0 * np.rad2deg(np.arcsin(n.CU_KALPHA / (2.0 * d)))
    assert abs(two_theta - 38.12) < 1e-6


def test_instrumental_correction_matters_most_for_sharp_peaks():
    # A broad peak barely moves; a sharp one moves a lot.
    broad_raw = n.scherrer(0.60, 38.1)
    broad_cor = n.scherrer(0.60, 38.1, fwhm_instrument_deg=0.1)
    sharp_raw = n.scherrer(0.15, 38.1)
    sharp_cor = n.scherrer(0.15, 38.1, fwhm_instrument_deg=0.1)
    assert (broad_cor - broad_raw) / broad_raw < 0.02
    assert (sharp_cor - sharp_raw) / sharp_raw > 0.25


def test_correction_refuses_a_peak_narrower_than_the_instrument():
    try:
        n.correct_broadening(0.08, 0.10)
    except ValueError:
        return
    raise AssertionError("should have refused")


def test_scherrer_size_falls_as_the_peak_broadens():
    sizes = [n.scherrer(w, 38.1) for w in (0.2, 0.4, 0.8, 1.6)]
    assert all(b < a for a, b in zip(sizes, sizes[1:]))
    # Halving the width doubles the size.
    assert abs(sizes[0] / sizes[1] - 2.0) < 1e-6


def test_williamson_hall_recovers_size_and_strain():
    # Build peaks from a known size and strain, then fit them back.
    size_nm, strain = 25.0, 0.0015
    tt = np.array([38.1, 44.3, 64.4, 77.4, 81.5])
    theta = np.deg2rad(tt / 2.0)
    beta = (n.K_SHAPE * n.CU_KALPHA / (size_nm * 10.0) / np.cos(theta)
            + 4.0 * strain * np.tan(theta))
    out = n.williamson_hall(tt, np.rad2deg(beta))
    assert abs(out["size_nm"] - size_nm) / size_nm < 0.05
    assert abs(out["strain"] - strain) < 2e-4
    assert out["r2"] > 0.99


def test_scherrer_alone_underestimates_size_when_strain_is_present():
    size_nm, strain = 25.0, 0.003
    tt = 77.4
    theta = np.deg2rad(tt / 2.0)
    beta = (n.K_SHAPE * n.CU_KALPHA / (size_nm * 10.0) / np.cos(theta)
            + 4.0 * strain * np.tan(theta))
    naive = n.scherrer(float(np.rad2deg(beta)), tt)
    assert naive < size_nm * 0.8


def test_intensity_mean_exceeds_the_number_mean():
    rng = np.random.default_rng(0)
    d = rng.lognormal(np.log(18.0), 0.32, 400)
    dist = n.size_distribution(d)
    assert dist.intensity_mean > dist.mean * 1.3


def test_lognormal_fit_recovers_its_parameters():
    rng = np.random.default_rng(3)
    d = rng.lognormal(np.log(20.0), 0.30, 3000)
    fit = n.fit_lognormal(d)
    assert abs(fit["median"] - 20.0) / 20.0 < 0.05
    assert abs(fit["sigma"] - 0.30) < 0.03
    assert fit["ks_p"] > 0.01


def test_required_count_grows_with_the_square_of_spread():
    few = n.minimum_count_for_precision(sd=2.0, mean=20.0)
    many = n.minimum_count_for_precision(sd=4.0, mean=20.0)
    assert 3.8 < many / few < 4.2       # ceil() rounding, so not exactly 4


def test_factorial_design_is_balanced_and_orthogonal():
    design = n.factorial_design({"temp": (40, 80), "pH": (6, 10),
                                 "extract": (5, 15)})
    assert all(len(v) == 8 for v in design.values())
    for name, levels in design.items():
        assert sum(levels) == 0                      # balanced
    cols = list(design.values())
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            assert np.dot(cols[i], cols[j]) == 0     # orthogonal


def test_main_effects_recover_the_coefficients_used_to_build_the_response():
    design = n.factorial_design({"A": (0, 1), "B": (0, 1)})
    a = np.array(design["A"], float)
    b = np.array(design["B"], float)
    y = 100.0 + 5.0 * a - 2.0 * b
    eff = n.main_effects(design, y)
    assert abs(eff["A"] - 10.0) < 1e-9      # effect is 2x the coefficient
    assert abs(eff["B"] + 4.0) < 1e-9


def test_interaction_is_found_when_present_and_not_when_absent():
    design = n.factorial_design({"A": (0, 1), "B": (0, 1)})
    a = np.array(design["A"], float)
    b = np.array(design["B"], float)
    no_int = n.interaction_effects(design, 100.0 + 5 * a - 2 * b)
    assert abs(no_int["A x B"]) < 1e-9
    with_int = n.interaction_effects(design, 100.0 + 5 * a - 2 * b + 7 * a * b)
    assert abs(with_int["A x B"] - 14.0) < 1e-9


def test_no_effect_is_significant_against_large_run_to_run_scatter():
    design = n.factorial_design({"A": (0, 1), "B": (0, 1)})
    y = 100.0 + 2.0 * np.array(design["A"], float)
    sig = n.effect_significance(n.main_effects(design, y), n_runs=4,
                                replicate_sd=20.0)
    assert not any(v["significant"] for v in sig.values())


if __name__ == "__main__":
    for fn in list(globals().values()):
        if callable(fn) and getattr(fn, "__name__", "").startswith("test_"):
            fn()
            print("pass:", fn.__name__)
