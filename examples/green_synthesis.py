"""
Green synthesis of silver nanoparticles, characterised end to end: screening
design over the synthesis conditions, then UV-Vis, XRD and TEM on the best run.

Data are simulated from known physics so every recovered value can be checked
against the truth.

    python examples/green_synthesis.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import nanoparticles as n

rng = np.random.default_rng(31)


def main() -> None:
    # ---- 1. Screening design -----------------------------------------------
    print("SCREENING DESIGN - 2^3 full factorial, response = SPR absorbance\n")
    factors = {"temperature (40/80 C)": (40, 80),
               "pH (6/10)": (6, 10),
               "leaf extract (5/15 %v/v)": (5, 15)}
    design = n.factorial_design(factors)

    A = np.array(design["temperature (40/80 C)"], float)
    B = np.array(design["pH (6/10)"], float)
    C = np.array(design["leaf extract (5/15 %v/v)"], float)
    # Temperature and extract concentration interact: hot and concentrated
    # gives far more than either alone.
    yield_ = (0.95 + 0.18 * A + 0.26 * B + 0.21 * C + 0.19 * A * C
              + rng.normal(0, 0.02, 8))
    replicate_sd = 0.02

    print(f"  {'run':>3}  {'T':>3} {'pH':>3} {'ext':>4}   absorbance")
    for i in range(8):
        print(f"  {i + 1:>3}  {A[i]:+3.0f} {B[i]:+3.0f} {C[i]:+4.0f}"
              f"   {yield_[i]:9.3f}")

    print("\n  Main effects")
    for name, val in n.main_effects(design, yield_).items():
        print(f"    {name:<28s} {val:+7.3f}")
    print("\n  Two-factor interactions")
    inter = n.interaction_effects(design, yield_)
    for name, val in inter.items():
        print(f"    {name:<52s} {val:+7.3f}")

    print("\n  Significance against run-to-run scatter "
          f"(sd = {replicate_sd})")
    allsig = n.effect_significance({**n.main_effects(design, yield_), **inter},
                                   n_runs=8, replicate_sd=replicate_sd)
    for name, s in allsig.items():
        mark = "significant" if s["significant"] else "not significant"
        print(f"    {name:<52s} t = {s['t']:+7.2f}  {mark}")
    print("\n  The temperature x extract interaction is real, so the two "
          "factors\n  cannot be optimised one at a time.")

    # ---- 2. UV-Vis on the best run ------------------------------------------
    print("\n\nUV-VIS - best run (80 C, pH 10, 15% extract)")
    wl = np.arange(350.0, 750.0, 1.0)
    true_lambda, true_fwhm = 412.0, 62.0
    sigma = true_fwhm / 2.3548
    spec = (1.42 * np.exp(-0.5 * ((wl - true_lambda) / sigma) ** 2)
            + 0.55 * np.exp(-(wl - 350.0) / 180.0)      # scattering background
            + rng.normal(0, 0.004, len(wl)))
    spr = n.fit_plasmon(wl, spec)
    print(f"  raw maximum at        {wl[np.argmax(spec)]:.0f} nm"
          f"       (biased by the background)")
    print(f"  fitted {spr}")
    print(f"  true lambda_max {true_lambda:.0f} nm, true FWHM {true_fwhm:.0f} nm")
    print(f"  indicative diameter from SPR position: "
          f"{n.mie_size_estimate(spr.lambda_max, 'Ag'):.0f} nm")
    print("  (aggregation red-shifts the band exactly as growth does; "
          "confirm in TEM)")

    # ---- 3. XRD --------------------------------------------------------------
    print("\n\nXRD - face-centred cubic silver")
    peaks = [(38.12, (1, 1, 1)), (44.30, (2, 0, 0)),
             (64.45, (2, 2, 0)), (77.40, (3, 1, 1))]
    true_size, true_strain = 22.0, 0.0012
    widths = []
    print(f"  {'2-theta':>8} {'hkl':>9} {'d (A)':>8} {'a (A)':>8} {'FWHM':>7}"
          f" {'Scherrer':>10}")
    for tt, hkl in peaks:
        theta = np.deg2rad(tt / 2.0)
        beta = (n.K_SHAPE * n.CU_KALPHA / (true_size * 10.0) / np.cos(theta)
                + 4.0 * true_strain * np.tan(theta))
        fwhm = float(np.rad2deg(beta))
        widths.append(fwhm)
        print(f"  {tt:8.2f} {str(hkl):>9} {n.d_spacing(tt):8.4f}"
              f" {n.lattice_parameter_cubic(tt, hkl):8.4f} {fwhm:7.3f}"
              f" {n.scherrer(fwhm, tt):9.1f} nm")

    wh = n.williamson_hall([p[0] for p in peaks], widths)
    print(f"\n  lattice parameter, mean of four reflections: "
          f"{np.mean([n.lattice_parameter_cubic(tt, hkl) for tt, hkl in peaks]):.4f} A"
          f"   (silver, literature 4.0862 A)")
    print(f"  Williamson-Hall size   {wh['size_nm']:6.1f} nm"
          f"   (true {true_size:.0f} nm)")
    print(f"  Williamson-Hall strain {wh['strain']:8.5f}"
          f"   (true {true_strain:.5f})")
    print(f"  fit R2                 {wh['r2']:6.4f}")
    print("\n  Each single-peak Scherrer value is lower than the true size, "
          "and falls\n  further at high angle, because strain broadening is "
          "being read as size.")

    # ---- 4. TEM --------------------------------------------------------------
    print("\n\nTEM - counted particle diameters")
    counts = rng.lognormal(np.log(19.0), 0.31, 180)
    dist = n.size_distribution(counts)
    print("  " + dist.report().replace("\n", "\n  "))

    fit = n.fit_lognormal(counts)
    verdict = ("consistent with lognormal" if fit["ks_p"] > 0.05
               else "NOT lognormal")
    print(f"\n  lognormal fit: median {fit['median']:.1f} nm, "
          f"geometric SD {fit['geometric_sd']:.2f}, "
          f"KS p = {fit['ks_p']:.3f}  -> {verdict}")

    need = n.minimum_count_for_precision(dist.sd, dist.mean,
                                         relative_precision=0.05)
    print(f"\n  {dist.n} particles counted; {need} are needed for the mean to "
          f"be\n  precise to 5% at 95% confidence."
          f"  {'Sufficient.' if dist.n >= need else 'Count more.'}")

    print(f"\n  XRD crystallite {wh['size_nm']:.0f} nm against TEM particle "
          f"{dist.mean:.0f} nm:\n  particles this close to the crystallite "
          "size are largely single-domain.")


if __name__ == "__main__":
    main()
