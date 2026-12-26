"""
nanoparticles.py - the green synthesis characterisation workflow: surface
plasmon resonance from a UV-Vis spectrum, crystallite size from XRD line
broadening, size distributions from TEM counts, and a factorial design over
synthesis conditions.

Two things here are easy to get wrong and are handled explicitly: the Scherrer
equation needs instrumental broadening removed before it means anything, and a
TEM number distribution is not the same population a light-scattering
instrument reports.

Paul Gikonda
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.optimize import curve_fit

# Scherrer shape factor for spherical crystallites with cubic symmetry.
K_SHAPE = 0.94
CU_KALPHA = 1.5406          # angstrom


# ----------------------------------------------------------------------------
# UV-Vis: surface plasmon resonance
# ----------------------------------------------------------------------------

@dataclass
class Plasmon:
    """A fitted SPR band."""

    lambda_max: float          # nm
    absorbance: float
    fwhm: float                # nm
    r2: float

    def __str__(self) -> str:
        return (f"SPR {self.lambda_max:.1f} nm, A = {self.absorbance:.3f}, "
                f"FWHM = {self.fwhm:.1f} nm (R2 {self.r2:.4f})")


def _gauss_plus_background(x, a, mu, sigma, c, m):
    return a * np.exp(-0.5 * ((x - mu) / sigma) ** 2) + c + m * x


def fit_plasmon(wavelength, absorbance, window: tuple[float, float] = (380.0, 700.0)
                ) -> Plasmon:
    """Fit the SPR band as a Gaussian on a sloping background.

    Taking lambda_max as the position of the maximum data point is accurate
    only to the wavelength step and is biased by the scattering background,
    which rises toward the blue. Fitting the band with the background in the
    model removes both problems.
    """
    w = np.asarray(wavelength, float)
    a = np.asarray(absorbance, float)
    mask = (w >= window[0]) & (w <= window[1])
    w, a = w[mask], a[mask]

    guess_mu = float(w[np.argmax(a)])
    p0 = [float(a.max() - a.min()), guess_mu, 40.0, float(a.min()), 0.0]
    popt, _ = curve_fit(_gauss_plus_background, w, a, p0=p0, maxfev=20000)
    amp, mu, sigma, c, m = popt

    resid = a - _gauss_plus_background(w, *popt)
    ss_tot = float(np.sum((a - a.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot else 0.0

    return Plasmon(lambda_max=float(mu), absorbance=float(amp),
                   fwhm=float(2.3548 * abs(sigma)), r2=r2)


def mie_size_estimate(lambda_max: float, metal: str = "Ag") -> float:
    """Rough particle diameter from the SPR position.

    Empirical, and only valid for roughly spherical, well-dispersed particles
    in water in the size range where the dipole term dominates. Aggregation
    red-shifts the band in exactly the way a size increase does, so this
    **cannot distinguish a larger particle from a flocculated smaller one**.
    Treat it as a flag to go and look in the microscope, not as a measurement.
    """
    if metal == "Ag":
        # Ag SPR moves from ~390 nm at 10 nm to ~450 nm at 80 nm.
        return float(np.clip((lambda_max - 386.0) * 1.55, 1.0, 150.0))
    if metal == "Au":
        # Au SPR moves from ~518 nm at 10 nm to ~575 nm at 100 nm.
        return float(np.clip((lambda_max - 516.0) * 1.70, 1.0, 200.0))
    raise ValueError(f"no calibration for {metal}")


# ----------------------------------------------------------------------------
# XRD: Scherrer and Williamson-Hall
# ----------------------------------------------------------------------------

def correct_broadening(fwhm_observed_deg: float, fwhm_instrument_deg: float,
                       profile: str = "gaussian") -> float:
    """Remove instrumental broadening from an observed peak width.

    Gaussian:   beta^2 = B^2 - b^2
    Lorentzian: beta   = B - b

    Skipping this step is the commonest error in a Scherrer calculation. With
    a typical instrumental width of 0.1 deg, an observed 0.30 deg peak gives
    28 nm uncorrected and 30 nm corrected — small. At 0.15 deg observed it
    gives 57 nm uncorrected and 77 nm corrected, a 35% error. The correction
    matters precisely where the crystallites are large.
    """
    B, b = float(fwhm_observed_deg), float(fwhm_instrument_deg)
    if b >= B:
        raise ValueError("observed width is not greater than the instrumental "
                         "width; the peak carries no size information")
    if profile == "gaussian":
        return float(np.sqrt(B * B - b * b))
    if profile == "lorentzian":
        return float(B - b)
    raise ValueError("profile must be 'gaussian' or 'lorentzian'")


def scherrer(fwhm_deg: float, two_theta_deg: float,
             wavelength: float = CU_KALPHA, k: float = K_SHAPE,
             fwhm_instrument_deg: float | None = None,
             profile: str = "gaussian") -> float:
    """Crystallite size in nm: D = K lambda / (beta cos theta).

    beta must be in radians and corrected for instrumental broadening. Pass
    `fwhm_instrument_deg` and the correction is applied here.
    """
    width = fwhm_deg
    if fwhm_instrument_deg is not None:
        width = correct_broadening(fwhm_deg, fwhm_instrument_deg, profile)
    beta = np.deg2rad(width)
    theta = np.deg2rad(two_theta_deg / 2.0)
    return float(k * wavelength / (beta * np.cos(theta)) / 10.0)   # A -> nm


def williamson_hall(two_theta_deg, fwhm_deg, wavelength: float = CU_KALPHA,
                    k: float = K_SHAPE,
                    fwhm_instrument_deg: float | None = None
                    ) -> dict[str, float]:
    """Separate size broadening from strain broadening across several peaks.

        beta cos(theta) = K lambda / D + 4 epsilon sin(theta)

    The intercept gives the size, the slope gives the microstrain. A single
    Scherrer calculation attributes all broadening to size, so it reports a
    crystallite that is too small whenever strain is present.
    """
    tt = np.asarray(two_theta_deg, float)
    fw = np.asarray(fwhm_deg, float)
    if fwhm_instrument_deg is not None:
        fw = np.array([correct_broadening(f, fwhm_instrument_deg) for f in fw])

    theta = np.deg2rad(tt / 2.0)
    beta = np.deg2rad(fw)
    y = beta * np.cos(theta)
    x = 4.0 * np.sin(theta)

    res = stats.linregress(x, y)
    size_nm = float(k * wavelength / res.intercept / 10.0) if res.intercept > 0 else float("inf")
    return {"size_nm": size_nm, "strain": float(res.slope),
            "r2": float(res.rvalue ** 2), "intercept": float(res.intercept),
            "n_peaks": float(len(tt))}


def d_spacing(two_theta_deg: float, wavelength: float = CU_KALPHA) -> float:
    """Bragg's law: d = lambda / (2 sin theta), in angstrom."""
    return float(wavelength / (2.0 * np.sin(np.deg2rad(two_theta_deg / 2.0))))


def lattice_parameter_cubic(two_theta_deg: float, hkl: tuple[int, int, int],
                            wavelength: float = CU_KALPHA) -> float:
    """a = d sqrt(h^2 + k^2 + l^2) for a cubic lattice, in angstrom."""
    h, k, l = hkl
    return float(d_spacing(two_theta_deg, wavelength)
                 * np.sqrt(h * h + k * k + l * l))


# ----------------------------------------------------------------------------
# TEM size distributions
# ----------------------------------------------------------------------------

@dataclass
class SizeDistribution:
    """A measured particle size population and the moments that describe it."""

    n: int
    mean: float
    sd: float
    median: float
    mode_lognormal: float
    d10: float
    d50: float
    d90: float
    pdi: float                  # polydispersity index, (sd/mean)^2
    span: float                 # (d90 - d10) / d50
    intensity_mean: float       # the z-average a DLS instrument would report

    def report(self) -> str:
        return "\n".join([
            f"n counted            {self.n}",
            f"number mean          {self.mean:8.2f} nm +/- {self.sd:.2f}",
            f"median               {self.median:8.2f} nm",
            f"lognormal mode       {self.mode_lognormal:8.2f} nm",
            f"d10 / d50 / d90      {self.d10:6.1f} / {self.d50:.1f} / {self.d90:.1f} nm",
            f"polydispersity index {self.pdi:8.3f}",
            f"span                 {self.span:8.3f}",
            f"intensity-weighted   {self.intensity_mean:8.2f} nm"
            "   (what DLS reports)",
        ])

    def __str__(self) -> str:
        return self.report()


def size_distribution(diameters) -> SizeDistribution:
    """Summarise counted particle diameters.

    The intensity-weighted mean is reported alongside the number mean because
    they are different populations and are routinely confused. Scattering
    intensity goes as d^6, so a handful of large particles dominate a DLS
    result while barely moving the TEM number mean. A TEM mean of 18 nm and a
    DLS z-average of 45 nm are not in conflict; they are measuring different
    weightings of the same sample.
    """
    d = np.asarray(diameters, float)
    d = d[d > 0]
    n = len(d)
    mean = float(d.mean())
    sd = float(d.std(ddof=1))

    log_d = np.log(d)
    mode_ln = float(np.exp(log_d.mean() - log_d.var(ddof=1)))

    d10, d50, d90 = (float(np.percentile(d, q)) for q in (10, 50, 90))
    weights = d ** 6
    intensity_mean = float(np.sum(d * weights) / np.sum(weights))

    return SizeDistribution(
        n=n, mean=mean, sd=sd, median=float(np.median(d)),
        mode_lognormal=mode_ln, d10=d10, d50=d50, d90=d90,
        pdi=float((sd / mean) ** 2), span=float((d90 - d10) / d50),
        intensity_mean=intensity_mean)


def fit_lognormal(diameters) -> dict[str, float]:
    """Fit a lognormal and test it, since particle sizes rarely are normal."""
    d = np.asarray(diameters, float)
    d = d[d > 0]
    shape, loc, scale = stats.lognorm.fit(d, floc=0.0)
    ks = stats.kstest(d, "lognorm", args=(shape, loc, scale))
    return {"sigma": float(shape), "median": float(scale),
            "geometric_sd": float(np.exp(shape)),
            "ks_statistic": float(ks.statistic), "ks_p": float(ks.pvalue)}


def minimum_count_for_precision(sd: float, mean: float,
                                relative_precision: float = 0.05,
                                confidence: float = 0.95) -> int:
    """How many particles must be counted for a given precision on the mean.

    A size reported from 30 counted particles carries a confidence interval
    most papers do not state. This returns the n that the stated precision
    actually requires.
    """
    z = float(stats.norm.ppf(0.5 + confidence / 2.0))
    cv = sd / mean
    return int(np.ceil((z * cv / relative_precision) ** 2))


# ----------------------------------------------------------------------------
# Design of experiments over synthesis conditions
# ----------------------------------------------------------------------------

def factorial_design(factors: dict[str, tuple[float, float]]) -> dict[str, list]:
    """Full two-level factorial over the named factors, in coded units."""
    names = list(factors)
    k = len(names)
    runs = 2 ** k
    design: dict[str, list] = {n: [] for n in names}
    for i in range(runs):
        for j, n in enumerate(names):
            design[n].append(-1 if (i >> j) & 1 == 0 else 1)
    return design


def main_effects(design: dict[str, list], response) -> dict[str, float]:
    """Effect of each factor: mean response at +1 minus mean at -1."""
    y = np.asarray(response, float)
    out = {}
    for name, levels in design.items():
        lv = np.asarray(levels, float)
        out[name] = float(y[lv > 0].mean() - y[lv < 0].mean())
    return out


def interaction_effects(design: dict[str, list], response) -> dict[str, float]:
    """Two-factor interactions, which is where synthesis chemistry usually
    lives: extract concentration and temperature rarely act independently."""
    y = np.asarray(response, float)
    names = list(design)
    out = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            prod = np.asarray(design[a], float) * np.asarray(design[b], float)
            out[f"{a} x {b}"] = float(y[prod > 0].mean() - y[prod < 0].mean())
    return out


def effect_significance(effects: dict[str, float], n_runs: int,
                        replicate_sd: float) -> dict[str, dict[str, float]]:
    """Standard error and significance for each effect.

    An effect is only meaningful against the run-to-run variation of the
    synthesis. Without replicates there is no error estimate and no effect can
    be called significant, however large it looks.
    """
    se = 2.0 * replicate_sd / np.sqrt(n_runs)
    out = {}
    for name, value in effects.items():
        t = value / se if se else float("inf")
        out[name] = {"effect": value, "se": se, "t": t,
                     "significant": abs(t) > 2.0}
    return out
