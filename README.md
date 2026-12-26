# nanoparticle-characterisation

The green synthesis workflow end to end: plasmon resonance from UV-Vis,
crystallite size from XRD line broadening, size distributions from TEM counts,
and a factorial design over synthesis conditions.

Two things in this workflow are routinely got wrong, and both are handled
explicitly here.

## Install

```
git clone https://github.com/dr-paulgikonda/nanoparticle-characterisation
cd nanoparticle-characterisation
pip install numpy scipy
```

```
python examples/green_synthesis.py
```

The example runs a 2³ design, finds a real temperature × extract interaction,
then characterises the best run by UV-Vis, XRD and TEM — recovering the true
crystallite size of 22.0 nm and strain of 0.00120 from the simulated
diffractogram, and a lattice parameter of 4.0859 Å against silver's literature
4.0862 Å.

## The first mistake: Scherrer without an instrumental correction

The Scherrer equation needs the *sample's* broadening, not the peak width the
diffractometer printed. Instrumental broadening must be removed first:

```python
n.scherrer(fwhm_deg=0.15, two_theta_deg=38.1, fwhm_instrument_deg=0.1)
```

With a 0.1° instrumental width, a broad 0.60° peak barely moves — under 2%.
A sharp 0.15° peak moves from **58.5 nm to 78.5 nm**. The correction matters
precisely where the crystallites are large, which is where people skip it.

### And Scherrer alone attributes all broadening to size

```
β cos θ = Kλ/D + 4ε sin θ
```

Strain broadens peaks too, and it broadens them more at high angle. Fit several
reflections with `williamson_hall` and the intercept gives the size while the
slope gives the microstrain. In the worked example, single-peak Scherrer
returns 17.8 nm at the (111) reflection and 15.1 nm at (311) — both wrong,
both wrong by different amounts — while Williamson-Hall returns the true 22 nm.
**A Scherrer size that falls as you move to higher angle is telling you there
is strain, not that your crystallites shrank.**

## The second mistake: comparing a TEM mean with a DLS z-average

They are different populations. Scattering intensity goes as d⁶, so a handful
of large particles dominate a light-scattering result while barely moving a
counted number mean. `size_distribution` reports both:

```
number mean          20.91 nm
intensity-weighted   35.79 nm   (what DLS reports)
```

A TEM mean of 21 nm and a DLS z-average of 36 nm are not in conflict and do not
need reconciling. They are the same sample weighted two ways.

Also returned: median, lognormal mode, d10/d50/d90, polydispersity index and
span. `fit_lognormal` fits the distribution **and runs a KS test**, because
particle sizes are usually lognormal and occasionally are not, and a quoted
mean ± SD assumes something that should be checked.

`minimum_count_for_precision` answers the question papers rarely state: how
many particles must be counted for the mean to be precise to 5%. In the
example, 180 were counted and 192 are needed.

## SPR position is not a size measurement

`fit_plasmon` fits the band as a Gaussian on a sloping background, which
removes the blue-rising scattering bias that shifts a raw λ_max by several nm.

`mie_size_estimate` converts λ_max to an indicative diameter and the docstring
says plainly what it cannot do: **aggregation red-shifts the band in exactly
the way growth does.** It is a prompt to look in the microscope, not a result.

## Design of experiments

```python
design = n.factorial_design({"temp": (40, 80), "pH": (6, 10), "extract": (5, 15)})
n.main_effects(design, response)
n.interaction_effects(design, response)
n.effect_significance(effects, n_runs=8, replicate_sd=0.02)
```

Interactions are computed as a matter of course, because synthesis chemistry is
where they live — extract concentration and temperature do not act
independently, and a one-factor-at-a-time optimisation will miss the optimum
entirely. `effect_significance` requires a replicate SD: without replicates
there is no error estimate and no effect can be called significant, however
large it looks.

## Tests

```
python tests/test_nanoparticles.py
```

Fifteen tests. The crystallography ones assert against constants that cannot
be fudged: four silver reflections must all return the same lattice parameter
to within 0.02 Å, Bragg's law must round-trip, and Williamson-Hall must recover
a size and strain used to build the peaks.

## Scope

Characterisation arithmetic. No instrument file parsers — export two columns.
No peak fitting of a raw diffractogram; FWHM values are taken as given, since
profile fitting a real pattern needs decisions about background and K-α₂
stripping that belong to the operator.

## Licence

MIT.
