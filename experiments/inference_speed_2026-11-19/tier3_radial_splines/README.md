# Tier 3: per-species cubic splines of the per-edge radial functions (2026-11-19)

`make_aot_compatible(..., spline_knots=K)` / `aot_deploy --spline-knots K` (opt-in; needs T2, T3, T5). Every per-edge
radial function of the v2 model is a function of the sender's species and the distance only: the folded ACE radial
weights g_z(r) (28 channels for the H100 model), and per attention block the normalised keys LN(e0_z(r)) (16) and the
radial bias b(r) (2). They are tabulated per species as cubic Hermite splines on [0.5 A, r_max] (values and
derivatives from the model in float64; clamped beyond r_max, where the functions are exactly zero or carry a zero
cutoff weight). Forces are the spline's own derivative. An approximation: pre-registered pass criteria (written before
any timing) against the exact program, on the real checkpoint in float64: max |dF| <= 1e-4 eV/A, |dE| <= 1e-6 eV/atom,
virial <= 1e-6 relative, NVE drift no worse.

Accuracy, real checkpoint, float64 (Mac CPU), against the exact program (T1-T6):

| knots | 640 atoms: dE/atom, max dF, virial rel | 10,240 atoms: dE/atom, max dF, virial rel |
|---:|---|---|
| 256 | 9.6e-9 eV, 6.7e-6 eV/A, 3.4e-5 | 2.4e-9 eV, 1.3e-5 eV/A, 1.2e-6 |
| 512 | 5.6e-10, 1.0e-6, 4.6e-6 | 1.4e-10, 1.5e-6, 4.8e-8 |
| 1024 | 3.9e-11, 9.3e-8, 7.3e-7 | 8.3e-12, 2.3e-7, 7.4e-9 |
| 2048 | 2.4e-12, 1.2e-8, 5.1e-8 | 5.3e-13, 2.6e-8, 1.1e-9 |
| 4096 | 2.3e-13, 7.2e-10, 2.9e-9 | 1.5e-15, 3.4e-9, 1.4e-10 |

The error falls ~h^4, as a cubic Hermite spline's must. 1024 knots meets every criterion (the 640-atom virial with a
1.4x margin); 2048 knots with >= 20x.

LAMMPS MD on tcm-pc10 (RTX 5060 Ti), with Tier 2 and OMP_NUM_THREADS=6, against Tier 2 alone:

| system | Tier 2 ms/step | Tier 3, 1024 knots | Tier 3, 2048 knots | gain |
|---|---:|---:|---:|---:|
| CsPbI3 10,240 (NVE) | 18.59 | 17.13 | 17.16 | 1.09x |
| CsPbI3 20,480 (NVE) | 36.73 | 33.51 | | 1.10x |
| water 11,664 (frozen) | 42.83 | 39.30 | | 1.09x |

NVE: temperatures agree with the exact program to 7 significant figures over 100 steps, total energy to the printed
digits, pressure to ~2e-6 relative; drift unchanged. Export verification passes for all four packages.

Two test-design artifacts found and fixed before the claim: (1) random tiny-model positions put two pairs at 0.47 A,
below r_min, where the spline extrapolates (its error did not shrink with knots); the test now uses a perturbed grid and
asserts all pairs >= 0.5 A. (2) the conservativeness check used a 1e-6 A finite-difference step, below the round-off
floor set by the model's float32 softmax (the exact program itself misses by 3.8e-6 there); the step is now 1e-4 A,
where both programs meet 2e-7 eV/A.
