# Philips-MacBook-Pro

Benchmark setups for [astro-benchmarks](https://github.com/AstroBenchmarks/astro-benchmarks) run on an Apple M5 Pro MacBook Pro (15 CPU cores, 24 GB RAM, macOS 27.2).

| code | benchmark | how to run |
|---|---|---|
| [adirondax](https://github.com/AdirondaxProject/adirondax) | Orszag-Tang | `pip install adirondax h5py && python adirondax/orszag-tang/orszag-tang.py` |
| [IdealMHD](https://github.com/lanyonai/IdealMHD) | Orszag-Tang | `pip install numpy h5py && python idealmhd/orszag-tang/run.py` |

Each script writes `<version>/result.json` and `<version>/data.h5` next to itself, ready to copy into `astro-benchmarks/results/<code>/Philips-MacBook-Pro/orszag-tang/`.

## IdealMHD driver

IdealMHD ships formally verified C kernels with an empty `main()`. `idealmhd/orszag-tang/orszag_tang.c` is the driver. It `#include`s the unmodified `implementations/hyperbolic_ideal_mhd_2d.c`: second-order finite volume with Dedner/GLM divergence cleaning, the variant Lanyon describes using for Orszag-Tang. It uses that file's kernels for minmod reconstruction, fluxes, HLL speeds, wave speeds, the GLM source and SSP-RK3 stages. It runs serially (one core), with periodic boundaries, `ch = 1`, `cp² = 0.18 ch`, and an adaptive timestep `dt = 0.8 / (max|λx|/dx + max|λy|/dy)`. `run.py` clones IdealMHD into `idealmhd/IdealMHD`, compiles with `cc -O3 -mcpu=native`, and times the whole executable.

**One deviation from the verified kernels.** The verified HLL speed estimate bounds only the MHD fast waves, not the GLM cleaning waves at ±`ch`. On Orszag-Tang (|u| ~ 1) that leaves about 80% of interfaces with `s1 > −ch` or `s2 < ch`, and ψ grows exponentially: the run aborts at t ≈ 0.06 for any `ch > 0`. The driver therefore forms the same HLL fluctuations from the verified flux and speed kernels, with the speeds widened to `[min(s1, −ch), max(s2, ch)]`. Compile with `-DUSE_VERIFIED_FLUCTUATIONS` to use the unmodified kernel and reproduce the failure. The plain `ideal_mhd_2d.c` scheme (no divergence cleaning) also fails at 512²: pressure goes negative at t ≈ 0.16.
