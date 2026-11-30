# Fixed Cartesian coordinates with CUDA graphs

This two-atom, four-bead harmonic example uses an additional harmonic bias
and an `nm_gle` thermostat. It fixes the y coordinate of atom 1 and the x
coordinate of atom 2. Masses and initial coordinates are explicit; the fixed
coordinates are identical across beads. It needs no external force client.

With i-PI installed and a CUDA-capable PyTorch environment, run in this folder:

```sh
i-pi input.xml --backend torch --device cuda --jit
```

The first two physical steps warm the caches, the third records CUDA graphs,
and the remaining steps replay them. The log must report that the step was
recorded; `--jit` alone does not prove graph replay. The focused regression
tests count actual graph segment replays and compare eager/JIT positions,
momenta, conserved quantities, removed kinetic energy and RNG states.

To run the eager reference, use a fresh copy of this folder and omit `--jit`.
Fixed-DOF JIT is restricted to torch/CUDA, closed-path NVE and NVT `nm_gle`;
JAX, barostats, open paths and other thermostats retain their guards.
