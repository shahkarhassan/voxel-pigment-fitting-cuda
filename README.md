# Voxel pigment fitting with C++17 and CUDA

A small inverse appearance experiment for a two-material translucent print. Given its thickness and a desired transmitted colour, how many voxels of each material should go in each column?

![Three panels showing target colour, simulated transmission and fraction of material A](preview.png)

Left to right, the requested image, the best simulated transmission, and the material fraction (blue is B, red is A). The print thickens from top to bottom. Some targets are unreachable. For example, even the most transparent mixture in a thick region may transmit too little green light.

## Experiment

A 96 × 64 × 24 grid contains air and two absorbing pigments. Each orthographic ray travels through d occupied voxels, each 0.1 mm thick. For every integer count a between 0 and d, the Beer–Lambert model predicts linear transmission per channel:

    T = exp(-0.1 * (a * mu_A + (d-a) * mu_B))

The solver selects the count with minimum squared RGB error. Each CUDA thread solves one column, using the same function as the CPU. Exhaustive search is feasible here because each ray has at most 25 choices. The raw volume puts A before B. Any permutation within a column produces the same transmission, so this measurement cannot identify layer order.

## Reproduce the CPU experiment

Run in this directory. The programs overwrite their generated outputs.

    make test-cpu

Equivalent manual commands:

    g++ -x c++ -std=c++17 -O2 -Wall -Wextra fit.cu -o fit
    ./fit
    python3 preview.py

| Method | Linear RGB RMSE on 6,144 synthetic targets |
| --- | ---: |
| Fixed split with floor(d/2) voxels of A | 0.235574 |
| Optimised integer counts | 0.153807 |

The C++ checks cover empty space, a known attenuation value, every feasible count at depths 1–24, and the fixed-split baseline. The Python script checks the exported volume and independently recomputes the minimum loss from the rounded CSV values. Display colours use a 1/2.2 power for preview only.

- `columns.csv` contains inputs, counts and fitted colours.
- `materials.raw` is unsigned 8-bit data in z, y, x order with x fastest. Air is 0, A is 1 and B is 2.

## Run the CUDA comparison

Use an NVIDIA GPU and compatible CUDA toolkit.

    nvcc -std=c++17 -O2 fit.cu -o fit_gpu
    ./fit_gpu

or:

    make cuda
    ./fit_gpu

The GPU build first runs the CPU reference. It checks every GPU loss and recomputes the loss of each GPU-selected count on the host with an absolute tolerance of 1e-6. Alternate counts near ties are reported.

**Verification status, 15 December 2026.** CPU reference and Python checks passed. The CUDA path has not yet been compiled or run on NVIDIA hardware. No speedup is claimed.

## Scope

This AI-assisted educational example uses synthetic attenuation values, independent straight rays and white illumination. It omits surface reflection, scattering, lateral light transport and printer calibration. An experimental follow-up could estimate attenuation from measured swatches and evaluate held-out thicknesses before introducing more complex transport.
