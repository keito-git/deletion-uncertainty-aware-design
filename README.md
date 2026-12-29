# Deletion- and uncertainty-aware experiment design: code

Python 3 with numpy and scipy (HiGHS through `scipy.optimize.milp`). Figures use matplotlib.

## Data (public, not included)
- Butterfly wing reflectance spectra: Zenodo record 19019034. Put the `*_reflectance.csv` files in `data/butterflies/`, or set `SPEC_DIR`.
- Natural background spectra (Dorin et al. 2023): Zenodo record 10641891. Flatten the CSV files into `data/backgrounds/`, or set `BG_DIR`.
- `bg_zero_flag.npy` marks the 79 of 402 backgrounds that contain zero reflectance; they are excluded (323 remain).

Run every script from this folder, for example `python3 a_decomp.py`. Scripts that read `sys.argv[1]` take the separation threshold in nm (the paper uses 1, 3 and 5; the main setting is 3), for example `python3 s5e_counts.py 3`.

## Scripts
| Script | Result |
|---|---|
| `env3.py`, `kappa_lib.py`, `clean_lib.py` | Visual model, data loading, deletion-set search |
| `s1_coupling.py` | Coupling of SWS1 with the SWS2 droplet |
| `a_decomp.py`, `a_decomp_mod.py` | Four-condition decomposition |
| `a_refspecies.py` | SWS2 fixed at 443.7 nm (condition A′) |
| `s1_species_media.py` | Species-specific visual models (needs Toomey et al. 2016, supplementary file 2) |
| `a_discrim.py` | Perceptual distance versus identifiability |
| `theorem_H.py` | Check of the Theorem 1 construction, N = 3 to 12 |
| `exact_d.py`, `exact_d_real.py` | Check of Proposition 1 and its counterexamples |
| `kappa_multi.py`, `kappa_group.py` | Deletion resistance at genus level |
| `s6_saturate.py`, `s6c_clean.py`, `full_grid_saturate*.py`, `s5_joint.py` | Deletion-aware cover versus redundancy |
| `a_exact.py` | Integer program for the optimal cover |
| `s2e_robust4.py`, `s4b_counts.py` | Uncertainty-aware design and failure counts |
| `s5b_dense_design.py`, `s5e_counts.py` | Settings not used in the design |
| `m_overlap.py` | Overlap of separating backgrounds under the fixed and coupled models |
| `t1_baselines.py` | Random and information-gain greedy baselines at 10 and 15 backgrounds (Table III) |
| `t2_infogreedy_budget.py`, `t3_infogreedy_budget_16_19.py` | Budget the information-gain greedy design needs for a full certificate |
| `t4_revision.py` | Revision experiments: cost of the lazy cover (`cost`), 2x2 ablation and failure decomposition (`ablation`), failures against the budget and information-gain checks (`curve_part`, `random_chunk`), random tie-breaking (`ties`); outputs in `t4_out/` |
| `figures/` | Figure scripts |

Saved designs (`*.npy`) are included so that the counting scripts can run without redoing the designs.

The `*.out` files next to `t1`–`t3` are the logs behind the baseline numbers in the manuscript.
