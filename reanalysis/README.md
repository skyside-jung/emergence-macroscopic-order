# Retrospective spatiotemporal analysis (P1–P4)

Proposed release: v1.1.0 — 2026-12-06

Companion research code and derived data for *Emergence of Macroscopic Order through Microscopic Interactions: An Information-Theoretic and Computational Investigation* (Namsu Jung).

This addition preserves the original V1–V5 simulation protocol, results and v1.0.0 release. It contains retrospective analyses of archived configurations and learning summaries, not newly generated Monte Carlo trajectories.

- `p123/`: spin-flip-symmetrized mutual information and correlation range (P1), growth and size scaling (P2), and toroidal cluster wrapping (P3).
- `p4_analysis/`: physical covariance-spectrum reference, matched condition/time comparisons to learned representations, observation-budget dependence, grouped validation against covariance-based baselines, and wrapping persistence (P4). V2 and V3/V5 ensembles are matched by condition/time, not by individual trajectory.
- `figures/`: additional manuscript and supplementary figures.
- `plot_physical_reference.py`: regenerate the additional main-text figure from the provided P4 tables.
- `REPRODUCE.md`: dependencies, commands and input archive identities.
- `SHA256SUMS.txt`: checksums of the files in this subdirectory.

Results support a distinction between geometric wrapping, physical ordering and finite-sample recognition. Pairwise information is determined by two-point correlation for the spin-flip-symmetric binary pair distribution. Additional information descriptors did not consistently improve held-out predictive performance over covariance-based baselines. Higher-order information structure is not established by these results.

Original research release: https://github.com/skyside-jung/emergence-macroscopic-order/releases/tag/v1.0.0

Original archive DOI: https://doi.org/10.5281/zenodo.24812213 (v1.0.0-era research materials; coverage of the required input archives should be checked). The new version will have its own archive identifier if deposited.
