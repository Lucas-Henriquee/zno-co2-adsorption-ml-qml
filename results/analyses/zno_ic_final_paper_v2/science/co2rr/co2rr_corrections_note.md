# CO2RR free-energy corrections

File: `co2rr_corrected_summary.csv` (one row per site and variant; written by `scripts/analysis/co2rr_corrections.py` from the energy.json checkpoints, no new DFT).

## Method

Free energies follow the computational hydrogen electrode (Norskov et al., J. Phys. Chem. B 108, 17886 (2004)) for * + CO2(g) -> COOH* -> CO* + H2O(g) -> * + CO(g) (Peterson et al., Energy Environ. Sci. 3, 1311 (2010)), at U = 0 V vs RHE. Adsorbates: harmonic approximation (ASE HarmonicThermo, slab frozen); gases: ideal gas, rigid rotor, harmonic oscillator (ASE IdealGasThermo) at the partial pressures of the run. U_L = -max(dG(CO2 -> COOH*), dG(COOH* -> CO* + H2O))/e.

- **a** - as computed: imaginary adsorbate modes removed from the partition function.
- **b** - quasi-harmonic floor: imaginary adsorbate modes and real adsorbate modes below 50 cm^-1 set to 50 cm^-1, which bounds their spurious entropy. The floor value is a choice of this work: Ribeiro, Marenich, Cramer, Truhlar, J. Phys. Chem. B 115, 14556 (2011) raise low modes to 100 cm^-1. The sensitivity to it is obtained by rerunning with `--low-mode-cm 100`. Gases are unchanged.
- **c** - (b) + semi-empirical gas-phase corrections for PBE (Granda-Marulanda, Rendon-Calle, Builes, Illas, Koper, Calle-Vallejo, ACS Catal. 10, 6900 (2020)): G(CO2) +0.19 eV, G(CO) -0.24 eV. The correction is applied to CO2(g) and CO(g) only; the adsorbates are not corrected. Hence only the steps with a gas-phase CO2 or CO change: the CO2 adsorption step and * + CO2(g) -> COOH* shift by -0.19 eV, CO* -> * + CO(g) by -0.24 eV, and COOH* -> CO* + H2O(g) is unchanged.

Sign convention of (c): G_corr = G_PBE - epsilon, with the PBE gas-phase errors epsilon(CO2) = -0.19 eV and epsilon(CO) = +0.24 eV. The overall reaction CO2(g) + 2(H+ + e-) -> CO(g) + H2O(g) changes by -0.43 eV; its experimental value is +0.20 eV.

Sites whose relaxed COOH* or CO* is not bound to the slab (geometry flag `*_desorbed`) have status `unbound`; sites whose relaxed structure is not COOH*/CO* (flags `cooh_c_bonded_to_lattice_o`, `cooh_dissociated`, `cooh_deprotonated`, `co_dissociated`) have status `wrong_intermediate` (takes precedence). Both are listed with their steps but get no U_L (`limiting_potential_v` empty; the formal value is in `limiting_potential_if_bound_v`) and no rank.

## Overall reaction (identical for every site)

| material | profile | variant | dG_overall (eV) | experiment (eV) |
|---|---|---|---|---|
| ZnO | base | a | +0.681 | +0.20 |
| ZnO | base | b | +0.681 | +0.20 |
| ZnO | base | c | +0.251 | +0.20 |
