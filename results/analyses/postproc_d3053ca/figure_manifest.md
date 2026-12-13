# CO2 Reduction Figure Manifest

## Figure 1: Adsorption-Energy Heatmap
- Input: `figure_adsorption_heatmap.csv`
- Axes: x=`site`, y=`material`, color=`adsorption_energy_ev`; only rows with `quality_flag` = ok.
- Goal: Compare thermodynamic favorability across oxide/site combinations.
- `eads_warning`: E_ads > 0 means not bound at PBE level; below 0.05 eV it is within
  the numerical uncertainty. The geometric `final_state` of run_dft.py is reported unchanged.

## Figure 2: CO2 Activation Scatter
- Input: `figure_activation_scatter.csv`
- Panels: C-O stretch `co_bond_stretch_ang` = `co_bond_avg_ang` - `co_bond_baseline_ang`, and O-C-O bend.
- Baseline: relaxed gas-phase CO2 of the same run (`co_bond_baseline_source`), or --co2-gas-bond-ang.
- Goal: Visualize bond stretching and bending that indicate molecular activation.

## Figure 3: Photo-Thermo Map
- Input: `figure_photo_thermo_map.csv`
- Axes: x=`adsorption_energy_ev`, y=`co2_isolated_first_bright_excitation_ev`, color=`material`, marker=`site`
- Goal: Adsorption energy next to the first bright LrTDDFT excitation of the isolated CO2 in its
  adsorbed geometry (not the optical response of the ZnO-CO2 system; not compared with any photocatalyst
  target).

## Figure 4: Site Ranking by Limiting Potential
- Input: `figure_site_ranking.csv`
- Axes: x=`limiting_potential_v` (V vs RHE, CHE; variant in `co2rr_pathway_template.csv`), y=`material_site`
- Ranked by U_L only (highest first); sites with `pathway_validity` unbound or wrong_intermediate are
  listed without rank.

## Figure 5: Gaussian-Broadened TDDFT Spectra
- Input: `results/tddft/<material>/<site>/transitions.csv` for every site with `quality_flag` = ok.
- Spectra of the isolated CO2 in its adsorbed geometry (not of the oxide/CO2 system).
- Axes: x = excitation energy (eV), y = Gaussian-broadened oscillator strength (eV^-1; f dimensionless),
  sigma = 0.10 eV.

## Primary Table Schema
- File: `co2_reduction_table.csv`
- Required columns: material, site, adsorption_energy_ev, eads_warning, co_bond_avg_ang, co_bond_baseline_ang, co_bond_stretch_ang, oco_angle_deg, co2_isolated_first_bright_excitation_ev, co2_isolated_peak_ev, pathway_validity, limiting_potential_v, rank_by_limiting_potential, quality_flag
- Include units in paper table caption: eV and Angstrom.

## Mechanistic Table Template
- File: `co2rr_pathway_template.csv`
- Auto-filled from `co2rr_corrected_summary.csv` (variant in `co2rr_variant`, default c) when it exists,
  else from `co2rr_pathway_summary.csv`; see `co2rr_corrections_note.md` for the corrections.
- `pathway_validity` = `unbound` (COOH* or CO* desorbed) or `wrong_intermediate` (relaxed structure is
  not COOH*/CO*): dG_* listed, `limiting_potential_v` empty (formal value in
  `limiting_potential_if_bound_v`), not ranked.
- Pathway: * + CO2(g) -> COOH* -> CO* + H2O(g) -> * + CO(g), computational hydrogen electrode.
- `energy_basis` = `free_energy_CHE`: step columns are `dG_*` (ZPE, heat capacity, -TS; slab frozen).
- `energy_basis` = `electronic_energies_only`: step columns are `dE_*`; these are not free energies.
- `limiting_potential_v` = -max(PCET steps at U = 0)/e in V vs RHE; CO desorption is a separate chemical step.
- `*_CO2_adsorption_ev` (* + CO2(g) -> CO2*) is a reference step, not part of the profile.
- `*_O_formation_from_H2O_ev`, if present, is a separate quantity and not part of the CO2 -> CO profile.