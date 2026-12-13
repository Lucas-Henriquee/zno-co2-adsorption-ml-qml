# CO2 Reduction Figure Manifest

## Figure 1: Adsorption-Energy Heatmap
- Input: `figure_adsorption_heatmap.csv`
- Axes: x=`site`, y=`material`, color=`adsorption_energy_ev`
- Goal: Compare thermodynamic favorability across oxide/site combinations.

## Figure 2: CO2 Activation Scatter
- Input: `figure_activation_scatter.csv`
- Axes: x=`co_bond_avg_ang`, y=`oco_angle_deg`, color=`reduction_proxy_score`
- Goal: Visualize bond stretching and bending that indicate molecular activation.

## Figure 3: Photo-Thermo Map
- Input: `figure_photo_thermo_map.csv`
- Axes: x=`adsorption_energy_ev`, y=`tddft_onset_ev`, color=`material`, marker=`site`
- Goal: Joint view of adsorption and optical response suitability with site-level markers.

## Figure 4: Site Ranking Bar Chart
- Input: `figure_site_ranking.csv`
- Axes: x=`material_site`, y=`reduction_proxy_score`
- Goal: Show the ordered shortlist for follow-up mechanistic studies.

## Figure 5: Gaussian-Broadened TDDFT Spectra
- Input: `results/tddft/<material>/<site>/transitions.csv` for the best-ranked site in each oxide.
- Axes: x=`energy_ev`, y=`gaussian_broadened_intensity` (normalized)
- Goal: Compare oxide-resolved optical fingerprints using consistent broadening (σ=0.10 eV).

## Primary Table Schema
- File: `co2_reduction_table.csv`
- Required columns: material, site, adsorption_energy_ev, co_bond_avg_ang, oco_angle_deg, tddft_onset_ev, tddft_peak_energy_ev, reduction_proxy_score, quality_flag
- Include units in paper table caption: eV and Angstrom.

## Mechanistic Table Template
- File: `co2rr_pathway_template.csv`
- Auto-filled from `co2rr_pathway_summary.csv` when pathway simulations exist.
- Includes DFT energies for CO2RR intermediates per site (COOH*, CO*, O*), stepwise ΔG, and limiting potential.
- Use this as the core publication table for mechanistic CO2-reduction energetics.