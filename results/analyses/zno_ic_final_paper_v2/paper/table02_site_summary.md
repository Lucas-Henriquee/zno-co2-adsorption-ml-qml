| Site | E_ads (eV) | Final state | O-C-O (deg) | Shortest C–surface distance (Å) | U_L, variant c (V) | Limiting step | NEB paths | MD adsorbed at start site | MD desorbed (persistent) | TDDFT first exc. (eV) |
|---|---|---|---|---|---|---|---|---|---|---|
| Top metal | +0.042 | physisorbed | 178.9 | 2.99 | -1.98 | CO2_to_COOH | top_metal -> bridge: endpoint not a minimum | 0.34 (0.20–0.57, n=3) | 0.03 (0.00–0.09, n=3) | 8.180 |
| Top oxygen | -0.011 | physisorbed | 179.3 | 3.46 | unbound | - | bridge -> top_oxygen: fwd < 0.03 eV, rev < 0.03 eV | 0.22 (0.08–0.39, n=3) | 0.00 (0.00–0.00, n=3) | 8.193 |
| Bridge | -0.025 | physisorbed | 179.9 | 4.11 | -2.05 | CO2_to_COOH | bridge -> top_oxygen: fwd < 0.03 eV, rev < 0.03 eV; top_metal -> bridge: endpoint not a minimum | 0.13 (0.01–0.21, n=3) | 0.00 (0.00–0.00, n=3) | 8.199 |

Note: Differences within ~0.05 eV in E_ads and ~0.1 V in U_L are not resolved; sites are listed in a fixed geometric order.
U_L: CHE limiting potential of CO2 -> CO, variant c, only for pathway_validity ok. NEB: barrier given only when resolved in neb_barriers.csv (fwd = from initial site, rev = from final site); otherwise below the barrier resolution, no saddle or endpoint not a minimum.
Shortest C–surface distance: minimum distance from C to any slab atom (not the C height above the topmost surface atom of Fig. 3b).
MD: mean over the trajectories with the per-seed range and n (partial = trajectory not finished) of the production fractions adsorbed at the start site (site assignment within the site radius, persistently desorbed frames excluded) and persistently desorbed (shortest CO2–surface distance above the threshold). TDDFT: isolated CO2 in the adsorbed geometry.
Material: ZnO; DFT: GPAW PBE.
