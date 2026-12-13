| Site | E_ads (eV) | Final state | O-C-O (deg) | C-slab (A) | U_L, variant c (V) | Limiting step | NEB paths | MD adsorbed at start site | MD desorbed (persistent) | TDDFT first exc. (eV) |
|---|---|---|---|---|---|---|---|---|---|---|
| Top metal | +0.042 | physisorbed | 178.9 | 2.99 | -1.98 | CO2_to_COOH | top_metal -> bridge: endpoint not a minimum | 0.41 (n=2) | 0.05 (n=2) | 8.179 |
| Top oxygen | -0.011 | physisorbed | 179.3 | 3.46 | unbound | - | bridge -> top_oxygen: fwd < 0.03 eV, rev < 0.03 eV | 0.24 (n=2) | 0.00 (n=2) | 8.193 |
| Bridge | -0.025 | physisorbed | 179.9 | 4.11 | -2.05 | CO2_to_COOH | bridge -> top_oxygen: fwd < 0.03 eV, rev < 0.03 eV; top_metal -> bridge: endpoint not a minimum | 0.11 (n=2) | 0.00 (n=2) | 8.198 |

Note: Differences within ~0.05 eV in E_ads and ~0.1 V in U_L are not resolved; sites are listed in a fixed geometric order.
U_L: CHE limiting potential of CO2 -> CO, variant c, only for pathway_validity ok. NEB: barrier given only when resolved in neb_barriers.csv (fwd = from initial site, rev = from final site); otherwise below the barrier resolution, no saddle or endpoint not a minimum.
MD: mean over the trajectories (n) of the production fractions adsorbed at the start site (lateral site assignment, persistently desorbed frames excluded) and persistently desorbed (CO2-slab distance above the threshold). TDDFT: isolated CO2 in the adsorbed geometry.
Material: ZnO; DFT: GPAW PBE.
