Fig. 1 (3D adsorption structures): files written by scripts.visualization.export_pymol.

Files
  <site>.pdb / <site>.cif   relaxed DFT structure of each site (lateral periodic shift only:
                            CO2 carbon at the cell centre); residue SLB = slab, CO2 = adsorbate
  fig01_adsorption_structures.pml   PyMOL script: loads the PDB files and sets one view
                            (sticks + spheres, element colours, white background, orthographic,
                            same tilted side view for every site, only the exposed surface
                            layer + CO2; the z threshold of each site is written in the script)
  fig01_<site>.png          rendered panel of each site (C-O lengths)
  fig01_adsorption_structures.png   panels side by side, (a), (b), (c)
  fig01_<site>_contact.png  the same view with the shortest CO2-surface contact (dashed, A)
  fig01_adsorption_structures_contact.png   contact panels side by side
  render_info.json          renderer used (pymol = headless PyMOL running the commands of the
                            script; ase = ASE + matplotlib fallback with the same atoms and view)

The PNG files are rendered automatically (export_pymol --render auto: PyMOL when the
pymol-open-source Python package is importable, else the ASE/matplotlib fallback).
Installing pymol-open-source (conda-forge) is optional and only changes the renderer.

Re-render interactively in PyMOL
  cd <this folder>
  pymol fig01_adsorption_structures.pml
and uncomment the "render <site>" blocks at the end of the script
(disable/enable/reset/zoom/ray/png); they write fig01_<site>.png and fig01_<site>_contact.png.
