# Fig. 1: 3D views of the relaxed ZnO-CO2 structures (written by scripts.visualization.export_pymol).
# Run from this folder: pymol fig01_adsorption_structures.pml
# Shown: CO2 and the exposed surface layer (slab atoms with z above the threshold of each site).

reinitialize
bg_color white
set orthoscopic, 1
set ray_opaque_background, 1
set antialias, 2
set ray_shadows, 0
set depth_cue, 0
set specular, 0.25
set sphere_scale, 0.3
set stick_radius, 0.12
set stick_color, grey70
set label_size, 18
set label_color, black
set label_distance_digits, 3
set dash_color, grey50
set dash_gap, 0
set dash_radius, 0.0
set auto_zoom, 0
set_color fig01_zn, [0.49, 0.5, 0.69]
set_color fig01_o, [0.8, 0.22, 0.24]
set_color fig01_c, [0.25, 0.26, 0.29]

# ---- top_metal (Top metal): exposed layer = slab atoms with z > 11.923 A
load top_metal.pdb, top_metal
select top_metal_co2, top_metal and resn CO2
# ids of the slab atoms with z > 11.923 A in top_metal.pdb
select top_metal_surface, top_metal and resn SLB and id 5+6+7+8+13+14+15+16
select top_metal_shown, top_metal_co2 or top_metal_surface
hide everything, top_metal
show sticks, top_metal_shown
show spheres, top_metal_shown
color fig01_zn, top_metal and elem Zn
color fig01_o, top_metal and elem O
color fig01_c, top_metal and elem C
set stick_color, grey70, top_metal
rotate x, -70.0, top_metal, camera=0, origin=[0, 0, 0]
# shortest CO2-surface contact C–Zn 2.99 A (fig01_<site>_contact.png)
distance top_metal_dist_contact, top_metal and id 18, top_metal and id 6
set dash_gap, 0.15, top_metal_dist_contact
set dash_length, 0.15, top_metal_dist_contact
set dash_radius, 0.03, top_metal_dist_contact
set dash_color, grey20, top_metal_dist_contact
set label_distance_digits, 2, top_metal_dist_contact
show labels, top_metal_dist_contact
# C-O length 1.174 A
distance top_metal_dist_co1, top_metal and id 18, top_metal and id 17
# C-O length 1.173 A
distance top_metal_dist_co2, top_metal and id 18, top_metal and id 19
hide dashes, top_metal_dist_co*
show labels, top_metal_dist_co*

# ---- top_oxygen (Top oxygen): exposed layer = slab atoms with z > 11.928 A
load top_oxygen.pdb, top_oxygen
select top_oxygen_co2, top_oxygen and resn CO2
# ids of the slab atoms with z > 11.928 A in top_oxygen.pdb
select top_oxygen_surface, top_oxygen and resn SLB and id 5+6+7+8+13+14+15+16
select top_oxygen_shown, top_oxygen_co2 or top_oxygen_surface
hide everything, top_oxygen
show sticks, top_oxygen_shown
show spheres, top_oxygen_shown
color fig01_zn, top_oxygen and elem Zn
color fig01_o, top_oxygen and elem O
color fig01_c, top_oxygen and elem C
set stick_color, grey70, top_oxygen
rotate x, -70.0, top_oxygen, camera=0, origin=[0, 0, 0]
# shortest CO2-surface contact O–O 3.32 A (fig01_<site>_contact.png)
distance top_oxygen_dist_contact, top_oxygen and id 19, top_oxygen and id 8
set dash_gap, 0.15, top_oxygen_dist_contact
set dash_length, 0.15, top_oxygen_dist_contact
set dash_radius, 0.03, top_oxygen_dist_contact
set dash_color, grey20, top_oxygen_dist_contact
set label_distance_digits, 2, top_oxygen_dist_contact
show labels, top_oxygen_dist_contact
# C-O length 1.174 A
distance top_oxygen_dist_co1, top_oxygen and id 18, top_oxygen and id 17
# C-O length 1.173 A
distance top_oxygen_dist_co2, top_oxygen and id 18, top_oxygen and id 19
hide dashes, top_oxygen_dist_co*
show labels, top_oxygen_dist_co*

# ---- bridge (Bridge): exposed layer = slab atoms with z > 11.929 A
load bridge.pdb, bridge
select bridge_co2, bridge and resn CO2
# ids of the slab atoms with z > 11.929 A in bridge.pdb
select bridge_surface, bridge and resn SLB and id 5+6+7+8+13+14+15+16
select bridge_shown, bridge_co2 or bridge_surface
hide everything, bridge
show sticks, bridge_shown
show spheres, bridge_shown
color fig01_zn, bridge and elem Zn
color fig01_o, bridge and elem O
color fig01_c, bridge and elem C
set stick_color, grey70, bridge
rotate x, -70.0, bridge, camera=0, origin=[0, 0, 0]
# shortest CO2-surface contact O–Zn 3.02 A (fig01_<site>_contact.png)
distance bridge_dist_contact, bridge and id 19, bridge and id 6
set dash_gap, 0.15, bridge_dist_contact
set dash_length, 0.15, bridge_dist_contact
set dash_radius, 0.03, bridge_dist_contact
set dash_color, grey20, bridge_dist_contact
set label_distance_digits, 2, bridge_dist_contact
show labels, bridge_dist_contact
# C-O length 1.173 A
distance bridge_dist_co1, bridge and id 18, bridge and id 17
# C-O length 1.174 A
distance bridge_dist_co2, bridge and id 18, bridge and id 19
hide dashes, bridge_dist_co*
show labels, bridge_dist_co*

deselect
# One site at a time: same view for each.
# ---- render top_metal (uncomment to save fig01_top_metal.png)
# disable
# enable top_metal
# enable top_metal_dist_co*
# reset
# zoom top_metal_shown, 1.5
# ray 1600, 1600
# png fig01_top_metal.png, dpi=600
# ---- render top_metal (uncomment to save fig01_top_metal_contact.png)
# disable
# enable top_metal
# enable top_metal_dist_contact
# reset
# zoom top_metal_shown, 1.5
# ray 1600, 1600
# png fig01_top_metal_contact.png, dpi=600
# ---- render top_oxygen (uncomment to save fig01_top_oxygen.png)
# disable
# enable top_oxygen
# enable top_oxygen_dist_co*
# reset
# zoom top_oxygen_shown, 1.5
# ray 1600, 1600
# png fig01_top_oxygen.png, dpi=600
# ---- render top_oxygen (uncomment to save fig01_top_oxygen_contact.png)
# disable
# enable top_oxygen
# enable top_oxygen_dist_contact
# reset
# zoom top_oxygen_shown, 1.5
# ray 1600, 1600
# png fig01_top_oxygen_contact.png, dpi=600
# ---- render bridge (uncomment to save fig01_bridge.png)
# disable
# enable bridge
# enable bridge_dist_co*
# reset
# zoom bridge_shown, 1.5
# ray 1600, 1600
# png fig01_bridge.png, dpi=600
# ---- render bridge (uncomment to save fig01_bridge_contact.png)
# disable
# enable bridge
# enable bridge_dist_contact
# reset
# zoom bridge_shown, 1.5
# ray 1600, 1600
# png fig01_bridge_contact.png, dpi=600

# Interactive start: top_metal
disable
enable top_metal
enable top_metal_dist_co*
reset
zoom top_metal_shown, 1.5
