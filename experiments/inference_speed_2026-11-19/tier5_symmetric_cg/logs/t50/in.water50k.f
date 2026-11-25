# Head-to-head, liquid water 3x3x3 replica of water.lammps-data (11,664 atoms), frozen positions: force evaluation only.
units           metal
atom_style      atomic
atom_modify     map yes
newton          on
boundary        p p p
read_data       /home/bp443/pa483/symmetrix-h2h/water.lammps-data
replicate       5 5 5
pair_style      ${ps}
pair_coeff      * * ${model} H O
neighbor        1.0 bin
neigh_modify    delay 5 every 1
thermo          50
thermo_style    custom step pe press
thermo_modify   format float %.12g norm no
dump d all custom 1 ${out} id fx fy fz
dump_modify d sort id format float %.10g
run 0
