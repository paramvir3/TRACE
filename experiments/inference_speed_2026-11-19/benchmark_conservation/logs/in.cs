# Step 2 (2026-11-22): NVE energy conservation, CsPbI3 10240 atoms, 400 K start.
units           metal
atom_style      atomic
atom_modify     map yes
newton          on
boundary        p p p
read_data       /home/bp443/pa483/symmetrix-h2h/data.NVT
mass            1 132.905
mass            2 204.199
mass            3 126.900
pair_style      ${ps}
pair_coeff      * * ${model} Cs Pb I
neighbor        1.0 bin
neigh_modify    delay 0 every 1 check yes
velocity        all create 400.0 1428 dist gaussian mom yes rot yes
fix             1 all nve
timestep        ${dt}
thermo          ${th}
thermo_style    custom step time temp pe ke etotal press
thermo_modify   format float %.12g norm no
run             ${n}
