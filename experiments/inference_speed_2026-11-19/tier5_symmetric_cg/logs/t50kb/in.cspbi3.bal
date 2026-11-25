# Head-to-head, CsPbI3 NVE (same protocol as tests/run_lammps/benchmark_aot/in.scale). -var ps / pc set the pair style.
units           metal
atom_style      atomic
atom_modify     map yes
newton          on
boundary        p p p
read_data       ../data.NVT
replicate       ${rx} 1 1
balance         1.0 x ${cut}
mass            1 132.905
mass            2 204.199
mass            3 126.900
pair_style      ${ps}
pair_coeff      * * ${model} Cs Pb I
neighbor        1.0 bin
neigh_modify    delay 5 every 1
velocity        all create 400.0 1428 dist gaussian
fix             1 all nve
timestep        0.002
thermo          50
thermo_style    custom step temp pe ke etotal press
run             30
reset_timestep  0
run             100
