# Head-to-head, CsPbI3 NVE (same protocol as tests/run_lammps/benchmark_aot/in.scale). -var ps / pc set the pair style.
units           metal
atom_style      atomic
atom_modify     map yes
newton          on
boundary        p p p
read_data       /home/bp443/pa483/symmetrix-h2h/data.NVT
replicate       ${rx} 1 1
mass            1 132.905
mass            2 204.199
mass            3 126.900
pair_style      ${ps}
pair_coeff      * * ${model} Cs Pb I
neighbor        1.0 bin
neigh_modify    delay 5 every 1
timestep        0.002
thermo          50
thermo_style    custom step pe press pxx pyy pzz pxy
thermo_modify   format float %.12g norm no
dump d all custom 1 ${out} id fx fy fz
dump_modify d sort id format float %.10g
run 0
