# Step-0 energy, forces and full pressure tensor (2026-11-26). -var data rx ry rz nw types ps model out
units           metal
atom_style      atomic
atom_modify     map yes
newton          ${nw}
boundary        p p p
read_data       ${data}
replicate       ${rx} ${ry} ${rz}
pair_style      ${ps}
pair_coeff      * * ${model} ${types}
neighbor        1.0 bin
thermo_style    custom step pe pxx pyy pzz pyz pxz pxy press
thermo_modify   format float %.15g norm no
dump d all custom 1 ${out} id fx fy fz
dump_modify d sort id format float %.12g
run 0
