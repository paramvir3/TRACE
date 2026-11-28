LAMMPS (30 Sep 2026 - Update 1)
  using 2 OpenMP thread(s) per MPI task
# H100 benchmark (2026-11-28): CsPbI3 NVE from 400 K, 2 fs; the protocol of tests/run_lammps/benchmark_aot/in.scale and of
# pc38's in.cspbi3 (30 warm-up steps, then 100 timed). -var rx / ry replicate, -var ps / model select the pair style.
units           metal
atom_style      atomic
atom_modify     map yes
newton          on
boundary        p p p
read_data       /root/trace-h100/inputs/data.NVT
Reading data file ...
  triclinic box = (0 0 0) to (83.4736 76.648 71.044) with tilt (0 0 0)
  1 by 1 by 1 MPI processor grid
  reading atoms ...
  10240 atoms
  reading velocities ...
  10240 velocities
  read_data CPU = 0.066 seconds
replicate       ${rx} ${ry} 1
replicate       1 ${ry} 1
replicate       1 1 1
Replication is creating a 1x1x1 = 1 times larger system...
  triclinic box = (0 0 0) to (83.4736 76.648 71.044) with tilt (0 0 0)
  1 by 1 by 1 MPI processor grid
  10240 atoms
  replicate CPU = 0.002 seconds
mass            1 132.905
mass            2 204.199
mass            3 126.900
pair_style      ${ps}
pair_style      transformers_ace
pair_coeff      * * ${model} Cs Pb I
pair_coeff      * * /root/trace-h100/pkg/model.transformers_ace.pt Cs Pb I
neighbor        1.0 bin
neigh_modify    delay 5 every 1
velocity        all create 400.0 1428 dist gaussian
fix             1 all nve
timestep        0.002
thermo          50
thermo_style    custom step temp pe ke etotal press
thermo_modify   format float %.10g
run             30
Neighbor list info ...
  update: every = 1 steps, delay = 5 steps, check = yes
  max neighbors/atom: 2000, page size: 100000
  master list distance cutoff = 7
  ghost atom cutoff = 7
  binsize = 3.5, bins = 24 22 21
  1 neighbor lists, perpetual/occasional/extra = 1 0 0
  (1) pair transformers_ace, perpetual
      attributes: full, newton on, ghost
      pair build: full/bin/ghost
      stencil: full/ghost/bin/3d
      bin: standard
Per MPI rank memory allocation (min/avg/max) = 8.962 | 8.962 | 8.962 Mbytes
   Step          Temp          PotEng         KinEng         TotEng         Press     
         0  400 -326446.8381 529.3978499 -325917.4403 6004.800266
        30  379.073087 -326419.1356 501.701193 -325917.4344 6827.028449
Loop time of 4.79402 on 2 procs for 30 steps with 10240 atoms

Performance: 1.081 ns/day, 22.195 hours/ns, 6.258 timesteps/s, 64.080 katom-step/s
103.7% CPU use with 1 MPI tasks x 2 OpenMP threads

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Pair    | 4.7896     | 4.7896     | 4.7896     |   0.0 | 99.91
Neigh   | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0.0010768  | 0.0010768  | 0.0010768  |   0.0 |  0.02
Output  | 6.262e-05  | 6.262e-05  | 6.262e-05  |   0.0 |  0.00
Modify  | 0.0023849  | 0.0023849  | 0.0023849  |   0.0 |  0.05
Other   |            | 0.0009072  |            |       |  0.02

Nlocal:          10240 ave       10240 max       10240 min
Histogram: 1 0 0 0 0 0 0 0 0 0
Nghost:           6755 ave        6755 max        6755 min
Histogram: 1 0 0 0 0 0 0 0 0 0
Neighs:              0 ave           0 max           0 min
Histogram: 1 0 0 0 0 0 0 0 0 0
FullNghs:       292712 ave      292712 max      292712 min
Histogram: 1 0 0 0 0 0 0 0 0 0

Total # of neighbors = 292712
Ave neighs/atom = 28.585156
Neighbor list builds = 0
Dangerous builds = 0
reset_timestep  0
run             100
Per MPI rank memory allocation (min/avg/max) = 8.962 | 8.962 | 8.962 Mbytes
   Step          Temp          PotEng         KinEng         TotEng         Press     
         0  379.073087 -326419.1355 501.701193 -325917.4344 6827.028019
        50  402.2796427 -326449.8574 532.4149447 -325917.4425 7867.133461
       100  400.1037965 -326446.9762 529.5352239 -325917.441 6402.285458
Loop time of 5.49338 on 2 procs for 100 steps with 10240 atoms

Performance: 3.146 ns/day, 7.630 hours/ns, 18.204 timesteps/s, 186.406 katom-step/s
115.5% CPU use with 1 MPI tasks x 2 OpenMP threads

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Pair    | 5.4375     | 5.4375     | 5.4375     |   0.0 | 98.98
Neigh   | 0.043829   | 0.043829   | 0.043829   |   0.0 |  0.80
Comm    | 0.0032371  | 0.0032371  | 0.0032371  |   0.0 |  0.06
Output  | 0.00010492 | 0.00010492 | 0.00010492 |   0.0 |  0.00
Modify  | 0.0060116  | 0.0060116  | 0.0060116  |   0.0 |  0.11
Other   |            | 0.002738   |            |       |  0.05

Nlocal:          10240 ave       10240 max       10240 min
Histogram: 1 0 0 0 0 0 0 0 0 0
Nghost:           6717 ave        6717 max        6717 min
Histogram: 1 0 0 0 0 0 0 0 0 0
Neighs:              0 ave           0 max           0 min
Histogram: 1 0 0 0 0 0 0 0 0 0
FullNghs:       292084 ave      292084 max      292084 min
Histogram: 1 0 0 0 0 0 0 0 0 0

Total # of neighbors = 292084
Ave neighs/atom = 28.523828
Neighbor list builds = 2
Dangerous builds = 0
Total wall time: 0:00:11
