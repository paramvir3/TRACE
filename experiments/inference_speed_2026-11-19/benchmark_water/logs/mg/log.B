LAMMPS (30 Sep 2026 - Update 1)
KOKKOS mode with Kokkos version 5.2.1 is enabled
  using double precision
  using view layout = legacy
  will use up to 1 GPU(s) per node
WARNING: When using a single thread, the Kokkos Serial backend (i.e. Makefile.kokkos_mpi_only) gives better performance than the OpenMP backend (src/KOKKOS/kokkos.cpp:334)
WARNING: Turning off GPU-aware MPI since it is not detected, use '-pk kokkos gpu/aware on' to override (src/KOKKOS/kokkos.cpp:427)
  using 1 OpenMP thread(s) per MPI task
package kokkos
package kokkos newton on neigh half
# Head-to-head, liquid water 3x3x3 replica of water.lammps-data (11,664 atoms), frozen positions: force evaluation only.
units           metal
atom_style      atomic
atom_modify     map yes
newton          on
boundary        p p p
read_data       /home/bp443/pa483/symmetrix-h2h/water.lammps-data
Reading data file ...
  orthogonal box = (0 0 0) to (16.043394 16.140627 16.043394)
  1 by 2 by 1 MPI processor grid
  reading atoms ...
  432 atoms
  read_data CPU = 0.014 seconds
replicate       3 3 3
Replication is creating a 3x3x3 = 27 times larger system...
  orthogonal box = (0 0 0) to (48.130183 48.421881 48.130183)
  1 by 2 by 1 MPI processor grid
  11664 atoms
  replicate CPU = 0.009 seconds
pair_style      ${ps}
pair_style      transformers_ace/aot
pair_coeff      * * ${model} H O
pair_coeff      * * /home/bp443/pa483/water_bench/w1_water.pt2 H O
neighbor        1.0 bin
neigh_modify    delay 5 every 1
thermo          50
thermo_style    custom step pe press
thermo_modify   format float %.12g norm no
dump d all custom 1 ${out} id fx fy fz
dump d all custom 1 /home/bp443/pa483/water_bench/mg/f_B.txt id fx fy fz
dump_modify d sort id format float %.10g
run 0

CITE-CITE-CITE-CITE-CITE-CITE-CITE-CITE-CITE-CITE-CITE-CITE-CITE

Your simulation uses code contributions which should be cited:

- KOKKOS package: https://doi.org/10.1145/3731599.3767498

@inproceedings{Johansson25,
 author = {A. Johansson and E. Weinberg and C. Trott and M. McCarthy and S. Moore},
 title = {{LAMMPS-KOKKOS}: {P}erformance Portable Molecular Dynamics Across Exascale Architectures},
 year = 2025,
 booktitle = {Proceedings of the SC '25 Workshops of the International Conference for High Performance Computing,
  Networking, Storage and Analysis},
 pages = {1217--1232},
}

CITE-CITE-CITE-CITE-CITE-CITE-CITE-CITE-CITE-CITE-CITE-CITE-CITE

WARNING: No fixes with time integration, atoms won't move
For more information see https://docs.lammps.org/err0028 (src/verlet.cpp:60)
Neighbor list info ...
  update: every = 1 steps, delay = 5 steps, check = yes
  max neighbors/atom: 2000, page size: 100000
  master list distance cutoff = 7
  ghost atom cutoff = 7
  binsize = 7, bins = 7 7 7
  1 neighbor lists, perpetual/occasional/extra = 1 0 0
  (1) pair transformers_ace/aot/kk, perpetual
      attributes: full, newton on, kokkos_device
      pair build: full/bin/kk/device
      stencil: full/bin/3d
      bin: kk/device
Per MPI rank memory allocation (min/avg/max) = 3.481 | 3.482 | 3.482 Mbytes
   Step         PotEng         Press     
         0  -1656.55129612 -4818.13850744
Loop time of 0.000436973 on 2 procs for 0 steps with 11664 atoms

99.4% CPU use with 2 MPI tasks x 1 OpenMP threads

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Pair    | 0          | 0          | 0          |   0.0 |  0.00
Neigh   | 0          | 0          | 0          |   0.0 |  0.00
Comm    | 0          | 0          | 0          |   0.0 |  0.00
Output  | 0          | 0          | 0          |   0.0 |  0.00
Modify  | 0          | 0          | 0          |   0.0 |  0.00
Other   |            | 0.000437   |            |       |100.00

Nlocal:           5832 ave        5841 max        5823 min
Histogram: 1 0 0 0 0 0 0 0 0 1
Nghost:           9460 ave        9620 max        9300 min
Histogram: 1 0 0 0 0 0 0 0 0 1
Neighs:              0 ave           0 max           0 min
Histogram: 2 0 0 0 0 0 0 0 0 0
FullNghs:       866700 ave      873801 max      859599 min
Histogram: 1 0 0 0 0 0 0 0 0 1

Total # of neighbors = 1733400
Ave neighs/atom = 148.61111
Neighbor list builds = 0
Dangerous builds = 0
Total wall time: 0:00:01
