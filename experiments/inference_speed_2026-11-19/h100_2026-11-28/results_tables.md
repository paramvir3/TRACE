## Timing (100 steps per run; median [min-max] over repeats)

| system | atoms | style | repeats | ms/step | spread % | us/atom/step | ns/day | peak GPU MiB | Pair % | Neigh % | builds | LAMMPS ns/day (median run) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cs10k | 10,240 | aot | 10 | 2.694 [2.659-3.033] | 13.9 | 0.2631 | 64.1 | 775 | 85.5 | 10.2 | 2 | 64.179 |
| cs10k | 10,240 | kk | 5 | 2.125 [2.090-2.136] | 2.2 | 0.2075 | 81.3 | 771 | 96.5 | 0.2 | 2 | 81.317 |
| cs10k | 10,240 | ts | 10 | 55.383 [54.839-57.558] | 4.9 | 5.4085 | 3.12 | 6641 | 99.0 | 0.8 | 2 | 3.118 |
| cs20k | 20,480 | aot | 5 | 4.694 [4.651-4.790] | 2.9 | 0.2292 | 36.8 | 887 | 83.4 | 11.6 | 2 | 36.814 |
| cs20k | 20,480 | kk | 5 | 3.635 [3.613-3.645] | 0.9 | 0.1775 | 47.5 | 889 | 97.8 | 0.1 | 2 | 47.542 |
| cs20k | 20,480 | ts | 5 | 97.854 [97.391-99.416] | 2.1 | 4.7780 | 1.77 | 12521 | 98.8 | 0.9 | 2 | 1.766 |
| cs41k | 40,960 | aot | 10 | 9.585 [9.345-9.811] | 4.9 | 0.2340 | 18 | 1103 | 76.3 | 18.6 | 3 | 18.058 |
| cs41k | 40,960 | kk | 5 | 6.783 [6.766-6.798] | 0.5 | 0.1656 | 25.5 | 1131 | 98.6 | 0.1 | 3 | 25.474 |
| cs41k | 40,960 | ts | 5 | 183.894 [183.035-185.028] | 1.1 | 4.4896 | 0.94 | 24335 | 98.4 | 1.2 | 3 | 0.94 |
| cs102k | 102,400 | aot | 5 | 23.680 [23.245-23.776] | 2.2 | 0.2313 | 7.3 | 1849 | 77.9 | 17.2 | 3 | 7.297 |
| cs102k | 102,400 | kk | 5 | 16.198 [16.186-16.236] | 0.3 | 0.1582 | 10.7 | 1907 | 99.2 | 0.1 | 3 | 10.668 |
| cs102k | 102,400 | ts | 5 | 443.050 [441.406-447.599] | 1.4 | 4.3267 | 0.39 | 59727 | 98.5 | 1.2 | 3 | 0.39 |
| cs205k | 204,800 | aot | 5 | 46.578 [46.458-47.008] | 1.2 | 0.2274 | 3.71 | 3053 | 77.1 | 17.7 | 3 | 3.71 |
| cs205k | 204,800 | kk | 5 | 31.606 [31.556-31.686] | 0.4 | 0.1543 | 5.47 | 3137 | 99.4 | 0.1 | 3 | 5.467 |
| cs205k | 204,800 | ts | 0 ok, 2 failed | | | | | 65249 | | | |
| cs410k | 409,600 | aot | 5 | 91.699 [90.936-92.179] | 1.4 | 0.2239 | 1.88 | 5357 | 76.3 | 17.6 | 3 | 1.884 |
| cs410k | 409,600 | kk | 5 | 62.085 [62.036-62.265] | 0.4 | 0.1516 | 2.78 | 5563 | 99.6 | 0.0 | 3 | 2.783 |
| cs410k | 409,600 | ts | 0 ok, 2 failed | | | | | 76293 | | | |
| cs819k | 819,200 | aot | 5 | 184.562 [184.418-184.807] | 0.2 | 0.2253 | 0.936 | 10075 | 74.7 | 17.9 | 3 | 0.936 |
| cs819k | 819,200 | kk | 5 | 123.726 [123.669-123.985] | 0.3 | 0.1510 | 1.4 | 10399 | 99.6 | 0.0 | 3 | 1.397 |
| cs819k | 819,200 | ts | 0 ok, 2 failed | | | | | 10675 | | | |
| cs1638k | 1,638,400 | aot | 5 | 372.604 [371.562-375.979] | 1.2 | 0.2274 | 0.464 | 19485 | 73.9 | 18.0 | 3 | 0.464 |
| cs1638k | 1,638,400 | kk | 5 | 247.649 [247.607-247.752] | 0.1 | 0.1512 | 0.698 | 20073 | 99.6 | 0.0 | 3 | 0.698 |
| cs1638k | 1,638,400 | ts | 0 ok, 2 failed | | | | | 20721 | | | |
| cs3277k | 3,276,800 | aot | 5 | 744.944 [743.928-752.421] | 1.1 | 0.2273 | 0.232 | 38259 | 73.7 | 17.9 | 3 | 0.232 |
| cs3277k | 3,276,800 | kk | 5 | 496.121 [496.115-496.361] | 0.0 | 0.1514 | 0.348 | 39445 | 99.7 | 0.0 | 3 | 0.348 |
| cs3277k | 3,276,800 | ts | 0 ok, 2 failed | | | | | 48411 | | | |
| water | 11,664 | aot | 5 | 5.208 [5.161-5.240] | 1.5 | 0.4465 | 8.3 | 975 | 98.4 | 0.0 | 0 | n/a (no timestep set) |
| water | 11,664 | kk | 5 | 4.905 [4.876-4.923] | 1.0 | 0.4205 | 8.81 | 963 | 98.7 | 0.0 | 0 | n/a (no timestep set) |
| water54k | 54,000 | aot | 5 | 24.220 [24.193-24.279] | 0.4 | 0.4485 | 1.78 | 2391 | 98.7 | 0.0 | 0 | n/a (no timestep set) |
| water54k | 54,000 | kk | 5 | 21.854 [21.823-21.900] | 0.4 | 0.4047 | 1.98 | 2343 | 99.7 | 0.0 | 0 | n/a (no timestep set) |

## S1: step-0 PotEng of every repeat against n x E(10,240) of the same style, repeat 1 (bar 1e-6 relative)

kk cs10k r1: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
kk cs10k r2: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
kk cs10k r3: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
kk cs10k r4: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
kk cs10k r5: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
kk cs20k r1: PE0 -652893.6762  n*E10k -652893.6762  rel 0.00e+00  PASS
kk cs20k r2: PE0 -652893.6762  n*E10k -652893.6762  rel 0.00e+00  PASS
kk cs20k r3: PE0 -652893.6762  n*E10k -652893.6762  rel 0.00e+00  PASS
kk cs20k r4: PE0 -652893.6762  n*E10k -652893.6762  rel 0.00e+00  PASS
kk cs20k r5: PE0 -652893.6762  n*E10k -652893.6762  rel 0.00e+00  PASS
kk cs41k r1: PE0 -1305787.352  n*E10k -1305787.352  rel 3.06e-10  PASS
kk cs41k r2: PE0 -1305787.352  n*E10k -1305787.352  rel 3.06e-10  PASS
kk cs41k r3: PE0 -1305787.352  n*E10k -1305787.352  rel 3.06e-10  PASS
kk cs41k r4: PE0 -1305787.352  n*E10k -1305787.352  rel 3.06e-10  PASS
kk cs41k r5: PE0 -1305787.352  n*E10k -1305787.352  rel 3.06e-10  PASS
kk cs102k r1: PE0 -3264468.381  n*E10k -3264468.381  rel 0.00e+00  PASS
kk cs102k r2: PE0 -3264468.381  n*E10k -3264468.381  rel 0.00e+00  PASS
kk cs102k r3: PE0 -3264468.381  n*E10k -3264468.381  rel 0.00e+00  PASS
kk cs102k r4: PE0 -3264468.381  n*E10k -3264468.381  rel 0.00e+00  PASS
kk cs102k r5: PE0 -3264468.381  n*E10k -3264468.381  rel 0.00e+00  PASS
kk cs205k r1: PE0 -6528936.762  n*E10k -6528936.762  rel 0.00e+00  PASS
kk cs205k r2: PE0 -6528936.762  n*E10k -6528936.762  rel 0.00e+00  PASS
kk cs205k r3: PE0 -6528936.762  n*E10k -6528936.762  rel 0.00e+00  PASS
kk cs205k r4: PE0 -6528936.762  n*E10k -6528936.762  rel 0.00e+00  PASS
kk cs205k r5: PE0 -6528936.762  n*E10k -6528936.762  rel 0.00e+00  PASS
kk cs410k r1: PE0 -13057873.52  n*E10k -13057873.52  rel 3.06e-10  PASS
kk cs410k r2: PE0 -13057873.52  n*E10k -13057873.52  rel 3.06e-10  PASS
kk cs410k r3: PE0 -13057873.52  n*E10k -13057873.52  rel 3.06e-10  PASS
kk cs410k r4: PE0 -13057873.52  n*E10k -13057873.52  rel 3.06e-10  PASS
kk cs410k r5: PE0 -13057873.52  n*E10k -13057873.52  rel 3.06e-10  PASS
kk cs819k r1: PE0 -26115747.05  n*E10k -26115747.05  rel 7.66e-11  PASS
kk cs819k r2: PE0 -26115747.05  n*E10k -26115747.05  rel 7.66e-11  PASS
kk cs819k r3: PE0 -26115747.05  n*E10k -26115747.05  rel 7.66e-11  PASS
kk cs819k r4: PE0 -26115747.05  n*E10k -26115747.05  rel 7.66e-11  PASS
kk cs819k r5: PE0 -26115747.05  n*E10k -26115747.05  rel 7.66e-11  PASS
kk cs1638k r1: PE0 -52231494.1  n*E10k -52231494.1  rel 7.66e-11  PASS
kk cs1638k r2: PE0 -52231494.1  n*E10k -52231494.1  rel 7.66e-11  PASS
kk cs1638k r3: PE0 -52231494.1  n*E10k -52231494.1  rel 7.66e-11  PASS
kk cs1638k r4: PE0 -52231494.1  n*E10k -52231494.1  rel 7.66e-11  PASS
kk cs1638k r5: PE0 -52231494.1  n*E10k -52231494.1  rel 7.66e-11  PASS
kk cs3277k r1: PE0 -104462988.2  n*E10k -104462988.2  rel 7.66e-11  PASS
kk cs3277k r2: PE0 -104462988.2  n*E10k -104462988.2  rel 7.66e-11  PASS
kk cs3277k r3: PE0 -104462988.2  n*E10k -104462988.2  rel 7.66e-11  PASS
kk cs3277k r4: PE0 -104462988.2  n*E10k -104462988.2  rel 7.66e-11  PASS
kk cs3277k r5: PE0 -104462988.2  n*E10k -104462988.2  rel 7.66e-11  PASS
aot cs10k r1: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
aot cs10k r2: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
aot cs10k r3: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
aot cs10k r4: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
aot cs10k r5: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
aot cs10k r6: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
aot cs10k r7: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
aot cs10k r8: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
aot cs10k r9: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
aot cs10k r10: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
aot cs20k r1: PE0 -652893.6762  n*E10k -652893.6762  rel 0.00e+00  PASS
aot cs20k r2: PE0 -652893.6762  n*E10k -652893.6762  rel 0.00e+00  PASS
aot cs20k r3: PE0 -652893.6762  n*E10k -652893.6762  rel 0.00e+00  PASS
aot cs20k r4: PE0 -652893.6762  n*E10k -652893.6762  rel 0.00e+00  PASS
aot cs20k r5: PE0 -652893.6762  n*E10k -652893.6762  rel 0.00e+00  PASS
aot cs41k r1: PE0 -1305787.352  n*E10k -1305787.352  rel 3.06e-10  PASS
aot cs41k r2: PE0 -1305787.352  n*E10k -1305787.352  rel 3.06e-10  PASS
aot cs41k r3: PE0 -1305787.352  n*E10k -1305787.352  rel 3.06e-10  PASS
aot cs41k r4: PE0 -1305787.352  n*E10k -1305787.352  rel 3.06e-10  PASS
aot cs41k r5: PE0 -1305787.352  n*E10k -1305787.352  rel 3.06e-10  PASS
aot cs41k r6: PE0 -1305787.352  n*E10k -1305787.352  rel 3.06e-10  PASS
aot cs41k r7: PE0 -1305787.352  n*E10k -1305787.352  rel 3.06e-10  PASS
aot cs41k r8: PE0 -1305787.352  n*E10k -1305787.352  rel 3.06e-10  PASS
aot cs41k r9: PE0 -1305787.352  n*E10k -1305787.352  rel 3.06e-10  PASS
aot cs41k r10: PE0 -1305787.352  n*E10k -1305787.352  rel 3.06e-10  PASS
aot cs102k r1: PE0 -3264468.381  n*E10k -3264468.381  rel 0.00e+00  PASS
aot cs102k r2: PE0 -3264468.381  n*E10k -3264468.381  rel 0.00e+00  PASS
aot cs102k r3: PE0 -3264468.381  n*E10k -3264468.381  rel 0.00e+00  PASS
aot cs102k r4: PE0 -3264468.381  n*E10k -3264468.381  rel 0.00e+00  PASS
aot cs102k r5: PE0 -3264468.381  n*E10k -3264468.381  rel 0.00e+00  PASS
aot cs205k r1: PE0 -6528936.762  n*E10k -6528936.762  rel 0.00e+00  PASS
aot cs205k r2: PE0 -6528936.762  n*E10k -6528936.762  rel 0.00e+00  PASS
aot cs205k r3: PE0 -6528936.762  n*E10k -6528936.762  rel 0.00e+00  PASS
aot cs205k r4: PE0 -6528936.762  n*E10k -6528936.762  rel 0.00e+00  PASS
aot cs205k r5: PE0 -6528936.762  n*E10k -6528936.762  rel 0.00e+00  PASS
aot cs410k r1: PE0 -13057873.52  n*E10k -13057873.52  rel 3.06e-10  PASS
aot cs410k r2: PE0 -13057873.52  n*E10k -13057873.52  rel 3.06e-10  PASS
aot cs410k r3: PE0 -13057873.52  n*E10k -13057873.52  rel 3.06e-10  PASS
aot cs410k r4: PE0 -13057873.52  n*E10k -13057873.52  rel 3.06e-10  PASS
aot cs410k r5: PE0 -13057873.52  n*E10k -13057873.52  rel 3.06e-10  PASS
aot cs819k r1: PE0 -26115747.05  n*E10k -26115747.05  rel 7.66e-11  PASS
aot cs819k r2: PE0 -26115747.05  n*E10k -26115747.05  rel 7.66e-11  PASS
aot cs819k r3: PE0 -26115747.05  n*E10k -26115747.05  rel 7.66e-11  PASS
aot cs819k r4: PE0 -26115747.05  n*E10k -26115747.05  rel 7.66e-11  PASS
aot cs819k r5: PE0 -26115747.05  n*E10k -26115747.05  rel 7.66e-11  PASS
aot cs1638k r1: PE0 -52231494.1  n*E10k -52231494.1  rel 7.66e-11  PASS
aot cs1638k r2: PE0 -52231494.1  n*E10k -52231494.1  rel 7.66e-11  PASS
aot cs1638k r3: PE0 -52231494.1  n*E10k -52231494.1  rel 7.66e-11  PASS
aot cs1638k r4: PE0 -52231494.1  n*E10k -52231494.1  rel 7.66e-11  PASS
aot cs1638k r5: PE0 -52231494.1  n*E10k -52231494.1  rel 7.66e-11  PASS
aot cs3277k r1: PE0 -104462988.2  n*E10k -104462988.2  rel 7.66e-11  PASS
aot cs3277k r2: PE0 -104462988.2  n*E10k -104462988.2  rel 7.66e-11  PASS
aot cs3277k r3: PE0 -104462988.2  n*E10k -104462988.2  rel 7.66e-11  PASS
aot cs3277k r4: PE0 -104462988.2  n*E10k -104462988.2  rel 7.66e-11  PASS
aot cs3277k r5: PE0 -104462988.2  n*E10k -104462988.2  rel 7.66e-11  PASS
ts cs10k r1: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
ts cs10k r2: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
ts cs10k r3: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
ts cs10k r4: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
ts cs10k r5: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
ts cs10k r6: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
ts cs10k r7: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
ts cs10k r8: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
ts cs10k r9: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
ts cs10k r10: PE0 -326446.8381  n*E10k -326446.8381  rel 0.00e+00  PASS
ts cs20k r1: PE0 -652893.6763  n*E10k -652893.6762  rel 1.53e-10  PASS
ts cs20k r2: PE0 -652893.6763  n*E10k -652893.6762  rel 1.53e-10  PASS
ts cs20k r3: PE0 -652893.6763  n*E10k -652893.6762  rel 1.53e-10  PASS
ts cs20k r4: PE0 -652893.6763  n*E10k -652893.6762  rel 1.53e-10  PASS
ts cs20k r5: PE0 -652893.6763  n*E10k -652893.6762  rel 1.53e-10  PASS
ts cs41k r1: PE0 -1305787.353  n*E10k -1305787.352  rel 4.59e-10  PASS
ts cs41k r2: PE0 -1305787.353  n*E10k -1305787.352  rel 4.59e-10  PASS
ts cs41k r3: PE0 -1305787.353  n*E10k -1305787.352  rel 4.59e-10  PASS
ts cs41k r4: PE0 -1305787.353  n*E10k -1305787.352  rel 4.59e-10  PASS
ts cs41k r5: PE0 -1305787.353  n*E10k -1305787.352  rel 4.59e-10  PASS
ts cs102k r1: PE0 -3264468.382  n*E10k -3264468.381  rel 3.06e-10  PASS
ts cs102k r2: PE0 -3264468.382  n*E10k -3264468.381  rel 3.06e-10  PASS
ts cs102k r3: PE0 -3264468.382  n*E10k -3264468.381  rel 3.06e-10  PASS
ts cs102k r4: PE0 -3264468.382  n*E10k -3264468.381  rel 3.06e-10  PASS
ts cs102k r5: PE0 -3264468.382  n*E10k -3264468.381  rel 3.06e-10  PASS

## Styles at step 0 (same system, repeat 1)

cs10k: kk -326446.8381  aot -326446.8381  ts -326446.8381  max |d| 0 eV
cs20k: kk -652893.6762  aot -652893.6762  ts -652893.6763  max |d| 0.0001 eV
cs41k: kk -1305787.352  aot -1305787.352  ts -1305787.353  max |d| 0.001 eV
cs102k: kk -3264468.381  aot -3264468.381  ts -3264468.382  max |d| 0.001 eV
cs205k: kk -6528936.762  aot -6528936.762  max |d| 0 eV
cs410k: kk -13057873.52  aot -13057873.52  max |d| 0 eV
cs819k: kk -26115747.05  aot -26115747.05  max |d| 0 eV
cs1638k: kk -52231494.1  aot -52231494.1  max |d| 0 eV
cs3277k: kk -104462988.2  aot -104462988.2  max |d| 0 eV
water: kk -1656.5517  aot -1656.5517  max |d| 0 eV
water54k: kk -7669.2208  aot -7669.2208  max |d| 0 eV

## S2: |TotEng(100) - TotEng(0)| / |TotEng| over the timed 100 steps (CsPbI3)

cs10k aot: max over repeats 2.06e-08  (repeats 10)
cs10k kk: max over repeats 2.06e-08  (repeats 5)
cs10k ts: max over repeats 2.03e-08  (repeats 10)
cs20k aot: max over repeats 9.97e-09  (repeats 5)
cs20k kk: max over repeats 9.97e-09  (repeats 5)
cs20k ts: max over repeats 9.97e-09  (repeats 5)
cs41k aot: max over repeats 6.14e-09  (repeats 10)
cs41k kk: max over repeats 6.14e-09  (repeats 5)
cs41k ts: max over repeats 6.14e-09  (repeats 5)
cs102k aot: max over repeats 1.53e-09  (repeats 5)
cs102k kk: max over repeats 1.53e-09  (repeats 5)
cs102k ts: max over repeats 1.84e-09  (repeats 5)
cs205k aot: max over repeats 7.67e-10  (repeats 5)
cs205k kk: max over repeats 7.67e-10  (repeats 5)
cs410k aot: max over repeats 0.00e+00  (repeats 5)
cs410k kk: max over repeats 0.00e+00  (repeats 5)
cs819k aot: max over repeats 7.67e-10  (repeats 5)
cs819k kk: max over repeats 7.67e-10  (repeats 5)
cs1638k aot: max over repeats 5.75e-10  (repeats 5)
cs1638k kk: max over repeats 5.75e-10  (repeats 5)
cs3277k aot: max over repeats 0.00e+00  (repeats 5)
cs3277k kk: max over repeats 0.00e+00  (repeats 5)
