set -u
cd /home/bp443/pa483/lammps-trace
for b in build-kk-aot build-aot; do
  ( cd $b && cmake -D PKG_MC=on . > ../$b-mc-configure-20261127.log 2>&1 && nice make -j4 lmp > ../$b-mc-build-20261127.log 2>&1; echo "$b exit=$?" )
done
echo MCDONE
