#include "pair_trace_base.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "neighbor.h"
#include "update.h"

#include <cstring>

using namespace LAMMPS_NS;

PairTraceBase::PairTraceBase(LAMMPS *lmp) : Pair(lmp)
{
  restartinfo = 0;
  one_coeff = 1;
  manybody_flag = 1;
  // There is no energy per pair.  Without this, compute group/group, compute pair/local and fix gcmc use the zero that
  // Pair::single() returns.
  single_enable = 0;
  // The virial is the model's strain derivative.  pair_style hybrid would take LAMMPS's sum of x.f instead, which is wrong
  // on one rank: compute() has given the ghosts' forces to their owners by then.
  no_virial_fdotr_compute = 1;
}

void PairTraceBase::check_run(const std::string &style) const
{
  if (strcmp(update->unit_style, "metal") != 0)
    error->all(FLERR, "pair_style " + style + " requires 'units metal' (eV and Angstrom)");
  if (atom->tag_enable == 0) error->all(FLERR, "pair_style " + style + " requires atom IDs");
}

void PairTraceBase::init_list(int id, NeighList *ptr)
{
  Pair::init_list(id, ptr);
  // The model needs every atom within its cutoff.  Where special_bonds is 0, LAMMPS's default, atoms one, two or three bonds
  // apart are not in the list: water with bonds in its data file would have no O-H neighbours.
  if (atom->molecular != Atom::ATOMIC && atom->nbonds > 0)
    for (int k = 1; k <= 3; k++)
      if (neighbor->special_flag[k] == 0)
        error->all(FLERR, "TRACE needs bonded atoms in the neighbour list: add 'special_bonds lj/coul 1 1 1'");
  if (neighbor->exclude && comm->me == 0)
    error->warning(FLERR, "neigh_modify exclude takes neighbours away from the atomic environments of TRACE");
}
