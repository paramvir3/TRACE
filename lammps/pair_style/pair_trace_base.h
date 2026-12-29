#ifndef LMP_PAIR_TRACE_BASE_H
#define LMP_PAIR_TRACE_BASE_H

#include "pair.h"

#include <string>

namespace LAMMPS_NS {

// What the TRACE pair styles have in common: what LAMMPS must know about a many-body model that gives one energy and one
// virial, and what the model needs from a run.  Each of these points was a wrong number without a message in at least one
// of the styles (2026-12-25; tests/test_lammps_runs.py).
class PairTraceBase : public Pair {
 public:
  PairTraceBase(class LAMMPS *);
  void init_list(int, class NeighList *) override;

 protected:
  void check_run(const std::string &style) const;    // units and atom IDs, for init_style()
};

}    // namespace LAMMPS_NS

#endif
