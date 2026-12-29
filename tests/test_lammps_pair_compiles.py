"""The LAMMPS pair styles must compile with the LibTorch at hand, with or without CUDA, old or new.

``patch_lammps.sh`` copies all of them into LAMMPS, and LAMMPS compiles every file of ``src``: a style that does not compile
stops the build of LAMMPS, also for those who only want the other one.  Until 2026-12-25 ``transformers_ace/aot`` included
CUDA headers and a loader that LibTorch has since 2.8, so nobody could build LAMMPS on a Mac or on a machine without CUDA.

LAMMPS itself is not needed: the classes below stand in for the parts of it that the styles use.  So does ``CUDA`` for the
parts of LibTorch that only a build with CUDA can compile; with it the code for the GPU is checked on any machine.
"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

STYLES = Path(__file__).resolve().parents[1] / "lammps" / "pair_style"
COMPILER = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
LAMMPS = {
    "mpi.h": "typedef int MPI_Comm;",
    "pointers.h": """
        #pragma once
        #include <cstdint>
        #include <cstdio>
        #include <string>
        #include "mpi.h"
        #define FLERR __FILE__, __LINE__
        #define NEIGHMASK 0x1FFFFFFF
        namespace LAMMPS_NS {
        typedef int tagint;
        typedef int64_t bigint;
        class Atom { public: enum { ATOMIC = 0 }; int ntypes, nlocal, nghost, tag_enable, molecular; bigint nbonds; double **x, **f; int *type; tagint *tag; };
        class Comm { public: int me, nprocs; };
        class Domain { public: double xprd, yprd, zprd, xy, xz, yz, boxlo[3], boxhi[3], boxlo_bound[3], boxhi_bound[3]; int triclinic; };
        class Error { public: [[noreturn]] void all(const char *, int, const std::string &); [[noreturn]] void one(const char *, int, const std::string &);
                      void warning(const char *, int, const std::string &); };
        class Force { public: int newton_pair, newton_bond; };
        class Memory { public: template <class T> void create(T **&, int, int, const char *); template <class T> void destroy(T **&); };
        class NeighList { public: int inum, *ilist, *numneigh, **firstneigh; };
        namespace NeighConst { enum { REQ_FULL = 1, REQ_GHOST = 2 }; }
        class NeighRequest;
        class Neighbor { public: int ago, exclude, special_flag[4]; double skin; NeighRequest *add_request(void *, int); };
        class Update { public: bigint ntimestep; char *unit_style; };
        class LAMMPS;
        class Pointers { protected: Atom *atom; Comm *comm; Domain *domain; Error *error; Force *force; Memory *memory;
                         Neighbor *neighbor; Update *update; MPI_Comm world; };
        }""",
    "pair.h": """
        #pragma once
        #include "pointers.h"
        namespace LAMMPS_NS {
        class Pair : protected Pointers {
         public:
          Pair(LAMMPS *); virtual ~Pair();
          int allocated, copymode, eflag_atom, vflag_atom, restartinfo, one_coeff, manybody_flag, single_enable, no_virial_fdotr_compute;
          int **setflag; double **cutsq, eng_vdwl, virial[6]; NeighList *list;
          virtual void compute(int, int) = 0; virtual void settings(int, char **) = 0; virtual void coeff(int, char **) = 0;
          virtual double init_one(int, int); virtual void init_style(); virtual void init_list(int, NeighList *);
         protected:
          void ev_init(int, int, int = 1);
        };
        }""",
    **{name + ".h": '#include "pointers.h"' for name in
       ("atom", "comm", "domain", "error", "force", "memory", "neigh_list", "neigh_request", "neighbor", "update")},
}


CUDA = {
    "c10/cuda/impl/cuda_cmake_macros.h": "",
    "c10/cuda/CUDAStream.h": """
        #pragma once
        namespace c10::cuda {
        struct CUDAStream { void synchronize() const; void *stream() const; };
        CUDAStream getStreamFromPool(bool = false, int = -1); CUDAStream getCurrentCUDAStream(int = -1);
        }""",
    "c10/cuda/CUDAGuard.h": '#include "CUDAStream.h"\nnamespace c10::cuda { struct CUDAStreamGuard { explicit CUDAStreamGuard(CUDAStream); }; }',
    "ATen/cuda/CUDAGraph.h": "#pragma once\nnamespace at::cuda { struct CUDAGraph { void capture_begin(); void capture_end(); void replay(); }; }",
}
NEW = tuple(int(x) for x in torch.__version__.split(".")[:2]) >= (2, 8)


def includes():
    root = Path(torch.__file__).resolve().parent / "include"
    return ["-I", str(root), "-I", str(root / "torch" / "csrc" / "api" / "include")]


def compiled(style, lammps, *options):
    """The compiler's errors."""
    done = subprocess.run([COMPILER, "-std=c++17", "-fsyntax-only", "-w", "-I", str(lammps), "-I", str(STYLES), *options, *includes(),
                           str(STYLES / f"{style}.cpp")], capture_output=True, text=True)
    errors = re.findall(r".*error.*", done.stderr)
    assert bool(errors) == (done.returncode != 0), done.stderr[-2000:]
    return errors


@pytest.fixture(scope="module")
def lammps(tmp_path_factory):
    folder = tmp_path_factory.mktemp("lammps")
    for name, text in {**LAMMPS, **{f"cuda/{k}": v for k, v in CUDA.items()}}.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)
    return folder


@pytest.mark.skipif(COMPILER is None or not (Path(torch.__file__).parent / "include").exists(), reason="needs a C++ compiler and LibTorch's headers")
@pytest.mark.parametrize("style", ["pair_trace_base", "pair_transformers_ace", "pair_transformers_ace_aot"])
def test_a_pair_style_compiles_with_this_libtorch(style, lammps):
    errors = compiled(style, lammps)
    assert not errors, "\n".join(errors[:5])


@pytest.mark.skipif(COMPILER is None or not NEW, reason="needs a C++ compiler and LibTorch 2.8 or newer")
def test_the_code_for_the_gpu_compiles(lammps):
    errors = compiled("pair_transformers_ace_aot", lammps, "-I", str(lammps / "cuda"))
    assert not errors, "\n".join(errors[:5])
    empty = lammps / "empty" / "ATen" / "cuda" / "CUDAGraph.h"          # it was the code for the GPU: without this class it fails
    empty.parent.mkdir(parents=True)
    empty.write_text("")
    errors = compiled("pair_transformers_ace_aot", lammps, "-I", str(lammps / "empty"), "-I", str(lammps / "cuda"))
    assert any("CUDAGraph" in e for e in errors)
