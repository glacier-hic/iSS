// Copyright @ 2012 Chun Shen and Zhi Qiu
// The block yields of correlated sampling for a block of eight species
// (FSSW::block_yields_by_state<8>), two species at a time in a 2-double
// vector. The same additions and multiplications in the same order, so the
// same yields bit for bit, provided the compiler does not fuse a multiply
// with an add: BlockYields.cpp is built with contraction off, and FSSW
// compares a few cell blocks with yield_by_state for every block of species.
#ifndef SRC_BLOCKYIELDS_H_
#define SRC_BLOCKYIELDS_H_

#include <cstdint>

namespace iSS_block_yields {

//! what FSSW::yield_by_state reads, for one block of eight species
struct Terms {
    const float *dsigma_u;      //!< per cell, in block order
    const float *bulkPi;        //!< per cell
    const uint32_t *state;      //!< per cell: its state
    const long *block_start;    //!< cell block ob: cells [start[ob], start[ob+1])
    long n_blocks;
    const double *up;           //!< [8]
    const double *r0;           //!< [state*8 + k]
    const double *bracket;      //!< [state*8 + k]
    const double *v0;           //!< [state]
    bool bulk, bulk_as_is, kind_1_21, kind_11_20, reg;
};

//! false: this build has no vector form (the caller keeps its loop)
bool available();

//! block_yield[k*n_blocks + ob] for every cell block ob, on the OpenMP threads
void block_yields_8(const Terms &t, double *block_yield);

}  // namespace iSS_block_yields

#endif  // SRC_BLOCKYIELDS_H_
