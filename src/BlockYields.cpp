// Copyright @ 2012 Chun Shen and Zhi Qiu
// See BlockYields.h. No multiply may be fused with an add in this file: the
// yields must be the ones of FSSW::yield_by_state bit for bit.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "BlockYields.h"

#include <cstring>

#include "data_struct.h"

namespace iSS_block_yields {

#if defined(__GNUC__) || defined(__clang__)

namespace {

typedef double v2d __attribute__((vector_size(16)));
typedef long long v2i __attribute__((vector_size(16)));

inline v2d load2(const double *p) {
    v2d v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

//! a where the mask is set, b elsewhere
inline v2d select(const v2i mask, const v2d a, const v2d b) {
    return reinterpret_cast<v2d>((reinterpret_cast<v2i>(a) & mask)
                                 | (reinterpret_cast<v2i>(b) & ~mask));
}

// KIND 0: no bulk delta f term; 1: kinds 1 and 21; 2: kinds 11 and 20
template <int KIND, bool REG>
void all_blocks(const Terms &t, double *block_yield) {
    const float *dsu = t.dsigma_u;
    const float *pi = t.bulkPi;
    const uint32_t *state = t.state;
    const long *start = t.block_start;
    const double *r0 = t.r0;
    const double *bracket = t.bracket;
    const double *v0 = t.v0;
    const long n_blocks = t.n_blocks;
    const bool bulk = t.bulk;
    const bool as_is = t.bulk_as_is;
    const v2d up0 = load2(t.up), up1 = load2(t.up + 2);
    const v2d up2 = load2(t.up + 4), up3 = load2(t.up + 6);
    const v2d zero = {0., 0.};
    #pragma omp parallel for schedule(dynamic, 16)
    for (long ob = 0; ob < n_blocks; ob++) {
        v2d s0 = zero, s1 = zero, s2 = zero, s3 = zero;
        for (long l = start[ob]; l < start[ob + 1]; l++) {
            const uint32_t u = state[l];
            const double dsigma_dot_u = dsu[l];
            double bulkPi = 0.0;
            if (bulk) {
                bulkPi = as_is ? double(pi[l]) : pi[l]/iSS_data::hbarC;
            }
            // kinds 1, 21: (up*dsigma_dot_u*(- bulkPi*v0))*bracket
            const double minus_pi_v0 = (KIND == 1) ? (- bulkPi*v0[u]) : 0.0;
            const double *r = r0 + static_cast<size_t>(u)*8;
            const double *b = bracket + static_cast<size_t>(u)*8;
            // yield_by_state for species j and j + 1
#define ISS_TWO_SPECIES(sum, up, j) {                                       \
                const v2d a = up*dsigma_dot_u;                              \
                const v2d N_eq = a*load2(r + j);                            \
                v2d deltaN_bulk = zero;                                     \
                if (KIND == 1) {                                            \
                    deltaN_bulk = (a*minus_pi_v0)*load2(b + j);             \
                } else if (KIND == 2) {                                     \
                    deltaN_bulk = (a*bulkPi)*load2(b + j);                  \
                }                                                           \
                v2d total_N = N_eq + deltaN_bulk;                           \
                total_N = total_N + zero;         /* + deltaN_qmu */        \
                if (REG) {                        /* min(2.*N_eq, total) */ \
                    const v2d two_N_eq = 2.*N_eq;                           \
                    total_N = select(total_N < two_N_eq, total_N, two_N_eq);\
                }                                                           \
                sum += select(zero < total_N, total_N, zero);               \
            }
            ISS_TWO_SPECIES(s0, up0, 0)
            ISS_TWO_SPECIES(s1, up1, 2)
            ISS_TWO_SPECIES(s2, up2, 4)
            ISS_TWO_SPECIES(s3, up3, 6)
#undef ISS_TWO_SPECIES
        }
        const size_t n = static_cast<size_t>(n_blocks);
        block_yield[0*n + ob] = s0[0];
        block_yield[1*n + ob] = s0[1];
        block_yield[2*n + ob] = s1[0];
        block_yield[3*n + ob] = s1[1];
        block_yield[4*n + ob] = s2[0];
        block_yield[5*n + ob] = s2[1];
        block_yield[6*n + ob] = s3[0];
        block_yield[7*n + ob] = s3[1];
    }
}

}  // namespace

bool available() { return true; }

void block_yields_8(const Terms &t, double *block_yield) {
    const int kind = t.kind_1_21 ? 1 : (t.kind_11_20 ? 2 : 0);
    if (t.reg) {
        switch (kind) {
            case 1: all_blocks<1, true>(t, block_yield); break;
            case 2: all_blocks<2, true>(t, block_yield); break;
            default: all_blocks<0, true>(t, block_yield); break;
        }
    } else {
        switch (kind) {
            case 1: all_blocks<1, false>(t, block_yield); break;
            case 2: all_blocks<2, false>(t, block_yield); break;
            default: all_blocks<0, false>(t, block_yield); break;
        }
    }
}

#else

bool available() { return false; }
void block_yields_8(const Terms &, double *) {}

#endif

}  // namespace iSS_block_yields
