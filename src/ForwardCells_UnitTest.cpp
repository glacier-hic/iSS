// Freeze-out cells at large |eta_s| (LHC grids reach 8, a boost of gamma ~ 1500):
// the same Milne cell at another eta_s must give the same local rest frame
// quantities and the same hadrons in y - eta_s. In single precision neither did.
// Run from a directory with iSS_tables and iSS_parameters.dat, or set ISS_TABLES
// and ISS_PARAMETERS.

#include "doctest.h"
#include "iSS.h"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

std::string from_env(const char *name, const char *fallback) {
    const char *p = std::getenv(name);
    return (p != nullptr) ? std::string(p) : std::string(fallback);
}

//! a directory with the music_input iSS reads (EOS 91: the SMASH list)
struct WorkDir {
    std::string path;
    WorkDir() {
        char name[] = "/tmp/iss_forward_XXXXXX";
        REQUIRE(mkdtemp(name) != nullptr);
        path = name;
        std::ofstream f(path + "/music_input");
        f << "EOS_to_use  91\nInclude_Bulk_Visc_Yes_1_No_0  0\n"
          << "Include_Rhob_Yes_1_No_0  0\nturn_on_baryon_diffusion  0\n"
          << "freeze_surface_in_binary  0\nEndOfData\n";
    }
    ~WorkDir() {
        unlink((path + "/music_input").c_str());
        rmdir(path.c_str());
    }
};

//! one moving cell with shear stress, at eta_s = eta
FO_surf cell(const double eta) {
    FO_surf s{};
    const double u[3] = {0.5, -0.3, 0.4};          // u^x, u^y, tau u^eta
    const double u0 = std::sqrt(1. + u[0]*u[0] + u[1]*u[1] + u[2]*u[2]);
    s.tau = 5.; s.xpt = 1.; s.ypt = 2.; s.eta = eta;
    s.u0 = u0; s.u1 = u[0]; s.u2 = u[1]; s.u3 = u[2];
    s.da0 = 40.; s.da1 = 10.; s.da2 = -5.; s.da3 = 30.;
    s.Edec = 0.3; s.Tdec = 0.15; s.Pdec = 0.05;
    // traceless and symmetric in the rest frame, boosted with u
    const double rest[3][3] = {{0.02, 0.005, -0.008}, {0.005, -0.015, 0.004},
                               {-0.008, 0.004, -0.005}};
    double B[4][3];                                // Lambda^mu_j of the boost
    for (int j = 0; j < 3; j++) {
        B[0][j] = u[j];
        for (int i = 0; i < 3; i++)
            B[i + 1][j] = (i == j ? 1. : 0.) + u[i]*u[j]/(u0 + 1.);
    }
    double pi[4][4] = {};
    for (int m = 0; m < 4; m++)
        for (int n = 0; n < 4; n++)
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    pi[m][n] += B[m][i]*rest[i][j]*B[n][j];
    s.pi00 = pi[0][0]; s.pi01 = pi[0][1]; s.pi02 = pi[0][2]; s.pi03 = pi[0][3];
    s.pi11 = pi[1][1]; s.pi12 = pi[1][2]; s.pi13 = pi[1][3];
    s.pi22 = pi[2][2]; s.pi23 = pi[2][3]; s.pi33 = pi[3][3];
    return s;
}

//! rotation invariants of the rest frame quantities: the boosts to different
//! eta_s differ by a rotation
struct Invariants {
    double ds0, ds_vec, pi_sq, ds_pi_ds;
};

Invariants invariants(const FO_surf_LRF &s) {
    const double d[3] = {s.da_mu_LRF[1], s.da_mu_LRF[2], s.da_mu_LRF[3]};
    const double xx = s.piLRF_xx, yy = s.piLRF_yy, zz = -xx - yy;
    const double p[3][3] = {{xx, s.piLRF_xy, s.piLRF_xz},
                            {s.piLRF_xy, yy, s.piLRF_yz},
                            {s.piLRF_xz, s.piLRF_yz, zz}};
    Invariants v = {s.da_mu_LRF[0], 0., 0., 0.};
    for (int i = 0; i < 3; i++) {
        v.ds_vec += d[i]*d[i];
        for (int j = 0; j < 3; j++) {
            v.pi_sq += p[i][j]*p[i][j];
            v.ds_pi_ds += d[i]*p[i][j]*d[j];
        }
    }
    return v;
}

struct Sampled {
    long n = 0, n_bad = 0;
    double mean = 0., rms = 0., pT = 0.;           // of y - eta_s, and <pT>
};

Sampled sample(const std::string &path, const double eta, const bool primaries,
               const int correlated) {
    const std::string tables = from_env("ISS_TABLES", "iSS_tables");
    iSS sampler(path, tables, tables,
                from_env("ISS_PARAMETERS", "iSS_parameters.dat"));
    ParameterReader *par = sampler.paraRdr_ptr;
    par->setVal("JSechoLevel", 0);
    par->setVal("hydro_mode", 2);
    par->setVal("afterburner_type", 1);
    par->setVal("MC_sampling", 4);
    par->setVal("turn_on_bulk", 0);
    par->setVal("turn_on_shear", 1);
    par->setVal("include_deltaf_shear", 1);
    par->setVal("include_deltaf_bulk", 0);
    par->setVal("bulk_deltaf_kind", 1);
    par->setVal("output_samples_into_files", 0);
    par->setVal("use_binary_format", 0);
    par->setVal("store_samples_in_memory", 1);
    par->setVal("perform_decays", 1);
    par->setVal("decay_smash_list", 1);
    par->setVal("number_of_repeated_sampling", 1000);
    par->setVal("keep_primaries", 1000);
    par->setVal("correlated_sampling", correlated);
    sampler.set_random_seed(11);
    std::vector<FO_surf> surface(1, cell(eta));
    sampler.getSurfaceCellFromJETSCAPE(surface);
    REQUIRE(sampler.generate_samples() == 0);
    Sampled r;
    for (int iev = 0; iev < 1000; iev++) {
        const std::vector<iSS_Hadron> &list = primaries
            ? *sampler.get_primary_list_iev(iev)
            : *sampler.get_hadron_list_iev(iev);
        for (const auto &h : list) {
            r.n++;
            if (!(std::isfinite(h.E) && std::isfinite(h.px)
                  && std::isfinite(h.py) && std::isfinite(h.pz))) {
                r.n_bad++;
                continue;
            }
            const double pT2 = static_cast<double>(h.px)*h.px
                               + static_cast<double>(h.py)*h.py;
            const double m = h.mass;
            const double dy = std::asinh(h.pz/std::sqrt(m*m + pT2)) - eta;
            r.mean += dy;
            r.rms += dy*dy;
            r.pT += std::sqrt(pT2);
        }
    }
    const double n_good = r.n - r.n_bad;
    REQUIRE(n_good > 0);
    r.mean /= n_good;
    r.pT /= n_good;
    r.rms = std::sqrt(r.rms/n_good - r.mean*r.mean);
    return r;
}

}  // namespace


TEST_CASE("the local rest frame of a cell does not depend on its eta_s") {
    iSS sampler(".", from_env("ISS_TABLES", "iSS_tables"),
                from_env("ISS_TABLES", "iSS_tables"),
                from_env("ISS_PARAMETERS", "iSS_parameters.dat"));
    std::vector<FO_surf> surface;
    for (const double eta : {0., 5., 8., -8., 9.}) surface.push_back(cell(eta));
    std::vector<FO_surf_LRF> lrf;
    sampler.transform_to_local_rest_frame(surface, lrf);
    REQUIRE(lrf.size() == surface.size());
    const Invariants ref = invariants(lrf[0]);
    for (size_t i = 1; i < lrf.size(); i++) {
        CAPTURE(surface[i].eta);
        const Invariants v = invariants(lrf[i]);
        CHECK(std::abs(v.ds0/ref.ds0 - 1.) < 1e-5);
        CHECK(std::abs(v.ds_vec/ref.ds_vec - 1.) < 1e-5);
        CHECK(std::abs(v.pi_sq/ref.pi_sq - 1.) < 0.02);
        CHECK(std::abs(v.ds_pi_ds/ref.ds_pi_ds - 1.) < 0.02);
    }
}


TEST_CASE("the hadrons of a forward cell: finite, the same in y - eta_s") {
    WorkDir work;
    for (const int correlated : {0, 1}) {
        for (const bool primaries : {true, false}) {
            const Sampled ref = sample(work.path, 0., primaries, correlated);
            REQUIRE(ref.n > 10000);
            CHECK(ref.n_bad == 0);
            for (const double eta : {8., -8., 9.}) {
                CAPTURE(correlated);
                CAPTURE(primaries);
                CAPTURE(eta);
                const Sampled s = sample(work.path, eta, primaries, correlated);
                CHECK(s.n_bad == 0);
                // 5 standard deviations of the difference; the hadrons of a
                // decay are correlated, hence the factor 2 in the variance
                const double sigma = std::sqrt(4./ref.n);
                CHECK(std::abs(s.n/static_cast<double>(ref.n) - 1.) < 5.*sigma);
                CHECK(std::abs(s.mean - ref.mean) < 5.*sigma*ref.rms);
                CHECK(std::abs(s.rms/ref.rms - 1.) < 5.*sigma);
                CHECK(std::abs(s.pT/ref.pT - 1.) < 5.*sigma);
            }
        }
    }
}
