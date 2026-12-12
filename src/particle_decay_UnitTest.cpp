// The SMASH-list decays and the float a hadron keeps its mass in
// (iSS_Hadron::mass): daughter masses that fit in double but not as floats
// made perform_two_body_decay exit(1) (f2(1270) -> rho rho) or decay with
// NaN momenta. Run from a directory with iSS_tables, or set ISS_TABLES.

#include "doctest.h"
#include "particle_decay.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {

std::string table_path() {
    const char *p = std::getenv("ISS_TABLES");
    return (p != nullptr) ? std::string(p) : std::string("iSS_tables");
}

iSS_Hadron moving_hadron(int pid, float mass) {
    iSS_Hadron h{};
    h.pid = pid;
    h.mass = mass;
    h.px = 0.3f;
    h.py = -0.2f;
    h.pz = 0.5f;
    h.E = std::sqrt(mass*mass + 0.38f);
    return h;
}

bool finite(const iSS_Hadron &h) {
    return std::isfinite(h.E) && std::isfinite(h.px) && std::isfinite(h.py)
           && std::isfinite(h.pz) && std::isfinite(h.t)
           && std::isfinite(h.x);
}

}  // namespace


TEST_CASE("fit_as_floats: masses that fit only in double are refused") {
    // the f2(1270) case: M = 1.276f, two rho masses whose double sum is
    // below M but whose floats sum above it
    const double M = static_cast<float>(1.276);
    int n_double_only = 0;
    for (int i = 0; i < 100000 && n_double_only < 10; i++) {
        std::array<double, 5> m{};
        m[0] = 0.45 + 1e-6*i;
        m[1] = M - m[0] - 1e-9;            // fits in double
        REQUIRE(m[0] + m[1] < M);
        const double f = static_cast<double>(static_cast<float>(m[0]))
                         + static_cast<double>(static_cast<float>(m[1]));
        CHECK(particle_decay::fit_as_floats(M, 2, m, nullptr, nullptr)
              == (f < M));
        if (!(f < M)) n_double_only++;
    }
    CHECK(n_double_only > 0);              // such masses exist
    // a Breit-Wigner daughter rounded onto its lowest mass is refused
    std::array<double, 5> m{}, lo{};
    std::array<bool, 5> bw{};
    lo[0] = 0.276; lo[1] = 0.276; bw[0] = bw[1] = true;
    m[0] = 0.276 + 1e-12; m[1] = 0.5;
    CHECK(particle_decay::fit_as_floats(M, 2, m, &lo, &bw)
          == (static_cast<float>(m[0]) > lo[0]));
    m[0] = 0.3;
    CHECK(particle_decay::fit_as_floats(M, 2, m, &lo, &bw));
}


TEST_CASE("two- and three-body decays without room do not exit") {
    auto ran = std::make_shared<RandomUtil::Random>(1);
    particle_decay dec(ran, AfterburnerType::SMASH, table_path());
    iSS_Hadron mother = moving_hadron(225, 1.276f);
    // no room by rounding only: decayed at rest, finite
    iSS_Hadron d1{}, d2{}, d3{};
    d1.pid = 113; d2.pid = 113;
    d1.mass = 0.7831594f;
    d2.mass = std::nextafter(mother.mass - d1.mass, 1.f);
    REQUIRE(static_cast<double>(d1.mass) + d2.mass
            >= static_cast<double>(mother.mass));
    CHECK(dec.perform_two_body_decay(&mother, &d1, &d2));
    CHECK(finite(d1));
    CHECK(finite(d2));
    CHECK(dec.get_n_at_rest() == 1);
    // exactly at threshold: p = 0, not NaN
    d1.mass = 0.638f; d2.mass = 0.638f;
    mother.mass = d1.mass + d2.mass;
    mother.E = std::sqrt(mother.mass*mother.mass + 0.38f);
    CHECK(dec.perform_two_body_decay(&mother, &d1, &d2));
    CHECK(finite(d1));
    CHECK(finite(d2));
    // no room at all: refused, the caller keeps the mother
    d1.mass = 0.9f; d2.mass = 0.9f;
    CHECK_FALSE(dec.perform_two_body_decay(&mother, &d1, &d2));
    CHECK(dec.get_n_decay_failed() == 1);
    // three bodies, no room by rounding only: at rest
    mother.mass = 1.2f;
    mother.E = std::sqrt(mother.mass*mother.mass + 0.38f);
    d1.mass = 0.4f; d2.mass = 0.4f;
    d3.mass = std::nextafter(mother.mass - d1.mass - d2.mass, 1.f);
    REQUIRE(static_cast<double>(d1.mass) + d2.mass + d3.mass
            >= static_cast<double>(mother.mass));
    CHECK(dec.perform_three_body_decay(&mother, &d1, &d2, &d3));
    CHECK(finite(d1));
    CHECK(finite(d2));
    CHECK(finite(d3));
    CHECK(dec.get_n_at_rest() == 2);
}


TEST_CASE("f2(1270) decays: the daughters always fit, as floats") {
    auto ran = std::make_shared<RandomUtil::Random>(4100104);
    particle_decay dec(ran, AfterburnerType::SMASH, table_path());
    const iSS_Hadron f2 = moving_hadron(225, 1.276f);
    std::vector<iSS_Hadron> daughters;
    long n_bad = 0;
    for (int i = 0; i < 1000000; i++) {
        iSS_Hadron mother = f2;
        daughters.clear();
        REQUIRE(dec.perform_decays(&mother, &daughters));
        double sum = 0.;
        for (const auto &d : daughters) {
            sum += d.mass;
            if (!finite(d)) n_bad++;
        }
        if (!(sum <= mother.mass)) n_bad++;
    }
    CHECK(n_bad == 0);
    CHECK(dec.get_n_closed_at_pole() > 0);   // rho rho was drawn
    CHECK(dec.get_n_decay_failed() == 0);
}
