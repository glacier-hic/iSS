// Copyright Chun Shen @ 2016
#ifndef SRC_particle_decay_h_
#define SRC_particle_decay_h_

#include <array>
#include <vector>
#include <string>
#include <memory>
#include <unordered_map>

#include "data_struct.h"
#include "Random.h"

class particle_decay {
 private:
    const std::string table_path_;
    const AfterburnerType afterburner_type_;
    std::vector<particle_info*> resonance_table;
    //! the table entry of a Monte Carlo id (the first one, as a search of
    //! the table from the front would find)
    std::unordered_map<int, particle_info*> resonance_by_pid_;
    std::shared_ptr<RandomUtil::Random> ran_gen_ptr;

    //! The SMASH list (EOS 91) has 215 channels that are closed at the pole
    //! masses (omega -> pi rho, eta' -> eta sigma, ...): SMASH opens them with
    //! mass-dependent widths. Here a picked channel the pole masses close gets
    //! Breit-Wigner masses for its unstable daughters, and a channel that stays
    //! closed even at their lowest masses is re-drawn among the open ones.
    //! Only for the SMASH list: the UrQMD and PDG lists decay as before.
    const bool smash_list_;
    //! decay_vertex_at_production: the daughters start where the mother was
    //! made instead of where she decays (the lifetime is still drawn, so the
    //! momenta are those of the default): every hadron then keeps the
    //! production point, and so the eta_s, of its primary.
    bool vertex_at_production_ = false;
    //! the lightest mass a particle can have and still decay (its own mass if
    //! it is stable): the lower end of its Breit-Wigner as a daughter
    std::unordered_map<int, double> min_mass_cache_;
    //! SMASH list: picked channels closed at the pole masses, channels
    //! re-drawn, mothers left undecayed (no channel open at all)
    long n_closed_at_pole_ = 0;
    long n_redrawn_ = 0;
    long n_undecayed_ = 0;
    //! the float a hadron keeps its mass in (iSS_Hadron::mass): daughter
    //! masses that fit in double but not as floats (draws done again),
    //! channels re-drawn because their daughters found no room, decays done
    //! at rest (no room left only by rounding) and decays that found no room
    //! at all (the mother is kept)
    long n_float_rejected_ = 0;
    long n_no_room_ = 0;
    long n_at_rest_ = 0;
    long n_decay_failed_ = 0;

    particle_info* find_resonance(const int monval) const {
        auto it = resonance_by_pid_.find(monval);
        return (it == resonance_by_pid_.end()) ? nullptr : it->second;
    }

    double min_decay_mass(int monval);
    //! true if the channel is open for a mother of mass M at the daughters'
    //! lowest masses
    bool channel_can_open(double M, const decay_channel_info *channel);
    //! the daughters' masses for a mother of mass M: the pole masses if they
    //! fit, else Breit-Wigner masses for the unstable daughters. They fit as
    //! the floats the daughters keep them in. False: no room in this channel.
    bool daughter_masses(double M, const decay_channel_info *channel,
                         std::array<double, 5> &masses);
    //! a channel open at M other than the ones tried, by branching ratio,
    //! whose daughters find room (their masses in masses); NULL if none
    decay_channel_info* redraw_with_room(double M,
                                         const particle_info *mother_info,
                                         decay_channel_info *failed,
                                         std::array<double, 5> &masses);

 public:
    particle_decay(std::shared_ptr<RandomUtil::Random> ran_gen,
                   AfterburnerType afterburner_type,
                   std::string table_path="iSS_tables");
    ~particle_decay();

    void set_decay_vertex_at_production(bool on) {
        vertex_at_production_ = on;
    }
    bool get_decay_vertex_at_production() const {
        return vertex_at_production_;
    }

    //! This function reads in resonance decay table
    int read_resonances_list();

    //! This is a test function to check whether the resonance table is
    //! read in correctly
    void check_resonance_table();

    //! This function returns particle width in GeV
    double get_particle_width(iSS_Hadron *part);

    //! This function checks whether the particle is stable
    int check_particle_stable(iSS_Hadron *part);

    //! This function returns the electric charge of particle
    int get_particle_charge(int monval);

    //! This function returns the baryon number of particle
    int get_particle_baryon_number(int monval);

    //! This function returns the strange number of particle
    int get_particle_strange_number(int monval);

    //! This function returns the particle mass for a given particle id
    double get_particle_mass(int POI_monval);

    //! This is a shell function to perform resonance decays. Returns false
    //! if the mother could not decay (SMASH list only, no channel open at its
    //! mass): then nothing is added, and the caller keeps the mother.
    bool perform_decays(iSS_Hadron *mother,
                        std::vector<iSS_Hadron>* daughter_list);

    //! true if the masses, as floats, leave room in a mother of mass M (the
    //! sum taken as perform_two/three_body_decay takes it) and, with lo, each
    //! Breit-Wigner daughter can still decay
    static bool fit_as_floats(double M, int n,
                              const std::array<double, 5> &masses,
                              const std::array<double, 5> *lo,
                              const std::array<bool, 5> *bw);

    //! SMASH list counters (see smash_list_)
    long get_n_closed_at_pole() const { return n_closed_at_pole_; }
    long get_n_redrawn() const { return n_redrawn_; }
    long get_n_undecayed() const { return n_undecayed_; }
    long get_n_float_rejected() const { return n_float_rejected_; }
    long get_n_no_room() const { return n_no_room_; }
    long get_n_at_rest() const { return n_at_rest_; }
    long get_n_decay_failed() const { return n_decay_failed_; }
    //! adds another decayer's counters (one thread's, in parallel sampling)
    void add_counters(const particle_decay &other) {
        n_closed_at_pole_ += other.n_closed_at_pole_;
        n_redrawn_ += other.n_redrawn_;
        n_undecayed_ += other.n_undecayed_;
        n_float_rejected_ += other.n_float_rejected_;
        n_no_room_ += other.n_no_room_;
        n_at_rest_ += other.n_at_rest_;
        n_decay_failed_ += other.n_decay_failed_;
    }


    //! This function perform two body decay. False (nothing done): the
    //! daughters do not fit in the mother, beyond rounding.
    bool perform_two_body_decay(iSS_Hadron *mother,
                                iSS_Hadron *daughter1,
                                iSS_Hadron *daughter2);

    //! This function perform 3 body decays (false as above)
    bool perform_three_body_decay(iSS_Hadron *mother,
                                  iSS_Hadron *daughter1,
                                  iSS_Hadron *daughter2,
                                  iSS_Hadron *daughter3);

    //! This function sample mother particle mass according to breit-wigner
    //! distribution
    double sample_breit_wigner(double mass, double width, double M_min);

    //! the same, truncated to M_min <= m <= M_max
    double sample_breit_wigner(double mass, double width, double M_min,
                               double M_max);
};

#endif  // SRC_particle_decay_h_
