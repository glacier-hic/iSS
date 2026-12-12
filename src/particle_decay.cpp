// Copyright Chun Shen @ 2016

#include <iostream>
#include <fstream>
#include <sstream>
#include <cmath>
#include <cstdlib>
#include "data_struct.h"
#include "particle_decay.h"

using namespace std;

particle_decay::particle_decay(shared_ptr<RandomUtil::Random> ran_gen,
                               AfterburnerType afterburner_type,
                               string table_path) :
        table_path_(table_path), afterburner_type_(afterburner_type),
        smash_list_(afterburner_type == AfterburnerType::SMASH) {
    ran_gen_ptr = ran_gen;
    resonance_table.clear();
    read_resonances_list();
}

particle_decay::~particle_decay() {
    for (unsigned int i = 0; i < resonance_table.size(); i++) {
        for (int j = 0; j < resonance_table[i]->decays; j++) {
            delete resonance_table[i]->decay_channels[j];
        }
        delete resonance_table[i];
    }
    resonance_table.clear();
}

//! This function reads in resonance decay table
int particle_decay::read_resonances_list() {
    double eps = 1e-15;
    //cout << " -- Read in particle resonance decay table..." << endl;
    std::string reso_filename;
    if (afterburner_type_ == AfterburnerType::SMASH) {
        reso_filename = table_path_ + "/pdg-SMASH.dat";
    } else if (afterburner_type_ == AfterburnerType::UrQMD) {
        reso_filename = table_path_ + "/pdg-urqmd_v3.3+.dat";
    } else {
        reso_filename = table_path_ + "/pdg-s95pv1.dat";
    }
    std::ifstream resofile(reso_filename.c_str());
    if (!resofile.good()) {
        cout << "[Error] Can not found pdg file: " << reso_filename << endl;
        exit(1);
    }

    int dummy_int;
    int particle_monval;
    resofile >> particle_monval;
    while (!resofile.eof()) {
        // add one resonance
        particle_info *temp_resonance = new particle_info;
        temp_resonance->monval = particle_monval;
        resofile >> temp_resonance->name;
        resofile >> temp_resonance->mass;
        resofile >> temp_resonance->width;
        resofile >> temp_resonance->gspin;        // spin degeneracy
        resofile >> temp_resonance->baryon;
        resofile >> temp_resonance->strange;
        resofile >> temp_resonance->charm;
        resofile >> temp_resonance->bottom;
        resofile >> temp_resonance->gisospin;     // isospin degeneracy
        resofile >> temp_resonance->charge;
        resofile >> temp_resonance->decays;
        for (int j = 0; j < temp_resonance->decays; j++) {
            // read in its decay channels
            decay_channel_info *temp_decay_channel = new decay_channel_info;
            resofile >> dummy_int;
            resofile >> temp_decay_channel->decay_Npart;
            resofile >> temp_decay_channel->branching_ratio;
            resofile >> temp_decay_channel->decay_part[0];
            resofile >> temp_decay_channel->decay_part[1];
            resofile >> temp_decay_channel->decay_part[2];
            resofile >> temp_decay_channel->decay_part[3];
            resofile >> temp_decay_channel->decay_part[4];
            temp_resonance->decay_channels.push_back(temp_decay_channel);
        }

        // decide whether particle is stable under strong interactions
        if (temp_resonance->decay_channels[0]->decay_Npart == 1) {
            temp_resonance->stable = 1;
        } else {
            temp_resonance->stable = 0;
        }
        resonance_table.push_back(temp_resonance);

        if (temp_resonance->baryon == 1) {
            // add anti-particle entry for baryon
            particle_info *temp_anti_resonance = new particle_info;
            temp_anti_resonance->monval = -temp_resonance->monval;
            ostringstream antiname;
            antiname << "Anti-" << temp_resonance->name;
            temp_anti_resonance->name = antiname.str();
            temp_anti_resonance->mass = temp_resonance->mass;
            temp_anti_resonance->width = temp_resonance->width;
            temp_anti_resonance->gspin = temp_resonance->gspin;
            temp_anti_resonance->baryon = -temp_resonance->baryon;
            temp_anti_resonance->strange = -temp_resonance->strange;
            temp_anti_resonance->charm = -temp_resonance->charm;
            temp_anti_resonance->bottom = -temp_resonance->bottom;
            temp_anti_resonance->gisospin = temp_resonance->gisospin;
            temp_anti_resonance->charge = -temp_resonance->charge;
            temp_anti_resonance->decays = temp_resonance->decays;
            temp_anti_resonance->stable = temp_resonance->stable;
            for (int j = 0; j < temp_resonance->decays; j++) {
                // add anti-particle decay channels
                decay_channel_info *temp_anti_decay_channel = (
                                                    new decay_channel_info);
                temp_anti_decay_channel->decay_Npart =
                        temp_resonance->decay_channels[j]->decay_Npart;
                temp_anti_decay_channel->branching_ratio =
                        temp_resonance->decay_channels[j]->branching_ratio;
                for (int k = 0; k < 5; k++) {
                    int decay_part_monval =
                            temp_resonance->decay_channels[j]->decay_part[k];
                    if (decay_part_monval == 0) {
                        // a null entry
                        temp_anti_decay_channel->decay_part[k] = 0;
                    } else {
                        // find the index for decay particle in the
                        // current resonance table
                        int idx;
                        int reso_table_length = resonance_table.size();
                        for (idx = 0; idx < reso_table_length; idx++) {
                            if (resonance_table[idx]->monval
                                == decay_part_monval) {
                                break;
                            }
                        }
                        double temp_br =
                            temp_resonance->decay_channels[j]->branching_ratio;
                        if (idx == reso_table_length
                            && temp_resonance->stable == 0 && temp_br > eps) {
                            cout << "Error: can not find decay particle index "
                                 << "for anti-baryon!" << endl;
                            cout << "particle monval : " 
                                 << decay_part_monval << endl;
                            exit(1);
                        }
                        if (resonance_table[idx]->baryon == 0
                            && resonance_table[idx]->charge == 0 
                            && resonance_table[idx]->strange == 0) {
                            temp_anti_decay_channel->decay_part[k] = (
                                                        decay_part_monval);
                        } else {
                            temp_anti_decay_channel->decay_part[k] = (
                                                        - decay_part_monval);
                        }
                    }
                }
                temp_anti_resonance->decay_channels.push_back(
                                                    temp_anti_decay_channel);
            }
            resonance_table.push_back(temp_anti_resonance);
        }
        resofile >> particle_monval;
    }
    resofile.close();  // close the pdg file
    int Nparticle = resonance_table.size();
    for (int i = 0; i < Nparticle; i++) {
        // determine the quantum statistics for bosons and fermions
        if (resonance_table[i]->baryon == 0) {
            resonance_table[i]->sign = -1;
        } else {
            resonance_table[i]->sign = 1;
        }
        resonance_by_pid_.emplace(resonance_table[i]->monval,
                                  resonance_table[i]);
    }
    return(Nparticle);
}


//! This is a test function to check whether the resonance table is read in
//! correctly
void particle_decay::check_resonance_table() {
    for (unsigned int i = 0; i < resonance_table.size(); i++) {
        cout << "name: " << resonance_table[i]->name << endl;
        cout << "monval: " << resonance_table[i]->monval << endl;
        cout << "mass: " << resonance_table[i]->mass << endl;
        cout << "stable: " << resonance_table[i]->stable << endl;
        cout << "# of decay channels: " << resonance_table[i]->decays << endl;
        for (int j = 0; j < resonance_table[i]->decays; j++) {
            cout << j << ": # of daughters: "
                 << resonance_table[i]->decay_channels[j]->decay_Npart << endl;
            cout << j << ": branching_ratio: "
                 << resonance_table[i]->decay_channels[j]->branching_ratio
                 << endl;
            cout << j << ": decay part: ";
            for (int k = 0;
                 k < resonance_table[i]->decay_channels[j]->decay_Npart;
                 k++) {
                 cout << resonance_table[i]->decay_channels[j]->decay_part[k]
                      << "  ";
            }
            cout << endl;
        }
    }
}

//! This function returns particle width in GeV
double particle_decay::get_particle_width(iSS_Hadron *part) {
    const particle_info *reso = find_resonance(part->pid);
    return (reso != nullptr) ? reso->width : 0.0;
}

//! This function checks whether the particle is stable
int particle_decay::check_particle_stable(iSS_Hadron *part) {
    const particle_info *reso = find_resonance(part->pid);
    return (reso != nullptr) ? reso->stable : 0;
}


//! This function returns the electric charge of particle
int particle_decay::get_particle_charge(int monval) {
    const particle_info *reso = find_resonance(monval);
    return (reso != nullptr) ? reso->charge : 0;
}

//! This function returns the baryon number of particle
int particle_decay::get_particle_baryon_number(int monval) {
    const particle_info *reso = find_resonance(monval);
    return (reso != nullptr) ? reso->baryon : 0;
}

//! This function returns the strange number of particle
int particle_decay::get_particle_strange_number(int monval) {
    const particle_info *reso = find_resonance(monval);
    return (reso != nullptr) ? reso->strange : 0;
}


//! This is a shell function to perform resonance decays
bool particle_decay::perform_decays(
            iSS_Hadron *mother, vector<iSS_Hadron>* daughter_list) {
    particle_info* mother_decay_info = find_resonance(mother->pid);
    if (mother_decay_info->stable == 1) {
        // the particle is a stable particle
        daughter_list->push_back(*mother);
        return(true);
    }
    int N_decay_channel = mother_decay_info->decays;
    double random_local = ran_gen_ptr->rand_uniform();
    double cumulated_branching_ratio = 0.0;
    decay_channel_info* picked_channel = NULL;
    for (int i_channel = 0; i_channel < N_decay_channel; i_channel++) {
        cumulated_branching_ratio += (
            mother_decay_info->decay_channels[i_channel]->branching_ratio);
        if (cumulated_branching_ratio > random_local) {
            picked_channel = mother_decay_info->decay_channels[i_channel];
            break;
        }
    }
    if (smash_list_) {
        if (picked_channel == NULL) {
            // the branching ratios sum to 1 only up to rounding
            picked_channel = mother_decay_info->decay_channels.back();
        }
        if (!channel_can_open(mother->mass, picked_channel)) {
            // closed even at the daughters' lowest masses: draw again among
            // the channels that are open at this mass, by branching ratio
            double open_sum = 0.;
            for (auto *channel : mother_decay_info->decay_channels) {
                if (channel->branching_ratio > 0.
                        && channel_can_open(mother->mass, channel)) {
                    open_sum += channel->branching_ratio;
                }
            }
            if (open_sum <= 0.) {
                n_undecayed_++;
                return(false);
            }
            n_redrawn_++;
            double random_open = ran_gen_ptr->rand_uniform()*open_sum;
            double cumulated = 0.;
            picked_channel = NULL;
            for (auto *channel : mother_decay_info->decay_channels) {
                if (channel->branching_ratio > 0.
                        && channel_can_open(mother->mass, channel)) {
                    picked_channel = channel;
                    cumulated += channel->branching_ratio;
                    if (cumulated > random_open) break;
                }
            }
        }
    }
    int N_decay_part = picked_channel->decay_Npart;
    std::array<double, 5> masses;
    if (smash_list_ && (N_decay_part == 2 || N_decay_part == 3)) {
        if (!daughter_masses(mother->mass, picked_channel, masses)) {
            // no room for the daughters (as floats): another open channel
            picked_channel = redraw_with_room(mother->mass, mother_decay_info,
                                              picked_channel, masses);
            if (picked_channel == NULL) {
                n_undecayed_++;
                return(false);
            }
            N_decay_part = picked_channel->decay_Npart;
        }
    } else {
        for (int k = 0; k < N_decay_part && k < 5; k++) {
            masses[k] = get_particle_mass(picked_channel->decay_part[k]);
        }
    }
    if (N_decay_part == 2) {
        iSS_Hadron daughter1, daughter2;
        int decay_part1_monval = picked_channel->decay_part[0];
        int decay_part2_monval = picked_channel->decay_part[1];
        daughter1.pid = decay_part1_monval;
        daughter2.pid = decay_part2_monval;
        daughter1.mass = masses[0];
        daughter2.mass = masses[1];
        if (!perform_two_body_decay(mother, &daughter1, &daughter2)) {
            return(false);
        }
        daughter_list->push_back(daughter1);
        daughter_list->push_back(daughter2);
    } else if (N_decay_part == 3) {
        iSS_Hadron daughter1, daughter2, daughter3;
        int decay_part1_monval = picked_channel->decay_part[0];
        int decay_part2_monval = picked_channel->decay_part[1];
        int decay_part3_monval = picked_channel->decay_part[2];
        daughter1.pid = decay_part1_monval;
        daughter2.pid = decay_part2_monval;
        daughter3.pid = decay_part3_monval;
        daughter1.mass = masses[0];
        daughter2.mass = masses[1];
        daughter3.mass = masses[2];
        if (!perform_three_body_decay(mother, &daughter1, &daughter2,
                                      &daughter3)) {
            return(false);
        }
        daughter_list->push_back(daughter1);
        daughter_list->push_back(daughter2);
        daughter_list->push_back(daughter3);
    }
    return(true);
}


//! the lowest mass a particle takes as a daughter: its pole mass if it has
//! no width, else the lowest mass it can still decay from
static inline bool has_breit_wigner(const particle_info *reso) {
    return reso->stable == 0 && reso->width > 1e-10;
}


double particle_decay::min_decay_mass(int monval) {
    auto it = min_mass_cache_.find(monval);
    if (it != min_mass_cache_.end()) return(it->second);
    const particle_info *reso = find_resonance(monval);
    if (reso == nullptr) {
        cout << "[Error]:particle_decay::min_decay_mass(): "
             << "Can not find particle with monval = " << monval << endl;
        exit(1);
    }
    // the pole mass first: a (non-physical) cycle in the table ends there
    min_mass_cache_[monval] = reso->mass;
    if (reso->stable == 1) return(reso->mass);
    double lowest = -1.;
    for (const auto *channel : reso->decay_channels) {
        if (channel->branching_ratio <= 0. || channel->decay_Npart < 2
                || channel->decay_Npart > 5) {
            continue;
        }
        double sum = 0.;
        for (int k = 0; k < channel->decay_Npart; k++) {
            const int d = channel->decay_part[k];
            const particle_info *dr = find_resonance(d);
            sum += (dr != nullptr && has_breit_wigner(dr)) ? min_decay_mass(d)
                                                           : get_particle_mass(d);
        }
        if (lowest < 0. || sum < lowest) lowest = sum;
    }
    if (lowest > 0.) min_mass_cache_[monval] = lowest;
    return(min_mass_cache_[monval]);
}


bool particle_decay::channel_can_open(double M,
                                      const decay_channel_info *channel) {
    const int n = channel->decay_Npart;
    if (n < 2 || n > 3) return(false);
    double sum = 0.;
    for (int k = 0; k < n; k++) {
        const int d = channel->decay_part[k];
        const particle_info *dr = find_resonance(d);
        sum += (dr != nullptr && has_breit_wigner(dr)) ? min_decay_mass(d)
                                                       : get_particle_mass(d);
    }
    return(sum < M);
}


bool particle_decay::fit_as_floats(double M, int n,
                                   const std::array<double, 5> &masses,
                                   const std::array<double, 5> *lo,
                                   const std::array<bool, 5> *bw) {
    // a hadron keeps its mass as a float (iSS_Hadron::mass): masses that fit
    // in double can stop fitting once rounded, and a Breit-Wigner daughter
    // drawn just above its lowest mass can fall onto it (it then cannot decay)
    double total = 0.;
    for (int k = 0; k < n; k++) {
        const double m = static_cast<float>(masses[k]);
        if (lo != nullptr && (*bw)[k] && !(m > (*lo)[k])) return(false);
        total += m;
    }
    return(total < M);
}


bool particle_decay::daughter_masses(double M,
                                     const decay_channel_info *channel,
                                     std::array<double, 5> &masses) {
    const int n = channel->decay_Npart;
    std::array<double, 5> lo, width;
    std::array<bool, 5> bw;
    double sum_pole = 0., sum_lo = 0.;
    int n_bw = 0;
    for (int k = 0; k < n; k++) {
        const int d = channel->decay_part[k];
        const particle_info *dr = find_resonance(d);
        masses[k] = get_particle_mass(d);
        bw[k] = (dr != nullptr && has_breit_wigner(dr));
        width[k] = bw[k] ? dr->width : 0.;
        lo[k] = bw[k] ? min_decay_mass(d) : masses[k];
        sum_pole += masses[k];
        sum_lo += lo[k];
        if (bw[k]) n_bw++;
    }
    if (sum_pole < M) {
        // open at the pole masses: as before
        if (fit_as_floats(M, n, masses, nullptr, nullptr)) return(true);
        // they fit only in double: Breit-Wigner masses, if any
        n_float_rejected_++;
        if (n_bw == 0) return(false);
    } else {
        n_closed_at_pole_++;
    }
    if (!(sum_lo < M)) return(false);   // closed even at the lowest masses
    std::array<double, 5> pole;
    for (int k = 0; k < n; k++) pole[k] = get_particle_mass(channel->decay_part[k]);
    // each unstable daughter from its Breit-Wigner between its lowest mass
    // and what the others leave at their lowest; with two or more of them
    // the sum can still exceed M: draw again. A draw that fits only in
    // double (rounding, about 1e-8 of the draws) is drawn again too.
    for (int itry = 0; itry < 10000; itry++) {
        double total = 0.;
        for (int k = 0; k < n; k++) {
            if (bw[k]) {
                const double hi = M - (sum_lo - lo[k]);
                masses[k] = sample_breit_wigner(pole[k], width[k], lo[k], hi);
            }
            total += masses[k];
        }
        if (total < M) {
            if (fit_as_floats(M, n, masses, &lo, &bw)) return(true);
            n_float_rejected_++;
        }
    }
    // never seen: share half the room above the lowest masses, which leaves
    // the other half as a margin
    const double room = (M - sum_lo)/(2.*n_bw);
    for (int k = 0; k < n; k++) masses[k] = lo[k] + (bw[k] ? room : 0.);
    return(fit_as_floats(M, n, masses, &lo, &bw));
}


decay_channel_info* particle_decay::redraw_with_room(
        double M, const particle_info *mother_info, decay_channel_info *failed,
        std::array<double, 5> &masses) {
    std::vector<const decay_channel_info*> tried(1, failed);
    auto usable = [&](const decay_channel_info *channel) {
        if (channel->branching_ratio <= 0.) return(false);
        for (auto *t : tried) if (t == channel) return(false);
        return(channel_can_open(M, channel));
    };
    for (;;) {
        n_no_room_++;
        double open_sum = 0.;
        for (auto *channel : mother_info->decay_channels) {
            if (usable(channel)) open_sum += channel->branching_ratio;
        }
        if (open_sum <= 0.) return(NULL);
        const double random_open = ran_gen_ptr->rand_uniform()*open_sum;
        double cumulated = 0.;
        decay_channel_info *picked = NULL;
        for (auto *channel : mother_info->decay_channels) {
            if (usable(channel)) {
                picked = channel;
                cumulated += channel->branching_ratio;
                if (cumulated > random_open) break;
            }
        }
        if (daughter_masses(M, picked, masses)) return(picked);
        tried.push_back(picked);
    }
}

//! This function returns the particle mass for a given particle id
double particle_decay::get_particle_mass(int POI_monval) {
    const particle_info *reso = find_resonance(POI_monval);
    if (reso == nullptr) {
        cout << "[Error]:particle_decay::get_particle_mass(): "
             << "Can not find particle with monval = " << POI_monval
             << endl;
        exit(1);
    }
    return(reso->mass);
}

//! This function perform two body decay
bool particle_decay::perform_two_body_decay(iSS_Hadron *mother,
                                            iSS_Hadron *daughter1,
                                            iSS_Hadron *daughter2) {
    double M_pole = mother->mass;
    double M_width = get_particle_width(mother);
    double m1 = daughter1->mass;
    double m2 = daughter2->mass;
    double M_min = m1 + m2;
    if (M_pole < M_min) {
        // no room: by rounding only (a channel open at the pole masses of a
        // list that is not the SMASH one), decay at rest; else keep the mother
        if (M_min - M_pole > 1e-6*M_pole) {
            n_decay_failed_++;
            return(false);
        }
        n_at_rest_++;
    }
    //double M_sampled = sample_breit_wigner(M_pole, M_width, M_min);
    double M_sampled = M_pole;
    double temp = M_sampled*M_sampled - m1*m1 - m2*m2;
    const double p_lrf2 = temp*temp - 4*m1*m1*m2*m2;
    double p_lrf = (p_lrf2 > 0.) ? sqrt(p_lrf2)/(2*M_sampled) : 0.;

    // randomly pick emission angle
    double phi = ran_gen_ptr->rand_uniform()*2*M_PI;
    double cos_theta = 2.*(ran_gen_ptr->rand_uniform() - 0.5);
    double sin_theta = sqrt(1. - cos_theta*cos_theta);

    // compute daughter particles' energy and momentum in the rest frame
    double E1_lrf = sqrt(p_lrf*p_lrf + m1*m1);
    double p1_lrf_x = p_lrf*sin_theta*cos(phi);
    double p1_lrf_y = p_lrf*sin_theta*sin(phi);
    double p1_lrf_z = p_lrf*cos_theta;
    double E2_lrf = sqrt(p_lrf*p_lrf + m2*m2);
    double p2_lrf_x = -p1_lrf_x;
    double p2_lrf_y = -p1_lrf_y;
    double p2_lrf_z = -p1_lrf_z;
    
    // compute mother velocity
    double vx = mother->px/mother->E;
    double vy = mother->py/mother->E;
    double vz = mother->pz/mother->E;

    // perform the boost
    double v2 = vx*vx + vy*vy + vz*vz;
    double gamma = 1./sqrt(1. - v2);
    double gamma_m_1 = gamma - 1.;
    double vp1 = vx*p1_lrf_x + vy*p1_lrf_y + vz*p1_lrf_z;
    double vp2 = vx*p2_lrf_x + vy*p2_lrf_y + vz*p2_lrf_z;
    daughter1->E = gamma*(E1_lrf + vp1);
    daughter1->px = p1_lrf_x + (gamma_m_1*vp1/v2 + gamma*E1_lrf)*vx;
    daughter1->py = p1_lrf_y + (gamma_m_1*vp1/v2 + gamma*E1_lrf)*vy;
    daughter1->pz = p1_lrf_z + (gamma_m_1*vp1/v2 + gamma*E1_lrf)*vz;
    daughter2->E = gamma*(E2_lrf + vp2);
    daughter2->px = p2_lrf_x + (gamma_m_1*vp2/v2 + gamma*E2_lrf)*vx;
    daughter2->py = p2_lrf_y + (gamma_m_1*vp2/v2 + gamma*E2_lrf)*vy;
    daughter2->pz = p2_lrf_z + (gamma_m_1*vp2/v2 + gamma*E2_lrf)*vz;

    double life_time = 1e10;
    if (M_width > 1e-10) {
        // compute life-time = gamma*1/\Gamma
        double tau0 = mother->E/(M_sampled)*1./(M_width);
        life_time = -tau0*log(ran_gen_ptr->rand_uniform())*0.19733;  // convert to fm
    }
    if (vertex_at_production_) life_time = 0.;

    daughter1->t = mother->t + life_time;
    daughter1->x = mother->x + mother->px/mother->E*life_time;
    daughter1->y = mother->y + mother->py/mother->E*life_time;
    daughter1->z = mother->z + mother->pz/mother->E*life_time;
    daughter2->t = mother->t + life_time;
    daughter2->x = mother->x + mother->px/mother->E*life_time;
    daughter2->y = mother->y + mother->py/mother->E*life_time;
    daughter2->z = mother->z + mother->pz/mother->E*life_time;

    return(true);
}


//! This function perform 3 body decays
bool particle_decay::perform_three_body_decay(iSS_Hadron *mother,
                                              iSS_Hadron *daughter1,
                                              iSS_Hadron *daughter2,
                                              iSS_Hadron *daughter3) {
    double M_pole = mother->mass;
    double M_width = get_particle_width(mother);
    double m1 = daughter1->mass;
    double m2 = daughter2->mass;
    double m3 = daughter3->mass;
    double M_min = m1 + m2 + m3;
    // no room: by rounding only, decay at rest; else keep the mother (as
    // in perform_two_body_decay)
    const bool at_rest = !(M_pole > M_min);
    if (at_rest) {
        if (M_min - M_pole > 1e-6*M_pole) {
            n_decay_failed_++;
            return(false);
        }
        n_at_rest_++;
    }
    //double M_sampled = sample_breit_wigner(M_pole, M_width, M_min);
    double M_sampled = M_pole;
    // generate lrf E1, E2, and theta12 using accept and reject method
    double E1_lrf, E2_lrf, E3_lrf, p1_lrf, p2_lrf, cos12_lrf;
    if (at_rest) {
        E1_lrf = m1; E2_lrf = m2; E3_lrf = m3;
        p1_lrf = 0.; p2_lrf = 0.; cos12_lrf = 1.;
    } else do {
        do {
            E1_lrf = ran_gen_ptr->rand_uniform()*(M_sampled - m1 - m2 - m3) + m1;
            E2_lrf = ran_gen_ptr->rand_uniform()*(M_sampled - m1 - m2 - m3) + m2;
        } while (E1_lrf + E2_lrf > M_sampled);
        p1_lrf = sqrt(E1_lrf*E1_lrf - m1*m1);
        p2_lrf = sqrt(E2_lrf*E2_lrf - m2*m2);
        E3_lrf = M_sampled - E1_lrf - E2_lrf;
        cos12_lrf = (E3_lrf*E3_lrf - p1_lrf*p1_lrf - p2_lrf*p2_lrf - m3*m3)
                     /(2.*p1_lrf*p2_lrf);
    } while (cos12_lrf < - 1.0 || cos12_lrf > 1.0);
    // now we get the a good sample

    // sample the lifetime
    double life_time = 1e10;
    if (M_width > 1e-10) {
        double tau = mother->E/(M_sampled)*1./M_width;
        life_time = -tau*log(ran_gen_ptr->rand_uniform())*0.19733;  // convert unit to fm
    }
    if (vertex_at_production_) life_time = 0.;
    // compute the decay position
    double decay_time = mother->t + life_time;
    double decay_x = mother->x + mother->px/mother->E*life_time;
    double decay_y = mother->y + mother->py/mother->E*life_time;
    double decay_z = mother->z + mother->pz/mother->E*life_time;

    // compute the momentum of decay daughters
    double tp2_lrf_x = p2_lrf*sqrt(1. - cos12_lrf*cos12_lrf);
    double tp2_lrf_z = p2_lrf*cos12_lrf;
    double tp3_lrf_x = - tp2_lrf_x;
    double tp3_lrf_z = - (p1_lrf + tp2_lrf_z); 
    double phi = 2.*M_PI*ran_gen_ptr->rand_uniform();
    double ksi = 2.*M_PI*ran_gen_ptr->rand_uniform();
    double cos_theta = 2.*ran_gen_ptr->rand_uniform() - 1.0;

    double sin_phi = sin(phi);
    double cos_phi = cos(phi);
    double sin_ksi = sin(ksi);
    double cos_ksi = cos(ksi);
    double sin_theta = sqrt(1. - cos_theta*cos_theta);

    double p1_lrf_x = - p1_lrf*sin_theta*cos_ksi;
    double p1_lrf_y = p1_lrf*sin_theta*sin_ksi;
    double p1_lrf_z = p1_lrf*cos_theta;
    E1_lrf = sqrt(m1*m1 + p1_lrf_x*p1_lrf_x
                  + p1_lrf_y*p1_lrf_y + p1_lrf_z*p1_lrf_z);
    double p2_lrf_x = (tp2_lrf_x*(cos_phi*cos_theta*cos_ksi - sin_phi*sin_ksi)
                       - tp2_lrf_z*sin_theta*cos_ksi);
    double p2_lrf_y = (tp2_lrf_x*(-cos_phi*cos_theta*sin_ksi - sin_phi*cos_ksi)
                       + tp2_lrf_z*sin_theta*sin_ksi);
    double p2_lrf_z = tp2_lrf_x*(cos_phi*sin_theta) + tp2_lrf_z*cos_theta;
    E2_lrf = sqrt(m2*m2 + p2_lrf_x*p2_lrf_x
                  + p2_lrf_y*p2_lrf_y + p2_lrf_z*p2_lrf_z);
    double p3_lrf_x = (tp3_lrf_x*(cos_phi*cos_theta*cos_ksi - sin_phi*sin_ksi)
                       - tp3_lrf_z*sin_theta*cos_ksi);
    double p3_lrf_y = (tp3_lrf_x*(-cos_phi*cos_theta*sin_ksi - sin_phi*cos_ksi)
                       + tp3_lrf_z*(sin_theta*sin_ksi));
    double p3_lrf_z = tp3_lrf_x*cos_phi*sin_theta + tp3_lrf_z*cos_theta;
    E3_lrf = sqrt(m3*m3 + p3_lrf_x*p3_lrf_x
                  + p3_lrf_y*p3_lrf_y + p3_lrf_z*p3_lrf_z);

    double vx = mother->px/mother->E;
    double vy = mother->py/mother->E;
    double vz = mother->pz/mother->E;
    double v2 = vx*vx + vy*vy + vz*vz;
    double gamma = 1./sqrt(1. - v2);
    double gamma_m_1 = gamma - 1.;
    double vp1 = vx*p1_lrf_x + vy*p1_lrf_y + vz*p1_lrf_z;
    double vp2 = vx*p2_lrf_x + vy*p2_lrf_y + vz*p2_lrf_z;
    double vp3 = vx*p3_lrf_x + vy*p3_lrf_y + vz*p3_lrf_z;

    daughter1->E = gamma*(E1_lrf + vp1);
    daughter1->px = p1_lrf_x + (gamma_m_1*vp1/v2 + gamma*E1_lrf)*vx;
    daughter1->py = p1_lrf_y + (gamma_m_1*vp1/v2 + gamma*E1_lrf)*vy;
    daughter1->pz = p1_lrf_z + (gamma_m_1*vp1/v2 + gamma*E1_lrf)*vz;
    daughter1->t = decay_time;
    daughter1->x = decay_x;
    daughter1->y = decay_y;
    daughter1->z = decay_z;

    daughter2->E = gamma*(E2_lrf + vp2);
    daughter2->px = p2_lrf_x + (gamma_m_1*vp2/v2 + gamma*E2_lrf)*vx;
    daughter2->py = p2_lrf_y + (gamma_m_1*vp2/v2 + gamma*E2_lrf)*vy;
    daughter2->pz = p2_lrf_z + (gamma_m_1*vp2/v2 + gamma*E2_lrf)*vz;
    daughter2->t = decay_time;
    daughter2->x = decay_x;
    daughter2->y = decay_y;
    daughter2->z = decay_z;

    daughter3->E = gamma*(E3_lrf + vp3);
    daughter3->px = p3_lrf_x + (gamma_m_1*vp3/v2 + gamma*E3_lrf)*vx;
    daughter3->py = p3_lrf_y + (gamma_m_1*vp3/v2 + gamma*E3_lrf)*vy;
    daughter3->pz = p3_lrf_z + (gamma_m_1*vp3/v2 + gamma*E3_lrf)*vz;
    daughter3->t = decay_time;
    daughter3->x = decay_x;
    daughter3->y = decay_y;
    daughter3->z = decay_z;

    return(true);
}

//! This function sample mother particle mass according to breit-wigner
//! distribution
double particle_decay::sample_breit_wigner(double mass, double width,
                                           double M_min) {
    // this function sample the Breit Wigner distribution for the mass
    // particle mass sampled is >= M_min
    // From Wiki: https://en.wikipedia.org/wiki/Cauchy_distribution
    // The CDF of BreitWigner (or Cauchy) distribution is
    // y = 1/pi arctan((x-x0)/gamma) + 1/2
    // The inverse CDF is 
    // x = x0 + gamma*tan(pi*(y - 1/2))

    // compute the minimum probability given by M_min
    double p_min = atan2((M_min - mass), width/2.)/M_PI + 0.5;
    // generate a random number from p_min to 1
    double y = (1. - p_min)*ran_gen_ptr->rand_uniform() + p_min;
    // compute the corresponding sampled mass
    double mass_sampled = mass + width/2.*tan(M_PI*(y - 0.5));
    return(mass_sampled);
}


double particle_decay::sample_breit_wigner(double mass, double width,
                                           double M_min, double M_max) {
    // the inverse CDF as above, between the probabilities of M_min and M_max
    double p_min = atan2((M_min - mass), width/2.)/M_PI + 0.5;
    double p_max = atan2((M_max - mass), width/2.)/M_PI + 0.5;
    if (p_max < p_min) p_max = p_min;
    double y = p_min + (p_max - p_min)*ran_gen_ptr->rand_uniform();
    double mass_sampled = mass + width/2.*tan(M_PI*(y - 0.5));
    return(mass_sampled);
}
