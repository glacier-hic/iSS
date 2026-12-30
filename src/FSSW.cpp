// Copyright @ 2020 Chun Shen

#include <stdio.h>
#include <stdlib.h>

#include <gsl/gsl_sf_bessel.h>
#include <gsl/gsl_sf_expint.h>
#include <gsl/gsl_sf_lambert.h>

#include <algorithm>
#include <iostream>
#include <sstream>
#include <string>
#include <fstream>
#include <cmath>
#include <iomanip>
#include <vector>
#include <array>
#include <cstring>
#include <limits>
#include <unordered_map>

#include "zlib.h"
#include "data_struct.h"
#include "readindata.h"
#include "FSSW.h"
#include "BlockYields.h"
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "RandomVariable1DArray.h"
#include "RandomVariable2DArray.h"
#include "ParameterReader.h"
#include "arsenal.h"
#include "Stopwatch.h"

using iSS_data::AMOUNT_OF_OUTPUT;
using iSS_data::VecD4;
using std::cout;
using std::endl;
using std::string;
using std::ostream;
using std::vector;
using std::ofstream;
using std::ifstream;
using std::setw;
using iSS_data::hbarC;

namespace {

// ISS_PREPARE_SERIAL=1: the cell blocks by a sort and the states numbered on
// one thread, as before
bool prepare_serial_wanted() {
    static const bool wanted = [] {
        const char *e = std::getenv("ISS_PREPARE_SERIAL");
        return (e != nullptr && e[0] != '\0' && e[0] != '0');
    }();
    return wanted;
}

}  // namespace


namespace {
// The NEoS-BQS delta f coefficient tables (text, 200 x 200 rows) are read once
// per process: iSS builds a new FSSW for every surface it samples (every event,
// and every further pass of an oversampled event), and parsing a table took
// ~65 ms each time. The cached table holds the numbers as read before.
std::mutex deltaf_table_cache_mutex;

//! the table of `filename`: a header line, then n_rows rows of n_cols numbers;
//! nullptr if the file cannot be opened
std::shared_ptr<const std::vector<std::vector<double>>> cached_deltaf_table(
        const std::string &filename, int n_rows, int n_cols) {
    using Table2D = std::vector<std::vector<double>>;
    static std::map<std::string, std::shared_ptr<const Table2D>> cache;
    std::lock_guard<std::mutex> lock(deltaf_table_cache_mutex);
    const std::string key = filename + "#" + std::to_string(n_rows) + "x"
                            + std::to_string(n_cols);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    std::ifstream table(filename.c_str());
    if (!table) return nullptr;
    std::string dummy;
    std::getline(table, dummy);  // header
    auto tb = std::make_shared<Table2D>();
    tb->reserve(static_cast<size_t>(n_rows));
    for (int i = 0; i < n_rows; i++) {
        std::vector<double> temp(n_cols, 0);
        for (int k = 0; k < n_cols; k++) {
            table >> temp[k];
        }
        tb->push_back(temp);
    }
    cache[key] = tb;
    return tb;
}
}  // namespace


//***************************************************************************
FSSW::FSSW(std::shared_ptr<RandomUtil::Random> ran_gen,
           Table* chosen_particles_in,
           std::vector<particle_info> particles_in,
           const std::vector<FO_surf_LRF> &FOsurf_ptr_in, int flag_PCE,
           ParameterReader* paraRdr_in, string path, string table_path,
           AfterburnerType afterburner_type) :
               path_(path), table_path_(table_path),
               afterburner_type_(afterburner_type), FOsurf_ptr(FOsurf_ptr_in) {

    ran_gen_ptr = ran_gen;
    momentum_sampler_ptr_ = std::shared_ptr<MomentumSamplerShell> (
            new MomentumSamplerShell(ran_gen_ptr));

    // get info
    flag_PCE_ = flag_PCE;

    iEoS_MUSIC_ = paraRdr_in->getVal("iEoS_MUSIC");

    particles = particles_in;
    int Nparticles = particles.size();

    //FOsurf_ptr = FOsurf_ptr_in;
    FO_length = FOsurf_ptr.size();

    paraRdr = paraRdr_in;
    echoLevel_ = paraRdr->getVal("JSechoLevel", 1);

    hydro_mode = paraRdr->getVal("hydro_mode");

    if (paraRdr->getVal("use_OSCAR_format") == 0) {
        bUSE_OSCAR_FORMAT = false;
    } else {
        bUSE_OSCAR_FORMAT = true;
    }
    if (paraRdr->getVal("use_OSCAR2013", 0) == 0) {
        bUSE_OSCAR2013 = false;
    } else {
        bUSE_OSCAR2013 = true;
    }
    if (paraRdr->getVal("use_gzip_format") == 0) {
        bUSE_GZIP_FORMAT = false;
    } else {
        bUSE_GZIP_FORMAT = true;
    }

    if (paraRdr->getVal("use_binary_format") == 0) {
        bUSE_BINARY_FORMAT = false;
    } else {
        bUSE_BINARY_FORMAT = true;
    }

    if (paraRdr->getVal("RegVisYield", 0) == 1) {
        flagRegVisYield_ = true;
    } else {
        flagRegVisYield_ = false;
    }

    if (paraRdr->getVal("include_deltaf_shear") == 0) {
        bINCLUDE_SHEAR_DELTAF = false;
    } else {
        bINCLUDE_SHEAR_DELTAF = true;
    }
    if (paraRdr->getVal("include_deltaf_bulk") == 0) {
        bINCLUDE_BULK_DELTAF = false;
    } else {
        bINCLUDE_BULK_DELTAF = true;
    }
    if (paraRdr->getVal("include_deltaf_diffusion") == 0) {
        bINCLUDE_DIFFUSION_DELTAF = false;
    } else {
        bINCLUDE_DIFFUSION_DELTAF = true;
    }

    bulk_deltaf_kind_ = paraRdr->getVal("bulk_deltaf_kind");
    if (bulk_deltaf_kind_ == 21) {
        NEoS_deltaf_kind_ = 1;
    } else if (bulk_deltaf_kind_ == 20) {
        NEoS_deltaf_kind_ = 0;
    } else {
        NEoS_deltaf_kind_ = -1;
    }

    local_charge_conservation = paraRdr->getVal("local_charge_conservation");

    correlated_sampling_ = (paraRdr->getVal("correlated_sampling", 0) != 0);
    corr_block_dtau_ = paraRdr->getVal("correlated_block_dtau", 0.5);
    corr_block_dx_ = paraRdr->getVal("correlated_block_dx", 1.0);
    corr_block_deta_ = paraRdr->getVal("correlated_block_deta", 0.5);
    if (correlated_sampling_ && local_charge_conservation == 1) {
        messager_ << "correlated_sampling does not support "
                  << "local_charge_conservation";
        messager_.flush("error");
        exit(1);
    }
    number_of_repeated_sampling = (
            paraRdr->getVal("number_of_repeated_sampling"));
    maximumSamplingEvents_ = paraRdr->getVal("maximum_sampling_events");

    flag_output_samples_into_files = (
                            paraRdr->getVal("output_samples_into_files"));
    flag_store_samples_in_memory = 1;
    Hadron_list = new vector< vector<iSS_Hadron>* >;

    decay_smash_list_ = (paraRdr->getVal("decay_smash_list", 0) != 0);
    keep_primaries_ = std::max(0, static_cast<int>(
                                    paraRdr->getVal("keep_primaries", 0)));
    if (paraRdr->getVal("perform_decays") == 1) {
        flag_perform_decays_ = true;
        decayer_ptr_ = std::unique_ptr<particle_decay>(new particle_decay(
                                ran_gen_ptr, afterburner_type_, table_path_));
        decayer_ptr_->set_decay_vertex_at_production(
                paraRdr->getVal("decay_vertex_at_production", 0) != 0);
    } else {
        flag_perform_decays_ = false;
    }

    int flag_include_spectators = paraRdr->getVal("include_spectators", 0);
    if (flag_include_spectators != 0) {
        flag_spectators_ = true;
        spectators_ptr_ = std::unique_ptr<Spectators>(new Spectators(
                                                flag_include_spectators));
        std::ostringstream spectatorFilename;
        spectatorFilename << path_ << "/spectators.dat";
        spectators_ptr_->readInSpectatorsFromFile(spectatorFilename.str());
    } else {
        flag_spectators_ = false;
    }

    // deal with chosen_particle_xxx tables
    number_of_chosen_particles = chosen_particles_in->getNumberOfRows();
    chosen_particles_sampling_table.resize(number_of_chosen_particles, 0);
    std::vector<int> unidentifiedPid_table;
    // first copy the chosen_particles table, but now using indecies 
    // instead of monval
    int current_idx = 0;
    for (int m = 0; m < number_of_chosen_particles; m++) {
        int monval = chosen_particles_in->get(1, m+1);
        for(int n = 0; n < Nparticles; n++) {
            if (particles[n].monval == monval) {
                chosen_particles_sampling_table[current_idx] = n;
                current_idx ++;
                break;
            } else if (n == Nparticles - 1) {
                unidentifiedPid_table.push_back(monval);
            }
        }
    }
    // check whether all chosen particles are in the particle list
    if (number_of_chosen_particles != current_idx) {
        messager_ << "not all chosen particles are "
                 << "in the pdg particle list!";
        messager_.flush("warning");
        messager_ << "There are " << number_of_chosen_particles - current_idx
                 << " particles can not be found in the pdg particle list!";
        messager_.flush("warning");
        messager_ << "Their monte carlo numbers are:";
        messager_.flush("warning");
        for (auto const &ipart : unidentifiedPid_table){
            messager_ << ipart;
            messager_.flush("warning");
        }
        number_of_chosen_particles = current_idx;
    }

    // sort particle list by its mass
    for (int m = 0; m < number_of_chosen_particles; m++) {
        for (int n = 0; n < number_of_chosen_particles-m-1; n++)
            if (particles[chosen_particles_sampling_table[n]].mass 
                > particles[chosen_particles_sampling_table[n+1]].mass) {
            // swap them
            int particle_idx = chosen_particles_sampling_table[n+1];
            chosen_particles_sampling_table[n+1] = (
                                        chosen_particles_sampling_table[n]);
            chosen_particles_sampling_table[n] = particle_idx;
        }
    }

    OSCAR_header_filename_ = table_path_ + "/OSCAR_header.txt";
    OSCAR_output_filename_ = "OSCAR.DAT";

    dN_dxtdy_for_one_particle_species.resize(FO_length, 0.);

    gsl_rng_env_setup();
    gsl_type_random_number = gsl_rng_default;
    gsl_random_r = gsl_rng_alloc(gsl_type_random_number);
    gsl_rng_set(gsl_random_r, ran_gen_ptr->get_seed());

    // arrays for bulk delta f coefficients
    if (bINCLUDE_BULK_DELTAF) {
        if (bulk_deltaf_kind_ == 0) {
            bulkdf_coeff_ = std::unique_ptr<Table> (new Table (
                table_path_
                + "/deltaf_tables/BulkDf_Coefficients_Hadrons_s95p-v0-PCE.dat"));
        } else if (bulk_deltaf_kind_ == 11) {
            load_bulk_deltaf_14mom_table(table_path_ + "/deltaf_tables");
        }
    }

    if (iEoS_MUSIC_ == 20) {
        eos_4d_.initialize_dfCoeffs(NEoS_deltaf_kind_);
    } else {
        if (NEoS_deltaf_kind_ == 1) {
            load_CE_deltaf_NEOSBQS_table(table_path_ + "/deltaf_tables");
        } else if (NEoS_deltaf_kind_ == 0) {
            load_22mom_deltaf_NEOSBQS_table(table_path_ + "/deltaf_tables");
        }
    }

    // load table for diffusion delta f coeffient
    if (bINCLUDE_DIFFUSION_DELTAF) {
        load_deltaf_qmu_coeff_table(
            table_path_ + "/deltaf_tables/Coefficients_RTA_diffusion.dat");
    }

    // create arrays for special functions who are needed to compute 
    // particle yields
    initialize_special_function_arrays();

}
//***************************************************************************


//***************************************************************************
FSSW::~FSSW() {
    if (bINCLUDE_BULK_DELTAF) {
        if (bulk_deltaf_kind_ == 11) {
            for (int i = 0; i < deltaf_bulk_coeff_14mom_table_length_T_; i++) {
                delete[] deltaf_bulk_coeff_14mom_c0_tb_[i];
                delete[] deltaf_bulk_coeff_14mom_c1_tb_[i];
                delete[] deltaf_bulk_coeff_14mom_c2_tb_[i];
            }
            delete deltaf_bulk_coeff_14mom_c0_tb_;
            delete deltaf_bulk_coeff_14mom_c1_tb_;
            delete deltaf_bulk_coeff_14mom_c2_tb_;
        }
    }

    if (bINCLUDE_DIFFUSION_DELTAF) {
        for (int i = 0; i < deltaf_qmu_coeff_table_length_T; i++) {
            delete [] deltaf_qmu_coeff_tb[i];
        }
        delete [] deltaf_qmu_coeff_tb;
    }

    gsl_rng_free(gsl_random_r);

    // clean arrays for special functions
    for (int i = 0; i < sf_tb_length; i++) {
        delete [] sf_bessel_Kn[i];
        if (bINCLUDE_DIFFUSION_DELTAF) {
            delete [] sf_expint_En[i];
        }
    }
    delete [] sf_bessel_Kn;
    if (bINCLUDE_DIFFUSION_DELTAF) {
        delete [] sf_expint_En;
    }

    for (unsigned int i = 0; i < Hadron_list->size(); i++) {
        delete (*Hadron_list)[i];
    }
    delete Hadron_list;
}
//***************************************************************************


//***************************************************************************
inline long FSSW::determine_number_to_sample(
    double dN_dy_in, int model, double para1) {
// From a non-integer averaged particles number dN, return an actual interger
// particle number that can be used in sampling.
    if (dN_dy_in < 0) {
        cout << "FSSW::"
             << "determine_number_to_sample error: "
             << "dN_dy should be positive but receives " << dN_dy_in << endl;
        exit(-1);
    }
    double dN_dy = dN_dy_in;
    long number_to_sample;
    long dN_dy_int = long(dN_dy); // integer part
    double dN_dy_fraction = dN_dy - dN_dy_int; // fractional part
    double p,k; // parameters in NBD

    // determine actual number of particles
    switch (model) // explained in parameters.dat
    {
        case 1: // with possibly 1 more particle
            number_to_sample = dN_dy_int;
            // lucky! 1 more particle...
            if (ran_gen_ptr->rand_uniform() < dN_dy_fraction)
                number_to_sample++; 
            break;
        case 10: // use NBD
            k = para1*dN_dy_fraction;
            p = 1.0/(1.0+para1);
            if (k<1e-15)
                number_to_sample = dN_dy_int;
            else 
                number_to_sample = (
                    dN_dy_int + gsl_ran_negative_binomial(gsl_random_r, p, k));
            break;
        case 20:
            k = para1*dN_dy;
            p = 1.0/(1.0+para1);
            if (k<1e-15) 
                number_to_sample = dN_dy_int;
            else 
                number_to_sample = (
                                gsl_ran_negative_binomial(gsl_random_r, p, k));
            break;
        case 30:  // use Poisson distribution
            if (dN_dy < 1e-15)
                number_to_sample = 0;
            else
                number_to_sample = gsl_ran_poisson(gsl_random_r, dN_dy);
            break;
        default:
            cout << "FSSW::"
                 << "determine_number_to_sample error: "
                 << "the model specified (" << model << ") "
                 << "to determine the number of particles is not found" 
                 << endl;
            exit(-1);
    }

    return number_to_sample;
}
//***************************************************************************


//***************************************************************************
bool FSSW::particles_are_the_same(int idx1, int idx2) {
    if (particles[idx1].sign != particles[idx2].sign)
        return false;
    if (particles[idx1].gspin != particles[idx2].gspin)
        return false;
    if (particles[idx1].baryon != particles[idx2].baryon)
        return false;
    if (particles[idx1].strange != particles[idx2].strange)
        return false;
    if (particles[idx1].charge != particles[idx2].charge)
        return false;
    double tolerance = paraRdr->getVal("grouping_tolerance");
    if (std::abs((particles[idx1].mass-particles[idx2].mass)
            /(particles[idx2].mass+1e-30)) > tolerance)
        return false;
    if (flag_PCE_ == 1) {
        for (long l = 0; l < FO_length; l++) {
            double chem1 = FOsurf_ptr[l].particle_mu_PCE[idx1];
            double chem2 = FOsurf_ptr[l].particle_mu_PCE[idx2];
            if (std::abs((chem1-chem2)/(chem2+1e-30)) > tolerance) {
                return false;
            }
        }
    }
    return true;
}



//***************************************************************************
void FSSW::shell() {
    sample_using_dN_dxtdy_4all_particles_conventional();
    if (!correlated_sampling_) {
        // (correlated sampling keeps the primaries as it samples them)
        for (size_t i = 0; i < primary_list_.size(); i++) {
            primary_list_[i] = *(*Hadron_list)[i];
        }
    }
    if (decays_on() && !correlated_sampling_) {
        // (correlated sampling decays each primary as it is sampled)
        perform_resonance_feed_down(Hadron_list);
    }
    if (flag_spectators_)
        addSpectatorsToHadronList();
    if (decays_on() && afterburner_type_ == AfterburnerType::SMASH) {
        // the SMASH list's closed channels (particle_decay::smash_list_)
        // and the safety nets of the float masses (particle_decay.h): one
        // summary instead of a message per hadron
        const long n_round = decayer_ptr_->get_n_float_rejected()
                             + decayer_ptr_->get_n_no_room()
                             + decayer_ptr_->get_n_at_rest();
        const bool bad = (decayer_ptr_->get_n_undecayed() > 0
                          || decayer_ptr_->get_n_decay_failed() > 0);
        if (echoLevel_ > 0 || bad || n_round > 0) {
            messager_ << "SMASH-list decays: " << decayer_ptr_->get_n_closed_at_pole()
                      << " channels closed at the pole masses opened with "
                      << "Breit-Wigner daughter masses, "
                      << decayer_ptr_->get_n_redrawn() << " re-drawn, "
                      << decayer_ptr_->get_n_undecayed()
                      << " mothers left undecayed (no channel open, or none with room)";
            if (n_round > 0 || decayer_ptr_->get_n_decay_failed() > 0) {
                messager_ << "; float masses: "
                          << decayer_ptr_->get_n_float_rejected()
                          << " daughter-mass draws done again, "
                          << decayer_ptr_->get_n_no_room()
                          << " channels without room re-drawn, "
                          << decayer_ptr_->get_n_at_rest()
                          << " decays at rest (rounding), "
                          << decayer_ptr_->get_n_decay_failed()
                          << " decays without room";
            }
            messager_ << "; mothers kept: "
                      << decayer_ptr_->get_n_undecayed()
                                         + decayer_ptr_->get_n_decay_failed();
            messager_.flush(bad ? "warning" : "info");
        }
    }

    //computeAvgTotalEnergyMomentum();

    if (bUSE_OSCAR_FORMAT) {
        if (bUSE_OSCAR2013 == 1) {
            combine_samples_to_OSCAR2013();
        } else {
            combine_samples_to_OSCAR();
        }
    } else if (bUSE_GZIP_FORMAT) {
        combine_samples_to_gzip_file();
    } else if (bUSE_BINARY_FORMAT) {
        combine_samples_to_binary_file();
    }
}


//***************************************************************************
void FSSW::combine_samples_to_OSCAR() {
    Stopwatch sw;
    sw.tic();
    messager_.info(" -- Now combine sample files to OSCAR file...");

    char line_buffer[500];

    // open file for output
    remove(OSCAR_output_filename_.c_str());
    ofstream oscar(OSCAR_output_filename_.c_str());

    // write header first
    ifstream header(OSCAR_header_filename_.c_str());
    if (!header.is_open()) {
        cout << endl 
            << "combine_samples_to_OSCAR error: OSCAR header file " 
            << OSCAR_header_filename_.c_str() << " not found." << endl;
        exit(-1);
    }
    while (true) {
        header.getline(line_buffer, 500);
        if (!header.eof()) {
            oscar << line_buffer << endl;
        } else {
            break;
        }
    }
    header.close();

    if (flag_store_samples_in_memory == 0) {
        // open control and sample files
        vector<ifstream*> controls(number_of_chosen_particles);
        vector<ifstream*> samples(number_of_chosen_particles);
        for (int m = 0; m < number_of_chosen_particles; m++) {
            int monval = particles[chosen_particles_sampling_table[m]].monval;
            // control files first
            std::stringstream samples_control_filename;
            samples_control_filename << path_ << "/samples_control_"
                                     << monval << ".dat";
            controls[m] = new ifstream ;
            controls[m]->open(samples_control_filename.str().c_str());
            if (!controls[m]->is_open()) {
                cout << endl
                     << "combine_samples_to_OSCAR error: control file "
                     << samples_control_filename.str() << " not found."
                     << endl;
                exit(-1);
            }
            std::stringstream samples_filename;
            samples_filename << path_ << "/samples_" << monval << ".dat";
            samples[m] = new ifstream ;
            samples[m]->open(samples_filename.str().c_str());
            if (!samples[m]->is_open()) {
                cout << endl
                     << "combine_samples_to_OSCAR error: sample file "
                     << samples_filename.str() << " not found." << endl;
                exit(-1);
            }
        }

        // big loop for generating OSCAR
        if (AMOUNT_OF_OUTPUT > 7) print_progressbar(-1);
        for (long sample_idx=1; sample_idx<=number_of_repeated_sampling; 
             sample_idx++) {
            // read-in number of particles for each species
            int number_of_particles[number_of_chosen_particles];
            long total_number_of_particles = 0;
            for (int m=0; m<number_of_chosen_particles; m++) {
                (*controls[m]) >> number_of_particles[m];
                total_number_of_particles += number_of_particles[m];
            }
            // sub-header for each event
            oscar << setw(10) << sample_idx << "  "
                  << setw(10) << total_number_of_particles << "  "
                  << setw(8) << 0.0 << "  " << setw(8) << 0.0 << endl;

            // now copy each line from samples file to OSCAR file
            long ipart = 1;
            for (int m = 0; m < number_of_chosen_particles; m++) {
                int monval = (
                        particles[chosen_particles_sampling_table[m]].monval);
                for (long ii = 1; ii <= number_of_particles[m]; ii++) {
                    oscar << setw(10) << ipart << "  "
                          << setw(10) << monval << "  ";
                    samples[m]->getline(line_buffer, 500);
                    oscar << line_buffer << endl;
                    ipart ++;
                }
            }
            if (AMOUNT_OF_OUTPUT > 7) {
                print_progressbar(static_cast<double>(
                            sample_idx/number_of_repeated_sampling));
            }
        }
    } else {
        for (unsigned int iev = 0; iev < Hadron_list->size(); iev++) {
            int total_number_of_particles = (*Hadron_list)[iev]->size();
            if (total_number_of_particles > 0) {
                // sub-header for each event
                oscar << setw(10) << iev << "  "
                      << setw(10) << total_number_of_particles << "  "
                      << setw(8) << 0.0 << "  " << setw(8) << 0.0 << endl;
                for (int ipart = 0; ipart < total_number_of_particles;
                     ipart++) {
                    oscar << setw(10) << ipart + 1 << "  "
                          << setw(10) << (*(*Hadron_list)[iev])[ipart].pid
                          << "  ";
                    snprintf(line_buffer, 500,
                             "%24.16e  %24.16e  %24.16e  %24.16e  %24.16e  %24.16e  %24.16e  %24.16e  %24.16e",
                             (*(*Hadron_list)[iev])[ipart].px,
                             (*(*Hadron_list)[iev])[ipart].py,
                             (*(*Hadron_list)[iev])[ipart].pz,
                             (*(*Hadron_list)[iev])[ipart].E,
                             (*(*Hadron_list)[iev])[ipart].mass,
                             (*(*Hadron_list)[iev])[ipart].x,
                             (*(*Hadron_list)[iev])[ipart].y,
                             (*(*Hadron_list)[iev])[ipart].z,
                             (*(*Hadron_list)[iev])[ipart].t);
                    oscar << line_buffer << endl;
                }
            }
        }
    }

    sw.toc();
    cout << endl
         << " -- combine_samples_to_OSCAR samples finishes " 
         << sw.takeTime() << " seconds."
         << endl;
}


void FSSW::combine_samples_to_OSCAR2013() {
    Stopwatch sw;
    sw.tic();
    messager_.info(" -- Now combine sample files to OSCAR 2013 file...");

    char line_buffer[500];

    // open file for output
    remove(OSCAR_output_filename_.c_str());
    ofstream oscar(OSCAR_output_filename_.c_str());

    // write header first
    oscar << "#!OSCAR2013 particle_lists t x y z mass p0 px py pz pdg ID charge"
          << endl;
    oscar << "# Units: fm fm fm fm GeV GeV GeV GeV GeV none none e" << endl;

    particle_info *particle_info_local = &particles[0];
    for (unsigned int iev = 0; iev < Hadron_list->size(); iev++) {
        int total_number_of_particles = (*Hadron_list)[iev]->size();
        if (total_number_of_particles > 0) {
            oscar << "# event " << iev + 1 << " out "
                  << total_number_of_particles << endl;
            for (int ipart = 0; ipart < total_number_of_particles;
                 ipart++) {
                int pid_local = (*(*Hadron_list)[iev])[ipart].pid;
                if (particle_info_local->monval != pid_local) {
                    for (unsigned int ii = 0; ii < particles.size(); ii++) {
                        if (particles[ii].monval == pid_local) {
                            particle_info_local = &particles[ii];
                            break;
                        }
                    }
                }
                snprintf(line_buffer, 500,
                         "%24.16e  %24.16e  %24.16e  %24.16e  %24.16e  %24.16e  %24.16e  %24.16e  %24.16e  %d  %d  %d",
                         (*(*Hadron_list)[iev])[ipart].t,
                         (*(*Hadron_list)[iev])[ipart].x,
                         (*(*Hadron_list)[iev])[ipart].y,
                         (*(*Hadron_list)[iev])[ipart].z,
                         (*(*Hadron_list)[iev])[ipart].mass,
                         (*(*Hadron_list)[iev])[ipart].E,
                         (*(*Hadron_list)[iev])[ipart].px,
                         (*(*Hadron_list)[iev])[ipart].py,
                         (*(*Hadron_list)[iev])[ipart].pz,
                         (*(*Hadron_list)[iev])[ipart].pid,
                         ipart + 1,
                         particle_info_local->charge
                         );
                oscar << line_buffer << endl;
            }
            oscar << "# event " << iev + 1 << " end 0 impact 0.000" << endl;
        }
    }

    sw.toc();
    cout << endl
         << " -- combine_samples_to_OSCAR2013 samples finishes " 
         << sw.takeTime() << " seconds."
         << endl;
}


void FSSW::combine_samples_to_gzip_file() {
    Stopwatch sw;
    sw.tic();
    messager_.info(" -- Now combine sample files to a gzip file...");

    // open file for output
    std::string gzip_output_filename = "particle_samples.gz";
    remove(gzip_output_filename.c_str());
    gzFile fp_gz = gzopen(gzip_output_filename.c_str(), "wb");

    for (auto const &ev_i: (*Hadron_list)) {
        int total_number_of_particles = ev_i->size();
        gzprintf(fp_gz, "%d \n", total_number_of_particles);
        for (auto &part_i: (*ev_i)) {
            gzprintf(fp_gz, "%d ", part_i.pid);
            gzprintf(fp_gz,
                     "%.7e %.7e %.7e %.7e %.7e %.7e %.7e %.7e %.7e\n",
                     part_i.mass,
                     part_i.t, part_i.x, part_i.y, part_i.z,
                     part_i.E, part_i.px, part_i.py, part_i.pz);
        }
    }
    gzclose(fp_gz);

    sw.toc();
    cout << endl
         << " -- combine_samples_to_gzip_file finishes "
         << sw.takeTime() << " seconds."
         << endl;
}


void FSSW::combine_samples_to_binary_file() {
    Stopwatch sw;
    sw.tic();
    messager_.info(" -- Now combine sample files to a binary file...");

    // open file for output
    std::string binary_output_filename = "particle_samples.bin";
    remove(binary_output_filename.c_str());
    FILE *outbin = NULL;
    outbin = fopen(binary_output_filename.c_str(), "wb");
    for (auto const &ev_i: (*Hadron_list)) {
        int total_number_of_particles = ev_i->size();
        fwrite(&total_number_of_particles, sizeof(int), 1, outbin);
        for (auto &part_i: (*ev_i)) {
            fwrite(&part_i.pid, sizeof(int), 1, outbin);
            float array[] = {
                static_cast<float>(part_i.mass),
                static_cast<float>(part_i.t), static_cast<float>(part_i.x),
                static_cast<float>(part_i.y), static_cast<float>(part_i.z),
                static_cast<float>(part_i.E), static_cast<float>(part_i.px),
                static_cast<float>(part_i.py), static_cast<float>(part_i.pz),
            };
            fwrite(array, sizeof(float), 9, outbin);
        }
    }
    fclose(outbin);

    sw.toc();
    cout << endl
         << " -- combine_samples_to_binary_file finishes "
         << sw.takeTime() << " seconds."
         << endl;
}


//***************************************************************************
void FSSW::getCellVisCoefficients(const FO_surf_LRF *surf,
                                  std::vector<double> &visCoefficients) {
// The delta f coefficients of one cell. They depend on the cell's (e, n_B)
// or (T, mu_B) only, not on the particle species.
    if (iEoS_MUSIC_ == 20) {
        //eos_4d_.getDeltafCoeffs(surf->Edec, surf->Bn, surf->Qn, surf->Sn,
        //                        visCoefficients);
        visCoefficients = surf->visCoeffs;
    } else {
        if (NEoS_deltaf_kind_ == 1) {
            getCENEOSBQSCoefficients(surf->Edec, std::abs(surf->Bn),
                                     visCoefficients);
        } else if (NEoS_deltaf_kind_ == 0) {
            get22momNEOSBQSCoefficients(surf->Edec, std::abs(surf->Bn),
                                        visCoefficients);
        }
    }

    if (bINCLUDE_BULK_DELTAF) {
        if (bulk_deltaf_kind_ == 11) {
            // OSU 14-moment
            getbulkvisCoefficients(surf->Tdec, surf->muB, visCoefficients);
        } else if (bulk_deltaf_kind_ != 21 && bulk_deltaf_kind_ != 20) {
            // bulk delta f at mu_B = 0
            getbulkvisCoefficients(surf->Tdec, visCoefficients);
        }
    }
}


void FSSW::prepare_cell_visCoefficients() {
// Compute the delta f coefficients of all cells once, instead of once per
// cell and species in the yield loop and once per hadron in the sampling.
    cellVisCoeffsReady_ = false;
    cellVisCoeffs_.assign(FO_length*kMaxVisCoeffs_, 0.);
    cellVisCoeffsSize_.assign(FO_length, 0);
    bool fits = true;
    #pragma omp parallel
    {
    std::vector<double> visCoefficients;
    #pragma omp for schedule(static)
    for (long l = 0; l < FO_length; l++) {
        getCellVisCoefficients(&FOsurf_ptr[cell_at(l)], visCoefficients);
        const int n = static_cast<int>(visCoefficients.size());
        if (n > kMaxVisCoeffs_) {
            #pragma omp atomic write
            fits = false;
            continue;
        }
        for (int i = 0; i < n; i++) {
            cellVisCoeffs_[l*kMaxVisCoeffs_ + i] = visCoefficients[i];
        }
        cellVisCoeffsSize_[l] = static_cast<unsigned char>(n);
    }
    }   // omp parallel
    if (fits) {
        cellVisCoeffsReady_ = true;
    } else {
        // more coefficients than the cache holds: compute them per cell
        release_cell_visCoefficients();
    }
}


void FSSW::release_cell_visCoefficients() {
    cellVisCoeffsReady_ = false;
    std::vector<double>().swap(cellVisCoeffs_);
    std::vector<unsigned char>().swap(cellVisCoeffsSize_);
}


void FSSW::prepare_cell_yield_inputs() {
// Pack what the yield loop reads of every cell into arrays of their own.
// The loop streams every cell once per block of species and is bound by
// memory traffic: FO_surf_LRF is 168 bytes per cell, the loop reads 24.
    cell_dsigma_u_.resize(FO_length);
    cell_T_.resize(FO_length);
    cell_muB_.resize(FO_length);
    cell_muS_.resize(FO_length);
    cell_muQ_.resize(FO_length);
    cell_bulkPi_.resize(FO_length);
    if (bINCLUDE_DIFFUSION_DELTAF) {
        cell_dsigma_q_.resize(FO_length);
        cell_qmu_coeff_.resize(FO_length);
        cell_prefactor_qmu_.resize(FO_length);
    }
    #pragma omp parallel for schedule(static)
    for (long l = 0; l < FO_length; l++) {
        const FO_surf_LRF &surf = FOsurf_ptr[cell_at(l)];
        cell_dsigma_u_[l] = surf.da_mu_LRF[0];
        cell_T_[l]        = surf.Tdec;
        cell_muB_[l]      = surf.muB;
        cell_muS_[l]      = surf.muS;
        cell_muQ_[l]      = surf.muQ;
        cell_bulkPi_[l]   = surf.bulkPi;
        if (bINCLUDE_DIFFUSION_DELTAF) {
            // the expressions the yield loop evaluated per cell
            cell_dsigma_q_[l] = (  surf.qmuLRF_x*surf.da_mu_LRF[1]
                                 + surf.qmuLRF_y*surf.da_mu_LRF[2]
                                 + surf.qmuLRF_z*surf.da_mu_LRF[3]);
            const double temp = surf.Tdec;
            const double mu_B = surf.muB;
            cell_qmu_coeff_[l] = get_deltaf_qmu_coeff(temp, mu_B);
            double rho_B = surf.Bn;
            double Edec = surf.Edec;
            double Pdec = surf.Pdec;
            cell_prefactor_qmu_[l] = rho_B/(Edec + Pdec);  // 1/GeV
        }
    }
    cellYieldInputsReady_ = true;

    // the cells' distinct states, bit for bit: (T, mu_B, mu_S, mu_Q) and,
    // when they are cached, the delta f coefficients (a cell's yield depends
    // on nothing else but dsigma.u and Pi); numbered in the order of their
    // first cell (per-species chemical potentials, PCE: not then)
    cellStatesReady_ = false;
    cell_state_.clear();
    state_T_.clear();
    state_muB_.clear();
    state_muS_.clear();
    state_muQ_.clear();
    state_first_cell_.clear();
    if (flag_PCE_ != 1 && FO_length > 0
            && FO_length < static_cast<long>(UINT32_MAX)) {
        struct Key {
            uint32_t w[4 + 2*kMaxVisCoeffs_];
            bool operator==(const Key &o) const {
                return std::memcmp(w, o.w, sizeof w) == 0;
            }
        };
        struct KeyHash {
            size_t operator()(const Key &k) const {
                uint64_t h = 1469598103934665603ULL;
                for (uint32_t x : k.w) {
                    h = (h ^ x)*1099511628211ULL;
                }
                return static_cast<size_t>(h);
            }
        };
        const auto key_of = [this](const long l) {
            Key k;
            std::memcpy(&k.w[0], &cell_T_[l], 4);
            std::memcpy(&k.w[1], &cell_muB_[l], 4);
            std::memcpy(&k.w[2], &cell_muS_[l], 4);
            std::memcpy(&k.w[3], &cell_muQ_[l], 4);
            if (cellVisCoeffsReady_) {
                std::memcpy(&k.w[4], &cellVisCoeffs_[l*kMaxVisCoeffs_],
                            kMaxVisCoeffs_*sizeof(double));
            } else {
                std::memset(&k.w[4], 0, kMaxVisCoeffs_*sizeof(double));
            }
            return k;
        };
        // every thread numbers the states of a run of consecutive cells in
        // the order of their first cell there; the runs' numberings are
        // then joined in the runs' order, which numbers the states in the
        // order of their first cell in the surface, as one thread would
        cell_state_.resize(FO_length);
#ifdef _OPENMP
        const int n_runs_max = prepare_serial_wanted() ? 1
                                                       : omp_get_max_threads();
#else
        const int n_runs_max = 1;
#endif
        std::vector<std::vector<Key>> run_keys(n_runs_max);
        std::vector<std::vector<long>> run_first(n_runs_max);
        std::vector<long> run_cell_0(n_runs_max + 1, FO_length);
        int n_runs = 1;
        #pragma omp parallel num_threads(n_runs_max)
        {
#ifdef _OPENMP
            const int n_team = omp_get_num_threads();
            const int r = omp_get_thread_num();
#else
            const int n_team = 1;
            const int r = 0;
#endif
            #pragma omp single
            n_runs = n_team;
            const long cell_0 = FO_length*r/n_team;
            const long cell_1 = FO_length*(r + 1)/n_team;
            run_cell_0[r] = cell_0;
            std::unordered_map<Key, uint32_t, KeyHash> index;
            for (long l = cell_0; l < cell_1; l++) {
                const Key k = key_of(l);
                auto it = index.find(k);
                if (it == index.end()) {
                    const uint32_t u =
                        static_cast<uint32_t>(run_keys[r].size());
                    it = index.emplace(k, u).first;
                    run_keys[r].push_back(k);
                    run_first[r].push_back(l);
                }
                cell_state_[l] = it->second;
            }
        }
        std::vector<std::vector<uint32_t>> run_state(n_runs);
        {
            std::unordered_map<Key, uint32_t, KeyHash> index;
            for (int r = 0; r < n_runs; r++) {
                run_state[r].resize(run_keys[r].size());
                for (size_t i = 0; i < run_keys[r].size(); i++) {
                    auto it = index.find(run_keys[r][i]);
                    if (it == index.end()) {
                        const uint32_t u =
                            static_cast<uint32_t>(state_T_.size());
                        it = index.emplace(run_keys[r][i], u).first;
                        const long l = run_first[r][i];
                        state_first_cell_.push_back(l);
                        state_T_.push_back(cell_T_[l]);
                        state_muB_.push_back(cell_muB_[l]);
                        state_muS_.push_back(cell_muS_[l]);
                        state_muQ_.push_back(cell_muQ_[l]);
                    }
                    run_state[r][i] = it->second;
                }
            }
        }
        if (n_runs > 1) {
            run_cell_0[n_runs] = FO_length;
            #pragma omp parallel for schedule(static, 1) num_threads(n_runs)
            for (int r = 0; r < n_runs; r++) {
                const uint32_t *global = run_state[r].data();
                for (long l = run_cell_0[r]; l < run_cell_0[r + 1]; l++) {
                    cell_state_[l] = global[cell_state_[l]];
                }
            }
        }
        cellStatesReady_ = true;
    }
}


void FSSW::release_cell_yield_inputs() {
    cellYieldInputsReady_ = false;
    cellStatesReady_ = false;
    std::vector<uint32_t>().swap(cell_state_);
    std::vector<float>().swap(state_T_);
    std::vector<float>().swap(state_muB_);
    std::vector<float>().swap(state_muS_);
    std::vector<float>().swap(state_muQ_);
    std::vector<long>().swap(state_first_cell_);
    std::vector<std::array<double, 6>>().swap(state_results_);
    std::vector<double>().swap(state_r0_);
    std::vector<double>().swap(state_bracket_);
    std::vector<double>().swap(state_v0_);
    std::vector<std::vector<double>>().swap(species_cdf_);
    std::vector<double>().swap(species_cdf_sum_);
    stateTermsReady_ = false;
    std::vector<float>().swap(cell_dsigma_u_);
    std::vector<float>().swap(cell_T_);
    std::vector<float>().swap(cell_muB_);
    std::vector<float>().swap(cell_muS_);
    std::vector<float>().swap(cell_muQ_);
    std::vector<float>().swap(cell_bulkPi_);
    std::vector<double>().swap(cell_dsigma_q_);
    std::vector<double>().swap(cell_qmu_coeff_);
    std::vector<double>().swap(cell_prefactor_qmu_);
    std::vector<double>().swap(dN_block_);
    std::vector<double>().swap(invCDF_storage_);
}


//***************************************************************************
void FSSW::calculate_dN_dxtdy_for_one_particle_species(
                                                const int real_particle_idx) {
/*
   The p_integral_table is a table stores results for the integral
     int( p^2 / ( exp(sqrt(p^2+m^2)-mu) + 1), p=0..inf)
   and m_integral_table is a table stores results for the integral
     int( p^2 / ( exp(sqrt(p^2+m^2)-mu) - 1), p=0..inf)
   for different m and mu values.
   The m values changes with row indices and it starts with
   integral_table_m0 with step integral_table_dm.
   The m-mu values changes with column indices and it starts with
   integral_table_m_minus_mu0 with step integral_table_dm_minus_mu.
   Note that here m and mu represent in fact m/T and mu/T so they are
   unitless.
*/
    const std::vector<int> species_idx(1, real_particle_idx);
    calculate_dN_dxtdy_for_species_block(
                    species_idx, dN_dxtdy_for_one_particle_species.data());
}


void FSSW::fill_state_results(const std::vector<int> &species_idx) {
// calculate_dN_analytic depends on the cell only through (T, mu_B, mu_S,
// mu_Q): evaluate it once per (state, species of the block) with the
// arguments the cell loop would pass; the same function of the same
// arguments, so the same results
    const int n_species = static_cast<int>(species_idx.size());
    const long n_states = static_cast<long>(state_T_.size());
    state_results_.resize(static_cast<size_t>(n_states)*n_species);
    #pragma omp parallel for schedule(dynamic, 64)
    for (long u = 0; u < n_states; u++) {
        const float muB = state_muB_[u];
        const float muS = state_muS_[u];
        const float muQ = state_muQ_[u];
        const double temp = state_T_[u];
        for (int s = 0; s < n_species; s++) {
            const particle_info *particle = &particles[species_idx[s]];
            const int baryon  = particle->baryon;
            const int strange = particle->strange;
            const int charge  = particle->charge;
            double mu = baryon*muB + strange*muS + charge*muQ;
            std::array<double, 6> &res =
                state_results_[static_cast<size_t>(u)*n_species + s];
            res.fill(0.0);
            calculate_dN_analytic(particle, mu, temp, res);
        }
    }
}


bool FSSW::prepare_state_terms(const std::vector<int> &species_idx) {
// The terms of every (state, species of the block) that the yield combines
// with a cell's dsigma.u and Pi (yield_by_state), from fill_state_results'
// table. false: the yield needs more than the state (no states, delta f
// coefficients not cached, diffusion delta f, PCE); the caller then uses the
// general loop.
    stateTermsReady_ = false;
    if (!(cellYieldInputsReady_ && cellStatesReady_ && cellVisCoeffsReady_
          && !bINCLUDE_DIFFUSION_DELTAF && flag_PCE_ != 1)) {
        return false;
    }
    // (fill_state_results(species_idx) must have run for this block)
    const int n_species = static_cast<int>(species_idx.size());
    const long n_states = static_cast<long>(state_T_.size());
    const int kind = bulk_deltaf_kind_;
    const bool bulk = bINCLUDE_BULK_DELTAF;
    const double unit_factor = 1.0/pow(hbarC, 3);  // unit: convert to unitless
    term_n_species_ = n_species;
    term_up_.resize(n_species);
    for (int s = 0; s < n_species; s++) {
        const int degen = particles[species_idx[s]].gspin;
        const double prefactor = degen/(2.*M_PI*M_PI);
        term_up_[s] = unit_factor*prefactor;
    }
    state_r0_.resize(static_cast<size_t>(n_states)*n_species);
    state_bracket_.resize(static_cast<size_t>(n_states)*n_species);
    state_v0_.resize(n_states);
    #pragma omp parallel for schedule(static)
    for (long u = 0; u < n_states; u++) {
        const double *visCoefficients =
            &cellVisCoeffs_[state_first_cell_[u]*kMaxVisCoeffs_];
        state_v0_[u] = visCoefficients[0];
        for (int s = 0; s < n_species; s++) {
            const size_t k = static_cast<size_t>(u)*n_species + s;
            const std::array<double, 6> &results_ptr = state_results_[k];
            const particle_info *particle = &particles[species_idx[s]];
            const int baryon  = particle->baryon;
            const int strange = particle->strange;
            const int charge  = particle->charge;
            const double mass = particle->mass;
            state_r0_[k] = results_ptr[0];
            double bracket = 0.;
            if (bulk) {
                if (kind == 1 || kind == 21) {
                    bracket = (- visCoefficients[1]*results_ptr[1]
                               + results_ptr[2]);
                } else if (kind == 11) {
                    bracket = (  results_ptr[1]*mass*mass*visCoefficients[0]
                               + results_ptr[2]*baryon*visCoefficients[1]
                               + results_ptr[3]*visCoefficients[2]);
                } else if (kind == 20) {
                    bracket = (  results_ptr[1]*mass*mass*visCoefficients[2]
                               + results_ptr[2]*(  baryon*visCoefficients[3]
                                                 + strange*visCoefficients[4]
                                                 + charge*visCoefficients[5])
                               + results_ptr[3]*(  visCoefficients[1]
                                                 - visCoefficients[2]));
                }
            }
            state_bracket_[k] = bracket;
        }
    }
    term_bulk_ = bulk;
    term_bulk_as_is_ = (kind == 21 || kind == 20 || kind == 11 || kind == 0);
    term_kind_1_21_ = bulk && (kind == 1 || kind == 21);
    term_kind_11_20_ = bulk && (kind == 11 || kind == 20);
    term_reg_ = flagRegVisYield_;
    stateTermsReady_ = true;
    return true;
}


void FSSW::calculate_dN_dxtdy_for_species_block(
        const std::vector<int> &species_idx, double *__restrict__ dN_out,
        double *block_yield_out) {
// dN/(dxt dy) in every cell for a block of species, dN_out[s*FO_length + l],
// from one pass over the cells. Per (cell, species) the arithmetic is that
// of one species at a time; the cells' data is read once per block instead
// of once per species, and that traffic is what bounded this loop. (dN_out
// aliases nothing the loop reads, so the species of a cell can overlap.)
    Stopwatch sw;
    sw.tic();

    const bool cached_coeffs = cellVisCoeffsReady_;
    const bool packed_inputs = cellYieldInputsReady_;
    const int n_species = static_cast<int>(species_idx.size());

    // now loop over all freeze-out cells and particles
    const double unit_factor = 1.0/pow(hbarC, 3);  // unit: convert to unitless

    struct SpeciesConst {
        const particle_info *particle;
        int baryon, strange, charge;
        double mass, prefactor;
    };
    std::vector<SpeciesConst> species(n_species);
    for (int s = 0; s < n_species; s++) {
        const particle_info *particle = &particles[species_idx[s]];
        const int degen = particle->gspin;
        species[s].particle  = particle;
        species[s].baryon    = particle->baryon;
        species[s].strange   = particle->strange;
        species[s].charge    = particle->charge;
        species[s].mass      = particle->mass;
        species[s].prefactor = degen/(2.*M_PI*M_PI);
    }

    const bool by_state = packed_inputs && cellStatesReady_;
    if (by_state) {
        fill_state_results(species_idx);
    }

    // With the delta f coefficients in the states too, everything but
    // dsigma.u and Pi is a function of (state, species): its terms once per
    // (state, species) (prepare_state_terms), then per species a loop over
    // the cells without branches (yield_by_state).
    if (by_state && prepare_state_terms(species_idx)) {
        for (int s = 0; s < n_species; s++) {
            double *__restrict__ out = dN_out + static_cast<size_t>(s)*FO_length;
            #pragma omp parallel for schedule(static)
            for (long l = 0; l < FO_length; l++) {
                out[l] = yield_by_state(s, l);
            }
        }
        if (block_yield_out != nullptr) {
            const long n_blocks = static_cast<long>(block_word_.size());
            #pragma omp parallel for schedule(dynamic, 16)
            for (long ob = 0; ob < n_blocks; ob++) {
                for (int s = 0; s < n_species; s++) {
                    const double *dN_s = dN_out + static_cast<size_t>(s)*FO_length;
                    double block_yield = 0.;
                    for (long l = block_start_[ob]; l < block_start_[ob + 1]; l++) {
                        block_yield += dN_s[l];
                    }
                    block_yield_out[s*n_blocks + ob] = block_yield;
                }
            }
        }
        sw.toc();
        if (AMOUNT_OF_OUTPUT > 2) {
            cout << endl << " -- calculate_dN_dxtdy_for_species_block (by "
                 << "state) finished in " << sw.takeTime() << " seconds."
                 << endl;
        }
        return;
    }

    // Every cell writes only its own dN_dxtdy elements, so the cells can be
    // done in parallel with the same arithmetic per cell as the serial loop.
    #pragma omp parallel
    {
    std::vector<double> visCoeffs_local;

    // calculate_dN_analytic depends on (mu, T) only for a given species, and
    // an isothermal surface has long runs of cells with the same (mu, T):
    // reuse the last result when both are exactly the same (per species)
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> last_mu(n_species, nan);
    std::vector<double> last_temp(n_species, nan);
    std::vector<std::array<double, 6>> results(n_species);
    for (auto &r : results) r.fill(0.0);

    // loop over all the fluid cells; with block_yield_out (correlated
    // sampling, cells in block order) a block's cells on one thread, and the
    // block's yield of every species summed right after them, in the cells'
    // order, while they are in this core's cache
    const bool by_block = (block_yield_out != nullptr);
    const long n_blocks = static_cast<long>(block_word_.size());
    const long n_outer = by_block ? n_blocks : FO_length;
    // blocks: dynamic, as the cores of a machine may differ in speed
    const long chunk = by_block ? 16 : 4096;
    #pragma omp for schedule(dynamic, chunk)
    for (long ob = 0; ob < n_outer; ob++) {
    const long l_begin = by_block ? block_start_[ob] : ob;
    const long l_end = by_block ? block_start_[ob + 1] : ob + 1;
    for (long l = l_begin; l < l_end; l++) {
        const FO_surf_LRF* surf = &FOsurf_ptr[cell_at(l)];
        float Tdec, muB, muS, muQ, bulkPi_cell, dsigma_u_cell;
        if (packed_inputs) {
            Tdec          = cell_T_[l];
            muB           = cell_muB_[l];
            muS           = cell_muS_[l];
            muQ           = cell_muQ_[l];
            bulkPi_cell   = cell_bulkPi_[l];
            dsigma_u_cell = cell_dsigma_u_[l];
        } else {
            Tdec          = surf->Tdec;
            muB           = surf->muB;
            muS           = surf->muS;
            muQ           = surf->muQ;
            bulkPi_cell   = surf->bulkPi;
            dsigma_u_cell = surf->da_mu_LRF[0];
        }
        const double temp = Tdec;
        const double mu_B = muB;

        double dsigma_dot_u = dsigma_u_cell;

        // delta f coefficients
        const double *visCoefficients;
        if (cached_coeffs) {
            visCoefficients = &cellVisCoeffs_[l*kMaxVisCoeffs_];
        } else {
            getCellVisCoefficients(surf, visCoeffs_local);
            visCoefficients = visCoeffs_local.data();
        }

        // bulk delta f contribution
        double bulkPi = 0.0;
        if (bINCLUDE_BULK_DELTAF) {
            if (bulk_deltaf_kind_ == 21 || bulk_deltaf_kind_ == 20) {
                bulkPi = bulkPi_cell;    // GeV/fm^3
            } else if (bulk_deltaf_kind_ == 11) {
                bulkPi = bulkPi_cell;    // GeV/fm^3
            } else {
                if (bulk_deltaf_kind_ == 0) {
                    bulkPi = bulkPi_cell;        // unit in GeV/fm^3
                } else {
                    bulkPi = bulkPi_cell/hbarC;  // unit in fm^-4
                }
            }
        }

        // diffusion delta f
        double dsigma_dot_q = 0.0;
        double deltaf_qmu_coeff = 1.0;
        double prefactor_qmu = 0.0;
        if (bINCLUDE_DIFFUSION_DELTAF) {
            if (packed_inputs) {
                dsigma_dot_q = cell_dsigma_q_[l];
                deltaf_qmu_coeff = cell_qmu_coeff_[l];
                prefactor_qmu = cell_prefactor_qmu_[l];
            } else {
                dsigma_dot_q = (  surf->qmuLRF_x*surf->da_mu_LRF[1]
                                + surf->qmuLRF_y*surf->da_mu_LRF[2]
                                + surf->qmuLRF_z*surf->da_mu_LRF[3]);

                deltaf_qmu_coeff = get_deltaf_qmu_coeff(temp, mu_B);

                double rho_B = surf->Bn;
                double Edec = surf->Edec;
                double Pdec = surf->Pdec;
                prefactor_qmu = rho_B/(Edec + Pdec);  // 1/GeV
            }
        }

        for (int s = 0; s < n_species; s++) {
            const particle_info *particle = species[s].particle;
            const int baryon  = species[s].baryon;
            const int strange = species[s].strange;
            const int charge  = species[s].charge;
            const double mass = species[s].mass;
            const double prefactor = species[s].prefactor;
            const std::array<double, 6> *results_of_cell;
            if (by_state) {
                results_of_cell = &state_results_[
                    static_cast<size_t>(cell_state_[l])*n_species + s];
            } else {
                double mu = baryon*muB + strange*muS + charge*muQ;
                if (flag_PCE_ == 1) {
                    double mu_PCE = surf->particle_mu_PCE[species_idx[s]];
                    mu += mu_PCE;
                }

                // calculate dN / (dxt dy)
                if (!(mu == last_mu[s] && temp == last_temp[s])) {
                    calculate_dN_analytic(particle, mu, temp, results[s]);
                    last_mu[s] = mu;
                    last_temp[s] = temp;
                }
                results_of_cell = &results[s];
            }
            const std::array<double, 6> &results_ptr = *results_of_cell;

            // calculate dN / (dxt dy) for all particles
            double total_N = 0;

            double N_eq = unit_factor*prefactor*dsigma_dot_u*results_ptr[0];

            double deltaN_bulk = 0.0;
            if (bINCLUDE_BULK_DELTAF) {
                if (bulk_deltaf_kind_ == 1) {
                    deltaN_bulk = (unit_factor*prefactor*dsigma_dot_u
                                   *(- bulkPi*visCoefficients[0])
                                   *(- visCoefficients[1]*results_ptr[1]
                                     + results_ptr[2]));
                } else if (bulk_deltaf_kind_ == 11) {
                    deltaN_bulk = (
                        unit_factor*prefactor*dsigma_dot_u*bulkPi
                        *(  results_ptr[1]*mass*mass*visCoefficients[0]
                          + results_ptr[2]*baryon*visCoefficients[1]
                          + results_ptr[3]*visCoefficients[2]));
                } else if (bulk_deltaf_kind_ == 21) {
                    // WSU Chapman-Enskog for NEoS BQS
                    deltaN_bulk = (unit_factor*prefactor*dsigma_dot_u
                                   *(- bulkPi*visCoefficients[0])
                                   *(- visCoefficients[1]*results_ptr[1]
                                     + results_ptr[2]));
                } else if (bulk_deltaf_kind_ == 20) {
                    // WSU 22-mom for NEoS BQS
                    deltaN_bulk = (unit_factor*prefactor*dsigma_dot_u*bulkPi
                        *(  results_ptr[1]*mass*mass*visCoefficients[2]
                          + results_ptr[2]*(  baryon*visCoefficients[3]
                                            + strange*visCoefficients[4]
                                            + charge*visCoefficients[5])
                          + results_ptr[3]*(  visCoefficients[1]
                                            - visCoefficients[2]))
                    );
                }
            }

            double deltaN_qmu = 0.0;
            if (bINCLUDE_DIFFUSION_DELTAF) {
                deltaN_qmu = (unit_factor*prefactor
                              *dsigma_dot_q/deltaf_qmu_coeff
                              *(- prefactor_qmu*results_ptr[4]
                                - baryon*results_ptr[5]));
            }

            total_N = N_eq + deltaN_bulk + deltaN_qmu;
            if (flagRegVisYield_) {
                total_N = std::min(2.*N_eq, total_N);
            }

            dN_out[s*FO_length + l] = std::max(0., total_N);
        }
    }   // l: cells (of block ob)
    if (by_block) {
        for (int s = 0; s < n_species; s++) {
            const double *dN_s = dN_out + s*FO_length;
            double block_yield = 0.;
            for (long l = l_begin; l < l_end; l++) {
                block_yield += dN_s[l];
            }
            block_yield_out[s*n_blocks + ob] = block_yield;
        }
    }
    }   // ob
    }   // omp parallel

    sw.toc();
    if (AMOUNT_OF_OUTPUT > 2) {
        cout << endl
             << " -- calculate_dN_dxtdy_for_species_block finished in "
             << sw.takeTime() << " seconds." << endl;
    }
}


//***************************************************************************
void FSSW::calculate_dN_analytic(
        const particle_info* particle, double mu, double Temperature,
        std::array<double, 6> &results) {
/* calculate particle yield using analytic formula as a series sum of Bessel 
   functions. The particle yield emitted from a given fluid cell is 
   \dsigma_mu u^\mu times the return value from this function
*/
    double N_eq = 0.0;                  // equilibrium contribution
    double deltaN_bulk_term1 = 0.0;     // contribution from bulk delta f
    double deltaN_bulk_term2 = 0.0;     // contribution from bulk delta f
    double deltaN_bulk_term3 = 0.0;     // contribution from bulk delta f
    double deltaN_qmu_term1 = 0.0;      // contribution from baryon diffusion
    double deltaN_qmu_term2 = 0.0;      // contribution from baryon diffusion


    const int sign    = particle->sign;
    const double mass = particle->mass;
    const double beta = 1./Temperature;

    double lambda = exp(beta*mu);  // fugacity factor

    int truncate_order;
    if (mass < 0.7 && Temperature > 0.05) {
        truncate_order = 10.;
    } else {
        truncate_order = 1.;
    }
    // compute the sum in the series
    for (int n = 1; n <= truncate_order; n++) {
        double arg = n*mass*beta;  // argument inside bessel functions

        double theta = pow(-sign, n-1);
        double fugacity = pow(lambda, n);
        double K_2 = get_special_function_K2(arg);

        N_eq += theta/n*fugacity*K_2;
        if (std::isnan(N_eq)) {
            cout << "N_eq is nan"
                 << ", theta = " << theta << ", n = " << n
                 << ", T = " << Temperature << "GeV, mu = " << mu << " GeV"
                 << ", exp(mu/T) = " << lambda
                 << ", exp(n*mu/T) = " << fugacity
                 << ", n*m/T = " << arg
                 << ", K_2 = " << K_2 << endl;
            exit(1);
        }

        if (bINCLUDE_BULK_DELTAF) {
            double K_1 = get_special_function_K1(arg);
            if (bulk_deltaf_kind_ == 1 || bulk_deltaf_kind_ == 21) {
                // Chapman-Enskog
                deltaN_bulk_term1 += theta*fugacity*(mass*beta*K_1 + 3*K_2/n);
                deltaN_bulk_term2 += theta*fugacity*K_1;
            } else if (bulk_deltaf_kind_ == 11 || bulk_deltaf_kind_ == 20) {
                // 14-moment/22-moment
                double K_3 = get_special_function_K3(arg);
                deltaN_bulk_term1 += theta*fugacity*K_2;  // mass
                deltaN_bulk_term2 += theta*fugacity*(mass*beta*K_1 + 3*K_2/n);  // E
                deltaN_bulk_term3 += theta*fugacity*(mass*beta*K_2 + 3*K_3/n);  // E^2
            }
        }

        if (bINCLUDE_DIFFUSION_DELTAF) {
            deltaN_qmu_term1 += theta/n*fugacity*K_2;

            std::vector<double> sf_expint_En_ptr(
                                            sf_expint_truncate_order-1, 0.);
            get_special_function_En(arg, sf_expint_En_ptr);

            double mbeta = mass*beta;
            double I_1_n = 0.0;
            double I_1_1 = exp(-arg)/arg*(2./(arg*arg) + 2./arg - 1./2.);
            double I_1_2 = 3./8.*sf_expint_En_ptr[0];
            I_1_n = I_1_1 + I_1_2;

            double double_factorial = 1.;  // record (2k-5)!!
            double factorial = 2.;         // record k! start with 2!
            double factor_2_to_k_power = 4.;      // record 2^k start with 2^2
            for (int k = 3; k <= sf_expint_truncate_order; k++) {
                double_factorial *= (2*k - 5);
                factorial *= k;
                factor_2_to_k_power *= 2;

                double I_1_k = (
                    3.*double_factorial/factor_2_to_k_power/factorial
                    *sf_expint_En_ptr[k-2]);
                I_1_n += I_1_k;
            }
            I_1_n = -(mbeta*mbeta*mbeta)*I_1_n;
            deltaN_qmu_term2 += n*theta*fugacity*I_1_n;
        }
    }

    // equilibrium contribution
    double prefactor_Neq = mass*mass*Temperature;
    N_eq = prefactor_Neq*N_eq;

    // contribution from bulk viscosity
    if (bINCLUDE_BULK_DELTAF) {
        if (bulk_deltaf_kind_ == 1 || bulk_deltaf_kind_ == 21) {
            // Chapman-Enskog
            deltaN_bulk_term1 = mass*mass/beta*deltaN_bulk_term1;
            deltaN_bulk_term2 = mass*mass*mass/3.*deltaN_bulk_term2;
            deltaN_bulk_term3 = 0.0;
        } else if (bulk_deltaf_kind_ == 11 || bulk_deltaf_kind_ == 20) {
            // 14-moment/22-moment
            deltaN_bulk_term1 = mass*mass/beta*deltaN_bulk_term1;
            deltaN_bulk_term2 = mass*mass/(beta*beta)*deltaN_bulk_term2;
            deltaN_bulk_term3 = mass*mass*mass/(beta*beta)*deltaN_bulk_term3;
        }
    } else {
        deltaN_bulk_term1 = 0.0;
        deltaN_bulk_term2 = 0.0;
        deltaN_bulk_term3 = 0.0;
    }

    // contribution from baryon diffusion
    if (bINCLUDE_DIFFUSION_DELTAF) {
        deltaN_qmu_term1 = mass*mass/(beta*beta)*deltaN_qmu_term1;
        deltaN_qmu_term2 = 1./(3.*beta*beta*beta)*deltaN_qmu_term2;
    }

    // final results
    results[0] = N_eq;
    results[1] = deltaN_bulk_term1;
    results[2] = deltaN_bulk_term2;
    results[3] = deltaN_bulk_term3;
    results[4] = deltaN_qmu_term1;
    results[5] = deltaN_qmu_term2;
}


int FSSW::compute_number_of_sampling_needed(
                                            int number_of_particles_needed) {
    double dNdy_thermal_pion = 0.;
    calculate_dN_dxtdy_for_one_particle_species(1);  // 1 for thermal pion^+
    for (long l = 0; l < FO_length; l++) {
        dNdy_thermal_pion += dN_dxtdy_for_one_particle_species[l];
    }
    // particle_info *particle = &particles[1];
    // cout << "check  Name: " << particle->name
    //      << ", Monte-carlo index: " << particle->monval
    //      << ", dN/dy = " << dNdy_thermal_pion << endl;
    int nev_needed = static_cast<int>(number_of_particles_needed
                                      /(6.*dNdy_thermal_pion));
    if (hydro_mode == 2) {
        nev_needed *= 10;
    }
    nev_needed = std::max(1, std::min(maximumSamplingEvents_, nev_needed));
    return(nev_needed);
}


//***************************************************************************
void FSSW::sample_using_dN_dxtdy_4all_particles_conventional() {
/*
 Sample using the already calculated dN_dxtdy_4all array.
 Different model can be used in the sampling.
*/
    Stopwatch sw_total;
    sw_total.tic();
    if (echoLevel_ > 0) {
        messager_.info(
                " Function sample_using_dN_dxtdy_4all_particles started...");
    }

    if (correlated_sampling_) {
        // the blocks first: the cell arrays below are kept in block order
        prepare_cell_blocks();
        cell_order_ = block_order_.data();
    }
    prepare_cell_visCoefficients();
    prepare_cell_yield_inputs();
    if (correlated_sampling_) {
        prepare_workers();
    }

    // control variables
    int sampling_model    = paraRdr->getVal("dN_dy_sampling_model");

    int flag_sample_upto_desired_particle_number = paraRdr->getVal(
                                    "sample_upto_desired_particle_number");
    if (flag_sample_upto_desired_particle_number == 1) {
        long number_of_particles_needed = paraRdr->getVal(
                                                "number_of_particles_needed");
        number_of_repeated_sampling = compute_number_of_sampling_needed(
                                                number_of_particles_needed);
    }

    if (sampling_model > 100) {
        cout << "FSSW::"
             << "sample_using_dN_dxtdy_4all_particles error: sampling model " 
             << sampling_model << " is not supported." << endl;
        exit(-1);
    }

    if (flag_store_samples_in_memory == 1) {
        for (int isample = 0; isample < number_of_repeated_sampling;
                isample++) {
            Hadron_list->push_back(new vector<iSS_Hadron> );
        }
    }
    primary_list_.assign(std::min(keep_primaries_, number_of_repeated_sampling),
                         std::vector<iSS_Hadron>());

    // use "conventional" sampling
    if (echoLevel_ > 0) {
        messager_ << "Sampling using dN/dy with "
                  << "sample_using_dN_dxtdy_4all_particles function.";
        messager_.flush("info");
        messager_ << "number of repeated sampling = "
                  << number_of_repeated_sampling;
        messager_.flush("info");
    }

    // The species in blocks: one pass over the cells gives the yields of a
    // whole block, then its species are sampled one after the other, so the
    // random draws come in the same order as with one species at a time.
    std::vector<int> block_species, block_n;
    for (int n = 0; n < number_of_chosen_particles; n++) {
        int real_particle_idx = chosen_particles_sampling_table[n];
        const particle_info *particle = &particles[real_particle_idx];
        if (local_charge_conservation == 1 && particle->charge < 0) {
            if (echoLevel_ > 0) {
                messager_ << "local charge conservation is turn on~ "
                          << "Skip the negative charge particles.";
                messager_.flush("info");
            }
        } else {
            block_species.push_back(real_particle_idx);
            block_n.push_back(n);
        }
        const bool block_full = (
            static_cast<int>(block_species.size()) >= kSpeciesBlock_);
        if (block_species.empty()
            || (!block_full && n < number_of_chosen_particles - 1)) {
            continue;
        }

        // by state (yield_by_state): uncorrelated, the yields and the
        // inverse CDFs in one pass; correlated, the yields when they are
        // needed, never all of them stored. The same values either way.
        bool by_state = false;
        if (cellYieldInputsReady_ && cellStatesReady_) {
            fill_state_results(block_species);
            by_state = prepare_state_terms(block_species);
        }
        if (by_state && !correlated_sampling_) {
            sample_species_block_fused(block_species, block_n);
            block_species.clear();
            block_n.clear();
            continue;
        }
        if (by_state && correlated_sampling_) {
            const long n_blocks = static_cast<long>(block_word_.size());
            const int n_sp = static_cast<int>(block_species.size());
            block_yield_.resize(static_cast<size_t>(n_sp)*n_blocks);
            // every species' block yield, the species' sums interleaved cell
            // by cell (each in the cells' order: the same sums)
            // (a full block of eight: two species at a time in a vector,
            // BlockYields.h; checked below against yield_by_state)
            if (!block_yields_vectors(n_sp, n_blocks)) {
                #pragma omp parallel for schedule(dynamic, 16)
                for (long ob = 0; ob < n_blocks; ob++) {
                    switch (n_sp) {
                        case 8: block_yields_by_state<8>(ob, n_blocks); break;
                        case 7: block_yields_by_state<7>(ob, n_blocks); break;
                        case 6: block_yields_by_state<6>(ob, n_blocks); break;
                        case 5: block_yields_by_state<5>(ob, n_blocks); break;
                        case 4: block_yields_by_state<4>(ob, n_blocks); break;
                        case 3: block_yields_by_state<3>(ob, n_blocks); break;
                        case 2: block_yields_by_state<2>(ob, n_blocks); break;
                        default: block_yields_by_state<1>(ob, n_blocks); break;
                    }
                }
            }
            for (size_t sp = 0; sp < block_species.size(); sp++) {
                const int idx = block_species[sp];
                if (echoLevel_ > 0) {
                    messager_ << "Index: " << block_n[sp] << ", Name: "
                              << particles[idx].name
                              << ", Monte-carlo index: "
                              << particles[idx].monval;
                    messager_.flush("info");
                }
            }
            if (workers_.size() > 1) {
                sample_species_group_correlated(block_species, nullptr);
            } else {
                for (int sp = 0; sp < n_sp; sp++) {
                    sample_one_species_correlated(block_species[sp], nullptr,
                                                  &block_yield_[sp*n_blocks],
                                                  sp);
                }
            }
            block_species.clear();
            block_n.clear();
            continue;
        }

        dN_block_.resize(block_species.size()*FO_length);
        if (correlated_sampling_) {
            block_yield_.resize(block_species.size()*block_word_.size());
            calculate_dN_dxtdy_for_species_block(block_species,
                                                 dN_block_.data(),
                                                 block_yield_.data());
        } else {
            calculate_dN_dxtdy_for_species_block(block_species,
                                                 dN_block_.data());
        }

        if (correlated_sampling_ && workers_.size() > 1) {
            if (echoLevel_ > 0) {
                for (size_t s = 0; s < block_species.size(); s++) {
                    messager_ << "Index: " << block_n[s] << ", Name: "
                              << particles[block_species[s]].name
                              << ", Monte-carlo index: "
                              << particles[block_species[s]].monval;
                    messager_.flush("info");
                }
            }
            sample_species_group_correlated(block_species, dN_block_.data());
            block_species.clear();
            block_n.clear();
            continue;
        }
        for (size_t s = 0; s < block_species.size(); s++) {
            const int idx = block_species[s];
            if (echoLevel_ > 0) {
                messager_ << "Index: " << block_n[s] << ", Name: "
                          << particles[idx].name
                          << ", Monte-carlo index: " << particles[idx].monval;
                messager_.flush("info");
            }
            const double *dN_cell = &dN_block_[s*FO_length];
            if (correlated_sampling_) {
                sample_one_species_correlated(
                    idx, dN_cell, &block_yield_[s*block_word_.size()]);
            } else {
                sample_one_species_conventional(idx, dN_cell);
            }
        }
        block_species.clear();
        block_n.clear();
    }   // n; particle loop
    release_cell_visCoefficients();
    release_cell_yield_inputs();
    cell_order_ = nullptr;
    release_cell_blocks();
    release_workers();

    sw_total.toc();
    if (echoLevel_ > 0) {
        cout << endl 
             << "sample_using_dN_dxtdy_4all_particles finished in " 
             << sw_total.takeTime() << " seconds." << endl;
    }
}


namespace {

// ISS_BLOCK_YIELDS=loop: the block yields from the loop over yield_by_state
bool block_yields_vectors_wanted() {
    static const bool wanted = [] {
        const char *e = std::getenv("ISS_BLOCK_YIELDS");
        return !(e != nullptr && std::strcmp(e, "loop") == 0);
    }();
    return wanted;
}

std::atomic<bool> block_yields_vectors_differ(false);

}  // namespace


bool FSSW::block_yields_vectors(const int n_sp, const long n_blocks) {
// block_yield_ of a block of eight species from iSS_block_yields. Up to 16
// cell blocks spread over the surface are computed again with
// yield_by_state: on any difference (a compiler that fused a multiply and an
// add after all) the vector form is off for the rest of the process and the
// caller's loop takes over. false: the caller's loop is to run.
    if (n_sp != 8 || !stateTermsReady_ || n_blocks < 1
            || !iSS_block_yields::available()
            || !block_yields_vectors_wanted()
            || block_yields_vectors_differ.load(std::memory_order_relaxed)) {
        return false;
    }
    iSS_block_yields::Terms t;
    t.dsigma_u = cell_dsigma_u_.data();
    t.bulkPi = cell_bulkPi_.data();
    t.state = cell_state_.data();
    t.block_start = block_start_.data();
    t.n_blocks = n_blocks;
    t.up = term_up_.data();
    t.r0 = state_r0_.data();
    t.bracket = state_bracket_.data();
    t.v0 = state_v0_.data();
    t.bulk = term_bulk_;
    t.bulk_as_is = term_bulk_as_is_;
    t.kind_1_21 = term_kind_1_21_;
    t.kind_11_20 = term_kind_11_20_;
    t.reg = term_reg_;
    iSS_block_yields::block_yields_8(t, block_yield_.data());

    const long n_check = std::min(16L, n_blocks);
    for (long j = 0; j < n_check; j++) {
        const long ob = j*(n_blocks/n_check);
        for (int k = 0; k < 8; k++) {
            double sum = 0.;
            for (long l = block_start_[ob]; l < block_start_[ob + 1]; l++) {
                sum += yield_by_state(k, l);
            }
            if (std::memcmp(&sum, &block_yield_[k*n_blocks + ob],
                            sizeof sum) != 0) {
                if (!block_yields_vectors_differ.exchange(true)) {
                    messager_ << "the block yields in vectors differ from "
                              << "yield_by_state (" << sum << " against "
                              << block_yield_[k*n_blocks + ob]
                              << "): the loop over yield_by_state from here";
                    messager_.flush("warning");
                }
                return false;
            }
        }
    }
    return true;
}


void FSSW::sample_species_block_fused(const std::vector<int> &species_idx,
                                      const std::vector<int> &block_n) {
// The uncorrelated sampling of a block of species with their yields by state
// (prepare_state_terms): every species' inverse CDF over the cells built
// with its yields in one pass, as RandomVariable1DArray::build builds it
// from them (each value below zero taken as zero, the running sum in the
// cells' order), the species on threads; then the species sampled one
// after the other, so the random draws come in the same order.
    const int n_sp = static_cast<int>(species_idx.size());
    if (static_cast<int>(species_cdf_.size()) < n_sp) species_cdf_.resize(n_sp);
    species_cdf_sum_.assign(n_sp, 0.);
    for (int sp = 0; sp < n_sp; sp++) species_cdf_[sp].resize(FO_length + 1);
    // Each running sum is a chain of dependent additions, so one species per
    // thread waits on the adder: a thread runs the sums of K species at once,
    // cell by cell (each in its own order, so the same sums), K from the
    // species per thread
#ifdef _OPENMP
    const int n_threads = std::max(1, omp_get_max_threads());
#else
    const int n_threads = 1;
#endif
    const int per = (n_sp + n_threads - 1)/n_threads;
    const int K = per >= 8 ? 8 : per >= 4 ? 4 : per >= 2 ? 2 : 1;
    const int n_groups = (n_sp + K - 1)/K;
    #pragma omp parallel for schedule(static, 1)
    for (int g = 0; g < n_groups; g++) {
        const int s0 = g*K;
        const int n_k = std::min(K, n_sp - s0);
        switch (n_k) {
            case 8: build_cdfs_by_state<8>(s0); break;
            case 7: build_cdfs_by_state<7>(s0); break;
            case 6: build_cdfs_by_state<6>(s0); break;
            case 5: build_cdfs_by_state<5>(s0); break;
            case 4: build_cdfs_by_state<4>(s0); break;
            case 3: build_cdfs_by_state<3>(s0); break;
            case 2: build_cdfs_by_state<2>(s0); break;
            default: build_cdfs_by_state<1>(s0); break;
        }
    }
    for (int sp = 0; sp < n_sp; sp++) {
        const int idx = species_idx[sp];
        if (echoLevel_ > 0) {
            messager_ << "Index: " << block_n[sp] << ", Name: "
                      << particles[idx].name
                      << ", Monte-carlo index: " << particles[idx].monval;
            messager_.flush("info");
        }
        RandomVariable1DArray rand1D(species_cdf_[sp], FO_length,
                                     species_cdf_sum_[sp], ran_gen_ptr);
        sample_one_species_from_cdf(idx, rand1D);
    }
}


void FSSW::sample_one_species_conventional(const int real_particle_idx,
                                           const double *dN_cell) {
// One species from its yield dN_cell[l] in every cell: per sample a
// multiplicity, per hadron its cell from the inverse CDF over all cells,
// then its momentum.
    RandomVariable1DArray rand1D(dN_cell, FO_length, ran_gen_ptr,
                                 invCDF_storage_, 0);
    sample_one_species_from_cdf(real_particle_idx, rand1D);
}


void FSSW::sample_one_species_from_cdf(const int real_particle_idx,
                                       RandomVariable1DArray &rand1D) {
// sample_one_species_conventional with the inverse CDF over the cells built
// already (from the yields, or with them: sample_species_block_fused)
    const particle_info *particle = &particles[real_particle_idx];
    const double mass = particle->mass;
    const int sign    = particle->sign;
    const int baryon  = particle->baryon;
    const int strange = particle->strange;
    const int charge  = particle->charge;
    const int sampling_model    = paraRdr->getVal("dN_dy_sampling_model");
    const double sampling_para1 = paraRdr->getVal("dN_dy_sampling_para1");
    std::vector<double> visCoeffs_local;

    // first get total number of particles
    double dN_dy = rand1D.return_sum();

    // get y range for sampling
    const double y_LB = paraRdr->getVal("y_LB");
    const double y_RB = paraRdr->getVal("y_RB");
    double dN;
    if (hydro_mode != 2) {
        dN = (y_RB - y_LB)*dN_dy;
    } else {
        // for (3+1)-d case, dN_dy is total N (summing over all etas)
        dN = dN_dy;
    }
    if (echoLevel_ > 0) {
        messager_ << " -- Sampling using dN_dy=" << dN_dy << ", "
                  << "dN=" << dN << "...";
        messager_.flush("info");
    }

    Stopwatch sw;
    sw.tic();

    if (AMOUNT_OF_OUTPUT > 7) {
        print_progressbar(-1);
    }

    for (long repeated_sampling_idx = 1; 
         repeated_sampling_idx <= number_of_repeated_sampling;
         repeated_sampling_idx++) {
        long number_to_sample = determine_number_to_sample(
            dN, sampling_model, sampling_para1);

        long sample_idx = 1;
        while (sample_idx <= number_to_sample) {
            // first, sample eta and freeze-out cell index
            long FO_idx = rand1D.rand();
            const FO_surf_LRF *surf = &FOsurf_ptr[FO_idx];

            const double *visCoefficients;
            if (cellVisCoeffsReady_) {
                visCoefficients = &cellVisCoeffs_[FO_idx*kMaxVisCoeffs_];
            } else {
                getCellVisCoefficients(surf, visCoeffs_local);
                visCoefficients = visCoeffs_local.data();
            }

            // diffusion delta f
            double deltaf_qmu_coeff = 1.0;
            if (bINCLUDE_DIFFUSION_DELTAF)
                deltaf_qmu_coeff = get_deltaf_qmu_coeff(surf->Tdec,
                                                        surf->muB);

            // next sample pt and phi
            double pT, phi, y_minus_eta_s;
            int status = sample_momemtum_from_a_fluid_cell(
                            mass, sign, baryon, strange, charge,
                            surf, visCoefficients, deltaf_qmu_coeff,
                            pT, phi, y_minus_eta_s);

            if (status == 0) {
                continue;
            } else {
                sample_idx++;
            }
            //number_of_success++; // to track success rate

            double eta_s = surf->eta;
            if (hydro_mode != 2) {
                double rap = (y_LB + (y_RB - y_LB)
                                     *ran_gen_ptr->rand_uniform());
                eta_s = rap - y_minus_eta_s;
            }

            add_one_sampled_particle(
                repeated_sampling_idx, surf, particle->monval,
                mass, pT, phi, y_minus_eta_s, eta_s);

            if (local_charge_conservation == 1 && particle->charge > 0) {
                // sample a negative particle from the same fluid cell
                double pT2, phi2, y_minus_eta_s2;
                int status2 = 0;
                do {
                    status2 = sample_momemtum_from_a_fluid_cell(
                            mass, sign, -baryon, -strange, -charge,
                            surf, visCoefficients, deltaf_qmu_coeff,
                            pT2, phi2, y_minus_eta_s2);
                } while (status2 == 0);
                add_one_sampled_particle(
                    repeated_sampling_idx, surf, -particle->monval,
                    mass, pT2, phi2, y_minus_eta_s2, eta_s);
            }
        }

        if (AMOUNT_OF_OUTPUT > 7) {
            print_progressbar(
                    static_cast<double>(repeated_sampling_idx)
                                        /number_of_repeated_sampling);
        }
    }
    if (AMOUNT_OF_OUTPUT > 7) print_progressbar(1);

    sw.toc();
    if (AMOUNT_OF_OUTPUT > 2) {
        cout << endl << "Sampling finished in " 
             << sw.takeTime() << " seconds." << endl;
    }
}


//***************************************************************************
// Correlated sampling (correlated_sampling = 1)
//
// The conventional sampler draws, per species and sample, a total multiplicity
// and then every hadron's cell from an inverse CDF over the whole cell list:
// the random numbers belong to positions in one sequence, so two surfaces that
// differ anywhere give unrelated hadrons everywhere. Here every draw is
// addressed by what it is for, with a counter-based generator (Philox):
//   - per (species, block): the number of hadrons in the block over all
//     samples, Poisson(K lambda_block) by inversion of one uniform;
//   - per hadron i of that block: its sample (uniform over the K samples, so
//     each sample gets an independent Poisson(lambda_block)), its cell
//     (inverse CDF within the block), its momentum, and its decays (a stream
//     of its own).
// Two surfaces that agree in a block then give the same hadrons there, and
// nearly agreeing blocks (the same cells with slightly different yields)
// mostly the same ones. Statistically it is the same Cooper-Frye sampling.

namespace {

// purposes, in the top bits of the third counter word
const uint32_t kPhiloxMultiplicity = 1u << 28;
const uint32_t kPhiloxHadron = 2u << 28;
const uint32_t kPhiloxDecay = 3u << 28;
const uint32_t kPhiloxIndexMask = (1u << 28) - 1;

uint32_t block_coordinate(const double value, const double width) {
    const double q = std::floor(value/width);
    const double clamped = std::max(-32768., std::min(32767., q));
    return static_cast<uint32_t>(static_cast<int>(clamped) + 32768);
}

}  // namespace


void FSSW::prepare_cell_blocks() {
// The cells in the order of (block, position in the surface), a block's
// cells contiguous. The block coordinates span a small box, so the cells
// are counted per block and put in place (a counting sort, on the threads);
// a surface whose box is too large for that is sorted. The same order either
// way: the cells two surfaces share keep their relative order, whatever the
// other adds.
    block_order_.resize(FO_length);
    block_start_.clear();
    block_word_.clear();
    std::vector<uint64_t> key(FO_length);
    const uint32_t kMax = std::numeric_limits<uint32_t>::max();
    uint32_t lo[4] = {kMax, kMax, kMax, kMax};
    uint32_t hi[4] = {0, 0, 0, 0};
    #pragma omp parallel
    {
        uint32_t t_lo[4] = {kMax, kMax, kMax, kMax};
        uint32_t t_hi[4] = {0, 0, 0, 0};
        #pragma omp for schedule(static) nowait
        for (long l = 0; l < FO_length; l++) {
            const FO_surf_LRF &surf = FOsurf_ptr[l];
            const uint32_t c[4] = {
                block_coordinate(surf.tau, corr_block_dtau_),
                block_coordinate(surf.eta, corr_block_deta_),
                block_coordinate(surf.xpt, corr_block_dx_),
                block_coordinate(surf.ypt, corr_block_dx_)};
            key[l] = ((static_cast<uint64_t>(c[0]) << 48)
                      | (static_cast<uint64_t>(c[1]) << 32)
                      | (static_cast<uint64_t>(c[2]) << 16) | c[3]);
            for (int i = 0; i < 4; i++) {
                t_lo[i] = std::min(t_lo[i], c[i]);
                t_hi[i] = std::max(t_hi[i], c[i]);
            }
        }
        #pragma omp critical
        for (int i = 0; i < 4; i++) {
            lo[i] = std::min(lo[i], t_lo[i]);
            hi[i] = std::max(hi[i], t_hi[i]);
        }
    }
    // the box of the block coordinates: block (c0, c1, c2, c3) is number
    // ((c0 - lo0)*n1 + (c1 - lo1))*n2 ..., in the order of the keys
    uint64_t n_box = (FO_length > 0) ? 1 : 0;
    uint64_t n[4] = {0, 0, 0, 0};
    const uint64_t box_max = 4*static_cast<uint64_t>(FO_length) + 65536;
    for (int i = 0; i < 4 && n_box > 0; i++) {
        n[i] = static_cast<uint64_t>(hi[i] - lo[i]) + 1;
        n_box = (n_box*n[i] <= box_max) ? n_box*n[i] : 0;
    }
    if (n_box == 0 || prepare_serial_wanted()) {
        std::vector<std::pair<uint64_t, long>> keyed(FO_length);
        for (long l = 0; l < FO_length; l++) keyed[l] = {key[l], l};
        std::sort(keyed.begin(), keyed.end());
        for (long j = 0; j < FO_length; j++) {
            block_order_[j] = keyed[j].second;
            if (j == 0 || keyed[j].first != keyed[j - 1].first) {
                block_start_.push_back(j);
                block_word_.push_back(
                    {{static_cast<uint32_t>(keyed[j].first >> 32),
                      static_cast<uint32_t>(keyed[j].first)}});
            }
        }
    } else {
        std::vector<uint32_t> box(FO_length);
        std::vector<uint32_t> count(n_box, 0);
        #pragma omp parallel for schedule(static)
        for (long l = 0; l < FO_length; l++) {
            const uint64_t k = key[l];
            const uint64_t b = (((((k >> 48) - lo[0])*n[1]
                                  + (((k >> 32) & 0xffff) - lo[1]))*n[2]
                                 + (((k >> 16) & 0xffff) - lo[2]))*n[3]
                                + ((k & 0xffff) - lo[3]));
            box[l] = static_cast<uint32_t>(b);
            #pragma omp atomic
            count[b]++;
        }
        // where each box's cells start, and the boxes with cells as blocks
        std::vector<long> first(n_box + 1);
        long at = 0;
        for (uint64_t b = 0; b < n_box; b++) {
            first[b] = at;
            if (count[b] > 0) {
                const uint64_t c3 = b % n[3] + lo[3];
                const uint64_t c2 = (b/n[3]) % n[2] + lo[2];
                const uint64_t c1 = (b/(n[3]*n[2])) % n[1] + lo[1];
                const uint64_t c0 = b/(n[3]*n[2]*n[1]) + lo[0];
                block_start_.push_back(at);
                block_word_.push_back(
                    {{static_cast<uint32_t>((c0 << 16) | c1),
                      static_cast<uint32_t>((c2 << 16) | c3)}});
            }
            at += count[b];
        }
        first[n_box] = at;
        // every thread takes a run of boxes holding about the same number
        // of cells and places their cells, passing over the surface in order
        #pragma omp parallel
        {
#ifdef _OPENMP
            const int n_team = omp_get_num_threads();
            const int i_thread = omp_get_thread_num();
#else
            const int n_team = 1;
            const int i_thread = 0;
#endif
            const long cell_0 = FO_length*i_thread/n_team;
            const long cell_1 = FO_length*(i_thread + 1)/n_team;
            // the boxes whose first cell is in [cell_0, cell_1)
            const uint32_t b0 = static_cast<uint32_t>(
                std::lower_bound(first.begin(), first.begin() + n_box, cell_0)
                - first.begin());
            const uint32_t b1 = static_cast<uint32_t>(
                std::lower_bound(first.begin(), first.begin() + n_box, cell_1)
                - first.begin());
            if (b1 > b0) {
                std::vector<long> next(first.begin() + b0, first.begin() + b1);
                for (long l = 0; l < FO_length; l++) {
                    const uint32_t b = box[l];
                    if (b >= b0 && b < b1) block_order_[next[b - b0]++] = l;
                }
            }
        }
    }
    block_start_.push_back(FO_length);
    if (echoLevel_ > 0) {
        messager_ << "correlated sampling: " << block_word_.size()
                  << " blocks of (dtau, dx, deta) = (" << corr_block_dtau_
                  << ", " << corr_block_dx_ << ", " << corr_block_deta_ << ")";
        messager_.flush("info");
    }
}


void FSSW::release_cell_blocks() {
    std::vector<long>().swap(block_order_);
    std::vector<long>().swap(block_start_);
    std::vector<std::array<uint32_t, 2>>().swap(block_word_);
}


void FSSW::prepare_workers() {
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = std::max(1, omp_get_max_threads());
#endif
    workers_.clear();
    workers_.resize(n_threads);
    workers_[0].reset(new SamplerWorker);
    workers_[0]->ran_gen = ran_gen_ptr;
    workers_[0]->momentum_sampler = momentum_sampler_ptr_;
    workers_[0]->decayer = decayer_ptr_.get();
    if (n_threads == 1) return;
    const long seed = ran_gen_ptr->get_seed();
    const bool decays = flag_perform_decays_;
    // each thread builds its own (the decayer reads its table)
    #pragma omp parallel num_threads(n_threads)
    {
#ifdef _OPENMP
        const int it = omp_get_thread_num();
#else
        const int it = 0;
#endif
        if (it > 0) {
            std::unique_ptr<SamplerWorker> w(new SamplerWorker);
            w->ran_gen = std::make_shared<RandomUtil::Random>(seed);
            w->momentum_sampler = std::make_shared<MomentumSamplerShell>(
                                                                w->ran_gen);
            if (decays) {
                w->own_decayer.reset(new particle_decay(
                            w->ran_gen, afterburner_type_, table_path_));
                w->own_decayer->set_decay_vertex_at_production(
                    decayer_ptr_ != nullptr
                    && decayer_ptr_->get_decay_vertex_at_production());
                w->decayer = w->own_decayer.get();
            }
            workers_[it] = std::move(w);
        }
    }
    for (const auto &w : workers_) {
        if (!w) {
            // fewer threads than asked for (e.g. a nested parallel region):
            // one thread
            workers_.resize(1);
            break;
        }
    }
}


void FSSW::release_workers() {
    for (size_t i = 1; i < workers_.size(); i++) {
        if (workers_[i] && workers_[i]->own_decayer && decayer_ptr_) {
            decayer_ptr_->add_counters(*workers_[i]->own_decayer);
        }
    }
    workers_.clear();
    std::vector<ItemOutput>().swap(item_output_);
}


void FSSW::decay_one_primary(SamplerWorker &w, const iSS_Hadron &primary,
                             const int isample, BlockSink &sink) {
// perform_resonance_feed_down for one primary: its whole decay chain
    std::vector<iSS_Hadron> &chain = w.decay_chain;
    std::vector<iSS_Hadron> &daughters = w.decay_daughters;
    chain.assign(1, primary);
    for (size_t ipart = 0; ipart < chain.size(); ipart++) {
        iSS_Hadron mother = chain[ipart];
        daughters.clear();
        if (!w.decayer->perform_decays(&mother, &daughters)) {
            sink.hadron(isample, mother);   // no channel open at its mass
            continue;
        }
        for (auto &daughter : daughters) {
            if (w.decayer->check_particle_stable(&daughter) == 1) {
                sink.hadron(isample, daughter);
            } else {
                chain.push_back(daughter);
            }
        }
    }
}


void FSSW::sample_one_species_correlated(const int real_particle_idx,
                                         const double *dN_cell,
                                         const double *block_yields,
                                         const int s_block) {
    const particle_info *particle = &particles[real_particle_idx];
    const bool decays = decays_on();
    const int n_keep = static_cast<int>(primary_list_.size());

    const uint32_t seed = static_cast<uint32_t>(ran_gen_ptr->get_seed());
    const double y_LB = paraRdr->getVal("y_LB");
    const double y_RB = paraRdr->getVal("y_RB");
    // (3+1)-d: dN_dxtdy is the cell's yield; (2+1)-d: per unit rapidity
    const double y_factor = (hydro_mode != 2) ? (y_RB - y_LB) : 1.0;

    const long n_blocks = static_cast<long>(block_word_.size());
    {
        // one thread: the hadrons go straight into the samples
        BlockSink sink;
        sink.samples = Hadron_list;
        sink.primaries = &primary_list_;
        for (long b = 0; b < n_blocks; b++) {
            sample_block_correlated(*workers_[0], sink, particle, dN_cell,
                                    s_block, block_yields[b], b,
                                    seed, n_keep, decays, y_LB, y_RB,
                                    y_factor);
        }
    }
    ran_gen_ptr->unset_stream();
}


void FSSW::sample_species_group_correlated(
        const std::vector<int> &species_idx, const double *dN_group) {
// sample_one_species_correlated for a group of species on several threads
    const int n_species = static_cast<int>(species_idx.size());
    const bool decays = decays_on();
    const int n_keep = static_cast<int>(primary_list_.size());
    const uint32_t seed = static_cast<uint32_t>(ran_gen_ptr->get_seed());
    const double y_LB = paraRdr->getVal("y_LB");
    const double y_RB = paraRdr->getVal("y_RB");
    const double y_factor = (hydro_mode != 2) ? (y_RB - y_LB) : 1.0;

    const long n_blocks = static_cast<long>(block_word_.size());
    const long n_chunks = (n_blocks + kBlocksPerItem_ - 1)/kBlocksPerItem_;
    const long n_items = n_species*n_chunks;
    item_output_.resize(n_items);
    const int n_workers = static_cast<int>(workers_.size());
    for (auto &w : workers_) {
        w->sink.hadrons.clear();
        w->sink.kept.clear();
    }

    std::atomic<long> next_item(0);
    #pragma omp parallel num_threads(n_workers)
    {
#ifdef _OPENMP
        const int it = omp_get_thread_num();
#else
        const int it = 0;
#endif
        SamplerWorker &w = *workers_[it];
        for (;;) {
            const long k = next_item.fetch_add(1, std::memory_order_relaxed);
            if (k >= n_items) break;
            const int s = static_cast<int>(k/n_chunks);
            const long b0 = (k % n_chunks)*kBlocksPerItem_;
            const long b1 = std::min(n_blocks, b0 + kBlocksPerItem_);
            const particle_info *particle = &particles[species_idx[s]];
            const double *dN_cell = dN_group ? dN_group + s*FO_length
                                             : nullptr;
            const double *yields = &block_yield_[s*n_blocks];
            ItemOutput &out = item_output_[k];
            out.thread = it;
            out.h0 = w.sink.hadrons.size();
            out.k0 = w.sink.kept.size();
            for (long b = b0; b < b1; b++) {
                sample_block_correlated(w, w.sink, particle, dN_cell, s,
                                        yields[b], b,
                                        seed, n_keep, decays, y_LB, y_RB,
                                        y_factor);
            }
            out.h1 = w.sink.hadrons.size();
            out.k1 = w.sink.kept.size();
        }
    }

    // in (species, block) order, as one thread would have appended them
    for (long k = 0; k < n_items; k++) {
        const ItemOutput &out = item_output_[k];
        const BlockSink &sink = workers_[out.thread]->sink;
        for (size_t i = out.k0; i < out.k1; i++) {
            primary_list_[sink.kept[i].first].push_back(sink.kept[i].second);
        }
        for (size_t i = out.h0; i < out.h1; i++) {
            (*Hadron_list)[sink.hadrons[i].first]->push_back(
                                                    sink.hadrons[i].second);
        }
    }
    ran_gen_ptr->unset_stream();
}


void FSSW::sample_block_correlated(SamplerWorker &w, BlockSink &sink_in,
                                   const particle_info *particle,
                                   const double *dN_cell, const int s_block,
                                   const double block_yield, const long b,
                                   const uint32_t seed, const int n_keep,
                                   const bool decays, const double y_LB,
                                   const double y_RB, const double y_factor) {
    const double mass = particle->mass;
    const int sign    = particle->sign;
    const int baryon  = particle->baryon;
    const int strange = particle->strange;
    const int charge  = particle->charge;
    const uint32_t species = static_cast<uint32_t>(particle->monval);
    const int n_samples = number_of_repeated_sampling;
    BlockSink &sink = sink_in;
    RandomUtil::Random &ran_gen = *w.ran_gen;
    std::vector<double> &block_cdf = w.block_cdf;

    const long j0 = block_start_[b];
    const long n_cells = block_start_[b + 1] - j0;
    // the yields are in block order (cell_order_): the block's are
    // dN_cell[j0, j0 + n_cells); block_yield is their sum in the cells'
    // order (calculate_dN_dxtdy_for_species_block)
    // (dN_cell nullptr: the yields by state, yield_by_state(s_block, .))
    const double *dN_block = dN_cell ? dN_cell + j0 : nullptr;
    if (block_yield <= 0.) return;
    const uint32_t w0 = block_word_[b][0], w1 = block_word_[b][1];

    ran_gen.set_stream(seed, species, w0, w1, kPhiloxMultiplicity);
    const long n_hadrons = RandomUtil::poisson_inverse(
        ran_gen.rand_uniform(), n_samples*y_factor*block_yield);
    if (n_hadrons == 0) return;
    // the running sum again, the same additions in the same order
    block_cdf.resize(n_cells);
    double running = 0.;
    for (long j = 0; j < n_cells; j++) {
        running += dN_block ? dN_block[j] : yield_by_state(s_block, j0 + j);
        block_cdf[j] = running;
    }
    if (n_hadrons > static_cast<long>(kPhiloxIndexMask)) {
        std::cerr << "correlated sampling: " << n_hadrons
                  << " hadrons in one block, too many to address" << std::endl;
        exit(1);
    }

    for (long i = 0; i < n_hadrons; i++) {
        ran_gen.set_stream(seed, species, w0, w1,
                           kPhiloxHadron | static_cast<uint32_t>(i));
        const int isample = std::min(
            n_samples - 1,
            static_cast<int>(n_samples*ran_gen.rand_uniform()));
        const FO_surf_LRF *surf = nullptr;
        double pT, phi, y_minus_eta_s;
        int status = 0;
        while (status == 0) {
            // the cell, within the block
            const double r = block_yield*ran_gen.rand_uniform();
            long j = std::upper_bound(block_cdf.begin(), block_cdf.end(), r)
                     - block_cdf.begin();
            j = std::min(j, n_cells - 1);
            const long FO_idx = block_order_[j0 + j];
            surf = &FOsurf_ptr[FO_idx];

            const double *visCoefficients;
            if (cellVisCoeffsReady_) {
                // (in block order, as the yields)
                visCoefficients = &cellVisCoeffs_[(j0 + j)*kMaxVisCoeffs_];
            } else {
                getCellVisCoefficients(surf, w.visCoeffs_local);
                visCoefficients = w.visCoeffs_local.data();
            }
            double deltaf_qmu_coeff = 1.0;
            if (bINCLUDE_DIFFUSION_DELTAF)
                deltaf_qmu_coeff = get_deltaf_qmu_coeff(surf->Tdec,
                                                        surf->muB);
            status = sample_momemtum_from_a_fluid_cell(
                            ran_gen, *w.momentum_sampler,
                            mass, sign, baryon, strange, charge,
                            surf, visCoefficients, deltaf_qmu_coeff,
                            pT, phi, y_minus_eta_s);
        }

        double eta_s = surf->eta;
        if (hydro_mode != 2) {
            double rap = y_LB + (y_RB - y_LB)*ran_gen.rand_uniform();
            eta_s = rap - y_minus_eta_s;
        }
        const iSS_Hadron primary = make_sampled_particle(
            surf, particle->monval, mass, pT, phi, y_minus_eta_s, eta_s);
        if (isample < n_keep) {
            sink.primary(isample, primary);
        }
        if (decays) {
            ran_gen.set_stream(seed, species, w0, w1,
                               kPhiloxDecay | static_cast<uint32_t>(i));
            decay_one_primary(w, primary, isample, sink);
        } else {
            sink.hadron(isample, primary);
        }
    }
}


void FSSW::getbulkvisCoefficients(
            const double Tdec, std::vector<double> &bulkvisCoefficients) {
    bulkvisCoefficients.resize(3, 0.);
   const double Tdec_fm = Tdec/hbarC;  // [1/fm]
   double Tdec_fm_power[11];    // cache the polynomial power of Tdec_fm
   Tdec_fm_power[1] = Tdec_fm;
   for (int ipower = 2; ipower < 11; ipower++) {
       Tdec_fm_power[ipower] = Tdec_fm_power[ipower-1]*Tdec_fm;
   }
   if (bulk_deltaf_kind_ == 0) {
       // 14 moment expansion
       // load from file

       //B0 [fm^3/GeV^3]
       bulkvisCoefficients[0] = (
                       bulkdf_coeff_->interp(1, 2, Tdec_fm, 5)/pow(hbarC, 3));

       // D0 [fm^3/GeV^2]
       bulkvisCoefficients[1] = (
                       bulkdf_coeff_->interp(1, 3, Tdec_fm, 5)/pow(hbarC, 2));

       // E0 [fm^3/GeV^3]
       bulkvisCoefficients[2] = (
                       bulkdf_coeff_->interp(1, 4, Tdec_fm, 5)/pow(hbarC, 3));

       // parameterization for mu = 0
       // B0[fm^3/GeV^3]
       //bulkvisCoefficients[0] = (
       //              exp(-15.04512474*Tdec_fm + 11.76194266)/pow(hbarC, 3)); 
       // D0 [fm^3/GeV^2]
       //bulkvisCoefficients[1] = (
       //              exp( -12.45699277*Tdec_fm + 11.4949293)/hbarC/hbarC);  
       // E0 [fm^3/GeV^3]
       //bulkvisCoefficients[2] = (
       //            -exp(-14.45087586*Tdec_fm + 11.62716548)/pow(hbarC, 3));
   } else if(bulk_deltaf_kind_ == 1) {  // relaxation type
       // parameterization from JF
       // A Polynomial fit to each coefficient -- X is the temperature in fm^-1
       // Both fits are reliable between T=100 -- 180 MeV, 
       // do not trust it beyond
       bulkvisCoefficients[0] = (  642096.624265727 
                                 - 8163329.49562861*Tdec_fm_power[1] 
                                 + 47162768.4292073*Tdec_fm_power[2] 
                                 - 162590040.002683*Tdec_fm_power[3] 
                                 + 369637951.096896*Tdec_fm_power[4] 
                                 - 578181331.809836*Tdec_fm_power[5] 
                                 + 629434830.225675*Tdec_fm_power[6] 
                                 - 470493661.096657*Tdec_fm_power[7] 
                                 + 230936465.421*Tdec_fm_power[8] 
                                 - 67175218.4629078*Tdec_fm_power[9] 
                                 + 8789472.32652964*Tdec_fm_power[10]);

       bulkvisCoefficients[1] = (  1.18171174036192 
                                 - 17.6740645873717*Tdec_fm_power[1]
                                 + 136.298469057177*Tdec_fm_power[2] 
                                 - 635.999435106846*Tdec_fm_power[3] 
                                 + 1918.77100633321*Tdec_fm_power[4] 
                                 - 3836.32258307711*Tdec_fm_power[5] 
                                 + 5136.35746882372*Tdec_fm_power[6] 
                                 - 4566.22991441914*Tdec_fm_power[7] 
                                 + 2593.45375240886*Tdec_fm_power[8] 
                                 - 853.908199724349*Tdec_fm_power[9]
                                 + 124.260460450113*Tdec_fm_power[10]);
   } else if (bulk_deltaf_kind_ == 2) {
       // A Polynomial fit to each coefficient -- X is the temperature in fm^-1
       // Both fits are reliable between T=100 -- 180 MeV
       // do not trust it beyond
       bulkvisCoefficients[0] = (  21091365.1182649 
                                 - 290482229.281782*Tdec_fm_power[1]
                                 + 1800423055.01882*Tdec_fm_power[2]
                                 - 6608608560.99887*Tdec_fm_power[3]
                                 + 15900800422.7138*Tdec_fm_power[4]
                                 - 26194517161.8205*Tdec_fm_power[5]
                                 + 29912485360.2916*Tdec_fm_power[6]
                                 - 23375101221.2855*Tdec_fm_power[7]
                                 + 11960898238.0134*Tdec_fm_power[8]
                                 - 3618358144.18576*Tdec_fm_power[9]
                                 + 491369134.205902*Tdec_fm_power[10]);

       bulkvisCoefficients[1] = (  4007863.29316896 
                                 - 55199395.3534188*Tdec_fm_power[1]
                                 + 342115196.396492*Tdec_fm_power[2]
                                 - 1255681487.77798*Tdec_fm_power[3]
                                 + 3021026280.08401*Tdec_fm_power[4]
                                 - 4976331606.85766*Tdec_fm_power[5]
                                 + 5682163732.74188*Tdec_fm_power[6]
                                 - 4439937810.57449*Tdec_fm_power[7]
                                 + 2271692965.05568*Tdec_fm_power[8]
                                 - 687164038.128814*Tdec_fm_power[9]
                                 + 93308348.3137008*Tdec_fm_power[10]);
   } else if (bulk_deltaf_kind_ == 3) {
       bulkvisCoefficients[0] = (  160421664.93603
                                 - 2212807124.97991*Tdec_fm_power[1]
                                 + 13707913981.1425*Tdec_fm_power[2]
                                 - 50204536518.1767*Tdec_fm_power[3]
                                 + 120354649094.362*Tdec_fm_power[4]
                                 - 197298426823.223*Tdec_fm_power[5]
                                 + 223953760788.288*Tdec_fm_power[6]
                                 - 173790947240.829*Tdec_fm_power[7]
                                 + 88231322888.0423*Tdec_fm_power[8]
                                 - 26461154892.6963*Tdec_fm_power[9]
                                 + 3559805050.19592*Tdec_fm_power[10]);
       bulkvisCoefficients[1] = (  33369186.2536556 
                                 - 460293490.420478*Tdec_fm_power[1]
                                 + 2851449676.09981*Tdec_fm_power[2]
                                 - 10443297927.601*Tdec_fm_power[3]
                                 + 25035517099.7809*Tdec_fm_power[4]
                                 - 41040777943.4963*Tdec_fm_power[5]
                                 + 46585225878.8723*Tdec_fm_power[6]
                                 - 36150531001.3718*Tdec_fm_power[7]
                                 + 18353035766.9323*Tdec_fm_power[8]
                                 - 5504165325.05431*Tdec_fm_power[9]
                                 + 740468257.784873*Tdec_fm_power[10]);
   } else if (bulk_deltaf_kind_ == 4) {
       bulkvisCoefficients[0] = (  1167272041.90731 
                                 - 16378866444.6842*Tdec_fm_power[1]
                                 + 103037615761.617*Tdec_fm_power[2]
                                 - 382670727905.111*Tdec_fm_power[3]
                                 + 929111866739.436*Tdec_fm_power[4]
                                 - 1540948583116.54*Tdec_fm_power[5]
                                 + 1767975890298.1*Tdec_fm_power[6]
                                 - 1385606389545*Tdec_fm_power[7]
                                 + 709922576963.213*Tdec_fm_power[8]
                                 - 214726945096.326*Tdec_fm_power[9]
                                 + 29116298091.9219*Tdec_fm_power[10]);
       bulkvisCoefficients[1] = (  5103633637.7213 
                                 - 71612903872.8163*Tdec_fm_power[1]
                                 + 450509014334.964*Tdec_fm_power[2]
                                 - 1673143669281.46*Tdec_fm_power[3]
                                 + 4062340452589.89*Tdec_fm_power[4]
                                 - 6737468792456.4*Tdec_fm_power[5]
                                 + 7730102407679.65*Tdec_fm_power[6]
                                 - 6058276038129.83*Tdec_fm_power[7]
                                 + 3103990764357.81*Tdec_fm_power[8]
                                 - 938850005883.612*Tdec_fm_power[9]
                                 + 127305171097.249*Tdec_fm_power[10]);
   }
   return;
}


void FSSW::load_bulk_deltaf_14mom_table(string filepath) {
    std::string folder_name = "/urqmd";
    if (afterburner_type_ == AfterburnerType::SMASH) {
        folder_name = "/smash_box";
    }
    std::stringstream file_c0;
    file_c0 << filepath << folder_name << "/c0.dat";
    ifstream c0_table(file_c0.str().c_str());
    if (!c0_table) {
        messager_ << "Can not found file: " << file_c0.str();
        messager_.flush("error");
        exit(1);
    }
    std::stringstream file_c1;
    file_c1 << filepath << folder_name << "/c1.dat";
    ifstream c1_table(file_c1.str().c_str());
    if (!c1_table) {
        messager_ << "Can not found file: " << file_c1.str();
        messager_.flush("error");
        exit(1);
    }
    std::stringstream file_c2;
    file_c2 << filepath << folder_name << "/c2.dat";
    ifstream c2_table(file_c2.str().c_str());
    if (!c2_table) {
        messager_ << "Can not found file: " << file_c2.str();
        messager_.flush("error");
        exit(1);
    }

    // get table size
    c0_table >> deltaf_bulk_coeff_14mom_table_length_T_
             >> deltaf_bulk_coeff_14mom_table_length_mu_;

    string dummy;
    // read header
    std::getline(c0_table, dummy);

    for (int i = 0; i < 3; i++) {
        std::getline(c1_table, dummy);
        std::getline(c2_table, dummy);
    }

    // allocate 2D tables
    deltaf_bulk_coeff_14mom_c0_tb_ = (
            new double* [deltaf_bulk_coeff_14mom_table_length_T_]);
    deltaf_bulk_coeff_14mom_c1_tb_ = (
            new double* [deltaf_bulk_coeff_14mom_table_length_T_]);
    deltaf_bulk_coeff_14mom_c2_tb_ = (
            new double* [deltaf_bulk_coeff_14mom_table_length_T_]);
    for (int i = 0; i < deltaf_bulk_coeff_14mom_table_length_T_; i++) {
        deltaf_bulk_coeff_14mom_c0_tb_[i] = (
                new double [deltaf_bulk_coeff_14mom_table_length_mu_]);
        deltaf_bulk_coeff_14mom_c1_tb_[i] = (
                new double [deltaf_bulk_coeff_14mom_table_length_mu_]);
        deltaf_bulk_coeff_14mom_c2_tb_[i] = (
                new double [deltaf_bulk_coeff_14mom_table_length_mu_]);
    }

    // load 2D table
    double temp1, temp2;
    for (int j = 0; j < deltaf_bulk_coeff_14mom_table_length_mu_; j++) {
        for (int i = 0; i < deltaf_bulk_coeff_14mom_table_length_T_; i++) {
            c0_table >> temp1 >> temp2 >> deltaf_bulk_coeff_14mom_c0_tb_[i][j];
            c1_table >> temp1 >> temp2 >> deltaf_bulk_coeff_14mom_c1_tb_[i][j];
            c2_table >> temp1 >> temp2 >> deltaf_bulk_coeff_14mom_c2_tb_[i][j];
            if (j == 0) {
                if (i == 0) {
                    deltaf_bulk_coeff_14mom_table_T0_ = temp1;
                    deltaf_bulk_coeff_14mom_table_mu0_ = temp2;
                } else if (i == 1) {
                    deltaf_bulk_coeff_14mom_table_dT_ = (
                            temp1 - deltaf_bulk_coeff_14mom_table_T0_);
                }
            } else if (j == 1) {
                if (i == 0) {
                    deltaf_bulk_coeff_14mom_table_dmu_ = (
                            temp2 - deltaf_bulk_coeff_14mom_table_mu0_);
                }
            }
        }
    }
    c0_table.close();
    c1_table.close();
    c2_table.close();
}


void FSSW::load_CE_deltaf_NEOSBQS_table(string filepath) {
    std::string folder_name = "/urqmd";
    if (afterburner_type_ == AfterburnerType::SMASH) {
        folder_name = "/smash";
    }
    std::stringstream filename;
    filename << filepath << folder_name << "/NEoSBQS_CE_deltafCoeff.dat";
    // define table size
    deltaf_coeff_NEOSBQS_table_length_e_ = 200;
    deltaf_coeff_NEOSBQS_table_length_nB_ = 200;

    // load 2D table (once per process)
    deltaf_coeff_CE_NEOSBQS_tb_ = cached_deltaf_table(
        filename.str(), deltaf_coeff_NEOSBQS_table_length_e_
                        *deltaf_coeff_NEOSBQS_table_length_nB_, 5);
    if (!deltaf_coeff_CE_NEOSBQS_tb_) {
        messager_ << "Can not found file: " << filename.str();
        messager_.flush("error");
        exit(1);
    }
    deltaf_coeff_NEOSBQS_table_de_ = (  (*deltaf_coeff_CE_NEOSBQS_tb_)[200][0]
                                      - (*deltaf_coeff_CE_NEOSBQS_tb_)[0][0]);
}


void FSSW::load_22mom_deltaf_NEOSBQS_table(string filepath) {
    std::string folder_name = "/urqmd";
    if (afterburner_type_ == AfterburnerType::SMASH) {
        folder_name = "/smash";
    }
    std::stringstream filename;
    filename << filepath << folder_name << "/NEoSBQS_22mom_deltafCoeff.dat";
    // define table size
    deltaf_coeff_NEOSBQS_table_length_e_ = 200;
    deltaf_coeff_NEOSBQS_table_length_nB_ = 200;

    // load 2D table (once per process)
    deltaf_coeff_22mom_NEOSBQS_tb_ = cached_deltaf_table(
        filename.str(), deltaf_coeff_NEOSBQS_table_length_e_
                        *deltaf_coeff_NEOSBQS_table_length_nB_, 8);
    if (!deltaf_coeff_22mom_NEOSBQS_tb_) {
        messager_ << "Can not found file: " << filename.str();
        messager_.flush("error");
        exit(1);
    }
    deltaf_coeff_NEOSBQS_table_de_ = (  (*deltaf_coeff_22mom_NEOSBQS_tb_)[200][0]
                                      - (*deltaf_coeff_22mom_NEOSBQS_tb_)[0][0]);
}


void FSSW::getbulkvisCoefficients(const double Tdec, const double mu_B,
                                  std::vector<double> &bulkvisCoefficients) {
    bulkvisCoefficients.resize(3, 0.);
    int idx_T = static_cast<int>((Tdec - deltaf_bulk_coeff_14mom_table_T0_)
                                 /deltaf_bulk_coeff_14mom_table_dT_);
    int idx_mu = static_cast<int>((mu_B - deltaf_bulk_coeff_14mom_table_mu0_)
                                  /deltaf_bulk_coeff_14mom_table_dmu_);
    double x_fraction = ((Tdec - deltaf_bulk_coeff_14mom_table_T0_)
                         /deltaf_bulk_coeff_14mom_table_dT_ - idx_T);
    double y_fraction = ((mu_B - deltaf_bulk_coeff_14mom_table_mu0_)
                         /deltaf_bulk_coeff_14mom_table_dmu_ - idx_mu);

    // avoid overflow and underflow
    int idx_T1 = std::max(
        0, std::min(deltaf_bulk_coeff_14mom_table_length_T_ - 1, idx_T));
    int idx_mu1 = std::max(
        0, std::min(deltaf_bulk_coeff_14mom_table_length_mu_ - 1, idx_mu));
    int idx_T2 = std::max(
        0, std::min(deltaf_bulk_coeff_14mom_table_length_T_ - 1, idx_T + 1));
    int idx_mu2 = std::max(
        0, std::min(deltaf_bulk_coeff_14mom_table_length_mu_ - 1, idx_mu + 1));

    double f1 = deltaf_bulk_coeff_14mom_c0_tb_[idx_T1][idx_mu1];
    double f2 = deltaf_bulk_coeff_14mom_c0_tb_[idx_T1][idx_mu2];
    double f3 = deltaf_bulk_coeff_14mom_c0_tb_[idx_T2][idx_mu2];
    double f4 = deltaf_bulk_coeff_14mom_c0_tb_[idx_T2][idx_mu1];
    double c0_T4 = (  f1*(1. - x_fraction)*(1. - y_fraction)
                    + f2*(1. - x_fraction)*y_fraction
                    + f3*x_fraction*y_fraction
                    + f4*x_fraction*(1. - y_fraction));
    f1 = deltaf_bulk_coeff_14mom_c1_tb_[idx_T1][idx_mu1];
    f2 = deltaf_bulk_coeff_14mom_c1_tb_[idx_T1][idx_mu2];
    f3 = deltaf_bulk_coeff_14mom_c1_tb_[idx_T2][idx_mu2];
    f4 = deltaf_bulk_coeff_14mom_c1_tb_[idx_T2][idx_mu1];
    double c1_T3 = (  f1*(1. - x_fraction)*(1. - y_fraction)
                    + f2*(1. - x_fraction)*y_fraction
                    + f3*x_fraction*y_fraction
                    + f4*x_fraction*(1. - y_fraction));
    f1 = deltaf_bulk_coeff_14mom_c2_tb_[idx_T1][idx_mu1];
    f2 = deltaf_bulk_coeff_14mom_c2_tb_[idx_T1][idx_mu2];
    f3 = deltaf_bulk_coeff_14mom_c2_tb_[idx_T2][idx_mu2];
    f4 = deltaf_bulk_coeff_14mom_c2_tb_[idx_T2][idx_mu1];
    double c2_T4 = (  f1*(1. - x_fraction)*(1. - y_fraction)
                    + f2*(1. - x_fraction)*y_fraction
                    + f3*x_fraction*y_fraction
                    + f4*x_fraction*(1. - y_fraction));
    double T3 = Tdec*Tdec*Tdec;
    double T4 = T3*Tdec;
    bulkvisCoefficients[0] = (c0_T4 - c2_T4)/T4;
    bulkvisCoefficients[1] = c1_T3/T3;
    bulkvisCoefficients[2] = (4.*c2_T4 - c0_T4)/T4;
}


void FSSW::getCENEOSBQSCoefficients(const double Edec, const double nB,
                                    std::vector<double> &visCoefficients) {
    const std::vector<std::vector<double>> &tb = *deltaf_coeff_CE_NEOSBQS_tb_;
    visCoefficients.resize(3, 0.);
    int idx_e = static_cast<int>((Edec - tb[0][0])
                                 /deltaf_coeff_NEOSBQS_table_de_);
    // avoid overflow and underflow
    idx_e = std::max(
        0, std::min(deltaf_coeff_NEOSBQS_table_length_e_ - 2, idx_e));
    int Ne1 = idx_e*deltaf_coeff_NEOSBQS_table_length_e_;
    int Ne2 = (idx_e+1)*deltaf_coeff_NEOSBQS_table_length_e_;
    double e_frac = ((Edec - tb[Ne1][0])
                     /deltaf_coeff_NEOSBQS_table_de_);

    double dnB1 = tb[Ne1+1][1];
    double dnB2 = tb[Ne2+1][1];
    int idx_nB1 = static_cast<int>((nB)/dnB1);
    int idx_nB2 = static_cast<int>((nB)/dnB2);
    // avoid overflow and underflow
    idx_nB1 = std::min(deltaf_coeff_NEOSBQS_table_length_nB_ - 2, idx_nB1);
    idx_nB2 = std::min(deltaf_coeff_NEOSBQS_table_length_nB_ - 2, idx_nB2);
    double nB_frac1 = std::min(
            1., (nB - tb[Ne1+idx_nB1][1])/dnB1);
    double nB_frac2 = std::min(
            1., (nB - tb[Ne2+idx_nB2][1])/dnB2);

    // check
    //cout << "ed = " << Edec
    //     << ", e0 = " << tb[Ne1][0]
    //     << ", e1 = " << tb[Ne2][0]
    //     << ", efrac = " << e_frac
    //     << ", nB = " << nB
    //     << ", nB1_0 = " << tb[Ne1+idx_nB1][1]
    //     << ", nB1_1 = " << tb[Ne1+idx_nB1+1][1]
    //     << ", nB_frac1 = " << nB_frac1
    //     << ", nB2_0 = " << tb[Ne2+idx_nB2][1]
    //     << ", nB2_1 = " << tb[Ne2+idx_nB2+1][1]
    //     << ", nB_frac2 = " << nB_frac2
    //     << endl;

    std::vector<double> interpCoeff(3, 0);
    for (int i = 2; i < 5; i++) {
        // c2_hat, zeta_hat, eta_hat
        double temp1 = (
              tb[Ne1+idx_nB1  ][i]*(1 - nB_frac1)
            + tb[Ne1+idx_nB1+1][i]*nB_frac1);
        double temp2 = (
              tb[Ne2+idx_nB2  ][i]*(1 - nB_frac2)
            + tb[Ne2+idx_nB2+1][i]*nB_frac2);

        interpCoeff[i-2] = temp1*(1. - e_frac) + temp2*e_frac;
    }
    visCoefficients[0] = 1./interpCoeff[1];
    visCoefficients[1] = 1./3. - interpCoeff[0];
    visCoefficients[2] = interpCoeff[2];
}


void FSSW::get22momNEOSBQSCoefficients(const double Edec, const double nB,
                                       std::vector<double> &visCoefficients) {
    const std::vector<std::vector<double>> &tb = *deltaf_coeff_22mom_NEOSBQS_tb_;
    visCoefficients.resize(6, 0.);
    int idx_e = static_cast<int>((Edec - tb[0][0])
                                 /deltaf_coeff_NEOSBQS_table_de_);
    // avoid overflow and underflow
    idx_e = std::max(
        0, std::min(deltaf_coeff_NEOSBQS_table_length_e_ - 2, idx_e));
    int Ne1 = idx_e*deltaf_coeff_NEOSBQS_table_length_e_;
    int Ne2 = (idx_e+1)*deltaf_coeff_NEOSBQS_table_length_e_;
    double e_frac = ((Edec - tb[Ne1][0])
                     /deltaf_coeff_NEOSBQS_table_de_);

    double dnB1 = tb[Ne1+1][1];
    double dnB2 = tb[Ne2+1][1];
    int idx_nB1 = static_cast<int>((nB)/dnB1);
    int idx_nB2 = static_cast<int>((nB)/dnB2);
    // avoid overflow and underflow
    idx_nB1 = std::min(deltaf_coeff_NEOSBQS_table_length_nB_ - 2, idx_nB1);
    idx_nB2 = std::min(deltaf_coeff_NEOSBQS_table_length_nB_ - 2, idx_nB2);
    double nB_frac1 = std::min(
            1., (nB - tb[Ne1+idx_nB1][1])/dnB1);
    double nB_frac2 = std::min(
            1., (nB - tb[Ne2+idx_nB2][1])/dnB2);

    // check
    //cout << "ed = " << Edec
    //     << ", e0 = " << tb[Ne1][0]
    //     << ", e1 = " << tb[Ne2][0]
    //     << ", efrac = " << e_frac
    //     << ", nB = " << nB
    //     << ", nB1_0 = " << tb[Ne1+idx_nB1][1]
    //     << ", nB1_1 = " << tb[Ne1+idx_nB1+1][1]
    //     << ", nB_frac1 = " << nB_frac1
    //     << ", nB2_0 = " << tb[Ne2+idx_nB2][1]
    //     << ", nB2_1 = " << tb[Ne2+idx_nB2+1][1]
    //     << ", nB_frac2 = " << nB_frac2
    //     << endl;

    std::vector<double> interpCoeff(6, 0);
    for (int i = 2; i < 8; i++) {
        double temp1 = (
              tb[Ne1+idx_nB1  ][i]*(1 - nB_frac1)
            + tb[Ne1+idx_nB1+1][i]*nB_frac1);
        double temp2 = (
              tb[Ne2+idx_nB2  ][i]*(1 - nB_frac2)
            + tb[Ne2+idx_nB2+1][i]*nB_frac2);

        interpCoeff[i-2] = temp1*(1. - e_frac) + temp2*e_frac;
    }

    for (int i = 0; i < 6; i++)
        visCoefficients[i] = interpCoeff[i];
}


void FSSW::load_deltaf_qmu_coeff_table(string filename) {
    ifstream table(filename.c_str());
    deltaf_qmu_coeff_table_length_T = 150;
    deltaf_qmu_coeff_table_length_mu = 100;
    delta_qmu_coeff_table_T0 = 0.05;
    delta_qmu_coeff_table_mu0 = 0.0;
    delta_qmu_coeff_table_dT = 0.001;
    delta_qmu_coeff_table_dmu = 0.007892;

    deltaf_qmu_coeff_tb = new double* [deltaf_qmu_coeff_table_length_T];
    for (int i = 0; i < deltaf_qmu_coeff_table_length_T; i++) {
        deltaf_qmu_coeff_tb[i] = new double [deltaf_qmu_coeff_table_length_mu];
    }

    // load 2D table
    double dummy;
    for (int j = 0; j < deltaf_qmu_coeff_table_length_mu; j++) {
        for (int i = 0; i < deltaf_qmu_coeff_table_length_T; i++) {
            table >> dummy >> dummy >> deltaf_qmu_coeff_tb[i][j];
        }
    }
    table.close();
}


double FSSW::get_deltaf_qmu_coeff(double T, double muB) {
    int idx_T = static_cast<int>((T - delta_qmu_coeff_table_T0)
                                 /delta_qmu_coeff_table_dT);
    int idx_mu = static_cast<int>((muB - delta_qmu_coeff_table_mu0)
                                  /delta_qmu_coeff_table_dmu);
    double x_fraction = ((T - delta_qmu_coeff_table_T0)
                         /delta_qmu_coeff_table_dT - idx_T);
    double y_fraction = ((muB - delta_qmu_coeff_table_mu0)
                         /delta_qmu_coeff_table_dmu - idx_mu); 

    //avoid overflow
    if (idx_mu > deltaf_qmu_coeff_table_length_mu - 2) {
        return(1e30);
    }
    if (idx_T > deltaf_qmu_coeff_table_length_T - 2) {
        return(1e30);
    }

    // avoid underflow
    if (idx_mu < 0) {
        return(1e30);
    }
    if (idx_T < 0) {
        return(1e30);
    }

    double f1 = deltaf_qmu_coeff_tb[idx_T][idx_mu];
    double f2 = deltaf_qmu_coeff_tb[idx_T][idx_mu+1];
    double f3 = deltaf_qmu_coeff_tb[idx_T+1][idx_mu+1];
    double f4 = deltaf_qmu_coeff_tb[idx_T+1][idx_mu];
    double coeff = (  f1*(1. - x_fraction)*(1. - y_fraction)
                    + f2*(1. - x_fraction)*y_fraction 
                    + f3*x_fraction*y_fraction
                    + f4*x_fraction*(1. - y_fraction));  // 1/fm^3
    return(coeff);
}


void FSSW::initialize_special_function_arrays() {
    if (echoLevel_ > 0) {
        messager_.info("Initializing special function arrays ... ");
    }
    sf_expint_truncate_order = 10;
    sf_x_min = 0.5;
    sf_x_max = 400;
    sf_dx = 0.05;
    sf_tb_length = static_cast<int>((sf_x_max - sf_x_min)/sf_dx) + 1;
    sf_bessel_Kn = new double* [sf_tb_length];
    if (bINCLUDE_DIFFUSION_DELTAF) {
        sf_expint_En = new double* [sf_tb_length];
    }
    for (int i = 0; i < sf_tb_length; i++) {
        sf_bessel_Kn[i] = new double [3];

        double sf_x = sf_x_min + i*sf_dx;

        if (bINCLUDE_BULK_DELTAF) {
            sf_bessel_Kn[i][0] = gsl_sf_bessel_K1(sf_x);     // store K_1
            sf_bessel_Kn[i][2] = gsl_sf_bessel_Kn(3, sf_x);     // store K_3
        } else {
            sf_bessel_Kn[i][0] = 0.0;
            sf_bessel_Kn[i][2] = 0.0;
        }

        sf_bessel_Kn[i][1] = gsl_sf_bessel_Kn(2, sf_x);  // store K_2

        if (bINCLUDE_DIFFUSION_DELTAF) {
            sf_expint_En[i] = new double [sf_expint_truncate_order-1];
            sf_expint_En[i][0] = gsl_sf_expint_E2(sf_x);     // store E_2
            for (int k = 1; k < sf_expint_truncate_order-1; k++) {
                sf_expint_En[i][k] = gsl_sf_expint_En(2*k+2, sf_x);
            }
        }
    }
}


double FSSW::get_special_function_K3(double arg) {
    double results;
    if (arg < sf_x_min || arg > sf_x_max-sf_dx) {
        if (AMOUNT_OF_OUTPUT > 5) {
            cout << "FSSW::get_special_function_K3: "
                 << "out of the table bound!" << endl;
            cout << "sf_x_min = " << sf_x_min << ", sf_x_max = " << sf_x_max
                 << ", arg = " << arg << endl;
        }
        results = gsl_sf_bessel_Kn(3, arg);
    } else {
        int idx = static_cast<int>((arg - sf_x_min)/sf_dx);
        double fraction = (arg - sf_x_min - idx*sf_dx)/sf_dx;
        results = ((1. - fraction)*sf_bessel_Kn[idx][2]
                    + fraction*sf_bessel_Kn[idx+1][2]);
    }
    return(results);
}


double FSSW::get_special_function_K2(double arg) {
    double results;
    if (arg < sf_x_min || arg > sf_x_max-sf_dx) {
        if (AMOUNT_OF_OUTPUT > 5) {
            cout << "FSSW::get_special_function_K2: "
                 << "out of the table bound!" << endl;
            cout << "sf_x_min = " << sf_x_min << ", sf_x_max = " << sf_x_max
                 << ", arg = " << arg << endl;
        }
        results = gsl_sf_bessel_Kn(2, arg);
    } else {
        int idx = static_cast<int>((arg - sf_x_min)/sf_dx);
        double fraction = (arg - sf_x_min - idx*sf_dx)/sf_dx;
        results = ((1. - fraction)*sf_bessel_Kn[idx][1]
                    + fraction*sf_bessel_Kn[idx+1][1]);
    }
    return(results);
}


double FSSW::get_special_function_K1(double arg) {
    double results;
    if (arg < sf_x_min || arg > sf_x_max-sf_dx) {
        if (AMOUNT_OF_OUTPUT > 5) {
            cout << "FSSW::get_special_function_K1: "
                 << "out of the table bound!" << endl;
            cout << "sf_x_min = " << sf_x_min << ", sf_x_max = " << sf_x_max
                 << ", arg = " << arg << endl;
        }
        results = gsl_sf_bessel_K1(arg);
    } else {
        int idx = static_cast<int>((arg - sf_x_min)/sf_dx);
        double fraction = (arg - sf_x_min - idx*sf_dx)/sf_dx;
        results = ((1. - fraction)*sf_bessel_Kn[idx][0]
                    + fraction*sf_bessel_Kn[idx+1][0]);
    }
    return(results);
}


void FSSW::get_special_function_En(
                                double arg, std::vector<double> &results) {
    if (arg < sf_x_min || arg > sf_x_max-sf_dx) {
        if (AMOUNT_OF_OUTPUT > 5) {
            cout << "FSSW::get_special_function_En: "
                 << "out of the table bound!" << endl;
            cout << "sf_x_min = " << sf_x_min << ", sf_x_max = " << sf_x_max
                 << ", arg = " << arg << endl;
        }
        results[0] = gsl_sf_expint_E2(arg);
        for (int i = 1; i < sf_expint_truncate_order-1; i++) {
            results[i] = gsl_sf_expint_En(2*i+2, arg);
        }
    } else {
        int idx = static_cast<int>((arg - sf_x_min)/sf_dx);
        double fraction = (arg - sf_x_min - idx*sf_dx)/sf_dx;
        for (int i = 0; i < sf_expint_truncate_order-1; i++) {
            results[i] = ((1. - fraction)*sf_expint_En[idx][i] 
                          + fraction*sf_expint_En[idx+1][i]);
        }
    }
}


void FSSW::check_samples_in_memory() {
    cout << "check samples in memory ... " << endl;
    cout << "number of events: " << Hadron_list->size() << endl;
    for (unsigned int i = 0; i < Hadron_list->size(); i++) {
        cout << "event " << i << ": number of particles = "
             << (*Hadron_list)[i]->size() << endl;
        for (unsigned int j = 0; j < (*Hadron_list)[i]->size(); j++) {
            cout << "particle " << j
                 << " pid = " << (*(*Hadron_list)[i])[j].pid
                 << " mass = " << (*(*Hadron_list)[i])[j].mass
                 << endl;
        }
    }
}


void FSSW::perform_resonance_feed_down(
                    vector< vector<iSS_Hadron>* >* input_particle_list) {
    if (echoLevel_ > 0) {
        cout << "perform resonance decays... " << endl;
    }
    // loop over events
    unsigned int nev = input_particle_list->size();
    vector<iSS_Hadron> temp_list;
    vector<iSS_Hadron> daughter_list;
    for (unsigned int ievent = 0; ievent < nev; ievent++) {
        // the event's primaries; unstable daughters are appended to them
        vector<iSS_Hadron> *event_list = (*input_particle_list)[ievent];
        temp_list.assign(event_list->begin(), event_list->end());
        event_list->clear();
        // perform resonance decays
        for (unsigned int ipart = 0; ipart < temp_list.size(); ipart++) {
            daughter_list.clear();
            if (!decayer_ptr_->perform_decays(&temp_list[ipart],
                                              &daughter_list)) {
                event_list->push_back(temp_list[ipart]);   // no channel open
                continue;
            }
            for (auto &daughter : daughter_list) {
                if (decayer_ptr_->check_particle_stable(&daughter) == 1) {
                    event_list->push_back(daughter);
                } else {
                    temp_list.push_back(daughter);
                }
            }
        }
    }
}


void FSSW::addSpectatorsToHadronList() {
    cout << "Add spectators to the hadron list... " << endl;
    // loop over events
    unsigned int nev = Hadron_list->size();
    for (unsigned int ievent = 0; ievent < nev; ievent++) {
        auto spectatorList = spectators_ptr_->getSpectatorList();
        for (auto ispec: spectatorList) {
            (*Hadron_list)[ievent]->push_back(ispec);
            if (ievent < primary_list_.size())
                primary_list_[ievent].push_back(ispec);
        }
    }
}


double FSSW::get_deltaf_bulk(
        const double mass, const double pdotu, const double bulkPi,
        const double Tdec, const int sign, const int baryon,
        const int strange, const int charge,
        const double f0, const double *bulkvisCoefficients) {
    if (!bINCLUDE_BULK_DELTAF) return(0.0);
    double delta_f_bulk = 0.0;
    if (bulk_deltaf_kind_ == 0) {
        delta_f_bulk = (-(1. - sign*f0)*bulkPi
                        *(  bulkvisCoefficients[0]*mass*mass
                          + bulkvisCoefficients[1]*pdotu
                          + bulkvisCoefficients[2]*pdotu*pdotu));
    } else if (bulk_deltaf_kind_ == 1) {
        double E_over_T = pdotu/Tdec;
        double mass_over_T = mass/Tdec;
        delta_f_bulk = (- 1.0*(1. - sign*f0)*bulkvisCoefficients[0]
                        *(mass_over_T*mass_over_T/(3.*E_over_T)
                          - bulkvisCoefficients[1]*E_over_T)*bulkPi);
    } else if (bulk_deltaf_kind_ == 2) {
        double E_over_T = pdotu/Tdec;
        delta_f_bulk = (- 1.*(1. - sign*f0)*bulkPi
                *(- bulkvisCoefficients[0] + bulkvisCoefficients[1]*E_over_T));
    } else if (bulk_deltaf_kind_ == 3) {
        double E_over_T = pdotu/Tdec;
        delta_f_bulk = (- 1.*(1. - sign*f0)*bulkPi/sqrt(E_over_T)
                *(- bulkvisCoefficients[0] + bulkvisCoefficients[1]*E_over_T));
    } else if (bulk_deltaf_kind_ == 4) {
        double E_over_T = pdotu/Tdec;
        delta_f_bulk = (- 1.*(1. - sign*f0)*bulkPi
                *(bulkvisCoefficients[0] - bulkvisCoefficients[1]/E_over_T));
    } else if (bulk_deltaf_kind_ == 11) {
        // OSU 14-moment
        delta_f_bulk = ((1. - sign*f0)*bulkPi*(
                          bulkvisCoefficients[0]*mass*mass
                        + bulkvisCoefficients[1]*baryon*pdotu
                        + bulkvisCoefficients[2]*pdotu*pdotu));
    } else if (bulk_deltaf_kind_ == 20) {
        // WSU 22-moment NEoS BQS
        delta_f_bulk = ((1. - sign*f0)*bulkPi*(
                          mass*mass*bulkvisCoefficients[2]
                        + pdotu*(  baryon*bulkvisCoefficients[3]
                                 + strange*bulkvisCoefficients[4]
                                 + charge*bulkvisCoefficients[5])
                        + pdotu*pdotu*(  bulkvisCoefficients[1]
                                       - bulkvisCoefficients[2])));
    } else if (bulk_deltaf_kind_ == 21) {
        // WSU Chapman-Enskog NEoS BQS
        double E_over_T = pdotu/Tdec;
        double mass_over_T = mass/Tdec;
        delta_f_bulk = (- 1.0*(1. - sign*f0)*bulkvisCoefficients[0]
                        *(mass_over_T*mass_over_T/(3.*E_over_T)
                          - bulkvisCoefficients[1]*E_over_T)*bulkPi);
    }
    return(delta_f_bulk);
}


int FSSW::sample_momemtum_from_a_fluid_cell(
        RandomUtil::Random &ran_gen,
        const MomentumSamplerShell &momentum_sampler,
        const double mass, const int sign,
        const int baryon, const int strange, const int charge,
        const FO_surf_LRF *surf,
        const double *visCoefficients,
        const double deltaf_qmu_coeff,
        double &pT, double &phi, double &y_minus_eta_s
        ) {
    const double Tdec = surf->Tdec;
    const double mu = std::min(mass, static_cast<double>(baryon*surf->muB
                                                         + strange*surf->muS
                                                         + charge*surf->muQ));
    const double deltaf_prefactor = (
                            1.0/(2.0*Tdec*Tdec*(surf->Edec + surf->Pdec)));
    const double prefactor_qmu = surf->Bn/(surf->Edec + surf->Pdec);
    const double dsigam_fac = (std::abs(surf->da_mu_LRF[0])
                            + sqrt(  surf->da_mu_LRF[1]*surf->da_mu_LRF[1]
                                   + surf->da_mu_LRF[2]*surf->da_mu_LRF[2]
                                   + surf->da_mu_LRF[3]*surf->da_mu_LRF[3]));
    int tries = 1;
    const int maximum_impatience = 5000;
    while (tries < maximum_impatience) {
        // refer to calculate_dNArrays function to see how
        // the rate is calculated
        // Basically it is "just Cooper-Frye"

        double p_mag = momentum_sampler.Sample_a_momentum(mass, Tdec, mu,
                                                                sign);
        double phi_candidate = 2*M_PI*ran_gen.rand_uniform();
        double cos_theta = 2.*ran_gen.rand_uniform() - 1.;
        double sin_theta = sqrt(1. - cos_theta*cos_theta);
        double pT_candidate = p_mag*sin_theta;

        double px = pT_candidate*cos(phi_candidate);
        double py = pT_candidate*sin(phi_candidate);

        double p0 = sqrt(mass*mass + p_mag*p_mag);
        double pz = p_mag*cos_theta;

        double pdsigma = (  p0*surf->da_mu_LRF[0] + px*surf->da_mu_LRF[1]
                          + py*surf->da_mu_LRF[2] + pz*surf->da_mu_LRF[3]);

        double f0 = 1./(exp((p0 - mu)/Tdec) + sign);

        // delta f for shear viscosity
        double delta_f_shear = 0.;
        if (bINCLUDE_SHEAR_DELTAF) {
            double Wfactor = (
                px*px*surf->piLRF_xx + 2.*px*py*surf->piLRF_xy
                + 2.*px*pz*surf->piLRF_xz
                + py*py*surf->piLRF_yy + 2.*py*pz*surf->piLRF_yz
                + pz*pz*(- surf->piLRF_xx - surf->piLRF_yy));
            if (NEoS_deltaf_kind_ == 1) {
                delta_f_shear = (
                    (1. - sign*f0)*Wfactor/(2.*visCoefficients[2])
                    /(p0*Tdec));
            } else if (NEoS_deltaf_kind_ == 0) {
                delta_f_shear = (1. - sign*f0)*Wfactor*visCoefficients[0];
            } else {
                delta_f_shear = (1. - sign*f0)*Wfactor*deltaf_prefactor;
            }
        }

        // delta f for bulk viscosity
        double delta_f_bulk = 0.;
        if (bINCLUDE_BULK_DELTAF) {
            double bulkPi = 0.;
            if (bulk_deltaf_kind_ == 11 || bulk_deltaf_kind_ == 21
                || bulk_deltaf_kind_ == 20) {
                bulkPi = surf->bulkPi;         // GeV/fm^3
            } else if (bulk_deltaf_kind_ == 1) {
                bulkPi = surf->bulkPi/hbarC;   // 1/fm^4
            }
            delta_f_bulk = get_deltaf_bulk(mass, p0, bulkPi, Tdec, sign,
                                           baryon, strange, charge,
                                           f0, visCoefficients);
        }

        // delta f for diffusion
        double delta_f_qmu = 0.0;
        if (bINCLUDE_DIFFUSION_DELTAF) {
            double qmufactor = (- px*surf->qmuLRF_x - py*surf->qmuLRF_y
                                - pz*surf->qmuLRF_z);
            delta_f_qmu = ((1. - sign*f0)*(prefactor_qmu - baryon/p0)
                           *qmufactor/deltaf_qmu_coeff);
        }

        double fact1 = pdsigma/p0/dsigam_fac;
        double fact2 = (1. + delta_f_shear + delta_f_bulk + delta_f_qmu)/2.;
        fact1 = std::max(0., std::min(1., fact1));
        fact2 = std::max(0., std::min(1., fact2));
        double accept_prob = fact1*fact2;

        if (ran_gen.rand_uniform() < accept_prob) {
            // accept the sample
            // now we need to boost the momentum to the lab frame
            VecD4 pLRF = {p0, px, py, pz};
            // (u^0 from the normalization: the floats of u_tz give
            // u.u = 1 only to gamma^2*6e-8, off by O(1) at |eta_s| ~ 8)
            VecD4 umu = {0., surf->u_tz[1], surf->u_tz[2], surf->u_tz[3]};
            umu[0] = sqrt(1. + umu[1]*umu[1] + umu[2]*umu[2] + umu[3]*umu[3]);
            VecD4 pLab = {0., 0., 0., 0.};
            boost_vector_back_to_lab_frame(pLRF, pLab, umu);

            // assigned to the return variables
            // (asinh: no difference E - p^z, which rounds to 0 far forward)
            pT = sqrt(pLab[1]*pLab[1] + pLab[2]*pLab[2]);
            phi = atan2(pLab[2], pLab[1]);
            y_minus_eta_s = asinh(pLab[3]/sqrt(mass*mass + pT*pT)) - surf->eta;
            return(1);
        }
        tries++;
    }
    return(0);
}


iSS_Hadron FSSW::make_sampled_particle(
                const FO_surf_LRF *surf, const int particle_monval,
                const double mass, const double pT, const double phi,
                const double y_minus_eta_s, const double eta_s) const {
    double rapidity_y = y_minus_eta_s + eta_s;

    const double px = pT*cos(phi);
    const double py = pT*sin(phi);
    const double mT = sqrt(mass*mass + pT*pT);
    const double p_z = mT*sinh(rapidity_y);
    const double E = mT*cosh(rapidity_y);
    const double z = surf->tau*sinh(eta_s);
    const double t = surf->tau*cosh(eta_s);

    iSS_Hadron temp_hadron;
    temp_hadron.pid        = particle_monval;
    temp_hadron.mass       = mass;
    temp_hadron.E          = E;
    temp_hadron.px         = px;
    temp_hadron.py         = py;
    temp_hadron.pz         = p_z;
    temp_hadron.t          = t;
    temp_hadron.x          = surf->xpt;
    temp_hadron.y          = surf->ypt;
    temp_hadron.z          = z;
    return temp_hadron;
}


void FSSW::add_one_sampled_particle(
                const int repeated_sampling_idx, const FO_surf_LRF *surf,
                const int particle_monval, const double mass,
                const double pT, const double phi,
                const double y_minus_eta_s, const double eta_s) {
    (*Hadron_list)[repeated_sampling_idx-1]->push_back(make_sampled_particle(
        surf, particle_monval, mass, pT, phi, y_minus_eta_s, eta_s));
}


// this function boost a 4-vector from the fluid local rest frame to
// the lab frame. The fluid velocity is u^\mu.
void FSSW::boost_vector_back_to_lab_frame(
                            VecD4 &p_LRF, VecD4 &p_lab, VecD4 &umu) const {
    double p_dot_u = 0.;
    for (int i = 1; i < 4; i++)
        p_dot_u += p_LRF[i]*umu[i];

    p_lab[0] = p_LRF[0]*umu[0] + p_dot_u;
    for (int i = 1; i < 4; i++)
        p_lab[i] = p_LRF[i] + (p_dot_u/(umu[0] + 1) + p_LRF[0])*umu[i];
}


double FSSW::bilinearInterp(std::vector<std::vector<double>>&mat,
                            int idx_e1, int idx_e2, int idx_nB1, int idx_nB2,
                            double x_fraction, double y_fraction) {
    double f1 = mat[idx_e1][idx_nB1];
    double f2 = mat[idx_e1][idx_nB2];
    double f3 = mat[idx_e2][idx_nB2];
    double f4 = mat[idx_e2][idx_nB1];
    double f = (  f1*(1. - x_fraction)*(1. - y_fraction)
                + f2*(1. - x_fraction)*y_fraction
                + f3*x_fraction*y_fraction
                + f4*x_fraction*(1. - y_fraction));
    return(f);
}


void FSSW::computeAvgTotalEnergyMomentum() {
    std::vector<std::vector<double>> PmuList;
    std::vector<std::vector<double>> ChargesList;
    for (auto const &ev_i: (*Hadron_list)) {
        std::vector<double> totalPmu(4, 0.);
        std::vector<double> totalCharges(3, 0.);
        for (auto &part_i: (*ev_i)) {
            totalPmu[0] += part_i.E;
            totalPmu[1] += part_i.px;
            totalPmu[2] += part_i.py;
            totalPmu[3] += part_i.pz;
            int idx = getParticleInfo(part_i.pid);
            totalCharges[0] += particles[idx].baryon;
            totalCharges[1] += particles[idx].charge;
            totalCharges[2] += particles[idx].strange;
        }
        PmuList.push_back(totalPmu);
        ChargesList.push_back(totalCharges);
    }
    int nev = 0;
    std::vector<double> Pmu_avg(4, 0);
    std::vector<double> Pmu_err(4, 0);
    std::vector<double> nQ_avg(3, 0);
    std::vector<double> nQ_err(3, 0);
    messager_.info("Averaged total energy and momentum:");
    for (int i = 0; i < 4; i++) {
        Pmu_avg[i] = Pmu_avg[i]/nev;
        Pmu_err[i] = sqrt((Pmu_err[i]/nev - Pmu_avg[i]*Pmu_avg[i])/nev);
        messager_ << "<P[" << i << "]> = " << Pmu_avg[i] << " +/- "
                  << Pmu_err[i] << " GeV.";
        messager_.flush("info");
    }
    messager_.info("Averaged total conserved charges:");
    for (int i = 0; i < 3; i++) {
        nQ_avg[i] = nQ_avg[i]/nev;
        nQ_err[i] = sqrt((nQ_err[i]/nev - nQ_avg[i]*nQ_avg[i])/nev);
        messager_ << "<nQ[" << i << "]> = " << nQ_avg[i] << " +/- "
                  << nQ_err[i] << ".";
        messager_.flush("info");
    }
}


int FSSW::getParticleInfo(const int monval) const {
    for (unsigned int i = 0; i < particles.size(); i++) {
        if (monval == particles[i].monval) {
            return(i);
        }
    }
    return(0);
}
