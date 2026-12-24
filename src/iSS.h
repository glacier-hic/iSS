#ifndef ISS_H
#define ISS_H

#include <string>
#include <vector>
#include <memory>
#include <functional>

#include "data_struct.h"
#include "ParameterReader.h"
#include "readindata.h"
#include "emissionfunction.h"
#include "Random.h"
#include "pretty_ostream.h"
#include "FSSW.h"
#include "spin_polarization.h"

class iSS {
 private:
    const std::string path_;
    const std::string table_path_;
    const std::string particle_table_path_;
    const std::string surface_filename_;

    std::vector<FO_surf> FOsurf_array_;
    std::vector<FO_surf_LRF> FOsurf_LRF_array_;
    //! The last surface's boosted cells, which clear() sets aside for
    //! getSurfaceCellsFromSource: it writes the next surface over them
    //! instead of constructing a million cells one by one (~25 ms). The
    //! same memory as the capacity FOsurf_LRF_array_ kept before.
    std::vector<FO_surf_LRF> FOsurf_LRF_spare_;
    bool spare_LRF_cells_ = false;
    std::vector<float> FOsurf_Tmunu_;
    std::vector<float> FOsurf_Q_;
    std::shared_ptr<RandomUtil::Random> ran_gen_ptr_;

    int echoLevel_;

    int flag_PCE_;
    AfterburnerType afterburner_type_;

    long randomSeed_;

    std::vector<particle_info> particle_;

    std::unique_ptr<EmissionFunctionArray> efa_;
    std::unique_ptr<FSSW> spectra_sampler_;

    std::unique_ptr<SpinPolarization> polarizor;

    pretty_ostream messager;

 public:
    iSS(std::string path, std::string table_path="iSS_tables",
        std::string particle_table_path="iSS_tables",
        std::string inputfile="iSS_parameters.dat",
        std::string surface_filename="surface.dat");
    ~iSS();

    ParameterReader *paraRdr_ptr;

    void set_random_seed();
    void set_random_seed(int randomSeed_in);

    void perform_checks();
    void construct_Tmunu_from_particle_samples();

    int shell();
    int read_in_FO_surface();
    void getSurfaceCellFromJETSCAPE(std::vector<FO_surf> &FOsurf_arr);
    //! The same from a source of cells instead of an array: cell_at(i, cell)
    //! writes cell i of the n_cells of the surface into a cell that was
    //! reset (any thread, any order).  Each cell goes through the steps of
    //! getSurfaceCellFromJETSCAPE at once, so the sampler gets the same
    //! cells in the same order and no array of the whole surface is built;
    //! where a step needs the whole surface (the checks, partial chemical
    //! equilibrium, a sampler that reads the cells unboosted, or
    //! ISS_SURFACE_ARRAY=1) the array is built and handed on as before.
    void getSurfaceCellsFromSource(
        long n_cells, const std::function<void(long, FO_surf &)> &cell_at);
    int generate_samples();
    void compute_spin_polarization();

    int get_number_of_sampled_events() {
        if (paraRdr_ptr->getVal("MC_sampling") == 4) {
            return(spectra_sampler_->get_number_of_sampled_events());
        } else {
            return(efa_->get_number_of_sampled_events());
        }
    };

    int get_number_of_particles(int iev) {
        if (paraRdr_ptr->getVal("MC_sampling") == 4) {
            return(spectra_sampler_->get_number_of_particles(iev));
        } else {
            return(efa_->get_number_of_particles(iev));
        }
    };

    iSS_Hadron get_hadron(int iev, int ipart) {
        if (paraRdr_ptr->getVal("MC_sampling") == 4) {
            return(spectra_sampler_->get_hadron(iev, ipart));
        } else {
            return(efa_->get_hadron(iev, ipart));
        }
    };

    std::vector<iSS_Hadron>* get_hadron_list_iev(const int iev) {
        if (paraRdr_ptr->getVal("MC_sampling") == 4) {
            return(spectra_sampler_->get_hadron_list_iev(iev));
        } else {
            return(efa_->get_hadron_list_iev(iev));
        }
    }

    //! keep_primaries (MC_sampling = 4): the samples whose undecayed hadrons
    //! were kept (the first N), and one of them
    int get_number_of_primary_samples() {
        if (paraRdr_ptr->getVal("MC_sampling") == 4 && spectra_sampler_) {
            return(spectra_sampler_->get_number_of_primary_samples());
        }
        return(0);
    }

    std::vector<iSS_Hadron>* get_primary_list_iev(const int iev) {
        return(spectra_sampler_->get_primary_list_iev(iev));
    }

    void clear();

    // this function transform all the variables to local rest frame of the
    // fluid cell and trasform them to the t-z coordinate
    //! FOsurf_LRF_array_ emptied, with the storage clear() set aside back
    //! in it (for the surfaces that do not come from a source of cells)
    void empty_LRF_array();
    bool cell_to_local_rest_frame(const FO_surf &surf_i,
                                  FO_surf_LRF &surf_LRF_i) const;
    void transform_to_local_rest_frame(
                std::vector<FO_surf> &FOsurf_ptr,
                std::vector<FO_surf_LRF> &FOsurf_LRF_ptr);
    void computeFOSurfTmunu(std::vector<FO_surf> &FOsurf_ptr);
    void getParticleQuantumNumbers(long monval, std::array<int, 3> &Qarr);
};


#endif  // ISS_H
