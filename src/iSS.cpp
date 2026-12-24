
#include <memory>
#include <algorithm>
#include <cstdlib>
#include <iomanip>

#include "Table.h"
#include "arsenal.h"
#include "iSS.h"
#include <iterator>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "Random.h"
#include "data_struct.h"
#include "Histogram.h"

using iSS_data::Vec4;

iSS::iSS(std::string path, std::string table_path,
         std::string particle_table_path, std::string inputfile,
         std::string surface_filename) :
        path_(path), table_path_(table_path),
        particle_table_path_(particle_table_path),
        surface_filename_(surface_filename) {

    flag_PCE_ = 0;
    paraRdr_ptr = new ParameterReader;
    paraRdr_ptr->readFromFile(inputfile);
    echoLevel_ = paraRdr_ptr->getVal("JSechoLevel", 1);
}


iSS::~iSS() {
    clear();
    delete paraRdr_ptr;
}


void iSS::clear() {
    FOsurf_array_.clear();
    if (spare_LRF_cells_ && !FOsurf_LRF_array_.empty()) {
        // kept as they are for the next surface from a source of cells
        FOsurf_LRF_spare_.swap(FOsurf_LRF_array_);
    }
    FOsurf_LRF_array_.clear();
    FOsurf_Tmunu_.clear();
    // the decay channels are allocated by read_FOdata::read_resonances_list
    // and owned here; the copies in the samplers do not use them
    for (auto &particle_i : particle_) {
        for (auto *channel : particle_i.decay_channels) delete channel;
    }
    particle_.clear();
}


int iSS::shell() {
    int status = read_in_FO_surface();
    if (status != 0) {
        messager << "Some errors happened in reading in the hyper-surface";
        messager.flush("error");
        exit(-1);
    }

    if (paraRdr_ptr->getVal("calculate_polarization", 0) == 1) {
        compute_spin_polarization();
    }

    if (paraRdr_ptr->getVal("MC_sampling") != 0) {
        set_random_seed();
        status = generate_samples();
        if (status != 0) {
            messager << "Some errors happened in generating particle samples";
            messager.flush("error");
            exit(-1);
        }
        return(0);
    }
    return(0);
}


void iSS::perform_checks() {
    messager.info("Performing checks for the samples ...");
    construct_Tmunu_from_particle_samples();
    Histogram hist_pion(0., 5., 100);
    Histogram hist_proton(0., 5., 100);
    int nev = get_number_of_sampled_events();
    for (int iev = 0; iev < nev; iev++) {
        int npart = get_number_of_particles(iev);
        for (int ipart = 0; ipart < npart; ipart++) {
            iSS_Hadron part_i = get_hadron(iev, ipart);
            //double p[4] = {part_i.E, part_i.px, part_i.py, part_i.pz};
            if (part_i.pid == 211) {
                double pT = sqrt(part_i.px*part_i.px + part_i.py*part_i.py);
                hist_pion.fill(pT, 1.);
            } else if (part_i.pid == 2212) {
                double pT = sqrt(part_i.px*part_i.px + part_i.py*part_i.py);
                hist_proton.fill(pT, 1.);
            }
        }
        hist_pion.add_an_event();
        hist_proton.add_an_event();
    }
    hist_pion.output_histogram("check_211_spectra.dat");
    hist_proton.output_histogram("check_2212_spectra.dat");
}


void iSS::empty_LRF_array() {
    spare_LRF_cells_ = false;
    if (FOsurf_LRF_spare_.capacity() > FOsurf_LRF_array_.capacity()) {
        FOsurf_LRF_array_.swap(FOsurf_LRF_spare_);
    }
    std::vector<FO_surf_LRF>().swap(FOsurf_LRF_spare_);
    FOsurf_LRF_array_.clear();
}


void iSS::getSurfaceCellFromJETSCAPE(std::vector<FO_surf> &FOsurf_arr) {
    FOsurf_array_.clear();
    empty_LRF_array();

    echoLevel_ = paraRdr_ptr->getVal("JSechoLevel", 1);
    read_FOdata freeze_out_data(paraRdr_ptr, path_, table_path_,
                                particle_table_path_);
    messager << "total number of cells: " <<  FOsurf_arr.size();
    messager.flush("info");
    if (FOsurf_arr.size() == 0) {
        messager << "No freeze-out fluid cell, exit now ...";
        messager.flush("Warning");
    }

    afterburner_type_ = freeze_out_data.get_afterburner_type();
    freeze_out_data.read_in_chemical_potentials(FOsurf_arr, particle_);
    flag_PCE_ = freeze_out_data.get_flag_PCE();

    // the surface's total T^{mu nu} and charges: printed at echoLevel > 0 and
    // used by perform_checks, otherwise a pass over the surface for nothing
    if (echoLevel_ > 0 || paraRdr_ptr->getVal("perform_checks", 0) == 1) {
        computeFOSurfTmunu(FOsurf_arr);
    }
    if (paraRdr_ptr->getVal("MC_sampling") == 4) {
        freeze_out_data.regulate_surface_cells(FOsurf_arr);
        transform_to_local_rest_frame(FOsurf_arr, FOsurf_LRF_array_);
    } else {
        FOsurf_array_ = FOsurf_arr;
    }
    if (echoLevel_ > 0) {
        messager.info(" -- Read in data finished!");
    }
}


void iSS::getSurfaceCellsFromSource(
        const long n_cells,
        const std::function<void(long, FO_surf &)> &cell_at) {
    echoLevel_ = paraRdr_ptr->getVal("JSechoLevel", 1);
    read_FOdata freeze_out_data(paraRdr_ptr, path_, table_path_,
                                particle_table_path_);
    // ISS_SURFACE_ARRAY=1: the array of the whole surface, as before
    const char *env = getenv("ISS_SURFACE_ARRAY");
    if (   (env != nullptr && env[0] == '1') || echoLevel_ > 0
        || paraRdr_ptr->getVal("perform_checks", 0) == 1
        || paraRdr_ptr->getVal("MC_sampling") != 4
        || freeze_out_data.chemical_potentials_per_cell()) {
        std::vector<FO_surf> cells(n_cells);
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < n_cells; i++) {
            cell_at(i, cells[i]);
        }
        getSurfaceCellFromJETSCAPE(cells);
        return;
    }

    FOsurf_array_.clear();
    // the cells clear() set aside: the first n_cells places are written
    // over below, so only the difference in number is constructed here
    if (FOsurf_LRF_spare_.size() > FOsurf_LRF_array_.size()) {
        FOsurf_LRF_array_.swap(FOsurf_LRF_spare_);
    }
    std::vector<FO_surf_LRF>().swap(FOsurf_LRF_spare_);
    spare_LRF_cells_ = true;
    messager << "total number of cells: " << n_cells;
    messager.flush("info");
    if (n_cells == 0) {
        messager << "No freeze-out fluid cell, exit now ...";
        messager.flush("Warning");
    }

    afterburner_type_ = freeze_out_data.get_afterburner_type();
    // no cell has chemical potentials of its own with these EOSs: this
    // reads the particle list
    std::vector<FO_surf> no_cells;
    freeze_out_data.read_in_chemical_potentials(no_cells, particle_);
    flag_PCE_ = freeze_out_data.get_flag_PCE();
    if (flag_PCE_ != 0) {
        messager << "iSS::getSurfaceCellsFromSource: this EOS needs the "
                 << "whole surface at once";
        messager.flush("error");
        exit(1);
    }

    // regulate_surface_cells' message, once for the surface
    if (paraRdr_ptr->getVal("regulateEOS", 0) == 1) {
        messager.info("Regulate local temperature with pure HRG EoS.");
    }
    // Every thread takes a run of consecutive cells, in thread order, and
    // each cell through the three steps at once: written by the source,
    // regulated, boosted. A thread writes the cells it keeps side by side
    // from its run's first place in the array, which leaves a gap behind
    // every run that dropped cells; the runs are then moved down over the
    // gaps, so the array holds the kept cells in the surface's order.
    FOsurf_LRF_array_.resize(n_cells);
    FO_surf_LRF *lrf = FOsurf_LRF_array_.data();
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif
    std::vector<long> run_first(n_threads, 0);
    std::vector<long> run_kept(n_threads, 0);
    int n_runs = 1;
    #pragma omp parallel num_threads(n_threads)
    {
        int n_team = 1;
        int i_thread = 0;
#ifdef _OPENMP
        n_team = omp_get_num_threads();
        i_thread = omp_get_thread_num();
#endif
        const long first = n_cells*i_thread/n_team;
        const long last = n_cells*(i_thread + 1)/n_team;
        long kept = 0;
        for (long i = first; i < last; i++) {
            FO_surf cell = FO_surf();
            cell_at(i, cell);
            freeze_out_data.regulate_cell(cell);
            FO_surf_LRF cell_LRF;
            if (cell_to_local_rest_frame(cell, cell_LRF)) {
                lrf[first + kept] = std::move(cell_LRF);
                kept++;
            }
        }
        run_first[i_thread] = first;
        run_kept[i_thread] = kept;
        #pragma omp single
        n_runs = n_team;
    }

    // Run r moves down by the cells dropped before it, onto the place
    // where the last cells of run r-1 still lie. So every run first sets
    // its last cells aside (as many as it moves down by), then all runs
    // move the rest down, then the cells set aside follow: no run then
    // writes where another still reads, and the runs can move at once.
    std::vector<long> run_dest(n_runs, 0);
    for (int r = 1; r < n_runs; r++) {
        run_dest[r] = run_dest[r - 1] + run_kept[r - 1];
    }
    const long n_kept = (  n_runs > 0
                         ? run_dest[n_runs - 1] + run_kept[n_runs - 1] : 0);
    std::vector<std::vector<FO_surf_LRF>> aside(n_runs);
    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for schedule(static, 1)
        for (int r = 1; r < n_runs; r++) {
            const long shift = run_first[r] - run_dest[r];
            const long n_aside = std::min(shift, run_kept[r]);
            FO_surf_LRF *run = lrf + run_first[r];
            aside[r].assign(
                std::make_move_iterator(run + run_kept[r] - n_aside),
                std::make_move_iterator(run + run_kept[r]));
        }
        #pragma omp for schedule(static, 1)
        for (int r = 1; r < n_runs; r++) {
            const long n_move = (  run_kept[r]
                                 - static_cast<long>(aside[r].size()));
            if (run_first[r] == run_dest[r]) continue;
            std::move(lrf + run_first[r], lrf + run_first[r] + n_move,
                      lrf + run_dest[r]);
        }
        #pragma omp for schedule(static, 1)
        for (int r = 1; r < n_runs; r++) {
            const long n_aside = static_cast<long>(aside[r].size());
            std::move(aside[r].begin(), aside[r].end(),
                      lrf + run_dest[r] + run_kept[r] - n_aside);
            std::vector<FO_surf_LRF>().swap(aside[r]);
        }
    }
    FOsurf_LRF_array_.resize(n_kept);
}


int iSS::read_in_FO_surface() {
    // no cells set aside for a surface from a file
    spare_LRF_cells_ = false;
    std::vector<FO_surf_LRF>().swap(FOsurf_LRF_spare_);
    echoLevel_ = paraRdr_ptr->getVal("JSechoLevel", 1);
    std::vector<FO_surf> FOsurf_temp;
    read_FOdata freeze_out_data(paraRdr_ptr, path_, table_path_,
                                particle_table_path_);
    freeze_out_data.read_in_freeze_out_data(FOsurf_temp, surface_filename_);
    if (echoLevel_ > 0) {
        messager << "total number of cells: " <<  FOsurf_temp.size();
        messager.flush("info");
    }
    if (FOsurf_temp.size() == 0) {
        messager << "No freeze-out fluid cell, exit now ...";
        messager.flush("Warning");
        exit(1);
    }

    afterburner_type_ = freeze_out_data.get_afterburner_type();
    freeze_out_data.read_in_chemical_potentials(FOsurf_temp, particle_);
    flag_PCE_ = freeze_out_data.get_flag_PCE();

    computeFOSurfTmunu(FOsurf_temp);
    if (paraRdr_ptr->getVal("MC_sampling") == 4) {
        transform_to_local_rest_frame(FOsurf_temp, FOsurf_LRF_array_);
        if (paraRdr_ptr->getVal("calculate_polarization", 0) == 1)
            FOsurf_array_ = FOsurf_temp;
    } else {
        FOsurf_array_ = FOsurf_temp;
    }
    if (echoLevel_ > 0) {
        messager.info(" -- Read in data finished!");
    }
    FOsurf_temp.clear();
    return(0);
}


void iSS::set_random_seed() {
    randomSeed_  = paraRdr_ptr->getVal("randomSeed");
    ran_gen_ptr_ = std::shared_ptr<RandomUtil::Random>(
                                        new RandomUtil::Random(randomSeed_));
}


void iSS::set_random_seed(int randomSeed_in) {
    randomSeed_ = randomSeed_in;
    ran_gen_ptr_ = std::shared_ptr<RandomUtil::Random>(
                                        new RandomUtil::Random(randomSeed_));
}


int iSS::generate_samples() {
    // skip others except for these particle
    Table chosen_particles;
    if (afterburner_type_ == AfterburnerType::SMASH) {
        chosen_particles.loadTableFromFile(
            particle_table_path_ + "/chosen_particles_SMASH.dat");
    } else if (afterburner_type_ == AfterburnerType::UrQMD) {
        chosen_particles.loadTableFromFile(
            particle_table_path_ + "/chosen_particles_urqmd_v3.3+.dat");
    } else {
        chosen_particles.loadTableFromFile(particle_table_path_
                                           + "/chosen_particles_s95p-v1.dat");
    }

    if (echoLevel_ > 0) {
        messager.info("Start computation and generating samples ...");
    }
    if (paraRdr_ptr->getVal("MC_sampling") == 4) {
        spectra_sampler_ = std::unique_ptr<FSSW> (new FSSW(
                    ran_gen_ptr_, &chosen_particles,
                    particle_, FOsurf_LRF_array_, flag_PCE_, paraRdr_ptr,
                    path_, table_path_, afterburner_type_));
        spectra_sampler_->shell();
    } else {
        Table pT_tab(table_path_ + "/bin_tables/pT_gauss_table.dat");
        Table phi_tab(table_path_ + "/bin_tables/phi_gauss_table.dat");
        // eta uniform dist table
        Table eta_tab(table_path_ + "/bin_tables/eta_uni_table.dat");
        //Table eta_tab("tables/eta_gauss_table_30_full.dat");
        efa_ = std::unique_ptr<EmissionFunctionArray> (
            new EmissionFunctionArray(
                ran_gen_ptr_, &chosen_particles, &pT_tab, &phi_tab, &eta_tab,
                particle_, FOsurf_array_, flag_PCE_, paraRdr_ptr,
                path_, table_path_, afterburner_type_));
        efa_->shell();
    }
    return(0);
}


//! One cell boosted to its local rest frame, in the t-z coordinates. false:
//! the cell is dropped (its dsigma^0 is negative there) and surf_LRF_i is
//! not to be used.
bool iSS::cell_to_local_rest_frame(const FO_surf &surf_i,
                                   FO_surf_LRF &surf_LRF_i) const {
    surf_LRF_i.tau = surf_i.tau;
    surf_LRF_i.xpt = surf_i.xpt;
    surf_LRF_i.ypt = surf_i.ypt;
    surf_LRF_i.eta = surf_i.eta;
    surf_LRF_i.Edec = surf_i.Edec;
    surf_LRF_i.Tdec = surf_i.Tdec;
    surf_LRF_i.Pdec = surf_i.Pdec;
    surf_LRF_i.Bn = surf_i.Bn;
    surf_LRF_i.muB = surf_i.muB;
    surf_LRF_i.muS = surf_i.muS;
    surf_LRF_i.muQ = surf_i.muQ;
    surf_LRF_i.bulkPi = surf_i.bulkPi;
    surf_LRF_i.particle_mu_PCE = surf_i.particle_mu_PCE;
    surf_LRF_i.visCoeffs = surf_i.visCoeffs;
    float cosh_eta = cosh(surf_i.eta);
    float sinh_eta = sinh(surf_i.eta);
    float ut = surf_i.u0*cosh_eta + surf_i.u3*sinh_eta;
    float uz = surf_i.u3*cosh_eta + surf_i.u0*sinh_eta;
    float ux = surf_i.u1;
    float uy = surf_i.u2;
    surf_LRF_i.u_tz[0] = ut;
    surf_LRF_i.u_tz[1] = ux;
    surf_LRF_i.u_tz[2] = uy;
    surf_LRF_i.u_tz[3] = uz;
    double LorentzBoost[4][4] = {
        {ut, -ux, -uy, -uz},
        {-ux, 1. + ux*ux/(ut + 1.), ux*uy/(ut + 1.), ux*uz/(ut + 1.)},
        {-uy, ux*uy/(ut + 1.), 1. + uy*uy/(ut + 1.), uy*uz/(ut + 1.)},
        {-uz, ux*uz/(ut + 1.), uy*uz/(ut + 1.), 1. + uz*uz/(ut + 1.)}
    };
    Vec4 da_upper = {
        surf_i.tau*surf_i.da0*cosh_eta - surf_i.da3*sinh_eta,
        -surf_i.tau*surf_i.da1,
        -surf_i.tau*surf_i.da2,
        -surf_i.da3*cosh_eta + surf_i.tau*surf_i.da0*sinh_eta};
    Vec4 da_LRF = {0., 0., 0., 0.};
    //double udotdsimga = surf_i.tau*(
    //    surf_i.u0*surf_i.da0 + surf_i.u1*surf_i.da1 + surf_i.u2*surf_i.da2
    //    + surf_i.u3*surf_i.da3/surf_i.tau);
    //double udotdsimga2 = (ut*da_upper[0] - ux*da_upper[1]
    //                      - uy*da_upper[2] - uz*da_upper[3]);
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            da_LRF[i] += LorentzBoost[i][j]*da_upper[j];
        }
        if (i == 0) {
            surf_LRF_i.da_mu_LRF[i] = da_LRF[i];
        } else {
            surf_LRF_i.da_mu_LRF[i] = -da_LRF[i];
        }
    }
    if (surf_LRF_i.da_mu_LRF[0] < 0) return false;
    //cout << "check: " << udotdsimga << "  " << udotdsimga2 << "  "
    //     << surf_i.da_mu_LRF[0] << endl;

    // transform the diffusion current
    Vec4 qmu_tz = {
        surf_i.qmu0*cosh_eta + surf_i.qmu3*sinh_eta,
        surf_i.qmu1,
        surf_i.qmu2,
        surf_i.qmu3*cosh_eta + surf_i.qmu0*sinh_eta};
    Vec4 qmu_LRF = {0., 0., 0., 0.};
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            qmu_LRF[i] += LorentzBoost[i][j]*qmu_tz[j];
        }
    }
    //cout << qmu_LRF[0] << endl;
    surf_LRF_i.qmuLRF_x = qmu_LRF[1];
    surf_LRF_i.qmuLRF_y = qmu_LRF[2];
    surf_LRF_i.qmuLRF_z = qmu_LRF[3];

    // transform the shear stress tensor
    float pi_tz[4][4];
    pi_tz[0][0] = (  surf_i.pi00*cosh_eta*cosh_eta
                   + 2.*surf_i.pi03*cosh_eta*sinh_eta
                   + surf_i.pi33*sinh_eta*sinh_eta);
    pi_tz[0][1] = surf_i.pi01*cosh_eta + surf_i.pi13*sinh_eta;
    pi_tz[0][2] = surf_i.pi02*cosh_eta + surf_i.pi23*sinh_eta;
    pi_tz[0][3] = (  surf_i.pi00*cosh_eta*sinh_eta
                   + surf_i.pi03*(cosh_eta*cosh_eta + sinh_eta*sinh_eta)
                   + surf_i.pi33*sinh_eta*cosh_eta);
    pi_tz[1][0] = pi_tz[0][1];
    pi_tz[1][1] = surf_i.pi11;
    pi_tz[1][2] = surf_i.pi12;
    pi_tz[1][3] = surf_i.pi01*sinh_eta + surf_i.pi13*cosh_eta;
    pi_tz[2][0] = pi_tz[0][2];
    pi_tz[2][1] = surf_i.pi12;
    pi_tz[2][2] = surf_i.pi22;
    pi_tz[2][3] = surf_i.pi02*sinh_eta + surf_i.pi23*cosh_eta;
    pi_tz[3][0] = pi_tz[0][3];
    pi_tz[3][1] = pi_tz[1][3];
    pi_tz[3][2] = pi_tz[2][3];
    pi_tz[3][3] = (  surf_i.pi00*sinh_eta*sinh_eta
                   + 2.*surf_i.pi03*sinh_eta*cosh_eta
                   + surf_i.pi33*cosh_eta*cosh_eta);
    // the five components the samplers read, each the same sum as an
    // entry of the full boost (the other eleven were computed and
    // dropped)
    const int used[5][2] = {{1, 1}, {1, 2}, {1, 3}, {2, 2}, {2, 3}};
    float pi_LRF[5];
    for (int k = 0; k < 5; k++) {
        const int i = used[k][0];
        const int j = used[k][1];
        pi_LRF[k] = 0.;
        for (int a = 0; a < 4; a++) {
            for (int b = 0; b < 4; b++) {
                pi_LRF[k] += (LorentzBoost[i][a]*pi_tz[a][b]
                              *LorentzBoost[b][j]);
            }
        }
    }
    surf_LRF_i.piLRF_xx = pi_LRF[0];
    surf_LRF_i.piLRF_xy = pi_LRF[1];
    surf_LRF_i.piLRF_xz = pi_LRF[2];
    surf_LRF_i.piLRF_yy = pi_LRF[3];
    surf_LRF_i.piLRF_yz = pi_LRF[4];
    return true;
}


// this function transform all the variables to local rest frame of the fluid
// cell and trasform them to the t-z coordinate
void iSS::transform_to_local_rest_frame(
        std::vector<FO_surf> &FOsurf_ptr,
        std::vector<FO_surf_LRF> &FOsurf_LRF_ptr) {
    if (echoLevel_ > 0) {
        messager.info("Transforming fluid cells to their local rest frame ...");
    }
    // every cell on its own: in parallel, the same arithmetic per cell.
    // A static schedule gives the threads consecutive ranges of cells in
    // thread order, so their lists of kept cells (dsigma^0 >= 0 in the rest
    // frame), joined in thread order, are in the surface's order. One
    // thread appends to FOsurf_LRF_ptr directly, as before.
    const long n_cells = static_cast<long>(FOsurf_ptr.size());
    FOsurf_LRF_ptr.reserve(FOsurf_LRF_ptr.size() + n_cells);
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif
    std::vector<std::vector<FO_surf_LRF>> parts(n_threads > 1 ? n_threads : 0);
    #pragma omp parallel num_threads(n_threads)
    {
    std::vector<FO_surf_LRF> *out = &FOsurf_LRF_ptr;
    if (n_threads > 1) {
#ifdef _OPENMP
        out = &parts[omp_get_thread_num()];
#endif
        out->reserve(n_cells/n_threads + 1);
    }
    #pragma omp for schedule(static)
    for (long icell = 0; icell < n_cells; icell++) {
        const FO_surf &surf_i = FOsurf_ptr[icell];
        FO_surf_LRF surf_LRF_i;
        if (!cell_to_local_rest_frame(surf_i, surf_LRF_i)) continue;
        out->push_back(surf_LRF_i);
    }
    }   // omp parallel
    for (auto &part : parts) {
        FOsurf_LRF_ptr.insert(FOsurf_LRF_ptr.end(),
                              std::make_move_iterator(part.begin()),
                              std::make_move_iterator(part.end()));
        std::vector<FO_surf_LRF>().swap(part);
    }
}


void iSS::compute_spin_polarization() {
    polarizor = std::unique_ptr<SpinPolarization> (
            new SpinPolarization(FOsurf_array_, particle_, path_, table_path_,
                                 *paraRdr_ptr));
    polarizor->compute_spin_polarization_shell();
}


void iSS::construct_Tmunu_from_particle_samples() {
    messager.info("Constructing the fluid cell T^{mu nu} from samples ...");
    double volume = (FOsurf_LRF_array_[0].da_mu_LRF[0]
                     /FOsurf_LRF_array_[0].u_tz[0]);
    int monval_cached = 0;
    std::array<int, 3> Qparticle = {0, 0, 0};
    double T[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            T[i][j] = 0.;
    double netChargeArr[3] = {0., 0., 0.};
    int nev = get_number_of_sampled_events();
    for (int iev = 0; iev < nev; iev++) {
        int npart = get_number_of_particles(iev);
        for (int ipart = 0; ipart < npart; ipart++) {
            iSS_Hadron part_i = get_hadron(iev, ipart);
            if (part_i.pid != monval_cached) {
                getParticleQuantumNumbers(part_i.pid, Qparticle);
                monval_cached = part_i.pid;
            }
            netChargeArr[0] += Qparticle[0];        // net baryon
            netChargeArr[1] += Qparticle[1];        // net strangeness
            netChargeArr[2] += Qparticle[2];        // net electric charge
            double p[4] = {part_i.E, part_i.px, part_i.py, part_i.pz};
            for (int ii = 0; ii < 4; ii++)
                for (int jj = 0; jj < 4; jj++)
                    T[ii][jj] += p[ii]*p[jj]/p[0];
        }
    }
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            T[i][j] /= (nev*volume);
        }
    }
    for (int i = 0; i < 3; i++) {
        netChargeArr[i] /= nev;
    }

    std::ofstream output("checkReconstructedTmunu.dat");
    output << "# Tmunu_FOcell[GeV/fm^3]  Tmunu_Particles[GeV/fm^3]  diff"
           << std::endl;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            output << std::scientific << std::setprecision(8)
                   << FOsurf_Tmunu_[4*i+j] << "  "
                   << T[i][j] << "  "
                   << (FOsurf_Tmunu_[4*i+j] - T[i][j])
                   << std::endl;
            messager << "check: T[" << i << "][" << j << "] = "
                     << FOsurf_Tmunu_[4*i+j] << " GeV/fm^3,  "
                     << T[i][j] << " GeV/fm^3, diff = "
                     << (FOsurf_Tmunu_[4*i+j] - T[i][j])
                     << " GeV/fm^3";
            messager.flush("info");
        }
    }
    for (int i = 0; i < 3; i++) {
        float Err = std::abs((FOsurf_Q_[i] - netChargeArr[i])/volume);
        if (i == 0) {       // only check net baryon density for now
            output << std::scientific << std::setprecision(8)
                   << FOsurf_Q_[i] << "  " << netChargeArr[i] << "  "
                   << Err << std::endl;
        }
        messager << "check: nQ[" << i << "] = " << FOsurf_Q_[i]
                 << "," << netChargeArr[i] << ", diff = " << Err;
        messager.flush("info");
    }
    output.close();
}


void iSS::getParticleQuantumNumbers(long monval, std::array<int, 3> &Qarr) {
    for (auto particle_i : particle_) {
        if (particle_i.monval == monval) {
            Qarr[0] = particle_i.baryon;
            Qarr[1] = particle_i.strange;
            Qarr[2] = particle_i.charge;
            return;
        }
    }
}


void iSS::computeFOSurfTmunu(std::vector<FO_surf> &FOsurf_ptr) {
    FOsurf_Tmunu_.clear();
    FOsurf_Tmunu_.resize(16, 0.);
    FOsurf_Q_.clear();
    FOsurf_Q_.resize(3, 0.);
    float gmunu[4][4];              // define the metric
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            gmunu[i][j] = 0.;
    gmunu[0][0] = 1.;
    for (int i = 1; i < 4; i++)
        gmunu[i][i] = -1.;

    float u[4];
    float pi_tz[4][4];
    float Tmunu[4][4];
    for (auto &surf_i: FOsurf_ptr) {
        float udotsigma = surf_i.tau*(
                surf_i.u0*surf_i.da0 + surf_i.u1*surf_i.da1
                + surf_i.u2*surf_i.da2 + surf_i.u3*surf_i.da3/surf_i.tau);
        FOsurf_Q_[0] += surf_i.Bn*udotsigma;
        FOsurf_Q_[1] += surf_i.Qn*udotsigma;
        FOsurf_Q_[2] += surf_i.Sn*udotsigma;
        float cosh_eta = cosh(surf_i.eta);
        float sinh_eta = sinh(surf_i.eta);
        u[0] = surf_i.u0*cosh_eta + surf_i.u3*sinh_eta;
        u[1] = surf_i.u1;
        u[2] = surf_i.u2;
        u[3] = surf_i.u3*cosh_eta + surf_i.u0*sinh_eta;
        pi_tz[0][0] = (  surf_i.pi00*cosh_eta*cosh_eta
                       + 2.*surf_i.pi03*cosh_eta*sinh_eta
                       + surf_i.pi33*sinh_eta*sinh_eta);
        pi_tz[0][1] = surf_i.pi01*cosh_eta + surf_i.pi13*sinh_eta;
        pi_tz[0][2] = surf_i.pi02*cosh_eta + surf_i.pi23*sinh_eta;
        pi_tz[0][3] = (  surf_i.pi00*cosh_eta*sinh_eta
                       + surf_i.pi03*(cosh_eta*cosh_eta + sinh_eta*sinh_eta)
                       + surf_i.pi33*sinh_eta*cosh_eta);
        pi_tz[1][0] = pi_tz[0][1];
        pi_tz[1][1] = surf_i.pi11;
        pi_tz[1][2] = surf_i.pi12;
        pi_tz[1][3] = surf_i.pi01*sinh_eta + surf_i.pi13*cosh_eta;
        pi_tz[2][0] = pi_tz[0][2];
        pi_tz[2][1] = surf_i.pi12;
        pi_tz[2][2] = surf_i.pi22;
        pi_tz[2][3] = surf_i.pi02*sinh_eta + surf_i.pi23*cosh_eta;
        pi_tz[3][0] = pi_tz[0][3];
        pi_tz[3][1] = pi_tz[1][3];
        pi_tz[3][2] = pi_tz[2][3];
        pi_tz[3][3] = (  surf_i.pi00*sinh_eta*sinh_eta
                       + 2.*surf_i.pi03*sinh_eta*cosh_eta
                       + surf_i.pi33*cosh_eta*cosh_eta);
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                Tmunu[i][j] = (
                    surf_i.Edec*u[i]*u[j]
                    - (surf_i.Pdec + surf_i.bulkPi)*(gmunu[i][j] - u[i]*u[j])
                    + pi_tz[i][j]);
                FOsurf_Tmunu_[4*i+j] += Tmunu[i][j];
            }
        }
    }
    if (echoLevel_ > 0) {
        messager << "The total energy-momentum tensor from the surface:";
        messager.flush("info");
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                messager << "T[" << i << "][" << j << "] = "
                         << std::scientific << std::setprecision(6)
                         << FOsurf_Tmunu_[4*i+j] << " GeV/fm^3.";
                messager.flush("info");
            }
        }
        messager << "The total charges from the surface (B, Q, S):";
        messager.flush("info");
        for (int i = 0; i < 3; i++) {
            messager << "nQ[" << i << "] = "
                     << std::scientific << std::setprecision(6)
                     << FOsurf_Q_[i];
            messager.flush("info");
        }
    }
}
