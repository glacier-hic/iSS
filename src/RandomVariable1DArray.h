// Ver 1.0.2

#ifndef RandomVariable1DArray_h
#define RandomVariable1DArray_h

#include <memory>
#include "Random.h"

class RandomVariable1DArray {
 private:
    std::vector<double>* invCDF;
    bool owns_invCDF_;
    long data_size;
    //double data_zero;
    double data_sum; // "tolerance zero value", max and sum
    RandomUtil::Random *ran_gen_;   // the owner outlives this object

    void build(const double *data, double zero);

 public:
    RandomVariable1DArray(std::vector<double>*,
                          std::shared_ptr<RandomUtil::Random> ran_gen,
                          double=1e-30);
    //! the inverse CDF in storage the caller owns and reuses from one
    //! species to the next, instead of allocating (and page-faulting) a
    //! new array of one double per cell every time
    RandomVariable1DArray(const double *data, long n,
                          std::shared_ptr<RandomUtil::Random> ran_gen,
                          std::vector<double> &storage, double=1e-30);
    //! an inverse CDF the caller has built already, as build() would have
    //! from the same data: prebuilt[0] = 0, prebuilt[l+1] the running sum
    //! of the first l+1 values (each below zero taken as zero), sum the last
    RandomVariable1DArray(std::vector<double> &prebuilt, long n, double sum,
                          std::shared_ptr<RandomUtil::Random> ran_gen);
    ~RandomVariable1DArray();
    long rand();
    double return_sum();
};

#endif

/*----------------------------------------------------------------------
 Change logs:

 04-11-2012:
 -- Ver 1.0:
    First version.
 04-16-2012:   
 -- Ver 1.0.1:
    Bug fix: The sampling should use a random number between the
    smallest (first) and largest (last) element of the inverse CDF, instead
    of between 0 and the largest element.
 07-31-2012:
 -- Ver 1.0.2:
    Bug fix: correct inverse CDF implementd.
    Note that the CDF array constructed has one more element than the
    corresponding PDF. The rule is that if the pdf f(x) on x_i is
    f_i=f(x_i), i=1...N, then the CDF F(x) takes value
    F_j=F(x_j)=sum(f(x_i), i<j). Thus F(x_0)=0, F(x_1)=f_0, ..., F(x_N)=1.
    The rule is that if a random number is between F(x_n) and F(x_(n+1)),
    the associated sample point is x_n.
-----------------------------------------------------------------------*/
