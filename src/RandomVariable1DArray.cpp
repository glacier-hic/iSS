// Ver. 1.0.2
// Less general than RandomVariable class: supports only 1d arrays.
// After initialization use rand() to sample.
// Note that if use sampleAccToInvCDF function to sample, then due to
// the rounding down problem the last point is always inaccessible.
// Note that the CDF array constructed has one more element than the
// corresponding PDF. The rule is that if the pdf f(x) on x_i is
// f_i=f(x_i), i=1...N, then the CDF F(x) takes value
// F_j=F(x_j)=sum(f(x_i), i<j). Thus F(x_0)=0, F(x_1)=f_0, ..., F(x_N)=1.
// The rule is that if a random number is between F(x_n) and F(x_(n+1)),
// the associated sample point is x_n.

#include <iostream>
#include <stdlib.h>
#include "arsenal.h"
#include "RandomVariable1DArray.h"

using namespace std;


//----------------------------------------------------------------------
// Constructors:
//----------------------------------------------------------------------
//----------------------------------------------------------------------
RandomVariable1DArray::RandomVariable1DArray(vector<double> *data_in,
                std::shared_ptr<RandomUtil::Random> ran_gen, double zero) {
    // Initilize from a given double* array data_in.
    // Values smaller than "zero" will be set to "zero".
    // get data info
    data_size = data_in->size();

    ran_gen_ = ran_gen.get();

    // allocate memory
    invCDF = new vector<double>(data_size+1, zero);
    owns_invCDF_ = true;

    build(data_in->data(), zero);
}


//----------------------------------------------------------------------
RandomVariable1DArray::RandomVariable1DArray(std::vector<double> &prebuilt,
                long n, double sum,
                std::shared_ptr<RandomUtil::Random> ran_gen) {
    data_size = n;
    ran_gen_ = ran_gen.get();
    invCDF = &prebuilt;
    owns_invCDF_ = false;
    data_sum = sum;
}
RandomVariable1DArray::RandomVariable1DArray(const double *data, long n,
                std::shared_ptr<RandomUtil::Random> ran_gen,
                vector<double> &storage, double zero) {
    data_size = n;
    ran_gen_ = ran_gen.get();
    storage.resize(data_size+1);
    invCDF = &storage;
    owns_invCDF_ = false;

    build(data, zero);
}


//----------------------------------------------------------------------
void RandomVariable1DArray::build(const double *data, double zero) {
    // generate inverse CDF
    // the running sum in a local: the stores to the inverse CDF could alias
    // the member data_sum, which would then go through memory every step
    double *out = invCDF->data();
    const long n = data_size;
    double sum = 0.0;
    out[0] = 0.0;
    for (long l = 0; l < n; l++) {
        double val = data[l];
      
        // enforce positiveness
        if (val<zero) val = zero;

        sum += val;

        // copy to inverse CDF
        out[l+1] = sum;
    }
    data_sum = sum;
}


//----------------------------------------------------------------------
RandomVariable1DArray::~RandomVariable1DArray()
{
  if (owns_invCDF_) delete invCDF;
}


//----------------------------------------------------------------------
long RandomVariable1DArray::rand() {
// Sample according to inverse CDF, which gives a (left, right) pair.
    return binarySearch(invCDF,
                        (*invCDF)[0]+(data_sum-(*invCDF)[0]-1e-15)*ran_gen_->rand_uniform());
}

//----------------------------------------------------------------------
double RandomVariable1DArray::return_sum()
// Return the maximum value in the inverse CDF.
{
  return data_sum;
}

