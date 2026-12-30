
//@HEADER
// ***************************************************
//
// HPCG: High Performance Conjugate Gradient Benchmark
//
// Contact:
// Michael A. Heroux ( maherou@sandia.gov)
// Jack Dongarra     (dongarra@eecs.utk.edu)
// Piotr Luszczek    (luszczek@eecs.utk.edu)
//
// ***************************************************
//@HEADER

/*!
 @file ComputeSYMGS.cpp

 HPCG routine
 */

#include "ComputeSYMGS.hpp"
#include "ComputeSYMGS_ref.hpp"

#if defined(HPCG_NO_MPI) && !defined(HPCG_NO_OPENMP)
namespace {
inline void SmoothRow(const SparseMatrix & A, const double * rhs,
                      double * x, local_int_t row) {
  const double * values = A.matrixValues[row];
  const local_int_t * columns = A.mtxIndL[row];
  const int count = A.nonzerosInRow[row];
  const double diagonal = *A.matrixDiagonal[row];
  double sum = rhs[row];
  for (int entry = 0; entry < count; ++entry)
    sum -= values[entry] * x[columns[entry]];
  sum += x[row] * diagonal;
  x[row] = sum / diagonal;
}
}
#endif

/*!
  Routine to compute one step of symmetric Gauss-Seidel:

  Assumption about the structure of matrix A:
  - Each row 'i' of the matrix has nonzero diagonal value whose address is matrixDiagonal[i]
  - Entries in row 'i' are ordered such that:
       - lower triangular terms are stored before the diagonal element.
       - upper triangular terms are stored after the diagonal element.
       - No other assumptions are made about entry ordering.

  Symmetric Gauss-Seidel notes:
  - We use the input vector x as the RHS and start with an initial guess for y of all zeros.
  - We perform one forward sweep.  Since y is initially zero we can ignore the upper triangular terms of A.
  - We then perform one back sweep.
       - For simplicity we include the diagonal contribution in the for-j loop, then correct the sum after

  @param[in] A the known system matrix
  @param[in] r the input vector
  @param[inout] x On entry, x should contain relevant values, on exit x contains the result of one symmetric GS sweep with r as the RHS.

  @return returns 0 upon success and non-zero otherwise

  @warning Early versions of this kernel (Version 1.1 and earlier) had the r and x arguments in reverse order, and out of sync with other kernels.

  @see ComputeSYMGS_ref
*/
int ComputeSYMGS( const SparseMatrix & A, const Vector & r, Vector & x) {

#if defined(HPCG_NO_MPI) && !defined(HPCG_NO_OPENMP)
  const SymgsWavefront & schedule = A.symgsWavefront;
  if (!schedule.offsets.empty()) {
    assert(r.localLength >= A.localNumberOfRows);
    assert(x.localLength == A.localNumberOfColumns);
    const local_int_t waves = static_cast<local_int_t>(schedule.offsets.size() - 1);
    const double * const rhs = r.values;
    double * const xv = x.values;

    #pragma omp parallel
    {
      for (int sweep = 0; sweep < 2; ++sweep) {
        for (local_int_t step = 0; step < waves; ++step) {
          const local_int_t wave = sweep == 0 ? step : waves - 1 - step;
          const local_int_t first = schedule.offsets[wave];
          const local_int_t end = schedule.offsets[wave + 1];
          // The implicit barrier completes each dependency wave.
          #pragma omp for schedule(static)
          for (local_int_t slot = first; slot < end; ++slot)
            SmoothRow(A, rhs, xv, schedule.rows[slot]);
        }
      }
    }
    return 0;
  }
#endif
  return ComputeSYMGS_ref(A, r, x);
}
