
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
 @file ComputeMG.cpp

 HPCG routine
 */

#include "ComputeMG.hpp"
#include "ComputeMG_ref.hpp"
#include "ComputeProlongation_ref.hpp"
#include "ComputeRestriction_ref.hpp"
#include "ComputeSPMV_ref.hpp"
#include "ComputeSYMGS.hpp"

/*!
  @param[in] A the known system matrix
  @param[in] r the input vector
  @param[inout] x On exit contains the result of the multigrid V-cycle with r as the RHS, x is the approximation to Ax = r.

  @return returns 0 upon success and non-zero otherwise

  @see ComputeMG_ref
*/
int ComputeMG(const SparseMatrix  & A, const Vector & r, Vector & x) {

  if (A.symgsWavefront.offsets.empty() || !A.mgData || !A.Ac) {
    A.isMgOptimized = false;
    return ComputeMG_ref(A, r, x);
  }

  A.isMgOptimized = true;
  assert(x.localLength == A.localNumberOfColumns);
  ZeroVector(x);
  int error = 0;
  for (int i = 0; i < A.mgData->numberOfPresmootherSteps; ++i)
    error += ComputeSYMGS(A, r, x);
  if (error) return error;
  error = ComputeSPMV_ref(A, x, *A.mgData->Axf);
  if (error) return error;
  error = ComputeRestriction_ref(A, r);
  if (error) return error;
  error = ComputeMG_ref(*A.Ac, *A.mgData->rc, *A.mgData->xc);
  if (error) return error;
  error = ComputeProlongation_ref(A, x);
  if (error) return error;
  for (int i = 0; i < A.mgData->numberOfPostsmootherSteps; ++i)
    error += ComputeSYMGS(A, r, x);
  return error;
}
