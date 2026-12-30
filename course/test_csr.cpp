#include "ComputeSPMV.hpp"
#include "ComputeSPMV_ref.hpp"
#include "OptimizeProblem.hpp"

#include <iostream>

namespace {
const local_int_t rows = 4;
const int counts[rows] = {2, 3, 3, 2};
const local_int_t columns[rows][3] = {{1, 0, 0}, {1, 0, 2}, {1, 2, 3}, {3, 2, 0}};
const double coefficients[rows][3] = {{-2, 9, 0}, {7, -3, -2}, {-1, 8, -4}, {6, -1, 0}};
const int diagonalSlots[rows] = {1, 0, 1, 0};

void BuildMatrix(SparseMatrix & matrix) {
  InitializeSparseMatrix(matrix, 0);
  matrix.localNumberOfRows = rows;
  matrix.localNumberOfColumns = rows;
  matrix.nonzerosInRow = new char[rows];
  matrix.mtxIndG = new global_int_t*[rows]();
  matrix.mtxIndL = new local_int_t*[rows];
  matrix.matrixValues = new double*[rows];
  matrix.matrixDiagonal = new double*[rows];
  for (local_int_t row = 0; row < rows; ++row) {
    matrix.nonzerosInRow[row] = counts[row];
    matrix.localNumberOfNonzeros += counts[row];
    matrix.mtxIndL[row] = new local_int_t[counts[row]];
    matrix.matrixValues[row] = new double[counts[row]];
    for (int entry = 0; entry < counts[row]; ++entry) {
      matrix.mtxIndL[row][entry] = columns[row][entry];
      matrix.matrixValues[row][entry] = coefficients[row][entry];
    }
    matrix.matrixDiagonal[row] = &matrix.matrixValues[row][diagonalSlots[row]];
  }
}

bool CheckProduct(const char * label, const SparseMatrix & matrix, Vector & x,
                  Vector & reference, Vector & actual, bool expectOptimized) {
  if (ComputeSPMV_ref(matrix, x, reference) || ComputeSPMV(matrix, x, actual)) {
    std::cerr << label << ": SpMV returned an error\n";
    return false;
  }
  if (matrix.isSpmvOptimized != expectOptimized) {
    std::cerr << label << ": wrong dispatch path\n";
    return false;
  }
  for (local_int_t row = 0; row < rows; ++row) {
    if (reference.values[row] != actual.values[row]) {
      std::cerr << label << ": row " << row << " expected " << reference.values[row]
                << " got " << actual.values[row] << '\n';
      return false;
    }
  }
  std::cout << label << ": all " << rows << " rows match reference exactly\n";
  return true;
}
}

int main() {
  SparseMatrix matrix;
  BuildMatrix(matrix);
  CGData cgData;
  Vector x, reference, actual, diagonal, original;
  InitializeVector(x, rows);
  InitializeVector(reference, rows);
  InitializeVector(actual, rows);
  InitializeVector(diagonal, rows);
  InitializeVector(original, rows);
  for (local_int_t row = 0; row < rows; ++row) {
    x.values[row] = 2 * row - 3;
    diagonal.values[row] = 1000000.0 * (row + 2);
  }
  CopyMatrixDiagonal(matrix, original);

  bool passed = CheckProduct("before packing", matrix, x, reference, actual, false);
  OptimizeProblem(matrix, cgData, reference, x, actual);
  const local_int_t expectedOffsets[] = {0, 2, 5, 8, 10};
  bool offsetsMatch = matrix.spmvCsr.rowOffsets.size() == rows + 1;
  for (local_int_t row = 0; offsetsMatch && row <= rows; ++row) {
    offsetsMatch = matrix.spmvCsr.rowOffsets[row] == expectedOffsets[row];
  }
  if (!offsetsMatch || OptimizeProblemMemoryUse(matrix) <= 0.0) {
    std::cerr << "unexpected compact storage\n";
    passed = false;
  }
  passed = CheckProduct("after packing", matrix, x, reference, actual, true) && passed;
  ReplaceMatrixDiagonal(matrix, diagonal);
  passed = CheckProduct("after diagonal replacement", matrix, x, reference, actual, true) && passed;
  ReplaceMatrixDiagonal(matrix, original);
  passed = CheckProduct("after diagonal restoration", matrix, x, reference, actual, true) && passed;
  OptimizeProblem(matrix, cgData, reference, x, actual);
  passed = CheckProduct("after re-packing", matrix, x, reference, actual, true) && passed;

  DeleteMatrix(matrix);
  if (OptimizeProblemMemoryUse(matrix) != 0.0 || !matrix.spmvCsr.rowOffsets.empty()) {
    std::cerr << "CSR storage was not released\n";
    passed = false;
  }
  DeleteVector(x);
  DeleteVector(reference);
  DeleteVector(actual);
  DeleteVector(diagonal);
  DeleteVector(original);
  return passed ? 0 : 1;
}
