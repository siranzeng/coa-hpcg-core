#include "ComputeSYMGS.hpp"
#include "ComputeSYMGS_ref.hpp"
#include "GenerateCoarseProblem.hpp"
#include "GenerateGeometry.hpp"
#include "GenerateProblem.hpp"
#include "OptimizeProblem.hpp"
#include "SetupHalo.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {
bool CheckDependencies(const SparseMatrix & matrix) {
  const SymgsWavefront & wavefront = matrix.symgsWavefront;
  const local_int_t rows = matrix.localNumberOfRows;
  if (wavefront.offsets.size() < 2 || wavefront.offsets.front() != 0 ||
      wavefront.offsets.back() != rows ||
      wavefront.rows.size() != static_cast<std::size_t>(rows)) return false;

  std::vector<local_int_t> waveOfRow(rows, -1);
  for (std::size_t wave = 0; wave + 1 < wavefront.offsets.size(); ++wave) {
    const local_int_t first = wavefront.offsets[wave];
    const local_int_t end = wavefront.offsets[wave + 1];
    if (first < 0 || first >= end || end > rows) return false;
    for (local_int_t slot = first; slot < end; ++slot) {
      const local_int_t row = wavefront.rows[slot];
      if (row < 0 || row >= rows || waveOfRow[row] >= 0) return false;
      waveOfRow[row] = static_cast<local_int_t>(wave);
    }
  }

  std::size_t directedEntries = 0;
  for (local_int_t row = 0; row < rows; ++row) {
    if (waveOfRow[row] < 0) return false;
    for (int entry = 0; entry < matrix.nonzerosInRow[row]; ++entry) {
      const local_int_t other = matrix.mtxIndL[row][entry];
      if (other == row) continue;
      const local_int_t first = std::min(row, other);
      const local_int_t last = std::max(row, other);
      if (waveOfRow[first] >= waveOfRow[last]) return false;
      ++directedEntries;
    }
  }
  for (const SparseMatrix * coarse = matrix.Ac; coarse; coarse = coarse->Ac)
    if (!coarse->symgsWavefront.offsets.empty()) return false;

  std::cout << "dependency check: " << rows << " rows, "
            << wavefront.offsets.size() - 1 << " waves, " << directedEntries
            << " off-diagonal entries; coarse levels use reference scheduling\n";
  return true;
}

bool CheckSweep(const char * label, bool zeroStart, const SparseMatrix & matrix,
                const Vector & rhs, Vector & expected, Vector & actual) {
  for (local_int_t row = 0; row < matrix.localNumberOfRows; ++row) {
    const double initial = zeroStart ? 0.0 : (row % 71 - 35) / 29.0;
    expected.values[row] = initial;
    actual.values[row] = initial;
  }
  if (ComputeSYMGS_ref(matrix, rhs, expected) || ComputeSYMGS(matrix, rhs, actual))
    return false;
  double norm = 0.0;
  double error = 0.0;
  for (local_int_t row = 0; row < matrix.localNumberOfRows; ++row) {
    if (!std::isfinite(expected.values[row]) || !std::isfinite(actual.values[row])) return false;
    norm = std::max(norm, std::fabs(expected.values[row]));
    error = std::max(error, std::fabs(expected.values[row] - actual.values[row]));
  }
  const double limit = 1e-12 * std::max(1.0, norm);
  const bool passes = error <= limit;
  std::cout << std::setprecision(17) << label << ", start=" << (zeroStart ? "zero" : "nonzero")
            << ", rows=" << matrix.localNumberOfRows << ", max_abs_error=" << error
            << ", limit=" << limit << ", " << (passes ? "PASS" : "FAIL") << '\n';
  return passes;
}
}

int main() {
  Geometry * geometry = new Geometry;
  GenerateGeometry(1, 0, 4, 0, 0, 0, 64, 64, 64, 1, 1, 1, geometry);
  SparseMatrix matrix;
  InitializeSparseMatrix(matrix, geometry);
  GenerateProblem(matrix, 0, 0, 0);
  SetupHalo(matrix);
  SparseMatrix * level = &matrix;
  for (int depth = 0; depth < 3; ++depth) {
    GenerateCoarseProblem(*level);
    level = level->Ac;
  }
  Vector rhs, expected, actual, originalDiagonal, scaledDiagonal;
  const local_int_t rows = matrix.localNumberOfRows;
  InitializeVector(rhs, rows);
  InitializeVector(expected, rows);
  InitializeVector(actual, rows);
  InitializeVector(originalDiagonal, rows);
  InitializeVector(scaledDiagonal, rows);
  CopyMatrixDiagonal(matrix, originalDiagonal);
  for (local_int_t row = 0; row < rows; ++row) {
    rhs.values[row] = (row % 97 - 48) / 19.0;
    const double scale = row < 9 ? (row + 2) * 1e6 : 1e6;
    scaledDiagonal.values[row] = originalDiagonal.values[row] * scale;
  }

  CGData unused;
  OptimizeProblem(matrix, unused, rhs, actual, expected);
  bool passed = CheckDependencies(matrix);
  if (!passed) std::cerr << "invalid wavefront dependency order or coverage\n";
  passed = CheckSweep("original diagonal", true, matrix, rhs, expected, actual) && passed;
  passed = CheckSweep("original diagonal", false, matrix, rhs, expected, actual) && passed;
  ReplaceMatrixDiagonal(matrix, scaledDiagonal);
  passed = CheckSweep("scaled diagonal", true, matrix, rhs, expected, actual) && passed;
  passed = CheckSweep("scaled diagonal", false, matrix, rhs, expected, actual) && passed;
  ReplaceMatrixDiagonal(matrix, originalDiagonal);
  passed = CheckSweep("restored diagonal", true, matrix, rhs, expected, actual) && passed;
  passed = CheckSweep("restored diagonal", false, matrix, rhs, expected, actual) && passed;
  DeleteMatrix(matrix);
  DeleteVector(rhs);
  DeleteVector(expected);
  DeleteVector(actual);
  DeleteVector(originalDiagonal);
  DeleteVector(scaledDiagonal);
  return passed ? 0 : 1;
}
