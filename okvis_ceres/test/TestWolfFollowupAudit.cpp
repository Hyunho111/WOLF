/**
 * Follow-up numerical checks for the WOLF S2 tangent chart.
 *
 * This file contains audit-only tests. It does not change estimator behavior.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <gtest/gtest.h>

#include <okvis/ceres/GroundNormalError.hpp>

namespace {

using Basis32 = Eigen::Matrix<double, 3, 2>;

Basis32 continuousPhysicalBasis(const Eigen::Vector3d& n, double azimuth) {
  Basis32 U;
  U.col(0) = Eigen::Vector3d(-std::sin(azimuth), std::cos(azimuth), 0.0);
  U.col(0).normalize();
  U.col(1) = n.cross(U.col(0)).normalized();
  return U;
}

double physicalGroundNormalCost(const Eigen::Vector3d& n,
                                double azimuth,
                                const Eigen::Vector2d& perturbation) {
  const Basis32 B =
      okvis::ceres::GroundNormalPathSlopeLookAheadMeasFunctor::
          buildTangentBasisAtUnit(n);
  const Basis32 U = continuousPhysicalBasis(n, azimuth);

  // Non-isotropic patch covariance expressed first in a continuous physical
  // tangent frame, then in the production chart used by the factor.
  Eigen::Matrix2d patchCovPhysical = Eigen::Matrix2d::Zero();
  patchCovPhysical(0, 0) = 0.02 * 0.02;
  patchCovPhysical(1, 1) = 0.06 * 0.06;
  const Eigen::Matrix3d patchCov3 = U * patchCovPhysical * U.transpose();
  Eigen::Matrix2d sigma = B.transpose() * patchCov3 * B;

  const Eigen::Vector3d dnDs = U * Eigen::Vector2d(0.012, -0.018);
  const Eigen::Vector2d Js = B.transpose() * dnDs;
  sigma += 0.35 * 0.35 * (Js * Js.transpose());
  sigma += 0.003 * 0.003 * Eigen::Matrix2d::Identity();
  sigma = 0.5 * (sigma + sigma.transpose());

  const Eigen::Vector3d nPred = (n + U * perturbation).normalized();
  const Eigen::Vector2d residual = B.transpose() * (nPred - n);
  return residual.dot(sigma.ldlt().solve(residual));
}

TEST(WolfFollowupAuditF1, PhysicalCostIsContinuousAcrossS2Chart) {
  constexpr int kAzimuthSamples = 720;
  constexpr double kBoundaryEpsilon = 1.0e-9;
  const std::array<Eigen::Vector2d, 4> perturbations = {{
      Eigen::Vector2d(0.010, -0.018),
      Eigen::Vector2d(-0.022, 0.007),
      Eigen::Vector2d(0.031, 0.026),
      Eigen::Vector2d(-0.015, -0.034)}};

  double maxRelativeCostJump = 0.0;
  double maxPatchCondition = 0.0;
  double minTransitionDet = std::numeric_limits<double>::infinity();
  double maxTransitionDet = -std::numeric_limits<double>::infinity();
  double minTransitionAngleDeg = std::numeric_limits<double>::infinity();
  double maxTransitionAngleDeg = -std::numeric_limits<double>::infinity();
  int negativeDetCount = 0;
  double worstAzimuthDeg = 0.0;
  int worstNormalSign = 0;

  for(const double sign : {-1.0, 1.0}) {
    for(int i = 0; i < kAzimuthSamples; ++i) {
      const double psi = 2.0 * M_PI * double(i) / double(kAzimuthSamples);
      const double zLowAbs = 0.9 - kBoundaryEpsilon;
      const double zHighAbs = 0.9 + kBoundaryEpsilon;
      const Eigen::Vector3d nLow(
          std::sqrt(1.0 - zLowAbs * zLowAbs) * std::cos(psi),
          std::sqrt(1.0 - zLowAbs * zLowAbs) * std::sin(psi),
          sign * zLowAbs);
      const Eigen::Vector3d nHigh(
          std::sqrt(1.0 - zHighAbs * zHighAbs) * std::cos(psi),
          std::sqrt(1.0 - zHighAbs * zHighAbs) * std::sin(psi),
          sign * zHighAbs);

      const Basis32 bLow =
          okvis::ceres::GroundNormalPathSlopeLookAheadMeasFunctor::
              buildTangentBasisAtUnit(nLow);
      const Basis32 bHigh =
          okvis::ceres::GroundNormalPathSlopeLookAheadMeasFunctor::
              buildTangentBasisAtUnit(nHigh);
      const Eigen::Matrix2d transition = bLow.transpose() * bHigh;
      const double det = transition.determinant();
      const double angleDeg = std::atan2(transition(1, 0), transition(0, 0))
          * 180.0 / M_PI;
      minTransitionDet = std::min(minTransitionDet, det);
      maxTransitionDet = std::max(maxTransitionDet, det);
      minTransitionAngleDeg = std::min(minTransitionAngleDeg, angleDeg);
      maxTransitionAngleDeg = std::max(maxTransitionAngleDeg, angleDeg);
      if(det < 0.0) {
        ++negativeDetCount;
      }

      const Basis32 U = continuousPhysicalBasis(nLow, psi);
      Eigen::Matrix2d patchCovPhysical = Eigen::Matrix2d::Zero();
      patchCovPhysical(0, 0) = 0.02 * 0.02;
      patchCovPhysical(1, 1) = 0.06 * 0.06;
      const Eigen::Matrix2d patchCovInChart =
          bLow.transpose() * U * patchCovPhysical * U.transpose() * bLow;
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig(patchCovInChart);
      ASSERT_EQ(eig.info(), Eigen::Success);
      maxPatchCondition = std::max(
          maxPatchCondition, eig.eigenvalues()(1) / eig.eigenvalues()(0));

      for(const Eigen::Vector2d& perturbation : perturbations) {
        const double cLow = physicalGroundNormalCost(nLow, psi, perturbation);
        const double cHigh = physicalGroundNormalCost(nHigh, psi, perturbation);
        const double relativeJump = std::abs(cHigh - cLow)
            / std::max(1.0, std::abs(cLow));
        if(relativeJump > maxRelativeCostJump) {
          maxRelativeCostJump = relativeJump;
          worstAzimuthDeg = psi * 180.0 / M_PI;
          worstNormalSign = sign > 0.0 ? 1 : -1;
        }
      }
    }
  }

  std::cout << std::setprecision(15)
            << "[WOLF_FOLLOWUP][F1] max_relative_cost_jump="
            << maxRelativeCostJump
            << " patch_cov_condition=" << maxPatchCondition
            << " transition_det_range=[" << minTransitionDet << ","
            << maxTransitionDet << "]"
            << " transition_angle_deg_range=[" << minTransitionAngleDeg << ","
            << maxTransitionAngleDeg << "]"
            << " negative_det_count=" << negativeDetCount
            << " worst_azimuth_deg=" << worstAzimuthDeg
            << " worst_normal_sign=" << worstNormalSign << std::endl;

  EXPECT_GT(maxPatchCondition, 8.9);
  EXPECT_LT(maxRelativeCostJump, 1.0e-9);
}

}  // namespace
