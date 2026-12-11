/**
 * Numerical audit tests for the WOLF/OKVIS pose perturbation convention.
 *
 * These tests deliberately use non-identity poses/extrinsics, tilted normals,
 * and simultaneous roll/pitch/yaw motion. Zero-residual checks are avoided.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <ceres/ceres.h>
#include <gtest/gtest.h>

#include <okvis/ceres/GroundNormalError.hpp>
#include <okvis/ceres/PoseLocalParameterization.hpp>
#include <okvis/ceres/WheelPlanarError.hpp>
#include <okvis/ceres/WheelRoseError.hpp>
#include <okvis/ceres/WheelSe2Error.hpp>

namespace {

using okvis::ceres::WheelManifoldPreintBsplineFunctor;

constexpr double kDeg = M_PI / 180.0;

Eigen::Quaterniond quaternionFromRpy(double roll, double pitch, double yaw) {
  return (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ())
          * Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY())
          * Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX())).normalized();
}

std::vector<double> poseVector(const Eigen::Vector3d& p,
                               const Eigen::Quaterniond& qIn) {
  const Eigen::Quaterniond q = qIn.normalized();
  return {p.x(), p.y(), p.z(), q.x(), q.y(), q.z(), q.w()};
}

Eigen::VectorXd evaluateResidual(::ceres::Problem& problem,
                                 ::ceres::ResidualBlockId residualId,
                                 int residualSize) {
  Eigen::VectorXd residual = Eigen::VectorXd::Zero(residualSize);
  double cost = 0.0;
  EXPECT_TRUE(problem.EvaluateResidualBlock(
      residualId, false, &cost, residual.data(), nullptr));
  return residual;
}

struct JacobianAuditResult {
  double relativeError = std::numeric_limits<double>::quiet_NaN();
  double translationColumnError = 0.0;
  double rotationColumnError = 0.0;
};

JacobianAuditResult auditPoseJacobians(
    ::ceres::CostFunction* costFunction,
    std::vector<std::vector<double>>& blockStorage,
    const std::vector<int>& poseBlockIndices,
    double h = 1.0e-6) {
  ::ceres::Problem::Options options;
  options.cost_function_ownership = ::ceres::DO_NOT_TAKE_OWNERSHIP;
  options.loss_function_ownership = ::ceres::DO_NOT_TAKE_OWNERSHIP;
  options.manifold_ownership = ::ceres::DO_NOT_TAKE_OWNERSHIP;
  ::ceres::Problem problem(options);
  okvis::ceres::PoseManifold manifold;

  std::set<int> poseSet(poseBlockIndices.begin(), poseBlockIndices.end());
  std::vector<double*> blocks;
  blocks.reserve(blockStorage.size());
  for(size_t i = 0; i < blockStorage.size(); ++i) {
    blocks.push_back(blockStorage[i].data());
    if(poseSet.count(int(i))) {
      EXPECT_EQ(blockStorage[i].size(), 7u);
      problem.AddParameterBlock(blocks.back(), 7, &manifold);
    } else {
      problem.AddParameterBlock(blocks.back(), int(blockStorage[i].size()));
    }
  }
  const ::ceres::ResidualBlockId residualId =
      problem.AddResidualBlock(costFunction, nullptr, blocks);
  const int m = costFunction->num_residuals();

  std::vector<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                            Eigen::RowMajor>> analytic(blocks.size());
  std::vector<double*> analyticPtrs(blocks.size(), nullptr);
  for(size_t i = 0; i < blocks.size(); ++i) {
    const int tangentSize = problem.ParameterBlockTangentSize(blocks[i]);
    analytic[i] = Eigen::MatrixXd::Zero(m, tangentSize);
    analyticPtrs[i] = analytic[i].data();
  }
  Eigen::VectorXd residual = Eigen::VectorXd::Zero(m);
  double robustCost = 0.0;
  EXPECT_TRUE(problem.EvaluateResidualBlock(
      residualId, false, &robustCost, residual.data(), analyticPtrs.data()));

  double numeratorSquared = 0.0;
  double denominatorSquared = 0.0;
  double maxTranslationError = 0.0;
  double maxRotationError = 0.0;
  for(const int blockIndex : poseBlockIndices) {
    EXPECT_EQ(problem.ParameterBlockSize(blocks[size_t(blockIndex)]), 7);
    EXPECT_EQ(problem.ParameterBlockTangentSize(blocks[size_t(blockIndex)]), 6);
    const std::vector<double> original = blockStorage[size_t(blockIndex)];
    Eigen::MatrixXd numerical = Eigen::MatrixXd::Zero(m, 6);
    for(int d = 0; d < 6; ++d) {
      Eigen::Matrix<double, 6, 1> step =
          Eigen::Matrix<double, 6, 1>::Zero();
      std::array<double, 7> plus{};
      std::array<double, 7> minus{};
      step(d) = h;
      EXPECT_TRUE(okvis::ceres::PoseManifold::plus(
          original.data(), step.data(), plus.data()));
      step(d) = -h;
      EXPECT_TRUE(okvis::ceres::PoseManifold::plus(
          original.data(), step.data(), minus.data()));

      std::copy(plus.begin(), plus.end(), blockStorage[size_t(blockIndex)].begin());
      const Eigen::VectorXd rPlus = evaluateResidual(problem, residualId, m);
      std::copy(minus.begin(), minus.end(), blockStorage[size_t(blockIndex)].begin());
      const Eigen::VectorXd rMinus = evaluateResidual(problem, residualId, m);
      numerical.col(d) = (rPlus - rMinus) / (2.0 * h);
      std::copy(original.begin(), original.end(), blockStorage[size_t(blockIndex)].begin());
    }
    const Eigen::MatrixXd difference = analytic[size_t(blockIndex)] - numerical;
    numeratorSquared += difference.squaredNorm();
    denominatorSquared += numerical.squaredNorm();
    maxTranslationError = std::max(
        maxTranslationError, difference.leftCols(3).cwiseAbs().maxCoeff());
    maxRotationError = std::max(
        maxRotationError, difference.rightCols(3).cwiseAbs().maxCoeff());
  }

  JacobianAuditResult result;
  result.relativeError = std::sqrt(numeratorSquared)
      / std::max(1.0, std::sqrt(denominatorSquared));
  result.translationColumnError = maxTranslationError;
  result.rotationColumnError = maxRotationError;
  return result;
}

std::vector<WheelManifoldPreintBsplineFunctor::Inc> auditWheelIncrements() {
  std::vector<WheelManifoldPreintBsplineFunctor::Inc> incs;
  double s = 0.0;
  for(int i = 0; i < 4; ++i) {
    WheelManifoldPreintBsplineFunctor::Inc inc;
    inc.ds = 0.31 + 0.025 * i;
    inc.dyaw = 0.032 - 0.004 * i;
    inc.s_mid_rel = s + 0.5 * inc.ds;
    s += inc.ds;
    inc.s_end_rel = s;
    inc.var_ds = 1.0e-12;
    inc.var_dyaw = 1.0e-12;
    inc.cov_ds_dyaw = 0.0;
    incs.push_back(inc);
  }
  return incs;
}

std::vector<std::vector<double>> auditControlPointBlocks() {
  return {{0.04, -0.11, 0.985},
          {0.08, -0.08, 1.015},
          {0.13, -0.03, 1.045},
          {0.19,  0.03, 1.075}};
}

TEST(WolfConventionAuditT1, HybridRoundTripHasExpectedFiniteAngleOrder) {
  const std::vector<double> base = poseVector(
      Eigen::Vector3d(1.3, -0.7, 2.1),
      quaternionFromRpy(4.0 * kDeg, 7.0 * kDeg, 40.0 * kDeg));
  const std::array<double, 6> magnitudes{{
      1.0e-6, 1.0e-4, 5.0e-2, 1.0e-1, 3.0e-1, 1.0}};
  std::mt19937 generator(20260720u);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::vector<double> slopeX;
  std::vector<double> slopeY;
  double maxTranslationError = 0.0;
  double errorAtOneRad = 0.0;

  for(const double theta : magnitudes) {
    double meanRotationError = 0.0;
    for(int sample = 0; sample < 200; ++sample) {
      Eigen::Vector3d axis(normal(generator), normal(generator), normal(generator));
      axis.normalize();
      Eigen::Vector3d translationDirection(
          normal(generator), normal(generator), normal(generator));
      translationDirection.normalize();
      Eigen::Matrix<double, 6, 1> delta;
      delta.head<3>() = 0.2 * translationDirection;
      delta.tail<3>() = theta * axis;
      std::array<double, 7> current{};
      ASSERT_TRUE(okvis::ceres::PoseManifold::plus(
          base.data(), delta.data(), current.data()));
      Eigen::Matrix<double, 6, 1> recovered;
      ASSERT_TRUE(okvis::ceres::PoseManifold::minus(
          current.data(), base.data(), recovered.data()));
      maxTranslationError = std::max(
          maxTranslationError, (recovered.head<3>() - delta.head<3>()).norm());
      meanRotationError += (recovered.tail<3>() - delta.tail<3>()).norm();
    }
    meanRotationError /= 200.0;
    if(theta >= 5.0e-2) {
      slopeX.push_back(std::log(theta));
      slopeY.push_back(std::log(meanRotationError));
    }
    if(theta == 1.0) {
      errorAtOneRad = meanRotationError;
    }
  }

  const double xMean = std::accumulate(slopeX.begin(), slopeX.end(), 0.0)
      / double(slopeX.size());
  const double yMean = std::accumulate(slopeY.begin(), slopeY.end(), 0.0)
      / double(slopeY.size());
  double covariance = 0.0;
  double variance = 0.0;
  for(size_t i = 0; i < slopeX.size(); ++i) {
    covariance += (slopeX[i] - xMean) * (slopeY[i] - yMean);
    variance += (slopeX[i] - xMean) * (slopeX[i] - xMean);
  }
  const double slope = covariance / variance;
  std::cout << std::setprecision(12)
            << "[WOLF_AUDIT][T1] rotation_loglog_slope=" << slope
            << " error_at_1rad=" << errorAtOneRad
            << " max_translation_error=" << maxTranslationError << std::endl;
  EXPECT_LT(maxTranslationError, 5.0e-15);
  EXPECT_NEAR(errorAtOneRad, 1.0 - 2.0 * std::sin(0.5), 1.0e-12);
  EXPECT_GT(slope, 2.95);
  EXPECT_LT(slope, 3.02);
}

TEST(WolfConventionAuditT3, FejPriorIsAntipodalInvariant) {
  const Eigen::Vector3d pRef(0.8, -0.4, 1.7);
  const Eigen::Quaterniond qRef =
      quaternionFromRpy(4.0 * kDeg, 7.0 * kDeg, 40.0 * kDeg);
  const Eigen::Matrix<double, 6, 1> delta =
      (Eigen::Matrix<double, 6, 1>()
       << 0.06, -0.03, 0.02, 0.17, -0.09, 0.11).finished();
  const std::vector<double> reference = poseVector(pRef, qRef);
  std::array<double, 7> current{};
  ASSERT_TRUE(okvis::ceres::PoseManifold::plus(
      reference.data(), delta.data(), current.data()));
  std::array<double, 7> antipodal = current;
  for(int i = 3; i < 7; ++i) antipodal[size_t(i)] *= -1.0;

  const Eigen::Matrix<double, 6, 1> prior =
      okvis::ceres::GroundNormalLinearizedMarginalPriorFunctor::
          boxMinusPose<double>(current.data(), pRef, qRef);
  const Eigen::Matrix<double, 6, 1> priorAntipodal =
      okvis::ceres::GroundNormalLinearizedMarginalPriorFunctor::
          boxMinusPose<double>(antipodal.data(), pRef, qRef);
  Eigen::Matrix<double, 6, 1> raw;
  Eigen::Matrix<double, 6, 1> rawAntipodal;
  ASSERT_TRUE(okvis::ceres::PoseManifold::minus(
      current.data(), reference.data(), raw.data()));
  ASSERT_TRUE(okvis::ceres::PoseManifold::minus(
      antipodal.data(), reference.data(), rawAntipodal.data()));

  Eigen::Matrix<double, 6, 6> R = Eigen::Matrix<double, 6, 6>::Identity();
  R.diagonal() << 1.0, 1.3, 1.7, 2.0, 2.4, 2.8;
  R(0, 4) = 0.2;
  R(2, 3) = -0.15;
  const Eigen::Matrix<double, 6, 1> d =
      (Eigen::Matrix<double, 6, 1>()
       << 0.3, -0.1, 0.2, 0.07, -0.05, 0.09).finished();
  const double cross = -(R.transpose() * d).dot(prior);
  const double crossAntipodal = -(R.transpose() * d).dot(priorAntipodal);
  std::cout << std::setprecision(12)
            << "[WOLF_AUDIT][T3] prior_antipodal_diff="
            << (prior - priorAntipodal).norm()
            << " raw_minus_rotation_sum="
            << (raw.tail<3>() + rawAntipodal.tail<3>()).norm()
            << " cross_term_diff=" << std::abs(cross - crossAntipodal)
            << std::endl;
  EXPECT_LT((prior - priorAntipodal).norm(), 1.0e-14);
  EXPECT_LT(std::abs(cross - crossAntipodal), 1.0e-14);
  EXPECT_LT((raw.tail<3>() + rawAntipodal.tail<3>()).norm(), 1.0e-14);
  EXPECT_GT((raw.tail<3>() - rawAntipodal.tail<3>()).norm(), 0.1);
}

TEST(WolfConventionAuditT4, NonTrivialFactorJacobiansUsePoseLeftTangent) {
  const Eigen::Vector3d rSB(0.30, -0.15, 0.80);
  const Eigen::Quaterniond qSB =
      quaternionFromRpy(5.0 * kDeg, -3.0 * kDeg, 12.0 * kDeg);
  const Eigen::Matrix3d C_SC =
      quaternionFromRpy(-4.0 * kDeg, 2.0 * kDeg, -9.0 * kDeg)
          .toRotationMatrix();
  const Eigen::Vector3d rSC(-0.12, 0.06, 0.18);
  const std::array<Eigen::Vector3d, 3> deltaRpy{{
      Eigen::Vector3d(3.0, -5.0, 11.0) * kDeg,
      Eigen::Vector3d(-8.0, 6.0, -14.0) * kDeg,
      Eigen::Vector3d(12.0, -10.0, 18.0) * kDeg}};
  double globalMax = 0.0;

  for(size_t setup = 0; setup < deltaRpy.size(); ++setup) {
    const Eigen::Quaterniond qI = quaternionFromRpy(
        (4.0 + 2.0 * setup) * kDeg,
        (7.0 - 1.5 * setup) * kDeg,
        (40.0 + 7.0 * setup) * kDeg);
    const Eigen::Vector3d dr = deltaRpy[setup];
    const Eigen::Quaterniond qJ =
        (quaternionFromRpy(dr.x(), dr.y(), dr.z()) * qI).normalized();
    const Eigen::Vector3d pI(0.7 + 0.1 * setup, -0.4, 1.6);
    const Eigen::Vector3d pJ = pI + Eigen::Vector3d(
        1.1 + 0.2 * setup, 0.24 - 0.05 * setup, 0.31 + 0.04 * setup);
    const std::vector<double> poseI = poseVector(pI, qI);
    const std::vector<double> poseJ = poseVector(pJ, qJ);

    auto run = [&](const char* label,
                   std::unique_ptr<::ceres::CostFunction> cost,
                   std::vector<std::vector<double>> blocks,
                   const std::vector<int>& poseIndices) {
      const JacobianAuditResult result =
          auditPoseJacobians(cost.get(), blocks, poseIndices);
      std::cout << std::setprecision(12)
                << "[WOLF_AUDIT][T4] setup=" << setup
                << " factor=" << label
                << " relative_error=" << result.relativeError
                << " translation_max=" << result.translationColumnError
                << " rotation_max=" << result.rotationColumnError << std::endl;
      globalMax = std::max(globalMax, result.relativeError);
      EXPECT_LT(result.relativeError, 1.0e-6) << label;
    };

    run("planar_se2",
        std::unique_ptr<::ceres::CostFunction>(
            okvis::ceres::WheelSe2ErrorFunctor::Create(
                Eigen::Vector3d(1.0, 0.2, 0.08),
                3.0 * Eigen::Matrix3d::Identity(), rSB, qSB)),
        {poseI, poseJ}, {0, 1});

    run("flat_se3",
        std::unique_ptr<::ceres::CostFunction>(
            okvis::ceres::WheelFlatSe3ErrorFunctor::Create(
                Eigen::Vector3d(1.0, 0.2, 0.08),
                2.0 * Eigen::Matrix<double, 6, 6>::Identity(), rSB, qSB)),
        {poseI, poseJ}, {0, 1});

    Eigen::Matrix<double, 6, 1> roseTheta;
    roseTheta << 0.04, -0.025, 0.09, 0.95, 0.16, 0.08;
    run("rose_minus",
        std::unique_ptr<::ceres::CostFunction>(
            okvis::ceres::rose::WheelRoseMinusErrorFunctor::Create(
                roseTheta, 1.5 * Eigen::Matrix<double, 6, 6>::Identity(),
                rSB, qSB)),
        {poseI, poseJ}, {0, 1});

    const Eigen::Vector3d nC =
        Eigen::AngleAxisd((9.0 + setup) * kDeg, Eigen::Vector3d::UnitY())
        * Eigen::Vector3d::UnitZ();
    run("binary_plane",
        std::unique_ptr<::ceres::CostFunction>(
            okvis::ceres::GroundNormalBinaryPlaneContactFunctor::Create(
                nC, -1.35, Eigen::Vector3d(0.2, -0.1, -0.4),
                C_SC, rSC, qSB.toRotationMatrix(), rSB, 2.3)),
        {poseI, poseJ}, {0, 1});

    std::vector<std::vector<double>> cps = auditControlPointBlocks();
    const Eigen::Vector3d nHat =
        Eigen::AngleAxisd((11.0 + setup) * kDeg,
                          Eigen::Vector3d(0.4, 0.9, 0.0).normalized())
        * Eigen::Vector3d::UnitZ();
    std::vector<std::vector<double>> normalBlocks{poseI};
    normalBlocks.insert(normalBlocks.end(), cps.begin(), cps.end());
    Eigen::Matrix2d normalInformation;
    normalInformation << 4.0, 0.4, 0.4, 7.0;
    run("ground_normal",
        std::unique_ptr<::ceres::CostFunction>(
            okvis::ceres::GroundNormalPathSlopeLookAheadMeasFunctor::Create(
                nHat, normalInformation, C_SC, 0.37, 0.0)),
        normalBlocks, {0});

    std::vector<std::vector<double>> wheelBlocks{poseI, poseJ};
    wheelBlocks.insert(wheelBlocks.end(), cps.begin(), cps.end());
    run("normal_lift",
        std::unique_ptr<::ceres::CostFunction>(
            WheelManifoldPreintBsplineFunctor::Create(
                {1, 2, 3, 4}, auditWheelIncrements(), 2.0, 1.0,
                Eigen::Matrix<double, 6, 6>::Identity(),
                0.0, false, 1.0, rSB, qSB, 0.0)),
        wheelBlocks, {0, 1});

    const Eigen::Quaterniond qRefI =
        (quaternionFromRpy(-0.03, 0.02, -0.04) * qI).normalized();
    const Eigen::Quaterniond qRefJ =
        (quaternionFromRpy(0.025, -0.018, 0.035) * qJ).normalized();
    Eigen::Matrix<double, 12, 12> sqrtInfo =
        Eigen::Matrix<double, 12, 12>::Identity();
    sqrtInfo.diagonal().array() += 0.1 * double(setup + 1);
    sqrtInfo(0, 7) = 0.08;
    sqrtInfo(3, 10) = -0.06;
    Eigen::Matrix<double, 12, 1> dxStar;
    dxStar.setLinSpaced(-0.06, 0.07);
    run("fej_prior",
        std::unique_ptr<::ceres::CostFunction>(
            okvis::ceres::GroundNormalLinearizedTwoPosePriorFunctor::Create(
                pI - Eigen::Vector3d(0.02, -0.01, 0.03), qRefI,
                pJ + Eigen::Vector3d(0.01, 0.02, -0.02), qRefJ,
                sqrtInfo, dxStar)),
        {poseI, poseJ}, {0, 1});
  }
  std::cout << std::setprecision(12)
            << "[WOLF_AUDIT][T4] global_max_relative_error="
            << globalMax << std::endl;
}

struct OneStepIncrementResult {
  Eigen::Vector3d p = Eigen::Vector3d::Zero();
  Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
};

OneStepIncrementResult integrateOneWheelStep(
    double ds, double dyaw, const Eigen::Matrix3d& C_BiW,
    const Eigen::Vector3d& g, const Eigen::Vector3d& gp) {
  OneStepIncrementResult out;
  const Eigen::Vector3d dtheta =
      okvis::ceres::wheelNormalIncrementDeltaTheta(
          ds, dyaw, C_BiW, g, gp);
  out.q = Eigen::Quaterniond(okvis::ceres::expSO3(dtheta)).normalized();
  out.p = ds * okvis::ceres::expSO3(0.5 * dtheta).col(0);
  return out;
}

TEST(WolfConventionAuditT5, InternalRightCovarianceMapsToExternalLeftCoordinates) {
  const std::vector<int> indices{1, 2, 3, 4};
  WheelManifoldPreintBsplineFunctor::Inc inc;
  inc.ds = 0.46;
  inc.dyaw = 0.075;
  inc.s_mid_rel = 0.23;
  inc.s_end_rel = 0.46;
  inc.var_ds = 4.0e-4;
  inc.var_dyaw = 9.0e-5;
  inc.cov_ds_dyaw = 0.3 * std::sqrt(inc.var_ds * inc.var_dyaw);
  WheelManifoldPreintBsplineFunctor functor(
      indices, {inc}, 2.0, 1.0,
      1.0e12 * Eigen::Matrix<double, 6, 6>::Identity(),
      0.0, false, 1.0,
      Eigen::Vector3d(0.30, -0.15, 0.80),
      quaternionFromRpy(5.0 * kDeg, -3.0 * kDeg, 12.0 * kDeg), 0.0);
  std::vector<Eigen::Vector3d> cps;
  cps.emplace_back(0.02, -0.14, 0.0);
  cps.emplace_back(0.08, -0.09, 0.0);
  cps.emplace_back(0.15, -0.02, 0.0);
  cps.emplace_back(0.23, 0.06, 0.0);
  const Eigen::Quaterniond qStart =
      quaternionFromRpy(4.0 * kDeg, 7.0 * kDeg, 40.0 * kDeg);
  const Eigen::Matrix3d C_BiW = qStart.toRotationMatrix().transpose();
  WheelManifoldPreintBsplineFunctor::LogRecord record;
  ASSERT_TRUE(functor.evaluateForLogging(cps, C_BiW, record));

  auto sampleIncrement = [&](double ds, double dyaw) {
    Eigen::Vector3d g, gp, gpp;
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    double u = 0.0;
    EXPECT_TRUE(functor.evaluateSplineFieldsAtS(
        cps, 2.0 + 0.5 * ds, g, gp, gpp, c0, c1, c2, c3, u,
        0.5 * dyaw, dyaw / ds));
    return integrateOneWheelStep(ds, dyaw, C_BiW, g, gp);
  };
  const OneStepIncrementResult nominal = sampleIncrement(inc.ds, inc.dyaw);

  Eigen::Matrix2d Q;
  Q << inc.var_ds, inc.cov_ds_dyaw,
       inc.cov_ds_dyaw, inc.var_dyaw;
  const Eigen::Matrix2d L = Q.llt().matrixL();
  constexpr int kSamples = 100000;
  Eigen::Matrix<double, 6, 1> mean = Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 6> second =
      Eigen::Matrix<double, 6, 6>::Zero();
  std::mt19937 generator(20260721u);
  std::normal_distribution<double> standardNormal(0.0, 1.0);
  for(int i = 0; i < kSamples; ++i) {
    const Eigen::Vector2d noise = L * Eigen::Vector2d(
        standardNormal(generator), standardNormal(generator));
    const OneStepIncrementResult sample = sampleIncrement(
        inc.ds - noise.x(), inc.dyaw - noise.y());
    Eigen::Matrix<double, 6, 1> error;
    error.head<3>() = sample.p - nominal.p;
    error.tail<3>() = okvis::ceres::logSO3Quaternion(
        sample.q * nominal.q.conjugate());
    mean += error;
    second.noalias() += error * error.transpose();
  }
  mean /= double(kSamples);
  const Eigen::Matrix<double, 6, 6> covarianceMc =
      (second - double(kSamples) * mean * mean.transpose())
      / double(kSamples - 1);
  Eigen::Matrix<double, 6, 6> rightToLeft =
      Eigen::Matrix<double, 6, 6>::Identity();
  rightToLeft.bottomRightCorner<3, 3>() = nominal.q.toRotationMatrix();
  const Eigen::Matrix<double, 6, 6> covarianceAnalyticLeft =
      rightToLeft * record.cov_pose * rightToLeft.transpose();
  const double relativeError =
      (covarianceAnalyticLeft - covarianceMc).norm() / covarianceMc.norm();
  const double untransformedError =
      (record.cov_pose - covarianceMc).norm() / covarianceMc.norm();

  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> anaSolver(
      covarianceAnalyticLeft);
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> mcSolver(
      covarianceMc);
  ASSERT_EQ(anaSolver.info(), Eigen::Success);
  ASSERT_EQ(mcSolver.info(), Eigen::Success);
  // Two independent input noises produce a rank-2 first-order covariance.
  // Compare the observable eigenspaces; individual null-space eigenvectors
  // have no stable identity and must not be paired by sorted index.
  const Eigen::Matrix<double, 6, 2> observableAna =
      anaSolver.eigenvectors().rightCols<2>();
  const Eigen::Matrix<double, 6, 2> observableMc =
      mcSolver.eigenvectors().rightCols<2>();
  Eigen::JacobiSVD<Eigen::Matrix2d> subspaceSvd(
      observableAna.transpose() * observableMc);
  const double minSubspaceCosine = std::clamp(
      subspaceSvd.singularValues().minCoeff(), 0.0, 1.0);
  const double maxPrincipalAngleDeg =
      std::acos(minSubspaceCosine) / kDeg;
  const double dominantCosine = std::clamp(
      std::abs(observableAna.col(1).dot(observableMc.col(1))), 0.0, 1.0);
  const double dominantAngleDeg = std::acos(dominantCosine) / kDeg;
  std::cout << std::setprecision(12)
            << "[WOLF_AUDIT][T5] samples=" << kSamples
            << " frobenius_relative_error=" << relativeError
            << " max_principal_angle_deg=" << maxPrincipalAngleDeg
            << " dominant_angle_deg=" << dominantAngleDeg
            << " untransformed_relative_error=" << untransformedError
            << " analytic_eigenvalues=" << anaSolver.eigenvalues().transpose()
            << " mc_eigenvalues=" << mcSolver.eigenvalues().transpose()
            << std::endl;
  EXPECT_LT(relativeError, 0.05);
  EXPECT_LT(maxPrincipalAngleDeg, 5.0);
  EXPECT_LT(dominantAngleDeg, 5.0);
  EXPECT_GT(untransformedError, relativeError);
}

Eigen::Matrix<double, 3, 2> measurementTangentBasis(
    const Eigen::Vector3d& input) {
  Eigen::Vector3d n = input;
  if(!std::isfinite(n.norm()) || n.norm() < 1.0e-12) {
    n = Eigen::Vector3d::UnitZ();
  } else {
    n.normalize();
  }
  Eigen::Vector3d axis = std::abs(n.z()) < 0.9
      ? Eigen::Vector3d::UnitZ() : Eigen::Vector3d::UnitX();
  Eigen::Vector3d b1 = axis - n * n.dot(axis);
  if(b1.squaredNorm() < 1.0e-12) {
    axis = Eigen::Vector3d::UnitY();
    b1 = axis - n * n.dot(axis);
  }
  b1.normalize();
  Eigen::Vector3d b2 = n.cross(b1).normalized();
  Eigen::Matrix<double, 3, 2> B;
  B.col(0) = b1;
  B.col(1) = b2;
  return B;
}

TEST(WolfConventionAuditT6, MeasurementAndFactorUseSameS2Gauge) {
  std::vector<Eigen::Vector3d> normals;
  normals.emplace_back(Eigen::Vector3d::UnitZ());
  normals.emplace_back(-Eigen::Vector3d::UnitZ());
  normals.emplace_back(Eigen::Vector3d(1.0e-9, -2.0e-9, 1.0).normalized());
  normals.emplace_back(Eigen::Vector3d(0.2, -0.4, 0.87).normalized());
  normals.emplace_back(Eigen::Vector3d(-0.7, 0.1, 0.70).normalized());
  for(double dz : {-1.0e-8, 1.0e-8}) {
    const double z = 0.9 + dz;
    normals.push_back(Eigen::Vector3d(std::sqrt(1.0 - z * z), 0.0, z));
  }
  double maxBasisDifference = 0.0;
  for(const Eigen::Vector3d& n : normals) {
    const Eigen::Matrix<double, 3, 2> measurement =
        measurementTangentBasis(n);
    const Eigen::Matrix<double, 3, 2> factor =
        okvis::ceres::GroundNormalPathSlopeLookAheadMeasFunctor::
            buildTangentBasisAtUnit(n);
    maxBasisDifference = std::max(
        maxBasisDifference,
        (measurement.transpose() * factor - Eigen::Matrix2d::Identity()).norm());
  }
  const double zLow = 0.9 - 1.0e-8;
  const double zHigh = 0.9 + 1.0e-8;
  const Eigen::Matrix<double, 3, 2> below = measurementTangentBasis(
      Eigen::Vector3d(std::sqrt(1.0 - zLow * zLow), 0.0, zLow));
  const Eigen::Matrix<double, 3, 2> above = measurementTangentBasis(
      Eigen::Vector3d(std::sqrt(1.0 - zHigh * zHigh), 0.0, zHigh));
  const Eigen::Matrix2d transition = below.transpose() * above;
  const double gaugeJumpDeg = std::acos(std::clamp(
      0.5 * transition.trace(), -1.0, 1.0)) / kDeg;
  std::cout << std::setprecision(12)
            << "[WOLF_AUDIT][T6] max_measurement_factor_basis_error="
            << maxBasisDifference
            << " axis_switch_gauge_jump_deg=" << gaugeJumpDeg << std::endl;
  EXPECT_LT(maxBasisDifference, 1.0e-14);
  // Record the deterministic coordinate jump. The report separately assesses
  // whether the common covariance/residual gauge makes it physical.
  EXPECT_GT(gaugeJumpDeg, 1.0);
}

TEST(WolfConventionAuditT8, FejPriorQuadraticMatchesItsHybridCoordinates) {
  const Eigen::Vector3d pRef(0.6, -0.25, 1.8);
  const Eigen::Quaterniond qRef =
      quaternionFromRpy(4.0 * kDeg, 7.0 * kDeg, 40.0 * kDeg);
  const std::vector<double> reference = poseVector(pRef, qRef);
  Eigen::Matrix<double, 6, 6> R = Eigen::Matrix<double, 6, 6>::Identity();
  R.diagonal() << 1.1, 1.4, 1.8, 2.1, 2.5, 3.0;
  R(0, 4) = 0.13;
  R(2, 3) = -0.17;
  R(4, 1) = 0.09;
  const Eigen::Matrix<double, 6, 1> d =
      (Eigen::Matrix<double, 6, 1>()
       << 0.23, -0.16, 0.08, 0.11, -0.07, 0.13).finished();
  const std::vector<int> blockSizes{7};
  const std::vector<int> blockTypes{
      okvis::ceres::GroundNormalLinearizedMarginalPriorFunctor::kPoseBlock};
  std::vector<Eigen::Vector3d> poseRefs;
  poseRefs.emplace_back(pRef);
  const std::vector<Eigen::Quaterniond> quaternionRefs{qRef};
  std::unique_ptr<::ceres::CostFunction> cost(
      okvis::ceres::GroundNormalLinearizedMarginalPriorFunctor::Create(
          blockSizes, blockTypes, poseRefs, quaternionRefs,
          std::vector<Eigen::Vector3d>(), R, d));
  ASSERT_TRUE(cost != nullptr);
  const double costAtReference = 0.5 * d.squaredNorm();
  const Eigen::Matrix<double, 6, 6> H = R.transpose() * R;
  const Eigen::Matrix<double, 6, 1> b = R.transpose() * d;
  const Eigen::Matrix<double, 6, 1> direction =
      (Eigen::Matrix<double, 6, 1>()
       << 0.35, -0.2, 0.28, 0.4, -0.5, 0.7).finished().normalized();
  double maxSmallRelativeError = 0.0;
  for(const double magnitude : {1.0e-6, 1.0e-4, 1.0e-3, 0.05, 0.3, 1.0}) {
    const Eigen::Matrix<double, 6, 1> requested = magnitude * direction;
    std::array<double, 7> current{};
    ASSERT_TRUE(okvis::ceres::PoseManifold::plus(
        reference.data(), requested.data(), current.data()));
    const double* parameters[] = {current.data()};
    Eigen::Matrix<double, 6, 1> residual;
    ASSERT_TRUE(cost->Evaluate(parameters, residual.data(), nullptr));
    const Eigen::Matrix<double, 6, 1> coordinate =
        okvis::ceres::GroundNormalLinearizedMarginalPriorFunctor::
            boxMinusPose<double>(current.data(), pRef, qRef);
    const double actualChange =
        0.5 * residual.squaredNorm() - costAtReference;
    // ViGraph stores b as the normal-equation RHS (-J^T r). Therefore
    // r=R*dx-d expands with the linear term -b^T*dx.
    const double predictedChange =
        -b.dot(coordinate) + 0.5 * coordinate.dot(H * coordinate);
    const double relativeError = std::abs(actualChange - predictedChange)
        / std::max(1.0, std::abs(actualChange));
    if(magnitude <= 1.0e-3) {
      maxSmallRelativeError = std::max(maxSmallRelativeError, relativeError);
    }
  }

  std::array<double, 7> antipodal{};
  std::copy(reference.begin(), reference.end(), antipodal.begin());
  for(int i = 3; i < 7; ++i) antipodal[size_t(i)] *= -1.0;
  const double* refParameters[] = {reference.data()};
  const double* antiParameters[] = {antipodal.data()};
  Eigen::Matrix<double, 6, 1> refResidual;
  Eigen::Matrix<double, 6, 1> antiResidual;
  ASSERT_TRUE(cost->Evaluate(refParameters, refResidual.data(), nullptr));
  ASSERT_TRUE(cost->Evaluate(antiParameters, antiResidual.data(), nullptr));
  std::cout << std::setprecision(12)
            << "[WOLF_AUDIT][T8] max_small_relative_error="
            << maxSmallRelativeError
            << " antipodal_residual_diff="
            << (refResidual - antiResidual).norm() << std::endl;
  EXPECT_LT(maxSmallRelativeError, 1.0e-12);
  EXPECT_LT((refResidual - antiResidual).norm(), 1.0e-14);
}

}  // namespace
