/**
 * Focused consistency tests for the ground-normal spline and wheel preintegration.
 */

#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <okvis/ViGraph.hpp>
#include <okvis/ViParametersReader.hpp>
#include <okvis/ViGraphEstimator.hpp>
#include <okvis/ceres/GroundNormalError.hpp>
#include <okvis/ceres/PoseLocalParameterization.hpp>
#include <okvis/ceres/SpeedAndBiasParameterBlock.hpp>
#include <okvis/ceres/WheelPlanarError.hpp>
#include <okvis/ceres/WheelRoseError.hpp>
#include <okvis/ceres/WheelSe2Error.hpp>
#include "rose_golden_data.hpp"

namespace {

using okvis::ceres::WheelManifoldPreintBsplineFunctor;

class InspectableViParametersReader final : public okvis::ViParametersReader {
 public:
  bool parseGroundNormalNode(
      const cv::FileNode& node,
      okvis::GroundNormalParameters& parameters) {
    return getGroundNormalCalibration(node, parameters);
  }
};

class InspectableViGraph final : public okvis::ViGraph {
 public:
  okvis::StateId addTestPose(uint64_t value = 42) {
    const okvis::StateId id(value);
    State state;
    state.timestamp = okvis::Time(0.0);
    okvis::kinematics::Transformation T_WS;
    T_WS.setIdentity();
    state.pose = std::make_shared<okvis::ceres::PoseParameterBlock>(
        T_WS, id.value(), state.timestamp);
    problem_->AddParameterBlock(state.pose->parameters(), 7, &poseManifold_);
    state.pose->setLocalParameterizationPtr(&poseManifold_);
    states_[id] = state;
    return id;
  }

  int ctrlAmbientSize(int idx) const {
    return problem_->ParameterBlockSize(
        groundNormalCtrlPts_.at(idx)->parameters());
  }

  int ctrlTangentSize(int idx) const {
    return problem_->ParameterBlockTangentSize(
        groundNormalCtrlPts_.at(idx)->parameters());
  }

  Eigen::Vector3d ctrlEstimate(int idx) const {
    return groundNormalCtrlPts_.at(idx)->estimate();
  }


  size_t binaryPlaneLinkCount(okvis::StateId id) const {
    return states_.at(id).groundNormalBinaryPlaneContactLinks.size();
  }

  size_t groundNormalCtrlPointCount() const {
    return groundNormalCtrlPts_.size();
  }

  const WheelManifoldLink* wheelLink(okvis::StateId from, okvis::StateId to) const {
    const auto stateIt = states_.find(from);
    if(stateIt == states_.end()) {
      return nullptr;
    }
    const auto linkIt = stateIt->second.wheelManifoldLinks.find(to);
    if(linkIt == stateIt->second.wheelManifoldLinks.end()) {
      return nullptr;
    }
    return &linkIt->second;
  }

  int wheelLinkResidualDim(okvis::StateId from, okvis::StateId to) const {
    const WheelManifoldLink* link = wheelLink(from, to);
    return link && link->errorTerm ? link->errorTerm->num_residuals() : -1;
  }

  bool wheelLinkCtrlIndicesEmpty(okvis::StateId from, okvis::StateId to) const {
    const WheelManifoldLink* link = wheelLink(from, to);
    return link != nullptr && link->ctrlIndices.empty();
  }

  int wheelLinkFactorModel(okvis::StateId from, okvis::StateId to) const {
    const WheelManifoldLink* link = wheelLink(from, to);
    return link ? int(link->factorModel) : -1;
  }
};

class InspectableViGraphEstimator final : public okvis::ViGraphEstimator {
 public:
  void addBareState(uint64_t value) {
    const okvis::StateId id(value);
    State state;
    state.timestamp = okvis::Time(0.0);
    states_[id] = state;
  }

  void addIncompatibleWheelLink(uint64_t from, uint64_t to) {
    const okvis::StateId fromId(from);
    const okvis::StateId toId(to);
    WheelManifoldLink link;
    link.state0 = fromId;
    link.state1 = toId;
    link.isPreintegration = true;
    // Empty preintIncs deliberately makes this bridge incompatible.
    states_.at(fromId).wheelManifoldLinks[toId] = link;
    states_.at(toId).wheelManifoldLinks[fromId] = link;
  }

  bool hasState(uint64_t value) const {
    return states_.count(okvis::StateId(value)) != 0;
  }

  bool hasWheelLink(uint64_t from, uint64_t to) const {
    const auto it = states_.find(okvis::StateId(from));
    return it != states_.end()
        && it->second.wheelManifoldLinks.count(okvis::StateId(to)) != 0;
  }

  void addFullState(uint64_t value) {
    const okvis::StateId id(value);
    State state;
    state.timestamp = okvis::Time(double(value) * 0.1);
    okvis::kinematics::Transformation T_WS;
    T_WS.setIdentity();
    state.pose = std::make_shared<okvis::ceres::PoseParameterBlock>(
        T_WS, id.value(), state.timestamp);
    problem_->AddParameterBlock(state.pose->parameters(), 7, &poseManifold_);
    state.pose->setLocalParameterizationPtr(&poseManifold_);
    okvis::SpeedAndBias sb = okvis::SpeedAndBias::Zero();
    state.speedAndBias = std::make_shared<okvis::ceres::SpeedAndBiasParameterBlock>(
        sb, id.value() + 1000000u, state.timestamp);
    problem_->AddParameterBlock(state.speedAndBias->parameters(), 9);
    states_[id] = state;
    AnyState anyState;
    anyState.timestamp = state.timestamp;
    anyState_[id] = anyState;
  }

  size_t wheelLinkIncCount(uint64_t from, uint64_t to) const {
    const auto it = states_.find(okvis::StateId(from));
    if(it == states_.end()) {
      return 0u;
    }
    const auto linkIt = it->second.wheelManifoldLinks.find(okvis::StateId(to));
    if(linkIt == it->second.wheelManifoldLinks.end()) {
      return 0u;
    }
    return linkIt->second.preintIncs.size();
  }

  int wheelLinkFactorModel(uint64_t from, uint64_t to) const {
    const auto it = states_.find(okvis::StateId(from));
    if(it == states_.end()) {
      return -1;
    }
    const auto linkIt = it->second.wheelManifoldLinks.find(okvis::StateId(to));
    if(linkIt == it->second.wheelManifoldLinks.end()) {
      return -1;
    }
    return int(linkIt->second.factorModel);
  }




};

std::array<double, 7> poseArray(
    const Eigen::Vector3d& p, const Eigen::Quaterniond& qIn) {
  const Eigen::Quaterniond q = qIn.normalized();
  return {{p.x(), p.y(), p.z(), q.x(), q.y(), q.z(), q.w()}};
}

std::vector<WheelManifoldPreintBsplineFunctor::Inc> wheelIncrements() {
  std::vector<WheelManifoldPreintBsplineFunctor::Inc> incs;
  double s = 0.0;
  for(int i = 0; i < 4; ++i) {
    WheelManifoldPreintBsplineFunctor::Inc inc;
    inc.ds = 0.12 + 0.01 * i;
    inc.dyaw = 0.008 - 0.001 * i;
    inc.s_mid_rel = s + 0.5 * inc.ds;
    s += inc.ds;
    inc.s_end_rel = s;
    inc.var_ds = 1e-12;
    inc.var_dyaw = 1e-12;
    inc.cov_ds_dyaw = 0.0;
    incs.push_back(inc);
  }
  return incs;
}

double exactVsCacheResidualError() {
  const std::vector<int> indices{1, 2, 3, 4};
  const auto incs = wheelIncrements();
  const Eigen::Matrix<double, 6, 6> information =
      Eigen::Matrix<double, 6, 6>::Identity();
  const Eigen::Quaterniond qSB = Eigen::Quaterniond::Identity();

  WheelManifoldPreintBsplineFunctor exact(
      indices, incs, 2.0, 1.0, information, 0.0, false, 10.0,
      Eigen::Vector3d::Zero(), qSB, 0.45);
  WheelManifoldPreintBsplineFunctor cached(
      indices, incs, 2.0, 1.0, information, 0.0, true, 10.0,
      Eigen::Vector3d::Zero(), qSB, 0.45);

  const Eigen::Quaterniond qI =
      Eigen::AngleAxisd(0.35, Eigen::Vector3d::UnitZ())
      * Eigen::AngleAxisd(-0.08, Eigen::Vector3d::UnitY())
      * Eigen::AngleAxisd(0.04, Eigen::Vector3d::UnitX());
  const Eigen::Quaterniond qJ =
      Eigen::AngleAxisd(0.39, Eigen::Vector3d::UnitZ())
      * Eigen::AngleAxisd(-0.075, Eigen::Vector3d::UnitY())
      * Eigen::AngleAxisd(0.045, Eigen::Vector3d::UnitX());
  std::array<double, 7> poseI = poseArray(Eigen::Vector3d(0.2, -0.1, 0.3), qI);
  std::array<double, 7> poseJ = poseArray(Eigen::Vector3d(0.72, 0.03, 0.28), qJ);

  std::array<std::array<double, 3>, 4> cps;
  {
    cps = {{{{0.035, -0.015, 0.0}},
            {{0.040, -0.010, 0.0}},
            {{0.047, -0.004, 0.0}},
            {{0.052,  0.002, 0.0}}}};
  }

  auto parameters = [&](const std::array<double, 7>& pi) {
    return std::array<const double*, 6>{
        pi.data(), poseJ.data(), cps[0].data(), cps[1].data(),
        cps[2].data(), cps[3].data()};
  };

  std::array<double, 6> residualExact{};
  std::array<double, 6> residualCached{};
  auto baseline = parameters(poseI);
  EXPECT_TRUE(exact(baseline.data(), residualExact.data()));
  EXPECT_TRUE(cached(baseline.data(), residualCached.data()));

  const std::array<double, 6> delta{{
      0.0, 0.0, 0.0, 8e-5, -6e-5, 5e-5}};
  std::array<double, 7> poseIPerturbed{};
  EXPECT_TRUE(okvis::ceres::PoseManifold::plus(
      poseI.data(), delta.data(), poseIPerturbed.data()));
  cps[1][0] += 7e-5;
  cps[2][1] -= 5e-5;
  

  auto perturbed = parameters(poseIPerturbed);
  EXPECT_TRUE(exact(perturbed.data(), residualExact.data()));
  EXPECT_TRUE(cached(perturbed.data(), residualCached.data()));

  Eigen::Map<const Eigen::Matrix<double, 6, 1>> re(residualExact.data());
  Eigen::Map<const Eigen::Matrix<double, 6, 1>> rc(residualCached.data());
  return (re - rc).norm();
}

struct CacheComparison {
  double residualError = std::numeric_limits<double>::infinity();
  double poseJacobianRelativeError = std::numeric_limits<double>::infinity();
  double ctrlJacobianRelativeError = std::numeric_limits<double>::infinity();
};

CacheComparison exactVsCacheComparison(
                                       double poseRotationRad,
                                       double ctrlDeltaNorm) {
  CacheComparison comparison;
  const std::vector<int> indices{1, 2, 3, 4};
  auto incs = wheelIncrements();
  for(size_t i = 0; i < incs.size(); ++i) {
    incs[i].ds *= 1.7;
    incs[i].dyaw = 0.025 - 0.003 * double(i);
  }
  const Eigen::Matrix<double, 6, 6> information =
      25.0 * Eigen::Matrix<double, 6, 6>::Identity();
  const Eigen::Quaterniond qSB = Eigen::Quaterniond::Identity();
  std::unique_ptr<::ceres::CostFunction> exactCost(
      WheelManifoldPreintBsplineFunctor::Create(
          indices, incs, 2.0, 1.0, information, 0.0, false, 0.0500001,
          Eigen::Vector3d::Zero(), qSB, 0.45));
  std::unique_ptr<::ceres::CostFunction> cachedCost(
      WheelManifoldPreintBsplineFunctor::Create(
          indices, incs, 2.0, 1.0, information, 0.0, true, 0.0500001,
          Eigen::Vector3d::Zero(), qSB, 0.45));

  const Eigen::Quaterniond qI =
      Eigen::AngleAxisd(0.35, Eigen::Vector3d::UnitZ())
      * Eigen::AngleAxisd(-0.08, Eigen::Vector3d::UnitY())
      * Eigen::AngleAxisd(0.04, Eigen::Vector3d::UnitX());
  const Eigen::Quaterniond qJ =
      Eigen::AngleAxisd(0.43, Eigen::Vector3d::UnitZ())
      * Eigen::AngleAxisd(-0.065, Eigen::Vector3d::UnitY())
      * Eigen::AngleAxisd(0.052, Eigen::Vector3d::UnitX());
  std::array<double, 7> poseI = poseArray(
      Eigen::Vector3d(0.2, -0.1, 0.3), qI);
  std::array<double, 7> poseJ = poseArray(
      Eigen::Vector3d(1.05, 0.12, 0.27), qJ);

  std::array<std::array<double, 3>, 4> cps;
  {
    cps = {{{{0.035, -0.015, 0.0}},
            {{0.040, -0.010, 0.0}},
            {{0.047, -0.004, 0.0}},
            {{0.052,  0.002, 0.0}}}};
  }

  auto parameters = [&](const std::array<double, 7>& pi) {
    return std::array<const double*, 6>{
        pi.data(), poseJ.data(), cps[0].data(), cps[1].data(),
        cps[2].data(), cps[3].data()};
  };

  std::array<double, 6> residualExact{};
  std::array<double, 6> residualCached{};
  auto baseline = parameters(poseI);
  if(!exactCost->Evaluate(baseline.data(), residualExact.data(), nullptr)
     || !cachedCost->Evaluate(baseline.data(), residualCached.data(), nullptr)) {
    ADD_FAILURE() << "Failed to seed exact/cache wheel factors";
    return comparison;
  }

  const Eigen::Vector3d rotationAxis =
      Eigen::Vector3d(0.3, -0.5, 0.8).normalized();
  std::array<double, 6> delta{{0.0, 0.0, 0.0,
                              poseRotationRad * rotationAxis.x(),
                              poseRotationRad * rotationAxis.y(),
                              poseRotationRad * rotationAxis.z()}};
  std::array<double, 7> poseIPerturbed{};
  if(!okvis::ceres::PoseManifold::plus(
        poseI.data(), delta.data(), poseIPerturbed.data())) {
    ADD_FAILURE() << "Failed to apply pose perturbation";
    return comparison;
  }
  cps[1][0] += ctrlDeltaNorm;
  cps[2][1] -= 0.6 * ctrlDeltaNorm;
  

  std::array<double, 42> exactPoseJacobian{};
  std::array<double, 42> cachedPoseJacobian{};
  std::array<double, 18> exactCtrlJacobian{};
  std::array<double, 18> cachedCtrlJacobian{};
  std::array<double*, 6> exactJacobianPointers{{
      exactPoseJacobian.data(), nullptr, nullptr, exactCtrlJacobian.data(),
      nullptr, nullptr}};
  std::array<double*, 6> cachedJacobianPointers{{
      cachedPoseJacobian.data(), nullptr, nullptr, cachedCtrlJacobian.data(),
      nullptr, nullptr}};
  auto perturbed = parameters(poseIPerturbed);
  if(!exactCost->Evaluate(perturbed.data(), residualExact.data(),
                          exactJacobianPointers.data())
     || !cachedCost->Evaluate(perturbed.data(), residualCached.data(),
                              cachedJacobianPointers.data())) {
    ADD_FAILURE() << "Failed to evaluate perturbed exact/cache wheel factors";
    return comparison;
  }

  using PoseJacobian = Eigen::Matrix<double, 6, 7, Eigen::RowMajor>;
  using CtrlJacobian = Eigen::Matrix<double, 6, 3, Eigen::RowMajor>;
  const Eigen::Map<const Eigen::Matrix<double, 6, 1>> rExact(
      residualExact.data());
  const Eigen::Map<const Eigen::Matrix<double, 6, 1>> rCached(
      residualCached.data());
  const Eigen::Map<const PoseJacobian> jPoseExact(exactPoseJacobian.data());
  const Eigen::Map<const PoseJacobian> jPoseCached(cachedPoseJacobian.data());
  const Eigen::Map<const CtrlJacobian> jCtrlExact(exactCtrlJacobian.data());
  const Eigen::Map<const CtrlJacobian> jCtrlCached(cachedCtrlJacobian.data());

  comparison.residualError = (rExact - rCached).norm();
  comparison.poseJacobianRelativeError =
      (jPoseExact - jPoseCached).norm()
      / std::max(1.0e-12, jPoseExact.norm());
  comparison.ctrlJacobianRelativeError =
      (jCtrlExact - jCtrlCached).norm()
      / std::max(1.0e-12, jCtrlExact.norm());
  return comparison;
}

TEST(LeftPerturbationConvention, PosePlusAndPriorMinusUseWorldFrameLeftOrdering) {
  const Eigen::Vector3d pRef(0.4, -0.2, 1.1);
  const Eigen::Quaterniond qRef =
      Eigen::AngleAxisd(0.7, Eigen::Vector3d::UnitZ())
      * Eigen::AngleAxisd(-0.25, Eigen::Vector3d::UnitY())
      * Eigen::AngleAxisd(0.12, Eigen::Vector3d::UnitX());
  const std::array<double, 7> poseRef = poseArray(pRef, qRef);
  const Eigen::Matrix<double, 6, 1> delta =
      (Eigen::Matrix<double, 6, 1>()
          << 0.03, -0.02, 0.01, 0.18, -0.11, 0.07).finished();
  std::array<double, 7> poseCurrent{};
  ASSERT_TRUE(okvis::ceres::PoseManifold::plus(
      poseRef.data(), delta.data(), poseCurrent.data()));

  const Eigen::Quaterniond qCurrent(
      poseCurrent[6], poseCurrent[3], poseCurrent[4], poseCurrent[5]);
  const Eigen::Vector3d leftLog = okvis::ceres::logSO3Quaternion(
      qCurrent * qRef.conjugate());
  const Eigen::Vector3d rightLog = okvis::ceres::logSO3Quaternion(
      qRef.conjugate() * qCurrent);
  EXPECT_LT((leftLog - delta.tail<3>()).norm(), 1.0e-10);
  EXPECT_GT((rightLog - delta.tail<3>()).norm(), 1.0e-2);

  Eigen::Matrix<double, 6, 1> manifoldMinus;
  ASSERT_TRUE(okvis::ceres::PoseManifold::minus(
      poseCurrent.data(), poseRef.data(), manifoldMinus.data()));
  const Eigen::Matrix<double, 6, 1> generalPriorMinus =
      okvis::ceres::GroundNormalLinearizedMarginalPriorFunctor::
          boxMinusPose<double>(poseCurrent.data(), pRef, qRef);
  const Eigen::Matrix<double, 6, 1> twoPosePriorMinus =
      okvis::ceres::GroundNormalLinearizedTwoPosePriorFunctor::
          boxMinusPose<double>(poseCurrent.data(), pRef, qRef);
  EXPECT_LT((generalPriorMinus - manifoldMinus).norm(), 1.0e-12);
  EXPECT_LT((twoPosePriorMinus - manifoldMinus).norm(), 1.0e-12);

  // OKVIS Minus uses 2*sin(theta/2)*axis rather than the exact logarithm.
  // The ordering is left in both cases; the finite-angle coordinate differs.
  EXPECT_GT((manifoldMinus.tail<3>() - leftLog).norm(), 1.0e-4);

  // PoseManifold::Minus itself is quaternion-sign dependent. The FEJ priors
  // intentionally retain their existing hemisphere normalization so an
  // antipodal representation of the same current rotation gives the same
  // prior coordinate. Both paths agree in the ordinary local chart above.
  std::array<double, 7> poseAntipodal = poseCurrent;
  for(int i = 3; i < 7; ++i) {
    poseAntipodal[size_t(i)] = -poseAntipodal[size_t(i)];
  }
  Eigen::Matrix<double, 6, 1> manifoldMinusAntipodal;
  ASSERT_TRUE(okvis::ceres::PoseManifold::minus(
      poseAntipodal.data(), poseRef.data(), manifoldMinusAntipodal.data()));
  const Eigen::Matrix<double, 6, 1> priorMinusAntipodal =
      okvis::ceres::GroundNormalLinearizedMarginalPriorFunctor::
          boxMinusPose<double>(poseAntipodal.data(), pRef, qRef);
  EXPECT_LT((priorMinusAntipodal - generalPriorMinus).norm(), 1.0e-12);
  EXPECT_LT((manifoldMinusAntipodal.head<3>()
             - manifoldMinus.head<3>()).norm(), 1.0e-12);
  EXPECT_LT((manifoldMinusAntipodal.tail<3>()
             + manifoldMinus.tail<3>()).norm(), 1.0e-12);
}

TEST(LeftPerturbationConvention, NormalResidualPoseJacobianMatchesClosedForm) {
  const double u = 0.37;
  std::array<std::array<double, 3>, 4> cps{{
      {{0.06, -0.04, 0.99}},
      {{0.09, -0.02, 1.01}},
      {{0.13,  0.01, 1.03}},
      {{0.17,  0.04, 1.05}}}};
  const Eigen::Quaterniond qWS =
      Eigen::AngleAxisd(0.55, Eigen::Vector3d::UnitZ())
      * Eigen::AngleAxisd(-0.16, Eigen::Vector3d::UnitY())
      * Eigen::AngleAxisd(0.08, Eigen::Vector3d::UnitX());
  const Eigen::Quaterniond qSC =
      Eigen::AngleAxisd(-0.18, Eigen::Vector3d::UnitZ())
      * Eigen::AngleAxisd(0.07, Eigen::Vector3d::UnitX());
  const Eigen::Matrix3d C_SC = qSC.toRotationMatrix();
  const std::array<double, 7> pose =
      poseArray(Eigen::Vector3d(0.2, -0.1, 0.3), qWS);
  Eigen::Vector3d nW, nWs;
  okvis::ceres::evalPathSlopeNormalAndDerivDs(
      u, cps[0].data(), cps[1].data(), cps[2].data(), cps[3].data(),
      1.0, 0.0, 0.0, nW, nWs);
  const Eigen::Vector3d nPredC =
      C_SC.transpose() * qWS.toRotationMatrix().transpose() * nW;
  const Eigen::Vector3d nHatC =
      (nPredC + Eigen::Vector3d(0.025, -0.018, 0.012)).normalized();
  Eigen::Matrix2d information = Eigen::Matrix2d::Zero();
  information.diagonal() << 4.0, 9.0;
  okvis::ceres::GroundNormalPathSlopeLookAheadMeasFunctor functor(
      nHatC, information, C_SC, u, 0.0);

  auto evaluate = [&](const std::array<double, 7>& poseValue) {
    Eigen::Vector2d residual = Eigen::Vector2d::Zero();
    EXPECT_TRUE(functor(
        poseValue.data(), cps[0].data(), cps[1].data(), cps[2].data(),
        cps[3].data(), residual.data()));
    return residual;
  };

  const Eigen::Matrix<double, 3, 2> B =
      okvis::ceres::GroundNormalPathSlopeLookAheadMeasFunctor::
          buildTangentBasisAtUnit(nHatC);
  const Eigen::Matrix2d sqrtInfo =
      okvis::ceres::GroundNormalPathSlopeLookAheadMeasFunctor::
          sqrtInfoFromInformation2(information);
  Eigen::Matrix<double, 2, 6> analytic =
      Eigen::Matrix<double, 2, 6>::Zero();
  analytic.rightCols<3>() =
      sqrtInfo * B.transpose() * C_SC.transpose()
      * qWS.toRotationMatrix().transpose() * okvis::ceres::skew3(nW);

  Eigen::Matrix<double, 2, 6> finiteDifference;
  const double h = 1.0e-7;
  for(int d = 0; d < 6; ++d) {
    Eigen::Matrix<double, 6, 1> step =
        Eigen::Matrix<double, 6, 1>::Zero();
    step(d) = h;
    std::array<double, 7> plus{};
    std::array<double, 7> minus{};
    ASSERT_TRUE(okvis::ceres::PoseManifold::plus(
        pose.data(), step.data(), plus.data()));
    step(d) = -h;
    ASSERT_TRUE(okvis::ceres::PoseManifold::plus(
        pose.data(), step.data(), minus.data()));
    finiteDifference.col(d) = (evaluate(plus) - evaluate(minus)) / (2.0 * h);
  }
  EXPECT_LT((analytic - finiteDifference).norm(), 2.0e-8);
  EXPECT_LT(finiteDifference.leftCols<3>().norm(), 1.0e-10);
}

TEST(LeftPerturbationConvention,
     WheelStartPoseJacobianMatchesFiniteDifferenceForPathSlope) {
  struct Mode {
    const char* name;
  };
  const std::array<Mode, 1> modes{{
      {"path_slope"}}};
  const std::vector<int> indices{1, 2, 3, 4};
  auto incs = wheelIncrements();
  for(size_t i = 0; i < incs.size(); ++i) {
    incs[i].ds *= 1.8;
    incs[i].dyaw = 0.035 - 0.004 * double(i);
    incs[i].path_frame_valid = true;
    incs[i].path_yaw_mid_rad = 0.6 + 0.02 * double(i);
    incs[i].path_kappa_mid_1pm = incs[i].dyaw / incs[i].ds;
  }
  const Eigen::Quaterniond qStart =
      Eigen::AngleAxisd(0.42, Eigen::Vector3d::UnitZ())
      * Eigen::AngleAxisd(-0.11, Eigen::Vector3d::UnitY())
      * Eigen::AngleAxisd(0.06, Eigen::Vector3d::UnitX());
  const Eigen::Matrix3d C_BiW = qStart.toRotationMatrix().transpose();

  for(const auto& mode : modes) {
    SCOPED_TRACE(mode.name);
    std::vector<Eigen::Vector3d> cps;
    {
      cps.push_back(Eigen::Vector3d(0.035, -0.020, 0.0));
      cps.push_back(Eigen::Vector3d(0.045, -0.010, 0.0));
      cps.push_back(Eigen::Vector3d(0.060,  0.004, 0.0));
      cps.push_back(Eigen::Vector3d(0.075,  0.018, 0.0));
    }
    WheelManifoldPreintBsplineFunctor functor(
        indices, incs, 2.0, 1.0,
        Eigen::Matrix<double, 6, 6>::Identity(), 0.0, false, 1.0,
        Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity(), 0.6);

    auto integrate = [&](const Eigen::Matrix3d& C,
                         Eigen::Vector3d& p,
                         Eigen::Quaterniond& q,
                         Eigen::Matrix<double, 6, 3>* JStart) {
      Eigen::MatrixXd JG;
      Eigen::Matrix<double, 6, 3> localJStart;
      Eigen::Matrix<double, 6, 6> covariance;
      const bool ok = functor.integrateAtControlPoints(
          cps, C, p, q, JG, localJStart, covariance);
      if(JStart) {
        *JStart = localJStart;
      }
      return ok;
    };

    Eigen::Vector3d p0;
    Eigen::Quaterniond q0;
    Eigen::Matrix<double, 6, 3> JStart;
    ASSERT_TRUE(integrate(C_BiW, p0, q0, &JStart));
    const double h = 1.0e-6;
    for(int d = 0; d < 3; ++d) {
      const Eigen::Vector3d axis = Eigen::Vector3d::Unit(d);
      // R_WB+ = Exp(delta_W) R_WB implies
      // C_BW+ = C_BW Exp(-delta_W).
      const Eigen::Matrix3d CPlus =
          C_BiW * okvis::ceres::expSO3(-h * axis);
      const Eigen::Matrix3d CMinus =
          C_BiW * okvis::ceres::expSO3(h * axis);
      Eigen::Vector3d pPlus, pMinus;
      Eigen::Quaterniond qPlus, qMinus;
      ASSERT_TRUE(integrate(CPlus, pPlus, qPlus, nullptr));
      ASSERT_TRUE(integrate(CMinus, pMinus, qMinus, nullptr));
      const Eigen::Vector3d dp = (pPlus - pMinus) / (2.0 * h);
      const Eigen::Vector3d dr =
          (okvis::ceres::logSO3Quaternion(q0.conjugate() * qPlus)
           - okvis::ceres::logSO3Quaternion(q0.conjugate() * qMinus))
          / (2.0 * h);
      EXPECT_LT((JStart.topRows<3>().col(d) - dp).norm(), 8.0e-5);
      EXPECT_LT((JStart.bottomRows<3>().col(d) - dr).norm(), 8.0e-5);
    }
  }
}

TEST(LeftPerturbationConvention,
     WheelResidualAutoDiffIncludesSensorBodyLeverArm) {
  const std::vector<int> indices{1, 2, 3, 4};
  const auto incs = wheelIncrements();
  const Eigen::Vector3d rSB(0.42, -0.17, 0.13);
  const Eigen::Quaterniond qSB =
      Eigen::AngleAxisd(0.08, Eigen::Vector3d::UnitZ())
      * Eigen::AngleAxisd(-0.04, Eigen::Vector3d::UnitY());
  std::unique_ptr<::ceres::CostFunction> cost(
      WheelManifoldPreintBsplineFunctor::Create(
          indices, incs, 2.0, 1.0,
          Eigen::Matrix<double, 6, 6>::Identity(), 0.0, false, 1.0,
          rSB, qSB, 0.0));

  const Eigen::Quaterniond qI =
      Eigen::AngleAxisd(0.35, Eigen::Vector3d::UnitZ())
      * Eigen::AngleAxisd(-0.08, Eigen::Vector3d::UnitY());
  const Eigen::Quaterniond qJ =
      Eigen::AngleAxisd(0.40, Eigen::Vector3d::UnitZ())
      * Eigen::AngleAxisd(-0.06, Eigen::Vector3d::UnitY());
  const std::array<double, 7> poseI =
      poseArray(Eigen::Vector3d(0.2, -0.1, 0.3), qI);
  const std::array<double, 7> poseJ =
      poseArray(Eigen::Vector3d(0.75, 0.04, 0.28), qJ);
  std::array<std::array<double, 3>, 4> cps{{
      {{0.06, -0.04, 0.99}},
      {{0.09, -0.02, 1.01}},
      {{0.13,  0.01, 1.03}},
      {{0.17,  0.04, 1.05}}}};

  auto parameters = [&](const std::array<double, 7>& pi,
                        const std::array<double, 7>& pj) {
    return std::array<const double*, 6>{
        pi.data(), pj.data(), cps[0].data(), cps[1].data(),
        cps[2].data(), cps[3].data()};
  };
  std::array<double, 42> ambientI{};
  std::array<double, 42> ambientJ{};
  std::array<double*, 6> jacobianPointers{{
      ambientI.data(), ambientJ.data(), nullptr, nullptr, nullptr, nullptr}};
  std::array<double, 6> residual{};
  auto baseline = parameters(poseI, poseJ);
  ASSERT_TRUE(cost->Evaluate(
      baseline.data(), residual.data(), jacobianPointers.data()));

  Eigen::Matrix<double, 7, 6, Eigen::RowMajor> plusJacI;
  Eigen::Matrix<double, 7, 6, Eigen::RowMajor> plusJacJ;
  ASSERT_TRUE(okvis::ceres::PoseManifold::plusJacobian(
      poseI.data(), plusJacI.data()));
  ASSERT_TRUE(okvis::ceres::PoseManifold::plusJacobian(
      poseJ.data(), plusJacJ.data()));
  using AmbientJacobian = Eigen::Matrix<double, 6, 7, Eigen::RowMajor>;
  const Eigen::Map<const AmbientJacobian> ambientJacI(ambientI.data());
  const Eigen::Map<const AmbientJacobian> ambientJacJ(ambientJ.data());
  const Eigen::Matrix<double, 6, 6> localJacI = ambientJacI * plusJacI;
  const Eigen::Matrix<double, 6, 6> localJacJ = ambientJacJ * plusJacJ;

  Eigen::Matrix<double, 6, 6> finiteI;
  Eigen::Matrix<double, 6, 6> finiteJ;
  const double h = 1.0e-7;
  for(int d = 0; d < 6; ++d) {
    Eigen::Matrix<double, 6, 1> step =
        Eigen::Matrix<double, 6, 1>::Zero();
    step(d) = h;
    std::array<double, 7> plus{};
    std::array<double, 7> minus{};
    std::array<double, 6> rPlus{};
    std::array<double, 6> rMinus{};

    ASSERT_TRUE(okvis::ceres::PoseManifold::plus(
        poseI.data(), step.data(), plus.data()));
    step(d) = -h;
    ASSERT_TRUE(okvis::ceres::PoseManifold::plus(
        poseI.data(), step.data(), minus.data()));
    auto paramsPlusI = parameters(plus, poseJ);
    auto paramsMinusI = parameters(minus, poseJ);
    ASSERT_TRUE(cost->Evaluate(paramsPlusI.data(), rPlus.data(), nullptr));
    ASSERT_TRUE(cost->Evaluate(paramsMinusI.data(), rMinus.data(), nullptr));
    finiteI.col(d) =
        (Eigen::Map<Eigen::Matrix<double, 6, 1>>(rPlus.data())
         - Eigen::Map<Eigen::Matrix<double, 6, 1>>(rMinus.data()))
        / (2.0 * h);

    step.setZero();
    step(d) = h;
    ASSERT_TRUE(okvis::ceres::PoseManifold::plus(
        poseJ.data(), step.data(), plus.data()));
    step(d) = -h;
    ASSERT_TRUE(okvis::ceres::PoseManifold::plus(
        poseJ.data(), step.data(), minus.data()));
    auto paramsPlusJ = parameters(poseI, plus);
    auto paramsMinusJ = parameters(poseI, minus);
    ASSERT_TRUE(cost->Evaluate(paramsPlusJ.data(), rPlus.data(), nullptr));
    ASSERT_TRUE(cost->Evaluate(paramsMinusJ.data(), rMinus.data(), nullptr));
    finiteJ.col(d) =
        (Eigen::Map<Eigen::Matrix<double, 6, 1>>(rPlus.data())
         - Eigen::Map<Eigen::Matrix<double, 6, 1>>(rMinus.data()))
        / (2.0 * h);
  }
  EXPECT_LT((localJacI - finiteI).norm(), 2.0e-5);
  EXPECT_LT((localJacJ - finiteJ).norm(), 2.0e-5);
}

TEST(WheelNormalMerge, FailureKeepsStateAndOriginalLinks) {
  InspectableViGraphEstimator graph;
  graph.addBareState(10);
  graph.addBareState(20);
  graph.addBareState(30);
  graph.addIncompatibleWheelLink(10, 20);
  graph.addIncompatibleWheelLink(20, 30);

  EXPECT_FALSE(graph.eliminateStateByImuMerge(
      okvis::StateId(20), okvis::StateId(10)));
  EXPECT_TRUE(graph.hasState(20));
  EXPECT_TRUE(graph.hasWheelLink(10, 20));
  EXPECT_TRUE(graph.hasWheelLink(20, 30));
  EXPECT_FALSE(graph.hasWheelLink(10, 30));
}

TEST(WheelNormalPathFrame, FixedIncrementMetadataOverridesLocalYaw) {
  const std::vector<int> indices{1, 2, 3, 4};
  WheelManifoldPreintBsplineFunctor::Inc inc;
  inc.ds = 0.5;
  inc.dyaw = 0.06;
  inc.s_mid_rel = 0.25;
  inc.s_end_rel = 0.5;
  inc.var_ds = 1.0e-12;
  inc.var_dyaw = 1.0e-12;
  inc.path_frame_valid = true;
  inc.path_yaw_mid_rad = 0.8;
  inc.path_kappa_mid_1pm = 0.12;

  const Eigen::Matrix<double,6,6> information =
      Eigen::Matrix<double,6,6>::Identity();
  std::vector<Eigen::Vector3d> cps;
  cps.push_back(Eigen::Vector3d(0.04, -0.03, 0.0));
  cps.push_back(Eigen::Vector3d(0.06, -0.01, 0.0));
  cps.push_back(Eigen::Vector3d(0.08,  0.02, 0.0));
  cps.push_back(Eigen::Vector3d(0.10,  0.04, 0.0));
  const Eigen::Matrix3d C_BiW =
      (Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ())
       * Eigen::AngleAxisd(-0.08, Eigen::Vector3d::UnitY()))
          .toRotationMatrix().transpose();

  WheelManifoldPreintBsplineFunctor fixed(
      indices, {inc}, 2.0, 1.0, information, 0.0, false, 1.0,
      Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity(), 0.0);
  inc.path_frame_valid = false;
  WheelManifoldPreintBsplineFunctor matchingFallback(
      indices, {inc}, 2.0, 1.0, information, 0.0, false, 1.0,
      Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity(), 0.77);
  WheelManifoldPreintBsplineFunctor differentFallback(
      indices, {inc}, 2.0, 1.0, information, 0.0, false, 1.0,
      Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity(), 0.0);

  WheelManifoldPreintBsplineFunctor::LogRecord fixedLog;
  WheelManifoldPreintBsplineFunctor::LogRecord matchingLog;
  WheelManifoldPreintBsplineFunctor::LogRecord differentLog;
  ASSERT_TRUE(fixed.evaluateForLogging(cps, C_BiW, fixedLog));
  ASSERT_TRUE(matchingFallback.evaluateForLogging(
      cps, C_BiW, matchingLog));
  ASSERT_TRUE(differentFallback.evaluateForLogging(
      cps, C_BiW, differentLog));

  EXPECT_LT((fixedLog.p_int - matchingLog.p_int).norm(), 1.0e-12);
  EXPECT_LT(okvis::ceres::logSO3Quaternion(
      fixedLog.q_int.conjugate() * matchingLog.q_int).norm(), 1.0e-12);
  EXPECT_GT((fixedLog.p_int - differentLog.p_int).norm(), 1.0e-6);
}

TEST(WheelNormalPathFrame, YawCurvatureNoiseEntersRollPitchCovariance) {
  const std::vector<int> indices{1, 2, 3, 4};
  WheelManifoldPreintBsplineFunctor::Inc inc;
  inc.ds = 0.45;
  inc.dyaw = 0.05;
  inc.s_mid_rel = 0.225;
  inc.s_end_rel = 0.45;
  inc.var_ds = 1.0e-12;
  inc.var_dyaw = 1.0e-4;
  inc.path_frame_valid = true;
  inc.path_yaw_mid_rad = 0.65;
  inc.path_kappa_mid_1pm = inc.dyaw / inc.ds;

  std::vector<Eigen::Vector3d> cps;
  cps.push_back(Eigen::Vector3d(0.05, -0.04, 0.0));
  cps.push_back(Eigen::Vector3d(0.07, -0.02, 0.0));
  cps.push_back(Eigen::Vector3d(0.10,  0.01, 0.0));
  cps.push_back(Eigen::Vector3d(0.12,  0.03, 0.0));
  WheelManifoldPreintBsplineFunctor functor(
      indices, {inc}, 2.0, 1.0,
      Eigen::Matrix<double,6,6>::Identity(), 0.0, false, 1.0,
      Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity(), 0.0);
  WheelManifoldPreintBsplineFunctor::LogRecord record;
  ASSERT_TRUE(functor.evaluateForLogging(
      cps, Eigen::Matrix3d::Identity(), record));
  EXPECT_GT(record.cov_pose(3,3) + record.cov_pose(4,4), 1.0e-10);
  EXPECT_GT(record.cov_pose(5,5), 1.0e-8);
}

TEST(WheelNormalCache, MidpointTranslationJacobiansMatchFiniteDifference) {
  const std::vector<int> indices{1, 2, 3, 4};
  auto incs = wheelIncrements();
  for(size_t i = 0; i < incs.size(); ++i) {
    incs[i].ds *= 1.8;
    incs[i].dyaw = 0.035 - 0.004 * double(i);
  }
  const Eigen::Matrix<double,6,6> information =
      Eigen::Matrix<double,6,6>::Identity();
  WheelManifoldPreintBsplineFunctor functor(
      indices, incs, 2.0, 1.0, information, 0.0, false, 10.0,
      Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity(), 0.0);

  std::vector<Eigen::Vector3d> cps;
  cps.push_back(Eigen::Vector3d(0.06, -0.04, 0.99));
  cps.push_back(Eigen::Vector3d(0.09, -0.02, 1.01));
  cps.push_back(Eigen::Vector3d(0.13,  0.01, 1.03));
  cps.push_back(Eigen::Vector3d(0.17,  0.04, 1.05));
  const Eigen::Quaterniond qStart =
      Eigen::AngleAxisd(0.42, Eigen::Vector3d::UnitZ())
      * Eigen::AngleAxisd(-0.11, Eigen::Vector3d::UnitY())
      * Eigen::AngleAxisd(0.06, Eigen::Vector3d::UnitX());
  const Eigen::Matrix3d C_BiW = qStart.toRotationMatrix().transpose();

  auto integrate = [&](const std::vector<Eigen::Vector3d>& values,
                       const Eigen::Matrix3d& C,
                       Eigen::Vector3d& p,
                       Eigen::Quaterniond& q,
                       Eigen::MatrixXd* JG,
                       Eigen::Matrix<double,6,3>* JT) {
    Eigen::MatrixXd localJG;
    Eigen::Matrix<double,6,3> localJT;
    Eigen::Matrix<double,6,6> covariance;
    const bool ok = functor.integrateAtControlPoints(
        values, C, p, q, localJG, localJT, covariance);
    if(JG) *JG = localJG;
    if(JT) *JT = localJT;
    return ok;
  };

  Eigen::Vector3d p0;
  Eigen::Quaterniond q0;
  Eigen::MatrixXd JG;
  Eigen::Matrix<double,6,3> JT;
  ASSERT_TRUE(integrate(cps, C_BiW, p0, q0, &JG, &JT));

  const double h = 1.0e-6;
  std::vector<Eigen::Vector3d> cpPlus = cps;
  std::vector<Eigen::Vector3d> cpMinus = cps;
  cpPlus[1].x() += h;
  cpMinus[1].x() -= h;
  Eigen::Vector3d pPlus, pMinus;
  Eigen::Quaterniond qPlus, qMinus;
  ASSERT_TRUE(integrate(cpPlus, C_BiW, pPlus, qPlus, nullptr, nullptr));
  ASSERT_TRUE(integrate(cpMinus, C_BiW, pMinus, qMinus, nullptr, nullptr));
  const Eigen::Vector3d dpDcp = (pPlus - pMinus) / (2.0 * h);
  const Eigen::Vector3d drDcp =
      (okvis::ceres::logSO3Quaternion(q0.conjugate() * qPlus)
       - okvis::ceres::logSO3Quaternion(q0.conjugate() * qMinus))
      / (2.0 * h);
  EXPECT_LT((JG.block<3,1>(0, 3) - dpDcp).norm(), 2.0e-5);
  EXPECT_LT((JG.block<3,1>(3, 3) - drDcp).norm(), 2.0e-5);

  const Eigen::Vector3d axis =
      Eigen::Vector3d(0.3, -0.5, 0.8).normalized();
  const Eigen::Matrix3d CPlus = C_BiW * okvis::ceres::expSO3(-h * axis);
  const Eigen::Matrix3d CMinus = C_BiW * okvis::ceres::expSO3(h * axis);
  ASSERT_TRUE(integrate(cps, CPlus, pPlus, qPlus, nullptr, nullptr));
  ASSERT_TRUE(integrate(cps, CMinus, pMinus, qMinus, nullptr, nullptr));
  const Eigen::Vector3d dpDtheta = (pPlus - pMinus) / (2.0 * h);
  const Eigen::Vector3d drDtheta =
      (okvis::ceres::logSO3Quaternion(q0.conjugate() * qPlus)
       - okvis::ceres::logSO3Quaternion(q0.conjugate() * qMinus))
      / (2.0 * h);
  EXPECT_LT((JT.topRows<3>() * axis - dpDtheta).norm(), 3.0e-5);
  EXPECT_LT((JT.bottomRows<3>() * axis - drDtheta).norm(), 3.0e-5);
}

TEST(GroundNormalDerivative, ProjectedDerivativeRemovesRadialFieldMotion) {
  Eigen::Vector3d g(0.2, -0.1, 1.4);
  Eigen::Vector3d gs = 2.3 * g;
  Eigen::Vector3d gss = -0.7 * g;
  okvis::ceres::projectUnitNormalFieldDerivatives(g, gs, gss);
  EXPECT_NEAR(g.norm(), 1.0, 1e-12);
  EXPECT_LT(gs.norm(), 1e-11);
  EXPECT_LT(gss.norm(), 1e-10);
}

TEST(GroundNormalDerivative, ProjectedFirstAndSecondDerivativeMatchFiniteDifference) {
  const Eigen::Vector3d g0(0.25, -0.18, 1.3);
  const Eigen::Vector3d g1(0.08, 0.05, -0.03);
  const Eigen::Vector3d g2(-0.02, 0.04, 0.01);
  Eigen::Vector3d n = g0;
  Eigen::Vector3d ns = g1;
  Eigen::Vector3d nss = g2;
  okvis::ceres::projectUnitNormalFieldDerivatives(n, ns, nss);

  const double h = 1e-4;
  auto unitField = [&](double s) {
    const Eigen::Vector3d raw = g0 + s * g1 + 0.5 * s * s * g2;
    return raw.normalized();
  };
  const Eigen::Vector3d np = unitField(h);
  const Eigen::Vector3d nm = unitField(-h);
  const Eigen::Vector3d nsFd = (np - nm) / (2.0 * h);
  const Eigen::Vector3d nssFd = (np - 2.0 * unitField(0.0) + nm) / (h * h);
  EXPECT_LT((ns - nsFd).norm(), 2e-8);
  EXPECT_LT((nss - nssFd).norm(), 2e-6);
}

TEST(GroundNormalDerivative, PathSlopeFirstAndSecondDerivativeMatchFiniteDifference) {
  std::array<double, 3> c0{{0.02, -0.025, 0.0}};
  std::array<double, 3> c1{{0.04, -0.012, 0.0}};
  std::array<double, 3> c2{{0.07,  0.006, 0.0}};
  std::array<double, 3> c3{{0.09,  0.018, 0.0}};
  const double knotDs = 0.8;
  const double u = 0.43;
  const double yaw = 0.72;
  const double kappa = 0.065;

  Eigen::Vector3d n, ns, nss;
  okvis::ceres::evalPathSlopeNormalAndDerivDs(
      u, c0.data(), c1.data(), c2.data(), c3.data(), knotDs,
      yaw, kappa, n, ns, &nss);

  const double h = 1e-4;
  auto normalAtOffset = [&](double ds) {
    Eigen::Vector3d value, derivative;
    okvis::ceres::evalPathSlopeNormalAndDerivDs(
        u + ds / knotDs, c0.data(), c1.data(), c2.data(), c3.data(),
        knotDs, yaw + kappa * ds, kappa, value, derivative);
    return value;
  };
  const Eigen::Vector3d np = normalAtOffset(h);
  const Eigen::Vector3d nm = normalAtOffset(-h);
  const Eigen::Vector3d nsFd = (np - nm) / (2.0 * h);
  const Eigen::Vector3d nssFd = (np - 2.0 * n + nm) / (h * h);
  EXPECT_LT((ns - nsFd).norm(), 3e-8);
  EXPECT_LT((nss - nssFd).norm(), 3e-6);
}

TEST(GroundNormalPlaneOffsetMap,
     RawPlanePreservesPointOffsetAndVariance) {
  const Eigen::Vector3d n_C(0.0, -1.0, 0.0);
  const Eigen::Vector3d pointRawC(4.0, 2.5, -0.75);
  okvis::ceres::Metric3dPlaneOffsetCalibration calibrated;
  ASSERT_TRUE(okvis::ceres::calibrateMetric3dPlaneOffset(
      n_C, pointRawC, 0.09, calibrated));

  EXPECT_TRUE(calibrated.planePointRawC.isApprox(pointRawC, 1.0e-12));
  EXPECT_TRUE(calibrated.planePointCalibratedC.isApprox(
      pointRawC, 1.0e-12));
  EXPECT_NEAR(calibrated.dRawC, 2.5, 1.0e-12);
  EXPECT_NEAR(calibrated.dCalibratedC, 2.5, 1.0e-12);
  EXPECT_NEAR(calibrated.varianceRawM2, 0.09, 1.0e-12);
  EXPECT_NEAR(calibrated.varianceCalibratedM2,
              0.09, 1.0e-12);
}

TEST(GroundNormalPlaneOffsetMap,
     FrozenObservedPlaneProducesNonzeroFutureContactResidual) {
  const Eigen::Vector3d n_W = Eigen::Vector3d::UnitZ();
  const Eigen::Vector3d planePoint_W(0.0, 0.0, 1.0);
  const Eigen::Vector3d q_B = Eigen::Vector3d::Zero();
  const Eigen::Matrix3d C_SB = Eigen::Matrix3d::Identity();
  const Eigen::Vector3d r_SB = Eigen::Vector3d::Zero();
  std::unique_ptr<::ceres::CostFunction> cost(
      okvis::ceres::GroundNormalBinaryPlaneContactFunctor::Create(
          n_W, 0.0, q_B, Eigen::Matrix3d::Identity(), planePoint_W,
          C_SB, r_SB, 4.0));

  // A fixed identity reference encodes the observed world plane as r_SC.
  const double referencePose[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0};
  double futurePose[7] = {0.0, 0.0, 1.25, 0.0, 0.0, 0.0, 1.0};
  const double* parameters[] = {referencePose, futurePose};
  double residual[1] = {0.0};
  ASSERT_TRUE(cost->Evaluate(parameters, residual, nullptr));
  EXPECT_NEAR(residual[0], 1.0, 1.0e-12);

  futurePose[2] = 1.0;
  ASSERT_TRUE(cost->Evaluate(parameters, residual, nullptr));
  EXPECT_NEAR(residual[0], 0.0, 1.0e-12);
}

TEST(GroundNormalPlaneOffsetMap,
     BinaryPlaneContactCouplesSourceAndTargetWithoutFreezingWorldPlane) {
  const Eigen::Vector3d n_C = Eigen::Vector3d::UnitZ();
  const Eigen::Vector3d q_B = Eigen::Vector3d::Zero();
  const Eigen::Matrix3d identity = Eigen::Matrix3d::Identity();
  const Eigen::Vector3d zero = Eigen::Vector3d::Zero();
  std::unique_ptr<::ceres::CostFunction> cost(
      okvis::ceres::GroundNormalBinaryPlaneContactFunctor::Create(
          n_C, -1.0, q_B, identity, zero, identity, zero, 2.0));

  auto source = poseArray(Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity());
  auto target = poseArray(Eigen::Vector3d(0.0, 0.0, 2.0),
                          Eigen::Quaterniond::Identity());
  const double* parameters[] = {source.data(), target.data()};
  double residual[1] = {0.0};
  ASSERT_TRUE(cost->Evaluate(parameters, residual, nullptr));
  EXPECT_NEAR(residual[0], 2.0, 1.0e-12);

  source[2] += 3.0;
  target[2] += 3.0;
  ASSERT_TRUE(cost->Evaluate(parameters, residual, nullptr));
  EXPECT_NEAR(residual[0], 2.0, 1.0e-12);

  target[2] -= 1.0;
  ASSERT_TRUE(cost->Evaluate(parameters, residual, nullptr));
  EXPECT_NEAR(residual[0], 0.0, 1.0e-12);
}

TEST(GroundNormalPlaneOffsetMap,
     ProductionGraphMirrorsBinaryPlaneContactLinkOnBothPoses) {
  InspectableViGraph graph;
  const okvis::StateId source = graph.addTestPose(500);
  const okvis::StateId target = graph.addTestPose(501);
  ASSERT_TRUE(graph.addGroundNormalBinaryPlaneContact(
      source, target, Eigen::Vector3d::UnitZ(), -1.0,
      Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity(),
      Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity(),
      Eigen::Vector3d::Zero(), 4.0, "Cauchy"));
  EXPECT_EQ(graph.binaryPlaneLinkCount(source), 1u);
  EXPECT_EQ(graph.binaryPlaneLinkCount(target), 1u);
  EXPECT_FALSE(graph.addGroundNormalBinaryPlaneContact(
      source, source, Eigen::Vector3d::UnitZ(), -1.0,
      Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity(),
      Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity(),
      Eigen::Vector3d::Zero(), 4.0, "Cauchy"));
}


TEST(WheelNormalOptionContract,
     SharedNoImuKernelMatchesFactorForPathSlope) {
  const std::vector<int> indices{1, 2, 3, 4};
  WheelManifoldPreintBsplineFunctor::Inc inc;
  inc.ds = 0.2;
  inc.dyaw = 0.03;
  inc.s_mid_rel = 0.1;
  inc.s_end_rel = 0.2;
  const std::vector<WheelManifoldPreintBsplineFunctor::Inc> incs{inc};
  std::vector<Eigen::Vector3d> cps;
  cps.push_back(Eigen::Vector3d(0.03, -0.02, 0.0));
  cps.push_back(Eigen::Vector3d(0.04, -0.01, 0.0));
  cps.push_back(Eigen::Vector3d(0.06, 0.01, 0.0));
  cps.push_back(Eigen::Vector3d(0.08, 0.03, 0.0));
  const Eigen::Quaterniond qStart =
      Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitZ())
      * Eigen::AngleAxisd(0.15, Eigen::Vector3d::UnitY());
  const Eigen::Matrix3d C_BiW = qStart.toRotationMatrix().transpose();

  {
    WheelManifoldPreintBsplineFunctor factor(
        indices, incs, 2.0, 1.0,
        Eigen::Matrix<double, 6, 6>::Identity(),
        0.0, false, 1.0, Eigen::Vector3d::Zero(),
        Eigen::Quaterniond::Identity(), 0.45);
    WheelManifoldPreintBsplineFunctor::LogRecord log;
    ASSERT_TRUE(factor.evaluateForLogging(cps, C_BiW, log));

    Eigen::Vector3d g;
    Eigen::Vector3d g_s;
    okvis::ceres::evalWheelNormalSplineFieldsAtSegment(
        0.1, cps[0].data(), cps[1].data(), cps[2].data(), cps[3].data(),
        1.0, 0.45 + 0.5 * inc.dyaw, inc.dyaw / inc.ds, g, g_s);
    const Eigen::Vector3d dtheta =
        okvis::ceres::wheelNormalIncrementDeltaTheta(
            inc.ds, inc.dyaw, C_BiW, g, g_s);
    const Eigen::Matrix3d Rhalf =
        okvis::ceres::expSO3(0.5 * dtheta);
    const Eigen::Vector3d expectedTranslation =
        inc.ds * Rhalf.col(0);
    const Eigen::Quaterniond expectedRotation(
        okvis::ceres::expSO3(dtheta));

    EXPECT_LT((log.p_int - expectedTranslation).norm(), 1.0e-12);
    EXPECT_LT(okvis::ceres::logSO3Quaternion(
        expectedRotation.conjugate() * log.q_int).norm(), 1.0e-12);
  }
}


TEST(GroundNormalGraph, PathSlopeControlPointHasTwoDimensionalTangent) {
  InspectableViGraph graph;
  ASSERT_TRUE(graph.ensureGroundNormalCtrlPoint(
      7, Eigen::Vector3d(0.03, -0.02, 123.0)));
  ASSERT_TRUE(graph.setGroundNormalCtrlPointPathSlopeManifold(7));
  EXPECT_EQ(graph.ctrlAmbientSize(7), 3);
  EXPECT_EQ(graph.ctrlTangentSize(7), 2);
  EXPECT_DOUBLE_EQ(graph.ctrlEstimate(7).z(), 0.0);
}

TEST(WheelNormalCovariance,
     InternalEncoderPropagationAndExternalModelFloorAreSeparated) {
  const std::vector<int> indices{1, 2, 3, 4};
  auto incs = wheelIncrements();
  for(size_t i = 0; i < incs.size(); ++i) {
    incs[i].var_ds = (2.0 + double(i)) * 1.0e-6;
    incs[i].var_dyaw = (3.0 + double(i)) * 1.0e-7;
    incs[i].cov_ds_dyaw =
        0.15 * std::sqrt(incs[i].var_ds * incs[i].var_dyaw);
  }
  Eigen::Matrix<double, 6, 6> modelFloor =
      Eigen::Matrix<double, 6, 6>::Zero();
  modelFloor.diagonal() << 0.04, 0.04, 0.09, 0.01, 0.01, 0.02;
  const Eigen::Matrix<double, 6, 6> information = modelFloor.inverse();
  std::vector<Eigen::Vector3d> cps;
  cps.push_back(Eigen::Vector3d(0.06, -0.04, 0.99));
  cps.push_back(Eigen::Vector3d(0.09, -0.02, 1.01));
  cps.push_back(Eigen::Vector3d(0.13,  0.01, 1.03));
  cps.push_back(Eigen::Vector3d(0.17,  0.04, 1.05));
  const Eigen::Quaterniond qStart =
      Eigen::AngleAxisd(0.42, Eigen::Vector3d::UnitZ())
      * Eigen::AngleAxisd(-0.11, Eigen::Vector3d::UnitY());

  WheelManifoldPreintBsplineFunctor base(
      indices, incs, 2.0, 1.0, information, 0.0, false, 1.0,
      Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity(), 0.0);
  WheelManifoldPreintBsplineFunctor::LogRecord baseLog;
  ASSERT_TRUE(base.evaluateForLogging(
      cps, qStart.toRotationMatrix().transpose(), baseLog));
  EXPECT_LT((baseLog.cov_floor - modelFloor).norm(), 1.0e-10);
  Eigen::Matrix<double, 6, 6> expectedTotal =
      baseLog.cov_pose + baseLog.cov_floor;
  expectedTotal.diagonal().array() += 1.0e-12;
  EXPECT_LT((baseLog.cov_total - expectedTotal).norm(), 1.0e-12);
  ASSERT_GT(baseLog.cov_pose.trace(), 0.0);

  auto scaledIncs = incs;
  for(auto& inc : scaledIncs) {
    inc.var_ds *= 100.0;
    inc.var_dyaw *= 100.0;
    inc.cov_ds_dyaw *= 100.0;
  }
  WheelManifoldPreintBsplineFunctor scaled(
      indices, scaledIncs, 2.0, 1.0, information, 0.0, false, 1.0,
      Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity(), 0.0);
  WheelManifoldPreintBsplineFunctor::LogRecord scaledLog;
  ASSERT_TRUE(scaled.evaluateForLogging(
      cps, qStart.toRotationMatrix().transpose(), scaledLog));
  EXPECT_NEAR(scaledLog.cov_pose.trace() / baseLog.cov_pose.trace(),
              100.0, 1.0e-8);
  EXPECT_LT((scaledLog.cov_floor - baseLog.cov_floor).norm(), 1.0e-14);
}

TEST(WheelNormalCache, MatchesExactNearOperationalRefreshThresholds) {
  struct Mode {
    const char* name;
  };
  const std::array<Mode, 1> modes{{
      {"path_slope"}}};
  const std::array<std::array<double, 2>, 3> scales{{
      {{1.0e-3, 1.0e-3}},
      {{1.0e-2, 1.0e-2}},
      // Stay just inside the hard 0.03-rad pose refresh boundary while
      // exercising the configured 0.05 CP boundary.
      {{2.9e-2, 5.0e-2}}}};

  for(const auto& mode : modes) {
    std::array<CacheComparison, 3> comparisons;
    for(size_t i = 0; i < scales.size(); ++i) {
      SCOPED_TRACE(std::string(mode.name)
                   + " pose=" + std::to_string(scales[i][0])
                   + " cp=" + std::to_string(scales[i][1]));
      comparisons[i] = exactVsCacheComparison( scales[i][0], scales[i][1]);
      EXPECT_TRUE(std::isfinite(comparisons[i].residualError));
      EXPECT_TRUE(std::isfinite(comparisons[i].poseJacobianRelativeError));
      EXPECT_TRUE(std::isfinite(comparisons[i].ctrlJacobianRelativeError));
      EXPECT_LT(comparisons[i].residualError, 5.0e-3);
      EXPECT_LT(comparisons[i].poseJacobianRelativeError, 2.0e-2);
      EXPECT_LT(comparisons[i].ctrlJacobianRelativeError, 6.5e-2);
    }
    // A first-order cache correction must leave a second-order residual gap.
    EXPECT_LT(comparisons[0].residualError, comparisons[1].residualError);
    EXPECT_GT(comparisons[1].residualError,
              20.0 * comparisons[0].residualError);
    EXPECT_LT(comparisons[1].residualError,
              500.0 * comparisons[0].residualError);
  }
}


TEST(WheelNormalCache, PathSlopeMatchesExactForSmallPoseAndCpUpdate) {
  EXPECT_LT(exactVsCacheResidualError(), 3e-5);
}

// ---------------------------------------------------------------------------
// Planar wheel baselines (planar_se2 / flat_se3)
// ---------------------------------------------------------------------------

okvis::kinematics::Transformation flatSe2Pose(const Eigen::Vector3d& dxyyaw) {
  return okvis::kinematics::Transformation(
      Eigen::Vector3d(dxyyaw.x(), dxyyaw.y(), 0.0),
      Eigen::Quaterniond(
          Eigen::AngleAxisd(dxyyaw.z(), Eigen::Vector3d::UnitZ())));
}

std::array<double, 7> poseArrayFromT(const okvis::kinematics::Transformation& T) {
  return poseArray(T.r(), T.q());
}

TEST(WheelPlanarFactor, PlanarSe2ResidualDimensionAndZRollPitchInsensitivity) {
  Eigen::Vector3d meas;
  Eigen::Matrix3d P3;
  ASSERT_TRUE(okvis::ceres::wheel_planar::composeWheelPlanarSe2FromIncs(
      wheelIncrements(), meas, P3));

  std::unique_ptr<::ceres::CostFunction> cost(
      okvis::ceres::WheelSe2ErrorFunctor::Create(
          meas, Eigen::Matrix3d::Identity(),
          Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity()));
  EXPECT_EQ(cost->num_residuals(), 3);
  ASSERT_EQ(cost->parameter_block_sizes().size(), 2u);
  EXPECT_EQ(cost->parameter_block_sizes()[0], 7);
  EXPECT_EQ(cost->parameter_block_sizes()[1], 7);

  okvis::ceres::WheelSe2ErrorFunctor functor(
      meas, Eigen::Matrix3d::Identity(),
      Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity());

  const std::array<double, 7> poseI =
      poseArrayFromT(okvis::kinematics::Transformation());
  const std::array<double, 7> poseJFlat = poseArrayFromT(flatSe2Pose(meas));
  // Same planar motion plus a z offset and a pitch rotation.
  okvis::kinematics::Transformation T_sloped(
      Eigen::Vector3d(meas.x(), meas.y(), 0.42),
      Eigen::Quaterniond(
          Eigen::AngleAxisd(meas.z(), Eigen::Vector3d::UnitZ())
          * Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitY())));
  const std::array<double, 7> poseJSloped = poseArrayFromT(T_sloped);

  Eigen::Vector3d resFlat = Eigen::Vector3d::Constant(1.0);
  Eigen::Vector3d resSloped = Eigen::Vector3d::Constant(-1.0);
  ASSERT_TRUE(functor(poseI.data(), poseJFlat.data(), resFlat.data()));
  ASSERT_TRUE(functor(poseI.data(), poseJSloped.data(), resSloped.data()));
  EXPECT_LT(resFlat.norm(), 1.0e-10);
  // planar_se2 does not constrain z/roll/pitch: identical residual.
  EXPECT_LT((resFlat - resSloped).norm(), 1.0e-10);
}

TEST(WheelPlanarFactor, FlatSe3FlatMotionZeroResidualAndDimension) {
  Eigen::Vector3d meas;
  Eigen::Matrix3d P3;
  ASSERT_TRUE(okvis::ceres::wheel_planar::composeWheelPlanarSe2FromIncs(
      wheelIncrements(), meas, P3));

  std::unique_ptr<::ceres::CostFunction> cost(
      okvis::ceres::WheelFlatSe3ErrorFunctor::Create(
          meas, Eigen::Matrix<double,6,6>::Identity(),
          Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity()));
  EXPECT_EQ(cost->num_residuals(), 6);
  ASSERT_EQ(cost->parameter_block_sizes().size(), 2u);
  EXPECT_EQ(cost->parameter_block_sizes()[0], 7);
  EXPECT_EQ(cost->parameter_block_sizes()[1], 7);

  okvis::ceres::WheelFlatSe3ErrorFunctor functor(
      meas, Eigen::Matrix<double,6,6>::Identity(),
      Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity());
  const std::array<double, 7> poseI =
      poseArrayFromT(okvis::kinematics::Transformation());
  const std::array<double, 7> poseJ = poseArrayFromT(flatSe2Pose(meas));
  Eigen::Matrix<double,6,1> res = Eigen::Matrix<double,6,1>::Constant(1.0);
  ASSERT_TRUE(functor(poseI.data(), poseJ.data(), res.data()));
  EXPECT_LT(res.norm(), 1.0e-10);
}

TEST(WheelPlanarFactor, FlatSe3SlopedMotionProducesZAndPitchResidual) {
  Eigen::Vector3d meas;
  Eigen::Matrix3d P3;
  ASSERT_TRUE(okvis::ceres::wheel_planar::composeWheelPlanarSe2FromIncs(
      wheelIncrements(), meas, P3));

  okvis::ceres::WheelFlatSe3ErrorFunctor functor(
      meas, Eigen::Matrix<double,6,6>::Identity(),
      Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity());
  const std::array<double, 7> poseI =
      poseArrayFromT(okvis::kinematics::Transformation());
  const double dz = 0.42;
  const double pitch = 0.1;
  okvis::kinematics::Transformation T_sloped(
      Eigen::Vector3d(meas.x(), meas.y(), dz),
      Eigen::Quaterniond(
          Eigen::AngleAxisd(meas.z(), Eigen::Vector3d::UnitZ())
          * Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY())));
  const std::array<double, 7> poseJ = poseArrayFromT(T_sloped);
  Eigen::Matrix<double,6,1> res = Eigen::Matrix<double,6,1>::Zero();
  ASSERT_TRUE(functor(poseI.data(), poseJ.data(), res.data()));
  // Residual order: [tx, ty, tz, roll, pitch, yaw].
  EXPECT_NEAR(res(2), dz, 1.0e-6);
  EXPECT_NEAR(res(4), 2.0 * std::sin(0.5 * pitch), 1.0e-6);
  EXPECT_LT(std::abs(res(0)), 1.0e-3);
  EXPECT_LT(std::abs(res(1)), 1.0e-3);
  EXPECT_LT(std::abs(res(3)), 1.0e-3);
  EXPECT_LT(std::abs(res(5)), 1.0e-3);
}

TEST(WheelPlanarFactor, ComposeConsistentUnderConcatenation) {
  auto incsA = wheelIncrements();
  auto incsB = wheelIncrements();
  for(size_t i = 0; i < incsB.size(); ++i) {
    incsB[i].ds = 0.21 + 0.02 * double(i);
    incsB[i].dyaw = -0.012 + 0.003 * double(i);
    incsB[i].var_ds = 2.5e-6;
    incsB[i].var_dyaw = 4.0e-7;
    incsB[i].cov_ds_dyaw = 1.0e-8;
  }
  std::vector<WheelManifoldPreintBsplineFunctor::Inc> incsAB = incsA;
  incsAB.insert(incsAB.end(), incsB.begin(), incsB.end());

  Eigen::Vector3d mA, mB, mAB;
  Eigen::Matrix3d PA, PB, PAB;
  ASSERT_TRUE(okvis::ceres::wheel_planar::composeWheelPlanarSe2FromIncs(incsA, mA, PA));
  ASSERT_TRUE(okvis::ceres::wheel_planar::composeWheelPlanarSe2FromIncs(incsB, mB, PB));
  ASSERT_TRUE(okvis::ceres::wheel_planar::composeWheelPlanarSe2FromIncs(incsAB, mAB, PAB));

  // Group composition of the two partial measurements.
  const Eigen::Vector2d tExpected =
      mA.head<2>() + okvis::ceres::wheel_planar::so2R(mA.z()) * mB.head<2>();
  EXPECT_LT((mAB.head<2>() - tExpected).norm(), 1.0e-12);
  EXPECT_NEAR(mAB.z(), mA.z() + mB.z(), 1.0e-12);

  // Right-invariant covariance composition.
  const Eigen::Matrix3d AdInvB =
      okvis::ceres::wheel_planar::se2AdjointInv(mB.head<2>(), mB.z());
  const Eigen::Matrix3d PExpected = AdInvB * PA * AdInvB.transpose() + PB;
  EXPECT_LT((PAB - PExpected).norm(), 1.0e-12);
}

TEST(WheelPlanarGraph, PlanarModesInstantiateNoGroundNormalState) {
  InspectableViGraph graph;
  okvis::ImuParameters imuParams;
  imuParams.use = false;
  graph.addImu(imuParams);
  const okvis::StateId id1 = graph.addTestPose(1);
  const okvis::StateId id2 = graph.addTestPose(2);
  const okvis::StateId id3 = graph.addTestPose(3);

  ASSERT_TRUE(graph.addWheelPlanarConstraint(
      id1, id2, wheelIncrements(), /*flat_se3=*/false,
      0.05, 0.5, 0.005, 3.0, 3.0, "Cauchy"));
  ASSERT_TRUE(graph.addWheelPlanarConstraint(
      id2, id3, wheelIncrements(), /*flat_se3=*/true,
      0.05, 0.5, 0.005, 3.0, 3.0, "Cauchy"));

  EXPECT_EQ(graph.groundNormalCtrlPointCount(), 0u);
  EXPECT_EQ(graph.wheelLinkResidualDim(id1, id2), 3);
  EXPECT_EQ(graph.wheelLinkResidualDim(id2, id3), 6);
  EXPECT_TRUE(graph.wheelLinkCtrlIndicesEmpty(id1, id2));
  EXPECT_TRUE(graph.wheelLinkCtrlIndicesEmpty(id2, id3));
  EXPECT_EQ(graph.wheelLinkFactorModel(id1, id2),
            int(okvis::ViGraph::WheelFactorModel::PlanarSe2));
  EXPECT_EQ(graph.wheelLinkFactorModel(id2, id3),
            int(okvis::ViGraph::WheelFactorModel::FlatSe3));
  // Rejects same-pose factors.
  EXPECT_FALSE(graph.addWheelPlanarConstraint(
      id1, id1, wheelIncrements(), false,
      0.05, 0.5, 0.005, 3.0, 3.0, "Cauchy"));
}

TEST(WheelPlanarGraph, MergeOnEliminationProducesDirectPlanarLink) {
  InspectableViGraphEstimator graph;
  okvis::ImuParameters imuParams;
  imuParams.use = false;
  graph.addImu(imuParams);
  graph.addFullState(10);
  graph.addFullState(20);
  graph.addFullState(30);
  ASSERT_TRUE(graph.addWheelPlanarConstraint(
      okvis::StateId(10), okvis::StateId(20), wheelIncrements(), /*flat_se3=*/true,
      0.05, 0.5, 0.005, 3.0, 3.0, "Cauchy"));
  ASSERT_TRUE(graph.addWheelPlanarConstraint(
      okvis::StateId(20), okvis::StateId(30), wheelIncrements(), /*flat_se3=*/true,
      0.05, 0.5, 0.005, 3.0, 3.0, "Cauchy"));

  EXPECT_TRUE(graph.eliminateStateByImuMerge(
      okvis::StateId(20), okvis::StateId(10)));
  EXPECT_FALSE(graph.hasState(20));
  EXPECT_TRUE(graph.hasWheelLink(10, 30));
  EXPECT_EQ(graph.wheelLinkIncCount(10, 30), 8u);
  EXPECT_EQ(graph.wheelLinkFactorModel(10, 30),
            int(okvis::ViGraph::WheelFactorModel::FlatSe3));
}

// ---------------------------------------------------------------------------
// ROSE wheel preintegration port (fidelity gate vs gtsam golden data)
// ---------------------------------------------------------------------------

std::vector<std::array<double,3>> roseSeqStraight() {
  return std::vector<std::array<double,3>>(200, {32.0, 32.0, 0.01});
}
std::vector<std::array<double,3>> roseSeqArc() {
  return std::vector<std::array<double,3>>(200, {30.0, 34.0, 0.01});
}
std::vector<std::array<double,3>> roseSeqVary() {
  std::vector<std::array<double,3>> ticks;
  for (int k = 0; k < 200; ++k) {
    ticks.push_back({30.0 + 2.0*std::sin(k/10.0),
                     31.0 + std::cos(k/7.0), 0.01});
  }
  return ticks;
}

void expectRoseGolden(const std::vector<std::array<double,3>>& ticks,
                      const double* theta_g, const double* cov_g) {
  okvis::ceres::rose::RoseParams params;  // defaults match the generator
  okvis::ceres::rose::RosePreintegrator pre(params);
  for (const auto& t : ticks) {
    pre.integrateTick(t[0], t[1], t[2]);
  }
  // Relative 1e-8 with an absolute floor of 2e-8: the golden reference's A
  // matrix comes from gtsam's central finite differences (h=1e-5), whose
  // noise floor on analytically-zero entries is ~1e-8.
  const double tolAbs = 2e-8;
  for (int i = 0; i < 6; ++i) {
    EXPECT_NEAR(pre.theta()[i], theta_g[i],
                tolAbs * std::max(1.0, std::abs(theta_g[i]))) << "theta " << i;
  }
  for (int i = 0; i < 36; ++i) {
    EXPECT_NEAR(pre.cov()(i/6, i%6), cov_g[i],
                tolAbs * std::max(1.0, std::abs(cov_g[i]))) << "cov " << i;
  }


}

TEST(WheelRoseGolden, StraightMatchesGtsam) {
  expectRoseGolden(roseSeqStraight(), rose_golden_straight_theta,
                   rose_golden_straight_cov);
}
TEST(WheelRoseGolden, ArcMatchesGtsam) {
  expectRoseGolden(roseSeqArc(), rose_golden_arc_theta, rose_golden_arc_cov);
}
TEST(WheelRoseGolden, VaryingMatchesGtsam) {
  expectRoseGolden(roseSeqVary(), rose_golden_vary_theta, rose_golden_vary_cov);
}

TEST(WheelRoseFactor, MinusZeroResidualOnExactMotion) {
  okvis::ceres::rose::RoseParams params;
  okvis::ceres::rose::RosePreintegrator pre(params);
  for (const auto& t : roseSeqArc()) pre.integrateTick(t[0], t[1], t[2]);

  Eigen::Matrix3d R;
  Eigen::Vector3d t;
  okvis::ceres::rose::se3Expmap<double>(pre.theta(), R, t);
  const std::array<double,7> poseI =
      poseArrayFromT(okvis::kinematics::Transformation());
  const std::array<double,7> poseJ = poseArray(t, Eigen::Quaterniond(R));

  okvis::ceres::rose::WheelRoseMinusErrorFunctor functor(
      pre.theta(), Eigen::Matrix<double,6,6>::Identity(),
      Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity());
  Eigen::Matrix<double,6,1> res = Eigen::Matrix<double,6,1>::Constant(1.0);
  ASSERT_TRUE(functor(poseI.data(), poseJ.data(), res.data()));
  EXPECT_LT(res.norm(), 1e-10);

  std::unique_ptr<::ceres::CostFunction> cost(
      okvis::ceres::rose::WheelRoseMinusErrorFunctor::Create(
          pre.theta(), pre.cov().inverse(),
          Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity()));
  EXPECT_EQ(cost->num_residuals(), 6);
}



TEST(WheelRoseFactor, ProbabilisticPlanarLimitTightensVertical) {
  okvis::ceres::rose::RoseParams loose;   // defaults
  okvis::ceres::rose::RoseParams tight = loose;
  tight.sigma_vz = 1e-4;
  tight.sigma_wx = 1e-4;
  tight.sigma_wy = 1e-4;
  okvis::ceres::rose::RosePreintegrator pl(loose), pt(tight);
  for (const auto& t : roseSeqStraight()) {
    pl.integrateTick(t[0], t[1], t[2]);
    pt.integrateTick(t[0], t[1], t[2]);
  }
  // z-translation (index 5) and roll/pitch (0,1) variances shrink toward the
  // hard flat constraint (flat_se3 limit).
  EXPECT_GT(pl.cov()(5,5) / pt.cov()(5,5), 1e4);
  EXPECT_GT(pl.cov()(0,0) / pt.cov()(0,0), 1e4);
  EXPECT_GT(pl.cov()(1,1) / pt.cov()(1,1), 1e4);
  // planar motion still integrates identically
  EXPECT_LT((pl.theta() - pt.theta()).norm(), 1e-12);
}

std::vector<WheelManifoldPreintBsplineFunctor::Inc> roseIncrements(
    uint64_t stamp_base_ns = 1000000000ull) {
  std::vector<WheelManifoldPreintBsplineFunctor::Inc> incs;
  double s = 0.0;
  for(int i = 0; i < 4; ++i) {
    WheelManifoldPreintBsplineFunctor::Inc inc;
    inc.ds = 0.5 + 0.02 * i;
    inc.dyaw = 0.01 - 0.002 * i;
    inc.s_mid_rel = s + 0.5 * inc.ds;
    s += inc.ds;
    inc.s_end_rel = s;
    inc.stamp0_ns = stamp_base_ns + uint64_t(i) * 100000000ull;
    inc.stamp1_ns = stamp_base_ns + uint64_t(i + 1) * 100000000ull;
    inc.var_ds = 1e-8;
    inc.var_dyaw = 1e-8;
    incs.push_back(inc);
  }
  return incs;
}

TEST(WheelRoseGraph, MinusCreationMergeAndNoGroundNormalState) {
  InspectableViGraphEstimator graph;
  okvis::ImuParameters imuParams;
  imuParams.use = false;
  graph.addImu(imuParams);
  graph.addFullState(10);
  graph.addFullState(20);
  graph.addFullState(30);
  okvis::ViGraph::RoseLinkParams rlp;  // defaults = original ROSE values
  ASSERT_TRUE(graph.addWheelRoseConstraint(
      okvis::StateId(10), okvis::StateId(20), roseIncrements(1000000000ull),
      1.52439, 0.31, 0.31, rlp, "None"));
  ASSERT_TRUE(graph.addWheelRoseConstraint(
      okvis::StateId(20), okvis::StateId(30), roseIncrements(1400000000ull),
      1.52439, 0.31, 0.31, rlp, "None"));
  EXPECT_EQ(graph.wheelLinkFactorModel(10, 20),
            int(okvis::ViGraph::WheelFactorModel::RoseMinus));

  EXPECT_TRUE(graph.eliminateStateByImuMerge(
      okvis::StateId(20), okvis::StateId(10)));
  EXPECT_FALSE(graph.hasState(20));
  EXPECT_TRUE(graph.hasWheelLink(10, 30));
  EXPECT_EQ(graph.wheelLinkIncCount(10, 30), 8u);
  EXPECT_EQ(graph.wheelLinkFactorModel(10, 30),
            int(okvis::ViGraph::WheelFactorModel::RoseMinus));
}



TEST(WheelPlanarGraph, MixedModelBridgeRefusesElimination) {
  InspectableViGraphEstimator graph;
  okvis::ImuParameters imuParams;
  imuParams.use = false;
  graph.addImu(imuParams);
  graph.addFullState(10);
  graph.addFullState(20);
  graph.addFullState(30);
  ASSERT_TRUE(graph.addWheelPlanarConstraint(
      okvis::StateId(10), okvis::StateId(20), wheelIncrements(), /*flat_se3=*/false,
      0.05, 0.5, 0.005, 3.0, 3.0, "Cauchy"));
  graph.addIncompatibleWheelLink(20, 30);

  EXPECT_FALSE(graph.eliminateStateByImuMerge(
      okvis::StateId(20), okvis::StateId(10)));
  EXPECT_TRUE(graph.hasState(20));
  EXPECT_TRUE(graph.hasWheelLink(10, 20));
  EXPECT_TRUE(graph.hasWheelLink(20, 30));
  EXPECT_FALSE(graph.hasWheelLink(10, 30));
}

}  // namespace
