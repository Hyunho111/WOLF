/**
 * OKVIS2-X - Open Keyframe-based Visual-Inertial SLAM Configurable with Dense 
 * Depth or LiDAR, and GNSS
 *
 * Copyright (c) 2015, Autonomous Systems Lab / ETH Zurich
 * Copyright (c) 2020, Smart Robotics Lab / Imperial College London
 * Copyright (c) 2025, Mobile Robotics Lab / Technical University of Munich 
 * and ETH Zurich
 *
 * SPDX-License-Identifier: BSD-3-Clause, see LICENESE file for details
 */

/**
 * @file ViGraph.cpp
 * @brief Source file for the ViGraph class.
 * @author Stefan Leutenegger
 */

#include <okvis/ViGraph.hpp>
#include <okvis/assert_macros.hpp>
#include <okvis/ceres/WheelSe2Error.hpp>
#include <okvis/ceres/WheelPlanarError.hpp>
#include <okvis/ceres/WheelRoseError.hpp>
#include <okvis/timing/Timer.hpp>
#include "ceres/covariance.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <limits>
#include <Eigen/SVD>
#include <Eigen/Eigenvalues>
#include <random>
#include <ceres/autodiff_cost_function.h>
#include <tuple>
#include <unordered_set>
#include <filesystem>
#include <fstream>
#include <iomanip>

#include <Eigen/Dense>
#include <vector>
#include <fstream>
#include <iostream>
#include <string>

/// \brief okvis Main namespace of this package.
namespace okvis {

namespace {
bool residualBlockExists(const ::ceres::Problem & problem,
                         const ::ceres::ResidualBlockId residualBlockId) {
  if (residualBlockId == nullptr) {
    return false;
  }
  std::vector<::ceres::ResidualBlockId> residualBlocks;
  problem.GetResidualBlocks(&residualBlocks);
  return std::find(residualBlocks.begin(), residualBlocks.end(), residualBlockId)
         != residualBlocks.end();
}

void removeResidualBlockIfPresent(::ceres::Problem * problem,
                                  const ::ceres::ResidualBlockId residualBlockId) {
  if (problem == nullptr || residualBlockId == nullptr) {
    return;
  }
  if (residualBlockExists(*problem, residualBlockId)) {
    problem->RemoveResidualBlock(residualBlockId);
  }
}

template <size_t N>
bool hasDuplicateIndices(const std::array<int, N>& indices) {
  std::array<int, N> sorted = indices;
  std::sort(sorted.begin(), sorted.end());
  return std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end();
}

bool hasDuplicateParameterBlocks(const std::vector<double*>& blocks) {
  std::unordered_set<double*> uniqueBlocks;
  uniqueBlocks.reserve(blocks.size());
  for(double* block : blocks) {
    if(block == nullptr) {
      return true;
    }
    if(!uniqueBlocks.insert(block).second) {
      return true;
    }
  }
  return false;
}
}  // namespace

struct FourDoFResidual {
  FourDoFResidual(const Eigen::Vector3d& point_G, const Eigen::Vector3d& point_W)
      : pG_(point_G), pW_(point_W) {}

  template <typename T>
  bool operator()(const T* const params, T* residuals) const {

    const Eigen::Matrix<T,3,1> r_GW(params[0], params[1], params[2]);
    const Eigen::Quaternion<T> q_GW(params[6], params[3],params[4], params[5]);

    Eigen::Matrix<T,3,1> pW_in_G = q_GW * pW_.template cast<T>() + r_GW;
    Eigen::Matrix<T,3,1> error = pG_.template cast<T>() - pW_in_G;

    residuals[0] = error[0];
    residuals[1] = error[1];
    residuals[2] = error[2];
    return true;
  }

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  const Eigen::Vector3d pG_;
  const Eigen::Vector3d pW_;
};

// --------------------------------------------------------------
// Solve 4DoF alignment given initial yaw + translation
// --------------------------------------------------------------
void Align4DoF_Ceres(const std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>>& points_G,
                     const std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>>& points_W,
                     kinematics::Transformation& T_GW_init,
                     kinematics::Transformation& T_GW_refined)
{
  if (points_G.size() != points_W.size() || points_G.empty()) {
    std::cerr << "Point clouds must match in size and not be empty.\n";
    return;
  }

  ::ceres::Problem problem;

  okvis::ceres::PoseParameterBlock gpsParameterBlock(T_GW_init,0,okvis::Time(0));
  auto* gpsExtrinsicLocalParametrisation = new okvis::ceres::PoseManifold4d();
  gpsParameterBlock.setLocalParameterizationPtr(gpsExtrinsicLocalParametrisation);
  problem.AddParameterBlock(gpsParameterBlock.parameters(), okvis::ceres::PoseParameterBlock::Dimension, gpsExtrinsicLocalParametrisation);

  // Add residuals
  for (size_t i = 0; i < points_G.size(); ++i) {
    ::ceres::CostFunction* cost_fn =
      new ::ceres::AutoDiffCostFunction<FourDoFResidual, 3, 7>(
        new FourDoFResidual(points_G[i], points_W[i]));
    ::ceres::LossFunction* loss_fn = new ::ceres::CauchyLoss(3.0);
    problem.AddResidualBlock(cost_fn, loss_fn, gpsParameterBlock.parameters());
  }

  ::ceres::Solver::Options options;
  options.linear_solver_type = ::ceres::DENSE_QR;
  options.minimizer_progress_to_stdout = false;
  options.max_num_iterations = 100;

  ::ceres::Solver::Summary summary;
  ::ceres::Solve(options, &problem, &summary);
  std::cout << summary.BriefReport() << std::endl;

  // Extract result
  T_GW_refined = gpsParameterBlock.estimate();
}

kinematics::Transformation umeyamaTransform(const std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>>& gpsPoints,
                                            const std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>>& worldPoints)
{
  // align based on SVD: source http://nghiaho.com/?page_id=671
  if(gpsPoints.size() < 3 || (gpsPoints.size() != worldPoints.size())){
    LOG(ERROR) << "Umeyama cannot be computed!";
    return kinematics::Transformation::Identity();
  }

  // compute centroids (A <-> world, B <-> gps)
  Eigen::Vector3d centroidGps, centroidWorld;
  Eigen::MatrixXd gpsPtMatrix(3, gpsPoints.size());
  Eigen::MatrixXd worldPtMatrix(3, worldPoints.size());
  centroidGps.setZero();
  centroidWorld.setZero();
  gpsPtMatrix.setZero();
  worldPtMatrix.setZero();

  for(size_t i = 0; i < gpsPoints.size() ; ++i){
    gpsPtMatrix.col(i) = gpsPoints.at(i);
    worldPtMatrix.col(i) = worldPoints.at(i);

    centroidGps += gpsPoints.at(i);
    centroidWorld += worldPoints.at(i);

  }
  centroidGps /= gpsPoints.size();
  centroidWorld /= worldPoints.size();

  // build H matrix
  gpsPtMatrix.colwise() -= centroidGps;
  worldPtMatrix.colwise() -= centroidWorld;

  Eigen::Matrix3d H;
  H = worldPtMatrix * gpsPtMatrix.transpose();

  double A = H(0,1) - H(1,0);
  double B = H(0,0) + H(1,1);
  double theta = M_PI / 2.0 - std::atan2(B,A);
  Eigen::Matrix3d R_yaw;
  R_yaw.setZero();
  R_yaw(0,0)=std::cos(theta);
  R_yaw(0,1) = - std::sin(theta);
  R_yaw(1,0) = std::sin(theta);
  R_yaw(1,1) = std::cos(theta);
  R_yaw(2,2) = 1.0;

  // translation
  Eigen::Vector3d t = centroidGps - R_yaw * centroidWorld;

  // Full transformation
  Eigen::Matrix4d T;
  T.setIdentity();
  T.topLeftCorner<3,3>() = R_yaw;
  T.topRightCorner<3,1>() = t;

  return kinematics::Transformation(T);
}

struct RigidResult {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  Eigen::Matrix3d R;
  Eigen::Vector3d t;
  double inlier_ratio;
  std::vector<int> inliers;
};

RigidResult estimateRigidRansac(const std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>>& gpsPoints,
                                const std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>>& worldPoints,
                                int iterations = 10,
                                size_t n_points = 6,
                                double inlierThreshold = 0.5,
                                double requiredInlierRatio = 0.7)
{
  if(gpsPoints.size() < 2*n_points) return RigidResult();
  assert(gpsPoints.size() == worldPoints.size());
  std::mt19937 rng(42);
  std::uniform_int_distribution<int> dist(0, gpsPoints.size() - 1);

  RigidResult best;
  best.inlier_ratio = 0.0;

  for (int it = 0; it < iterations; ++it) {
    std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> gpsSubset, worldSubset;
    std::vector<int> idxs;
    while (idxs.size() < n_points) {
      int idx = dist(rng);
      if (std::find(idxs.begin(), idxs.end(), idx) == idxs.end())
        idxs.push_back(idx);
    }
    for (int i : idxs) {
      gpsSubset.push_back(gpsPoints[i]);
      worldSubset.push_back(worldPoints[i]);
    }

    // Compute Umeyama Alignment
    kinematics::Transformation T_align = umeyamaTransform(gpsSubset, worldSubset);
    Eigen::Vector3d t = T_align.r();
    Eigen::Matrix3d R_yaw = T_align.C();

    // ---- Count inliers
    std::vector<int> inliers;
    for (size_t i = 0; i < gpsPoints.size(); ++i) {
      Eigen::Vector3d est = R_yaw * worldPoints[i] + t;
      double err = (gpsPoints[i] - est).norm();
      if (err < inlierThreshold)
        inliers.push_back(i);
    }

    double ratio = static_cast<double>(inliers.size()) / gpsPoints.size();

    if (ratio > best.inlier_ratio) {
      best.inlier_ratio = ratio;
      best.R = R_yaw;
      best.t = t;
      best.inliers = inliers;
    }

    // Optional early exit
    if (ratio > requiredInlierRatio)
      break;
  }

  return best;
}
// Add a camera to the configuration. Sensors can only be added and never removed.
ViGraph::ViGraph() : globCartesianFrame_(earth_)
{
  cauchyLossFunctionPtr_.reset(new ::ceres::CauchyLoss(1.0));
  cauchyGpsLossFunctionPtr_.reset(new ::ceres::CauchyLoss(3.0));
  tukeyDepthLossFunctionPtr_.reset(new ::ceres::TukeyLoss(0.1));
  tukeyLidarLossFunctionPtr_.reset(new ::ceres::TukeyLoss(2.0));
  ::ceres::Problem::Options problemOptions;
  problemOptions.manifold_ownership =
      ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
  problemOptions.loss_function_ownership =
      ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
  problemOptions.cost_function_ownership =
      ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
  problemOptions.enable_fast_removal = true;
  problem_.reset(new ::ceres::Problem(problemOptions));
  options_.linear_solver_type = ::ceres::SPARSE_NORMAL_CHOLESKY;
  options_.trust_region_strategy_type = ::ceres::DOGLEG;
  //options_.dense_linear_algebra_library_type = ::ceres::LAPACK; // somehow slow on Jetson...
}

int ViGraph::addCamera(const CameraParameters& cameraParameters) {
  cameraParametersVec_.push_back(cameraParameters);
  return static_cast<int>(cameraParametersVec_.size()) - 1;
}

// Add an IMU to the configuration.
int ViGraph::addImu(const ImuParameters& imuParameters) {
  if (imuParametersVec_.size() > 1) {
    LOG(ERROR) << "only one IMU currently supported";
    return -1;
  }
  imuParametersVec_.push_back(imuParameters);
  return static_cast<int>(imuParametersVec_.size()) - 1;
}

// Add a GPS sensor to the configuration.
int ViGraph::addGps(const GpsParameters& gpsParameters) {
  if (gpsParametersVec_.size() > 1) {
    LOG(ERROR) << "only one GPS currently supported";
    return -1;
  }
  gpsParametersVec_.push_back(gpsParameters);
  return static_cast<int>(gpsParametersVec_.size()) - 1;
}

StateId ViGraph::addStatesInitialise(
    const Time &timestamp, const ImuMeasurementDeque &imuMeasurements,
    const cameras::NCameraSystem & nCameraSystem)
{
  State state;
  state.timestamp = timestamp;
  state.isKeyframe = true; // first one must be keyframe.
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.size()==0, "states added before...")
  StateId id(1);

  // set translation to zero, unit rotation
  kinematics::Transformation T_WS;
  T_WS.setIdentity();

  if (imuParametersVec_.at(0).use) {
    OKVIS_ASSERT_TRUE_DBG(Exception, imuMeasurements.size() > 0, "no IMU measurements passed")

    // acceleration vector
    Eigen::Vector3d acc_B = Eigen::Vector3d::Zero();
    for (okvis::ImuMeasurementDeque::const_iterator it = imuMeasurements.begin();
         it < imuMeasurements.end();
         ++it) {
      acc_B += it->measurement.accelerometers;
    }
    acc_B /= double(imuMeasurements.size());
    Eigen::Vector3d e_acc = acc_B.normalized();

    // align with ez_W:
    Eigen::Vector3d ez_W(0.0, 0.0, 1.0);
    Eigen::Matrix<double, 6, 1> poseIncrement;
    poseIncrement.head<3>() = Eigen::Vector3d::Zero();
    poseIncrement.tail<3>() = ez_W.cross(e_acc).normalized();
    double angle = std::acos(ez_W.transpose() * e_acc);
    poseIncrement.tail<3>() *= angle;
    T_WS.oplus(-poseIncrement);
  } else {
    // otherwise we assume the camera is vertical & upright
    kinematics::Transformation T_WC;
    T_WC.set(T_WC.r(), T_WC.q() * Eigen::Quaterniond(-sqrt(2), sqrt(2), 0, 0));
    T_WS = T_WC * nCameraSystem.T_SC(0)->inverse();
  }

  // now set/add states
  state.pose.reset(new ceres::PoseParameterBlock(T_WS, id.value(), timestamp));
  SpeedAndBias speedAndBias = SpeedAndBias::Zero();
  speedAndBias.tail<3>() = imuParametersVec_.at(0).a0;
  speedAndBias.segment<3>(3) = imuParametersVec_.at(0).g0;
  state.speedAndBias.reset(
        new ceres::SpeedAndBiasParameterBlock(speedAndBias, id.value(), timestamp));
  problem_->AddParameterBlock(state.pose->parameters(), 7, &poseManifold_);
  state.pose->setLocalParameterizationPtr(&poseManifold_);
  problem_->AddParameterBlock(state.speedAndBias->parameters(), 9);
  for(size_t i = 0; i<cameraParametersVec_.size(); ++i) {
    const kinematics::Transformation T_SC = *nCameraSystem.T_SC(i);
    state.extrinsics.push_back(std::shared_ptr<ceres::PoseParameterBlock>(
                                 new ceres::PoseParameterBlock(T_SC, id.value(), timestamp)));
    problem_->AddParameterBlock(state.extrinsics.back()->parameters(), 7,
                                &poseManifold_);
    state.extrinsics.back()->setLocalParameterizationPtr(&poseManifold_);
  }

  // set gps parameter block first time
  kinematics::Transformation T_GW0;
  T_GW0.setIdentity();
  state.T_GW.reset(new ceres::PoseParameterBlock(T_GW0,id.value(),timestamp));
  problem_->AddParameterBlock(state.T_GW->parameters(),7,&gpsExtrinsicLocalParametrisation_);
  state.T_GW->setLocalParameterizationPtr(&gpsExtrinsicLocalParametrisation_);
  problem_->SetParameterBlockVariable(state.T_GW->parameters());

  // add the priors
  Eigen::Matrix<double, 6, 1> informationDiag = Eigen::Matrix<double, 6, 1>::Ones();
  informationDiag[0] = 1.0e8;
  informationDiag[1] = 1.0e8;
  informationDiag[2] = 1.0e8;
  if(imuParametersVec_.at(0).use) {
    // yaw and pitch not fixed
    informationDiag[3] = 0.0;
    informationDiag[4] = 0.0;
  } else {
    // Fixed first-state rotation prior in the no-IMU path; world-x/y components.
    informationDiag[3] = okvis::wolf_runtime::kEstimatorInitRotationPriorInformation;
    informationDiag[4] = okvis::wolf_runtime::kEstimatorInitRotationPriorInformation;
  }
  informationDiag[5] = (imuParametersVec_.at(0).use) ? 1.0e2 : okvis::wolf_runtime::kEstimatorInitRotationPriorInformation;
  state.posePrior.errorTerm.reset(new ceres::PoseError(T_WS, informationDiag));
  const double sigma_bg = imuParametersVec_.at(0).sigma_bg;
  const double sigma_ba = imuParametersVec_.at(0).sigma_ba;
  state.speedAndBiasPrior.errorTerm.reset(
        new ceres::SpeedAndBiasError(speedAndBias, 0.1, sigma_bg * sigma_bg, sigma_ba * sigma_ba));
  state.posePrior.residualBlockId = problem_->AddResidualBlock(
        state.posePrior.errorTerm.get(), nullptr, state.pose->parameters());
  state.speedAndBiasPrior.residualBlockId = problem_->AddResidualBlock(
        state.speedAndBiasPrior.errorTerm.get(), nullptr, state.speedAndBias->parameters());
  for(size_t i = 0; i<cameraParametersVec_.size(); ++i) {
    if(cameraParametersVec_.at(i).online_calibration.do_extrinsics) {
      // add a pose prior
      PosePrior extrinsicsPrior;
      const double sigma_r = cameraParametersVec_.at(i).online_calibration.sigma_r;
      const double sigma_alpha = cameraParametersVec_.at(i).online_calibration.sigma_alpha;
      extrinsicsPrior.errorTerm.reset(
            new ceres::PoseError(
              state.extrinsics.at(i)->estimate(), sigma_r*sigma_r, sigma_alpha*sigma_alpha));
      extrinsicsPrior.residualBlockId = problem_->AddResidualBlock(
                extrinsicsPrior.errorTerm.get(), nullptr, state.extrinsics.at(i)->parameters());
      state.extrinsicsPriors.push_back(extrinsicsPrior);
    } else {
      // simply fix
      problem_->SetParameterBlockConstant(state.extrinsics.at(i)->parameters());
      state.extrinsics.at(i)->setFixed(true);
    }
  }

  states_[id] = state; // actually add...
  AnyState anyState;
  anyState.timestamp = state.timestamp;
  anyState.T_Sk_S = kinematics::Transformation::Identity();
  anyState.v_Sk = Eigen::Vector3d::Zero();
  anyState_[id] = anyState; // add, never remove.

  return id;
}

StateId ViGraph::addStatesPropagate(const Time &timestamp,
                                     const ImuMeasurementDeque &imuMeasurements, bool isKeyframe)
{
  // propagate state
  State state;
  state.timestamp = timestamp;
  state.isKeyframe = isKeyframe;
  StateId id(states_.rbegin()->first+1);
  State & lastState = states_.rbegin()->second;
  kinematics::Transformation T_WS = lastState.pose->estimate();
  SpeedAndBias speedAndBias = lastState.speedAndBias->estimate();
  if(imuParametersVec_.at(0).use) {
    /*int n = */ceres::ImuError::propagation(imuMeasurements,
                                         imuParametersVec_.at(0),
                                         T_WS,
                                         speedAndBias,
                                         lastState.timestamp,
                                         timestamp);
  } else {
    // try and apply constant velocity model
    auto iter = states_.rbegin();
    ++iter;
    if (iter != states_.rend()) {
      const double r = (timestamp - lastState.timestamp).toSec()
                       / (lastState.timestamp - iter->second.timestamp).toSec();
      kinematics::Transformation T_WS_m1 = iter->second.pose->estimate();
      Eigen::Vector3d dr = r * (T_WS.r() - T_WS_m1.r());
      Eigen::AngleAxisd daa(T_WS.q() * T_WS_m1.q().inverse());
      daa.angle() *= r;
      T_WS.set(T_WS.r() + dr, T_WS.q() * Eigen::Quaterniond(daa));
    }
  }
  state.pose.reset(new ceres::PoseParameterBlock(T_WS, id.value(), timestamp));
  problem_->AddParameterBlock(state.pose->parameters(), 7, &poseManifold_);
  state.pose->setLocalParameterizationPtr(&poseManifold_);
  state.speedAndBias.reset(new ceres::SpeedAndBiasParameterBlock(
                             speedAndBias, id.value(), timestamp));
  problem_->AddParameterBlock(state.speedAndBias->parameters(), 9);

  // create IMU link
  ImuLink imuLink;
  if(imuParametersVec_.at(0).use) {
    OKVIS_ASSERT_TRUE_DBG(Exception,
                          lastState.timestamp > imuMeasurements.front().timeStamp,
                          "Cannot propagate IMU: " << lastState.timestamp << ">"
                                                   << imuMeasurements.front().timeStamp)
    OKVIS_ASSERT_TRUE_DBG(Exception,
                                                  timestamp < imuMeasurements.back().timeStamp,
                                                  "Cannot propagate IMU: " << timestamp << "<"
                                                   << imuMeasurements.back().timeStamp)
    imuLink.errorTerm.reset(new ceres::ImuError(imuMeasurements, imuParametersVec_.at(0),
                                                lastState.timestamp, timestamp));
  }
  if(imuLink.errorTerm) {
    // add to ceres
    imuLink.residualBlockId = problem_->AddResidualBlock(
      imuLink.errorTerm.get(), nullptr,
      lastState.pose->parameters(), lastState.speedAndBias->parameters(),
      state.pose->parameters(), state.speedAndBias->parameters());

    //OKVIS_ASSERT_TRUE(
    //  Exception, okvis::ceres::jacobiansCorrect(problem_.get(), imuLink.residualBlockId),
    //  "Jacobian verification failed")

    // store IMU link
    lastState.nextImuLink = imuLink;
    state.previousImuLink = imuLink;
  } else {
    // No IMU: keep temporal links empty.
    lastState.nextImuLink = ImuLink();
    state.previousImuLink = ImuLink();
  }

  // propagate extrinsics (if needed)
  for(size_t i = 0; i<cameraParametersVec_.size(); ++i) {
    // re-use same extrinsics
    state.extrinsics.push_back(lastState.extrinsics.at(i));
  }

  // GPS trafo: point back to initial parameter blocj
  state.T_GW = lastState.T_GW;
  state.GpsFactors.clear();

  states_[id] = state; // actually add...
  AnyState anyState;
  anyState.timestamp = state.timestamp;
  anyState.T_Sk_S = kinematics::Transformation::Identity();
  anyState.v_Sk = Eigen::Vector3d::Zero();
  anyState_[id] = anyState; // add, never remove.

  return id;
}

bool ViGraph::addStatesFromOther(StateId stateId, const ViGraph &other)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, other.states_.count(stateId), "stateId not found")

  State state;
  const State& otherState = other.states_.at(stateId);
  state.timestamp = otherState.timestamp;
  state.isKeyframe = otherState.isKeyframe;

  // clone states
  const size_t numCameras = otherState.extrinsics.size();
  state.extrinsics.resize(numCameras);

  // create all new from otherState
  state.pose.reset(new ceres::PoseParameterBlock(
                     otherState.pose->estimate(), stateId.value(), otherState.timestamp));
  state.speedAndBias.reset(new ceres::SpeedAndBiasParameterBlock(
                     otherState.speedAndBias->estimate(), stateId.value(), otherState.timestamp));
  for(size_t i = 0; i < numCameras; ++i) {
    state.extrinsics.at(i).reset(
            new ceres::PoseParameterBlock(otherState.extrinsics.at(i)->estimate(),
                                          stateId.value(), otherState.timestamp));
  }
  // GPS trafo; Trafo stays the same!!
  state.T_GW = otherState.T_GW;

  // handle priors, if any
  if(otherState.posePrior.errorTerm) {
    PosePrior& posePrior = state.posePrior;
    posePrior.errorTerm.reset(new ceres::PoseError(otherState.posePrior.errorTerm->measurement(),
                                                   otherState.posePrior.errorTerm->information()));
    posePrior.residualBlockId = problem_->AddResidualBlock(posePrior.errorTerm.get(),
                                                           nullptr, state.pose->parameters());
  }
  if(otherState.speedAndBiasPrior.errorTerm) {
    SpeedAndBiasPrior& speedAndBiasPrior = state.speedAndBiasPrior;
    speedAndBiasPrior.errorTerm.reset(
          new ceres::SpeedAndBiasError(otherState.speedAndBiasPrior.errorTerm->measurement(),
                                       otherState.speedAndBiasPrior.errorTerm->information()));
    speedAndBiasPrior.residualBlockId = problem_->AddResidualBlock(
          speedAndBiasPrior.errorTerm.get(), nullptr, state.speedAndBias->parameters());
  }
  for(size_t i=0; i<otherState.extrinsicsPriors.size(); ++i) {
    PosePrior extrinsicsPrior;
    const PosePrior& otherExtrinsicsPrior = state.extrinsicsPriors.at(i);
    extrinsicsPrior.errorTerm.reset(
          new ceres::PoseError(otherExtrinsicsPrior.errorTerm->measurement(),
                               otherExtrinsicsPrior.errorTerm->information()));
    extrinsicsPrior.residualBlockId = problem_->AddResidualBlock(
          extrinsicsPrior.errorTerm.get(), nullptr, state.extrinsics.at(i)->parameters());
    state.extrinsicsPriors.push_back(extrinsicsPrior);
  }

  // handle links, if any
  if(otherState.previousImuLink.errorTerm) {
    auto otherIter = other.states_.find(stateId);
    OKVIS_ASSERT_TRUE_DBG(Exception, otherIter != other.states_.begin(), "no previous state")
    otherIter--;
    const State& otherPreviousState = otherIter->second;
    const Time t_0 = otherPreviousState.timestamp;
    const Time t_1 = otherState.timestamp;
    State& previousState = states_.rbegin()->second;
    OKVIS_ASSERT_TRUE_DBG(Exception, otherIter->first == states_.rbegin()->first,
                      "different previous states")
    OKVIS_ASSERT_TRUE_DBG(Exception, t_0 == previousState.timestamp, "inconsistent previous times")
    ImuLink imuLink;
    imuLink.errorTerm = otherState.previousImuLink.errorTerm->clone();
    imuLink.residualBlockId = problem_->AddResidualBlock(
          imuLink.errorTerm.get(), nullptr,
          previousState.pose->parameters(), previousState.speedAndBias->parameters(),
          state.pose->parameters(), state.speedAndBias->parameters());
    state.previousImuLink = imuLink;
    previousState.nextImuLink = imuLink;

    // and possibly relative camera poses
    for(size_t i=0; i<otherState.previousExtrinsicsLink.size(); ++i) {
      ExtrinsicsLink extrinsicsLink;
      const ceres::RelativePoseError& otherRelativePoseError =
          *otherState.previousExtrinsicsLink.at(i).errorTerm;
      extrinsicsLink.errorTerm.reset(
            new ceres::RelativePoseError(otherRelativePoseError.information()));
      extrinsicsLink.residualBlockId = problem_->AddResidualBlock(
            extrinsicsLink.errorTerm.get(), nullptr, previousState.extrinsics.at(i)->parameters(),
            state.extrinsics.at(i)->parameters());
      state.previousExtrinsicsLink.push_back(extrinsicsLink);
      previousState.nextExtrinsicsLink.push_back(extrinsicsLink);
    }
  }

  states_[stateId] = state; // actually add...
  AnyState anyState;
  anyState.timestamp = state.timestamp;
  anyState.T_Sk_S = kinematics::Transformation::Identity();
  anyState.v_Sk = Eigen::Vector3d::Zero();
  anyState_[stateId] = anyState; // add, never remove.

  return true;
}

bool ViGraph::addLandmark(LandmarkId landmarkId, const Eigen::Vector4d &homogeneousPoint,
                           bool initialised)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, landmarkId.isInitialised(), "landmark ID invalid")
  OKVIS_ASSERT_TRUE_DBG(Exception, landmarks_.count(landmarkId) == 0, "landmark already exists")
  Landmark landmark;
  landmark.hPoint.reset(new ceres::HomogeneousPointParameterBlock(
                          homogeneousPoint, landmarkId.value(), initialised));
  problem_->AddParameterBlock(landmark.hPoint->parameters(), 4,
                              &homogeneousPointManifold_);
  landmark.hPoint->setLocalParameterizationPtr(&homogeneousPointManifold_);
  landmarks_[landmarkId] = landmark;
  return true;
}

LandmarkId ViGraph::addLandmark(const Eigen::Vector4d &homogeneousPoint, bool initialised)
{
  const LandmarkId landmarkId = landmarks_.empty() ?
        LandmarkId(1) : LandmarkId(landmarks_.rbegin()->first+1); // always increase highest ID by 1
  Landmark landmark;
  landmark.hPoint.reset(new ceres::HomogeneousPointParameterBlock(
                          homogeneousPoint, landmarkId.value(), initialised));
  problem_->AddParameterBlock(landmark.hPoint->parameters(), 4,
                              &homogeneousPointManifold_);
  landmark.hPoint->setLocalParameterizationPtr(&homogeneousPointManifold_);
  OKVIS_ASSERT_TRUE_DBG(Exception, landmarks_.count(landmarkId) == 0, "Bug: landmark not added")
  landmarks_[landmarkId] = landmark;
  return landmarkId;
}

bool ViGraph::removeLandmark(LandmarkId landmarkId)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, landmarks_.count(landmarkId), "landmark does not exists")
  Landmark& landmark = landmarks_.at(landmarkId);

  // remove all observations
  for(auto observation : landmark.observations) {
    removeResidualBlockIfPresent(problem_.get(), observation.second.residualBlockId);
    removeResidualBlockIfPresent(problem_.get(), observation.second.depthError.residualBlockId);
    observations_.erase(observation.first);
    // also remove it in the state
    StateId stateId(observation.first.frameId);
    states_.at(stateId).observations.erase(observation.first);
  }

  // now remove the landmark itself
  problem_->RemoveParameterBlock(landmark.hPoint->parameters());
  landmarks_.erase(landmarkId);
  return true;
}

bool ViGraph::setLandmarkInitialised(LandmarkId landmarkId, bool initialised)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, landmarks_.count(landmarkId), "landmark does not exists")
  landmarks_.at(landmarkId).hPoint->setInitialized(initialised);
  return true;
}

bool ViGraph::isLandmarkInitialised(LandmarkId landmarkId) const
{
  OKVIS_ASSERT_TRUE_DBG(Exception, landmarks_.count(landmarkId), "landmark does not exists")
  return landmarks_.at(landmarkId).hPoint->initialized();
}

bool ViGraph::isLandmarkAdded(LandmarkId landmarkId) const
{
  return landmarks_.count(landmarkId)>0;
}

void ViGraph::checkObservations() const {

  // check by overall observations
  for(auto obs : observations_) {
    OKVIS_ASSERT_TRUE(Exception,
                      landmarks_.at(obs.second.landmarkId).observations.count(obs.first),
                      "observations check failed")
    OKVIS_ASSERT_TRUE(Exception,
                      states_.at(StateId(obs.first.frameId)).observations.count(obs.first),
                      "observations check failed")
  }

  // check by states
  for(auto state : states_) {
    for(auto obs : state.second.observations) {
      OKVIS_ASSERT_TRUE(Exception,
                        landmarks_.at(obs.second.landmarkId).observations.count(obs.first),
                        "observations check failed")
      OKVIS_ASSERT_TRUE(Exception, observations_.count(obs.first), "observations check failed")
    }
  }

  // check by landmarks
  for(auto lm : landmarks_) {
    for(auto obs : lm.second.observations) {
      OKVIS_ASSERT_TRUE(Exception, observations_.count(obs.first), "observations check failed")
      OKVIS_ASSERT_TRUE(Exception,
                        states_.at(StateId(obs.first.frameId)).observations.count(obs.first),
                        "observations check failed");
    }
  }

}

bool ViGraph::removeObservation(KeypointIdentifier keypointId)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, observations_.count(keypointId), "observation does not exists")
  Observation observation = observations_.at(keypointId);

  // remove in ceres
  removeResidualBlockIfPresent(problem_.get(), observation.residualBlockId);
  removeResidualBlockIfPresent(problem_.get(), observation.depthError.residualBlockId);

  // remove everywhere in bookkeeping
  OKVIS_ASSERT_TRUE_DBG(Exception, landmarks_.count(observation.landmarkId),
                        "landmark does not exists")
  Landmark& landmark = landmarks_.at(observation.landmarkId);
  OKVIS_ASSERT_TRUE_DBG(Exception, landmark.observations.count(keypointId),
                    "observation does not exists")
  landmark.observations.erase(keypointId);
  StateId stateId(keypointId.frameId);
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(stateId),
                    "state does not exists")
  State& state = states_.at(stateId);
  OKVIS_ASSERT_TRUE_DBG(Exception, state.observations.count(keypointId),
                    "observation does not exists")
  state.observations.erase(keypointId);
  observations_.erase(keypointId);

  // covisibilities invalid
  covisibilitiesComputed_ = false;

  return true;
}

bool ViGraph::computeCovisibilities()
{
  if(covisibilitiesComputed_) {
    return true; // already done previously
  }
  coObservationCounts_.clear();
  visibleFrames_.clear();
  for(auto iter=landmarks_.begin(); iter!=landmarks_.end(); ++iter) {
    if(iter->second.classification == 10 || iter->second.classification == 11
       || iter->second.classification == 13 || iter->second.classification == 14
       || iter->second.classification == 15) {
      continue;
    }
    auto obs = iter->second.observations;
    std::set<uint64> covisibilities;
    for(auto obsiter=obs.begin(); obsiter!=obs.end(); ++obsiter) {
      covisibilities.insert(obsiter->first.frameId);
      visibleFrames_.insert(StateId(obsiter->first.frameId));
    }
    for(auto i0=covisibilities.begin(); i0!=covisibilities.end(); ++i0) {
      for(auto i1=covisibilities.begin(); i1!=covisibilities.end(); ++i1) {
        if(*i1>=*i0) {
          continue;
        }
        if(coObservationCounts_.find(*i0)==coObservationCounts_.end()) {
          coObservationCounts_[*i0][*i1] = 1;
        } else {
          if (coObservationCounts_.at(*i0).find(*i1)==coObservationCounts_.at(*i0).end()) {
            coObservationCounts_.at(*i0)[*i1] = 1;
          } else {
            coObservationCounts_.at(*i0).at(*i1)++;
          }
        }
      }
    }
  }
  covisibilitiesComputed_ = true;
  return coObservationCounts_.size()>0;
}

int ViGraph::covisibilities(StateId pose_i, StateId pose_j) const
{
  OKVIS_ASSERT_TRUE(Exception, covisibilitiesComputed_, "covisibilities not yet computed")
  if(pose_i==pose_j) {
    return 0;
  }
  size_t a=pose_i.value();
  size_t b=pose_j.value();
  if(pose_i < pose_j) {
    b=pose_i.value();
    a=pose_j.value();
  }
  if(coObservationCounts_.count(a)) {
    if(coObservationCounts_.at(a).count(b)) {
      return coObservationCounts_.at(a).at(b);
    }
  }
  return 0;
}

bool ViGraph::addRelativePoseConstraint(StateId poseId0, StateId poseId1,
                                         const kinematics::Transformation &T_S0S1,
                                         const Eigen::Matrix<double, 6, 6> &information,
                                         const std::string& robustFunction) // hyunho, 2025-12-29: add robust function
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(poseId0), "stateId not found")
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(poseId1), "stateId not found")
  State & state0 = states_.at(poseId0);
  State & state1 = states_.at(poseId1);
  OKVIS_ASSERT_TRUE_DBG(Exception, state0.relativePoseLinks.count(poseId1)==0,
                    "relative pose error already exists")
  OKVIS_ASSERT_TRUE_DBG(Exception, state1.relativePoseLinks.count(poseId0)==0,
                    "relative pose error already exists")
  RelativePoseLink relativePoseLink;
  relativePoseLink.errorTerm.reset(new ceres::RelativePoseError(information, T_S0S1));
  // hyunho, 2025-12-29: add robust function
  // relativePoseLink.residualBlockId = problem_->AddResidualBlock(relativePoseLink.errorTerm.get(),
  //                                                               nullptr, state0.pose->parameters(),
  //                                                               state1.pose->parameters());
  ::ceres::LossFunction* loss = nullptr;
  if(robustFunction == "Cauchy") {
    loss = cauchyLossFunctionPtr_.get();
  } else if(robustFunction != "None") {
    LOG(ERROR) << "Only robustFunction=None or Cauchy supported for relative pose constraints.";
  }
  relativePoseLink.residualBlockId = problem_->AddResidualBlock(
        relativePoseLink.errorTerm.get(), loss,
        state0.pose->parameters(), state1.pose->parameters());
  relativePoseLink.state0 = poseId0;
  relativePoseLink.state1 = poseId1;
  // add to book-keeping
  state0.relativePoseLinks[poseId1] = relativePoseLink;
  state1.relativePoseLinks[poseId0] = relativePoseLink;

  return true;
}

bool ViGraph::removeRelativePoseConstraint(StateId poseId0, StateId poseId1)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(poseId0),
                        "stateId " << poseId0.value() << " not found")
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(poseId1),
                        "stateId " << poseId1.value() << "not found")
  State & state0 = states_.at(poseId0);
  State & state1 = states_.at(poseId1);
  OKVIS_ASSERT_TRUE_DBG(Exception, state0.relativePoseLinks.count(poseId1)==1,
                    "relative pose error does not exists")
  OKVIS_ASSERT_TRUE_DBG(Exception, state1.relativePoseLinks.count(poseId0)==1,
                    "relative pose error does not exists")
  RelativePoseLink & relativePoseLink = state0.relativePoseLinks.at(poseId1);
  removeResidualBlockIfPresent(problem_.get(), relativePoseLink.residualBlockId);

  // add to book-keeping
  state0.relativePoseLinks.erase(poseId1);
  state1.relativePoseLinks.erase(poseId0);

  return true;
}

bool ViGraph::ensureGroundNormalCtrlPoint(int idx, const Eigen::Vector3d& init_n_W)
{
  if(idx < 0) return false;
  if(groundNormalCtrlPts_.count(idx)) {
    return true;
  }
  auto pb = std::make_shared<ceres::NormalVectorParameterBlock>(init_n_W, uint64_t(1000000 + idx));
  problem_->AddParameterBlock(pb->parameters(), 3);
  groundNormalCtrlPts_[idx] = pb;
  return true;
}

bool ViGraph::setGroundNormalCtrlPointConstant(int idx)
{
  const auto it = groundNormalCtrlPts_.find(idx);
  if(it == groundNormalCtrlPts_.end() || !it->second) {
    return false;
  }
  problem_->SetParameterBlockConstant(it->second->parameters());
  return true;
}

bool ViGraph::setGroundNormalCtrlPointPathSlopeManifold(int idx)
{
  const auto it = groundNormalCtrlPts_.find(idx);
  if(it == groundNormalCtrlPts_.end() || !it->second) {
    return false;
  }
  double* const parameters = it->second->parameters();
  parameters[2] = 0.0;
  problem_->SetManifold(parameters, &groundNormalPathSlopeManifold_);
  groundNormalPathSlopeCtrlPts_.insert(idx);
  return problem_->ParameterBlockTangentSize(parameters) == 2;
}

void ViGraph::getGroundNormalCtrlPointEstimates(
    std::map<int, std::array<double,3>>& out) const {
  out.clear();
  for(const auto& kv : groundNormalCtrlPts_) {
    const Eigen::Vector3d n = kv.second->estimate();
    out[kv.first] = {n.x(), n.y(), n.z()};
  }
}

bool ViGraph::addGroundNormalPathSlopeCZeroPrior(int idx, double weight)
{
  if(weight <= 0.0) return true;
  if(!groundNormalCtrlPts_.count(idx)) return false;
  if(groundNormalPathSlopeCZero_.count(idx) &&
     groundNormalPathSlopeCZero_.at(idx).residualBlockId != nullptr) {
    return true;  // idempotent
  }
  GroundNormalPathSlopeCZeroLink link;
  link.i = idx;
  link.errorTerm.reset(okvis::ceres::GroundNormalPathSlopeCZeroFunctor::Create(weight));
  link.residualBlockId = problem_->AddResidualBlock(
        link.errorTerm.get(), nullptr, groundNormalCtrlPts_.at(idx)->parameters());
  groundNormalPathSlopeCZero_[idx] = link;
  return true;
}

bool ViGraph::addGroundNormalPathSlopeMagnitudePrior(int idx, double weight)
{
  if(weight <= 0.0) return true;
  if(!groundNormalCtrlPts_.count(idx)) return false;
  if(groundNormalPathSlopeMagnitude_.count(idx) &&
     groundNormalPathSlopeMagnitude_.at(idx).residualBlockId != nullptr) {
    return true;  // idempotent
  }
  GroundNormalPathSlopeMagnitudeLink link;
  link.i = idx;
  link.errorTerm.reset(okvis::ceres::GroundNormalPathSlopeMagnitudeFunctor::Create(weight));
  link.residualBlockId = problem_->AddResidualBlock(
        link.errorTerm.get(), nullptr, groundNormalCtrlPts_.at(idx)->parameters());
  groundNormalPathSlopeMagnitude_[idx] = link;
  return true;
}

bool ViGraph::addGroundNormalPathSlopeSmoothnessPrior(int i0, int i1, int i2, double weight)
{
  if(weight <= 0.0) return true;
  if(!(groundNormalCtrlPts_.count(i0) && groundNormalCtrlPts_.count(i1) && groundNormalCtrlPts_.count(i2))) {
    return false;
  }
  if(hasDuplicateIndices<3>({{i0, i1, i2}})) {
    LOG_EVERY_N(WARNING, 200)
        << "Skipping path-slope smoothness prior with duplicate control-point indices: "
        << i0 << ", " << i1 << ", " << i2;
    return true;
  }
  const auto key = std::make_tuple(i0,i1,i2);
  if(groundNormalPathSlopeSmooth_.count(key) &&
     groundNormalPathSlopeSmooth_.at(key).residualBlockId != nullptr) {
    return true;
  }
  GroundNormalSplineSmoothLink link;
  link.i0 = i0; link.i1 = i1; link.i2 = i2;
  link.errorTerm.reset(okvis::ceres::GroundNormalPathSlopeSmoothnessFunctor::Create(weight));
  link.residualBlockId = problem_->AddResidualBlock(
        link.errorTerm.get(), nullptr,
        groundNormalCtrlPts_.at(i0)->parameters(),
        groundNormalCtrlPts_.at(i1)->parameters(),
        groundNormalCtrlPts_.at(i2)->parameters());
  groundNormalPathSlopeSmooth_[key] = link;
  return true;
}

bool ViGraph::addGroundNormalSplineMeasurement(StateId poseId_i,
                                               int c0, int c1, int c2, int c3,
                                               double u,
                                               const Eigen::Vector3d& n_hat_C,
                                               const Eigen::Matrix2d& information,
                                               const Eigen::Matrix3d& C_SC,
                                               const std::string& robustFunction,
                                               double path_yaw_rad)
{
  if(states_.count(poseId_i) == 0) return false;
  if(!(groundNormalCtrlPts_.count(c0) && groundNormalCtrlPts_.count(c1) &&
       groundNormalCtrlPts_.count(c2) && groundNormalCtrlPts_.count(c3))) {
    return false;
  }
  if(hasDuplicateIndices<4>({{c0, c1, c2, c3}})) {
    LOG_EVERY_N(WARNING, 200)
        << "Skipping ground-normal spline measurement with duplicate control-point indices: "
        << c0 << ", " << c1 << ", " << c2 << ", " << c3;
    return true;
  }
  State& state_i = states_.at(poseId_i);
  OKVIS_ASSERT_TRUE_DBG(Exception, state_i.groundNormalSplineMeasLinks.count(StateId(uint64_t(c1))) == 0,
                        "ground normal spline meas link already exists (weak key)")

  GroundNormalSplineMeasLink link;
  link.poseState = poseId_i;
  link.ctrl0 = c0; link.ctrl1 = c1; link.ctrl2 = c2; link.ctrl3 = c3;
  {
    link.errorTerm.reset(okvis::ceres::GroundNormalPathSlopeLookAheadMeasFunctor::Create(
                           n_hat_C, information, C_SC, u, path_yaw_rad));
  }

  ::ceres::LossFunction* loss = nullptr;
  if(robustFunction == "Cauchy") {
    loss = cauchyLossFunctionPtr_.get();
  } else if(robustFunction != "None") {
    LOG(ERROR) << "Only robustFunction=None or Cauchy supported for ground normal spline constraints.";
  }

  link.residualBlockId = problem_->AddResidualBlock(
        link.errorTerm.get(), loss,
        state_i.pose->parameters(),
        groundNormalCtrlPts_.at(c0)->parameters(),
        groundNormalCtrlPts_.at(c1)->parameters(),
        groundNormalCtrlPts_.at(c2)->parameters(),
        groundNormalCtrlPts_.at(c3)->parameters());

  // bookkeeping (store in incident state only)
  state_i.groundNormalSplineMeasLinks[StateId(uint64_t(c1))] = link;
  return true;
}

bool ViGraph::addGroundNormalBinaryPlaneContact(
    StateId source_pose,
    StateId target_pose,
    const Eigen::Vector3d& n_C,
    double d_C,
    const Eigen::Vector3d& q_B,
    const Eigen::Matrix3d& C_SC,
    const Eigen::Vector3d& r_SC,
    const Eigen::Matrix3d& C_SB,
    const Eigen::Vector3d& r_SB,
    double information,
    const std::string& robustFunction)
{
  if(source_pose == target_pose || states_.count(source_pose) == 0 ||
     states_.count(target_pose) == 0 || !n_C.allFinite() ||
     !std::isfinite(d_C) || !q_B.allFinite() || !C_SC.allFinite() ||
     !r_SC.allFinite() || !C_SB.allFinite() || !r_SB.allFinite() ||
     !std::isfinite(information) || information <= 0.0 || n_C.norm() <= 1.0e-9) {
    return false;
  }

  GroundNormalBinaryPlaneContactLink link;
  link.sourceState = source_pose;
  link.targetState = target_pose;
  link.q_B = q_B;
  const double sqrt_info = std::sqrt(std::max(1.0e-12, information));
  link.errorTerm.reset(okvis::ceres::GroundNormalBinaryPlaneContactFunctor::Create(
      n_C, d_C, q_B, C_SC, r_SC, C_SB, r_SB, sqrt_info));

  ::ceres::LossFunction* loss = nullptr;
  if(robustFunction == "Cauchy") {
    loss = cauchyLossFunctionPtr_.get();
  } else if(robustFunction != "None") {
    LOG(ERROR) << "Only robustFunction=None or Cauchy supported for binary plane-contact constraints.";
  }

  link.residualBlockId = problem_->AddResidualBlock(
      link.errorTerm.get(), loss,
      states_.at(source_pose).pose->parameters(),
      states_.at(target_pose).pose->parameters());
  states_.at(source_pose).groundNormalBinaryPlaneContactLinks.push_back(link);
  states_.at(target_pose).groundNormalBinaryPlaneContactLinks.push_back(link);
  return true;
}

bool ViGraph::addWheelManifoldPreintConstraint(
    StateId poseId0, StateId poseId1,
    const std::vector<int>& ctrl_indices,
    const std::vector<ceres::WheelManifoldPreintBsplineFunctor::Inc>& incs,
    double s0_abs,
    double knot_ds_m,
    const Eigen::Matrix<double,6,6>& information,
    double ctrl_point_std,
    bool use_cache_correction,
    double cache_refresh_dg_norm,
    const std::string& robustFunction,
    double path_yaw0_rad)
{
  if(states_.count(poseId0) == 0 || states_.count(poseId1) == 0) return false;
  if(imuParametersVec_.empty()) return false;
  if(ctrl_indices.empty() || incs.empty()) return false;
  for(const int idx : ctrl_indices) {
    if(!groundNormalCtrlPts_.count(idx)) {
      return false;
    }
  }

  State& s0 = states_.at(poseId0);
  State& s1 = states_.at(poseId1);
  OKVIS_ASSERT_TRUE_DBG(Exception, s0.wheelManifoldLinks.count(poseId1) == 0,
                        "wheel manifold link already exists")

  const okvis::kinematics::Transformation T_SB = imuParametersVec_.back().T_BS.inverse();
  const Eigen::Vector3d r_SB = T_SB.r();
  const Eigen::Quaterniond q_SB = T_SB.q();

  WheelManifoldLink link;
  link.state0 = poseId0;
  link.state1 = poseId1;
  link.ctrlIndices = ctrl_indices;
  link.infoHint = information;
  link.isPreintegration = true;
  link.preintIncs = incs;
  link.preintS0Abs = s0_abs;
  link.preintKnotDsM = knot_ds_m;
  link.preintCtrlPointStd = ctrl_point_std;
  link.preintUseCacheCorrection = use_cache_correction;
  link.preintCacheRefreshDgNorm = cache_refresh_dg_norm;
  link.robustFunction = robustFunction;
  link.pathYaw0Rad = path_yaw0_rad;
  // Activation audit marker (once): lets a run.log prove which factor path the
  // wheel-preint links took (contract e19 gate: configs can silently misplace
  // keys; the log line is the ground truth).
  static bool loggedWheelFactorPath = false;
  if(!loggedWheelFactorPath) {
    LOG(INFO) << "[WheelPreintFactorPath] analytic_jacobian=1 cached_serving=1"
              << " tauG=" << wolf_runtime::kWheelCacheControlPointThreshold
              << " tauTh=" << wolf_runtime::kWheelCacheRotationThreshold;
    loggedWheelFactorPath = true;
  }
  {
    auto fun = std::make_shared<okvis::ceres::WheelManifoldPreintBsplineFunctor>(
        ctrl_indices, incs, s0_abs, knot_ds_m, information, ctrl_point_std,
        use_cache_correction, cache_refresh_dg_norm, r_SB, q_SB, path_yaw0_rad);
    auto* ac = new okvis::ceres::WheelPreintAnalyticCost(
        std::move(fun), ctrl_indices.size());

    link.errorTerm.reset(ac);
  }
  ::ceres::LossFunction* loss = nullptr;
  if(robustFunction == "Cauchy") {
    loss = cauchyLossFunctionPtr_.get();
  } else if(robustFunction != "None") {
    LOG(ERROR) << "Only robustFunction=None or Cauchy supported for wheel manifold preint constraints.";
  }

  std::vector<double*> blocks;
  blocks.reserve(3 + ctrl_indices.size());
  blocks.push_back(s0.pose->parameters());
  blocks.push_back(s1.pose->parameters());
  for(const int idx : ctrl_indices) {
    blocks.push_back(groundNormalCtrlPts_.at(idx)->parameters());
  }
  if(hasDuplicateParameterBlocks(blocks)) {
    LOG_EVERY_N(WARNING, 200)
        << "Skipping wheel manifold preintegration factor with duplicate parameter blocks.";
    return true;
  }
  link.residualBlockId = problem_->AddResidualBlock(
        link.errorTerm.get(), loss, blocks);

  s0.wheelManifoldLinks[poseId1] = link;
  s1.wheelManifoldLinks[poseId0] = link;

  // LAT (2026-08-21, plan leverB_lateral_slip_plan): nonholonomic lateral-slip
  // factor per wheel link. Member options (setWheelLateralSlipOptions) so fresh
  // and merged links behave identically without per-call plumbing.

  return true;
}  // end addWheelManifoldPreintConstraint

bool ViGraph::addWheelPlanarConstraint(
    StateId poseId0, StateId poseId1,
    const std::vector<ceres::WheelManifoldPreintBsplineFunctor::Inc>& incs,
    bool flat_se3,
    double xy_std_m,
    double yaw_std_rad,
    double flat_z_std_m,
    double flat_roll_std_deg,
    double flat_pitch_std_deg,

    const std::string& robustFunction)
{
  if(states_.count(poseId0) == 0 || states_.count(poseId1) == 0) return false;
  if(imuParametersVec_.empty()) return false;
  if(incs.empty()) return false;
  if(poseId0 == poseId1) return false;

  State& s0 = states_.at(poseId0);
  State& s1 = states_.at(poseId1);
  OKVIS_ASSERT_TRUE_DBG(Exception, s0.wheelManifoldLinks.count(poseId1) == 0,
                        "wheel link already exists")

  Eigen::Vector3d meas_dxyyaw = Eigen::Vector3d::Zero();
  Eigen::Matrix3d P3 = Eigen::Matrix3d::Zero();
  if(!ceres::wheel_planar::composeWheelPlanarSe2FromIncs(incs, meas_dxyyaw, P3)) {
    return false;
  }

  // Encoder noise (composed) once + model floors once, matching the
  // normal-lift covariance policy.
  Eigen::Matrix3d cov3 = P3;
  {
    const double st = std::max(1e-9, xy_std_m);
    const double syaw = std::max(1e-9, yaw_std_rad);
    cov3(0,0) += st*st;
    cov3(1,1) += st*st;
    cov3(2,2) += syaw*syaw;
    cov3.diagonal().array() += 1e-12;
  }


  const okvis::kinematics::Transformation T_SB = imuParametersVec_.back().T_BS.inverse();
  const Eigen::Vector3d r_SB = T_SB.r();
  const Eigen::Quaterniond q_SB = T_SB.q();

  WheelManifoldLink link;
  link.state0 = poseId0;
  link.state1 = poseId1;
  link.isPreintegration = false;
  link.factorModel = flat_se3 ? WheelFactorModel::FlatSe3 : WheelFactorModel::PlanarSe2;
  link.preintIncs = incs;
  link.planarXyStdM = xy_std_m;
  link.planarYawStdRad = yaw_std_rad;
  link.flatZStdM = flat_z_std_m;
  link.flatRollStdDeg = flat_roll_std_deg;
  link.flatPitchStdDeg = flat_pitch_std_deg;
  link.robustFunction = robustFunction;

  if(!flat_se3) {
    Eigen::Matrix3d info3 = cov3.inverse();
    for(int i = 0; i < 3; ++i) {
      if(!std::isfinite(info3(i,i)) || info3(i,i) < 1e-12) {
        info3.setZero();
        info3.diagonal().setConstant(1e-12);
        break;
      }
    }
    link.infoHint.setIdentity();
    link.infoHint.block<2,2>(0,0) = info3.block<2,2>(0,0);
    link.infoHint(5,5) = info3(2,2);
    link.errorTerm.reset(okvis::ceres::WheelSe2ErrorFunctor::Create(
        meas_dxyyaw, info3, r_SB, q_SB));
  } else {
    // z/roll/pitch flat-assumption floors accumulate with increment count,
    // matching the normal-lift heuristic floor recipe.
    const double N = std::max<double>(1.0, double(incs.size()));
    const double N_eff = std::min<double>(N, 50.0);
    const double sigma_scale = std::sqrt(N_eff);
    const double sigma_z = std::max(1e-9, flat_z_std_m) * sigma_scale;
    const double sigma_roll = std::max(1e-9, flat_roll_std_deg * M_PI/180.0) * sigma_scale;
    const double sigma_pitch = std::max(1e-9, flat_pitch_std_deg * M_PI/180.0) * sigma_scale;

    Eigen::Matrix<double,6,6> cov6 = Eigen::Matrix<double,6,6>::Zero();
    cov6.block<2,2>(0,0) = cov3.block<2,2>(0,0);
    cov6.block<2,1>(0,5) = cov3.block<2,1>(0,2);
    cov6.block<1,2>(5,0) = cov3.block<1,2>(2,0);
    cov6(5,5) = cov3(2,2);
    cov6(2,2) = sigma_z*sigma_z;
    cov6(3,3) = sigma_roll*sigma_roll;
    cov6(4,4) = sigma_pitch*sigma_pitch;
    cov6.diagonal().array() += 1e-12;

    Eigen::Matrix<double,6,6> info6 = cov6.inverse();
    link.infoHint = info6;
    link.errorTerm.reset(okvis::ceres::WheelFlatSe3ErrorFunctor::Create(
        meas_dxyyaw, info6, r_SB, q_SB));
  }

  ::ceres::LossFunction* loss = nullptr;
  if(robustFunction == "Cauchy") {
    loss = cauchyLossFunctionPtr_.get();
  } else if(robustFunction != "None") {
    LOG(ERROR) << "Only robustFunction=None or Cauchy supported for planar wheel constraints.";
  }

  link.residualBlockId = problem_->AddResidualBlock(
      link.errorTerm.get(), loss,
      s0.pose->parameters(), s1.pose->parameters());

  s0.wheelManifoldLinks[poseId1] = link;
  s1.wheelManifoldLinks[poseId0] = link;
  return true;
}  // end addWheelPlanarConstraint

bool ViGraph::addWheelRoseConstraint(
    StateId poseId0, StateId poseId1,
    const std::vector<ceres::WheelManifoldPreintBsplineFunctor::Inc>& incs,
    double wheel_base_m,
    double wheel_radius_left_m,
    double wheel_radius_right_m,
    const RoseLinkParams& rose_params,
    const std::string& robustFunction)
{
  if(states_.count(poseId0) == 0 || states_.count(poseId1) == 0) return false;
  if(imuParametersVec_.empty()) return false;
  if(incs.empty()) return false;
  if(poseId0 == poseId1) return false;

  State& s0 = states_.at(poseId0);
  State& s1 = states_.at(poseId1);
  OKVIS_ASSERT_TRUE_DBG(Exception, s0.wheelManifoldLinks.count(poseId1) == 0,
                        "wheel link already exists")

  // Re-integrate the ROSE preintegration from raw increments. Wheel rates
  // are recovered exactly from (ds, dyaw, dt) with the same intrinsics.
  okvis::ceres::rose::RoseParams rp;
  rp.b = wheel_base_m;
  rp.rl = wheel_radius_left_m;
  rp.rr = wheel_radius_right_m;
  rp.sigma_rad_s = rose_params.sigma_rad_s;
  rp.sigma_wx = rose_params.sigma_wx;
  rp.sigma_wy = rose_params.sigma_wy;
  rp.sigma_vy = rose_params.sigma_vy;
  rp.sigma_vz = rose_params.sigma_vz;
  okvis::ceres::rose::RosePreintegrator pre(rp);
  for(const auto& inc : incs) {
    if(inc.stamp1_ns <= inc.stamp0_ns) continue;
    const double dt = double(inc.stamp1_ns - inc.stamp0_ns) * 1.0e-9;
    const double sl = inc.ds - 0.5 * wheel_base_m * inc.dyaw;
    const double sr = inc.ds + 0.5 * wheel_base_m * inc.dyaw;
    const double wl = sl / (wheel_radius_left_m * dt);
    const double wr = sr / (wheel_radius_right_m * dt);
    pre.integrateTick(wl, wr, dt);
  }
  if(pre.deltaT() <= 0.0) {
    return false;
  }

  Eigen::Matrix<double,6,6> cov = pre.cov();
  cov.diagonal().array() += 1e-12;
  const Eigen::Matrix<double,6,6> info6 = cov.inverse();

  const okvis::kinematics::Transformation T_SB = imuParametersVec_.back().T_BS.inverse();
  const Eigen::Vector3d r_SB = T_SB.r();
  const Eigen::Quaterniond q_SB = T_SB.q();

  WheelManifoldLink link;
  link.state0 = poseId0;
  link.state1 = poseId1;
  link.isPreintegration = false;
  link.factorModel = WheelFactorModel::RoseMinus;
  link.preintIncs = incs;
  link.roseParams = rose_params;
  link.roseWheelBaseM = wheel_base_m;
  link.roseWheelRadiusLeftM = wheel_radius_left_m;
  link.roseWheelRadiusRightM = wheel_radius_right_m;
  link.robustFunction = robustFunction;
  link.infoHint = info6;

  ::ceres::LossFunction* loss = nullptr;
  if(robustFunction == "Cauchy") {
    loss = cauchyLossFunctionPtr_.get();
  } else if(robustFunction != "None") {
    LOG(ERROR) << "Only robustFunction=None or Cauchy supported for ROSE wheel constraints.";
  }

  {
    link.errorTerm.reset(okvis::ceres::rose::WheelRoseMinusErrorFunctor::Create(
        pre.theta(), info6, r_SB, q_SB));
    link.residualBlockId = problem_->AddResidualBlock(
        link.errorTerm.get(), loss,
        s0.pose->parameters(), s1.pose->parameters());
  }

  s0.wheelManifoldLinks[poseId1] = link;
  s1.wheelManifoldLinks[poseId0] = link;
  return true;
}  // end addWheelRoseConstraint

bool ViGraph::marginalizeGroundNormalPose(StateId pose_id)
{
  const auto stateIt = states_.find(pose_id);
  if(stateIt == states_.end() || !stateIt->second.pose) {
    return false;
  }
  double* const dropPosePtr = stateIt->second.pose->parameters();
  if(!problem_->HasParameterBlock(dropPosePtr)
     || problem_->IsParameterBlockConstant(dropPosePtr)) {
    return true;
  }
  const int dropPoseSize = problem_->ParameterBlockTangentSize(dropPosePtr);
  if(dropPoseSize != 6) {
    LOG(WARNING) << "[GroundNormal][PoseMarg] unexpected pose tangent size="
                 << dropPoseSize << " state=" << pose_id.value();
    return false;
  }

  const State& dropState = stateIt->second;
  if(dropState.groundNormalSplineMeasLinks.empty() &&
     dropState.groundNormalBinaryPlaneContactLinks.empty() &&
     dropState.groundNormalLinearizedPosePriorLinks.empty() &&
     dropState.groundNormalLinearizedMarginalPriorIds.empty()) {
    return true;
  }

  std::vector<::ceres::ResidualBlockId> liveResiduals;
  problem_->GetResidualBlocks(&liveResiduals);
  const std::unordered_set<::ceres::ResidualBlockId> liveSet(
      liveResiduals.begin(), liveResiduals.end());
  // Residuals are accumulated in a deterministic order: the order in which the
  // links are stored on the dropped state, with marginal priors by creation
  // sequence. A ResidualBlockId is a pointer, so ordering by it would make the
  // Schur complement depend on heap addresses and differ between runs.
  std::vector<::ceres::ResidualBlockId> selectedResiduals;
  std::unordered_set<::ceres::ResidualBlockId> selectedSeen;
  auto selectResidual = [&](::ceres::ResidualBlockId id) {
    if(id != nullptr && liveSet.count(id) && selectedSeen.insert(id).second) {
      selectedResiduals.push_back(id);
    }
  };
  for(const auto& kv : dropState.groundNormalSplineMeasLinks) {
    selectResidual(kv.second.residualBlockId);
  }
  for(const auto& link : dropState.groundNormalBinaryPlaneContactLinks) {
    selectResidual(link.residualBlockId);
  }

  for(const auto& link : dropState.groundNormalLinearizedPosePriorLinks) {
    selectResidual(link.residualBlockId);
  }
  {
    // Marginal priors touching this pose, ordered by creation sequence.
    std::vector<::ceres::ResidualBlockId> priorIds(
        dropState.groundNormalLinearizedMarginalPriorIds.begin(),
        dropState.groundNormalLinearizedMarginalPriorIds.end());
    auto seqOf = [&](::ceres::ResidualBlockId id) -> uint64_t {
      const auto it = groundNormalLinearizedMarginalPriors_.find(id);
      return it == groundNormalLinearizedMarginalPriors_.end() ? ~uint64_t(0) : it->second.seq;
    };
    std::stable_sort(priorIds.begin(), priorIds.end(),
                     [&](::ceres::ResidualBlockId a, ::ceres::ResidualBlockId b) {
                       return seqOf(a) < seqOf(b);
                     });
    for(const auto id : priorIds) {
      selectResidual(id);
    }
  }
  if(selectedResiduals.empty()) {
    return true;
  }

  std::map<const double*, StateId> poseByPtr;
  for(const auto& kv : states_) {
    if(kv.second.pose) {
      poseByPtr[kv.second.pose->parameters()] = kv.first;
    }
  }
  std::map<const double*, int> ctrlByPtr;
  for(const auto& kv : groundNormalCtrlPts_) {
    ctrlByPtr[kv.second->parameters()] = kv.first;
  }

  std::set<StateId> keepPoseIds;
  std::set<int> keepCtrlIds;
  for(const auto residualId : selectedResiduals) {
    std::vector<double*> blocks;
    problem_->GetParameterBlocksForResidualBlock(residualId, &blocks);
    for(const double* block : blocks) {
      if(block == dropPosePtr || problem_->IsParameterBlockConstant(block)) {
        continue;
      }
      const auto pose = poseByPtr.find(block);
      if(pose != poseByPtr.end()) {
        keepPoseIds.insert(pose->second);
        continue;
      }
      const auto ctrl = ctrlByPtr.find(block);
      if(ctrl != ctrlByPtr.end()) {
        keepCtrlIds.insert(ctrl->second);
        continue;
      }
      LOG(WARNING) << "[GroundNormal][PoseMarg] unsupported retained parameter block"
                   << " state=" << pose_id.value();
      return false;
    }
  }

  std::map<const double*, int> keepOffset;
  std::map<const double*, int> keepTangentSize;
  int nKeep = 0;
  for(const StateId id : keepPoseIds) {
    const double* ptr = states_.at(id).pose->parameters();
    keepOffset[ptr] = nKeep;
    keepTangentSize[ptr] = 6;
    nKeep += 6;
  }
  for(const int idx : keepCtrlIds) {
    const double* ptr = groundNormalCtrlPts_.at(idx)->parameters();
    const int tangentSize = problem_->ParameterBlockTangentSize(ptr);
    keepOffset[ptr] = nKeep;
    keepTangentSize[ptr] = tangentSize;
    nKeep += tangentSize;
  }
  if(nKeep == 0) {
    return true;
  }

  Eigen::MatrixXd Hrr = Eigen::MatrixXd::Zero(nKeep, nKeep);
  Eigen::MatrixXd Hrm = Eigen::MatrixXd::Zero(nKeep, dropPoseSize);
  Eigen::MatrixXd Hmm = Eigen::MatrixXd::Zero(dropPoseSize, dropPoseSize);
  Eigen::VectorXd br = Eigen::VectorXd::Zero(nKeep);
  Eigen::VectorXd bm = Eigen::VectorXd::Zero(dropPoseSize);
  int usedResiduals = 0;
  int robustResiduals = 0;
  for(const auto residualId : selectedResiduals) {
    const ::ceres::CostFunction* cost =
        problem_->GetCostFunctionForResidualBlock(residualId);
    if(cost == nullptr || cost->num_residuals() <= 0) {
      continue;
    }
    const int residualSize = cost->num_residuals();
    std::vector<double*> blocks;
    problem_->GetParameterBlocksForResidualBlock(residualId, &blocks);
    std::vector<Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>> jacobians(
        blocks.size());
    std::vector<double*> jacobianPtrs(blocks.size(), nullptr);
    bool dimensionsOk = true;
    for(size_t i = 0; i < blocks.size(); ++i) {
      if(problem_->IsParameterBlockConstant(blocks[i])) {
        jacobianPtrs[i] = nullptr;
        continue;
      }
      const int tangentSize = problem_->ParameterBlockTangentSize(blocks[i]);
      if(tangentSize <= 0) {
        dimensionsOk = false;
        break;
      }
      jacobians[i] = Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>::Zero(
          residualSize, tangentSize);
      jacobianPtrs[i] = jacobians[i].data();
    }
    if(!dimensionsOk) {
      continue;
    }
    Eigen::VectorXd residual = Eigen::VectorXd::Zero(residualSize);
    double robustCost = 0.0;
    if(!problem_->EvaluateResidualBlock(
           residualId, true, &robustCost, residual.data(), jacobianPtrs.data())) {
      continue;
    }
    if(problem_->GetLossFunctionForResidualBlock(residualId) != nullptr) {
      ++robustResiduals;
    }
    Eigen::MatrixXd Jkeep = Eigen::MatrixXd::Zero(residualSize, nKeep);
    Eigen::MatrixXd Jdrop = Eigen::MatrixXd::Zero(residualSize, dropPoseSize);
    for(size_t i = 0; i < blocks.size(); ++i) {
      const double* block = blocks[i];
      if(block == dropPosePtr) {
        if(jacobians[i].cols() != dropPoseSize) {
          dimensionsOk = false;
          break;
        }
        Jdrop += jacobians[i];
        continue;
      }
      const auto offset = keepOffset.find(block);
      if(offset == keepOffset.end()) {
        continue;
      }
      const int tangentSize = keepTangentSize.at(block);
      if(jacobians[i].cols() != tangentSize) {
        dimensionsOk = false;
        break;
      }
      Jkeep.block(0, offset->second, residualSize, tangentSize) += jacobians[i];
    }
    if(!dimensionsOk) {
      continue;
    }
    Hrr.noalias() += Jkeep.transpose() * Jkeep;
    Hrm.noalias() += Jkeep.transpose() * Jdrop;
    Hmm.noalias() += Jdrop.transpose() * Jdrop;
    br.noalias() -= Jkeep.transpose() * residual;
    bm.noalias() -= Jdrop.transpose() * residual;
    ++usedResiduals;
  }
  if(usedResiduals == 0) {
    return false;
  }

  Hmm = 0.5 * (Hmm + Hmm.transpose());
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> hmmSolver(Hmm);
  if(hmmSolver.info() != Eigen::Success || !hmmSolver.eigenvalues().allFinite()) {
    return false;
  }
  const double hmmMaxEig = std::max(0.0, hmmSolver.eigenvalues().maxCoeff());
  const double hmmThreshold = std::max(1.0e-12, 1.0e-10 * hmmMaxEig);
  Eigen::VectorXd hmmInv = Eigen::VectorXd::Zero(dropPoseSize);
  for(int i = 0; i < dropPoseSize; ++i) {
    if(hmmSolver.eigenvalues()(i) > hmmThreshold) {
      hmmInv(i) = 1.0 / hmmSolver.eigenvalues()(i);
    }
  }
  const Eigen::MatrixXd HmmPseudoInverse =
      hmmSolver.eigenvectors() * hmmInv.asDiagonal()
      * hmmSolver.eigenvectors().transpose();
  Eigen::MatrixXd Hprior = Hrr - Hrm * HmmPseudoInverse * Hrm.transpose();
  Eigen::VectorXd bprior = br - Hrm * HmmPseudoInverse * bm;
  Hprior = 0.5 * (Hprior + Hprior.transpose());
  if(!Hprior.allFinite() || !bprior.allFinite()) {
    return false;
  }

  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> priorSolver(Hprior);
  if(priorSolver.info() != Eigen::Success || !priorSolver.eigenvalues().allFinite()) {
    return false;
  }
  const double priorMaxEig = std::max(0.0, priorSolver.eigenvalues().maxCoeff());
  const double priorThreshold = std::max(1.0e-12, 1.0e-8 * priorMaxEig);
  const Eigen::VectorXd projectedB = priorSolver.eigenvectors().transpose() * bprior;
  Eigen::MatrixXd R = Eigen::MatrixXd::Zero(nKeep, nKeep);
  Eigen::VectorXd d = Eigen::VectorXd::Zero(nKeep);
  int priorRank = 0;
  for(int i = 0; i < nKeep; ++i) {
    const double lambda = priorSolver.eigenvalues()(i);
    if(!(std::isfinite(lambda) && lambda > priorThreshold)) {
      continue;
    }
    const double sqrtLambda = std::sqrt(lambda);
    R.row(i) = sqrtLambda * priorSolver.eigenvectors().col(i).transpose();
    d(i) = projectedB(i) / sqrtLambda;
    ++priorRank;
  }
  if(priorRank == 0 || !R.allFinite() || !d.allFinite()) {
    return true;
  }

  std::vector<int> blockSizes;
  std::vector<int> blockTypes;
  std::vector<Eigen::Vector3d> poseRRefs;
  std::vector<Eigen::Quaterniond> poseQRefs;
  std::vector<Eigen::Vector3d> ctrlRefs;
  std::vector<double*> priorBlocks;
  std::vector<StateId> priorPoseIds;
  std::vector<int> priorCtrlIds;
  for(const StateId id : keepPoseIds) {
    const auto T_WS_ref = states_.at(id).pose->estimate();
    blockSizes.push_back(7);
    blockTypes.push_back(
        okvis::ceres::GroundNormalLinearizedMarginalPriorFunctor::kPoseBlock);
    poseRRefs.push_back(T_WS_ref.r());
    poseQRefs.push_back(T_WS_ref.q());
    priorBlocks.push_back(states_.at(id).pose->parameters());
    priorPoseIds.push_back(id);
  }
  for(const int idx : keepCtrlIds) {
    blockSizes.push_back(3);
    blockTypes.push_back(
        groundNormalPathSlopeCtrlPts_.count(idx)
            ? okvis::ceres::GroundNormalLinearizedMarginalPriorFunctor::kPathSlopeCtrlBlock
            : okvis::ceres::GroundNormalLinearizedMarginalPriorFunctor::kCtrlBlock);
    ctrlRefs.push_back(groundNormalCtrlPts_.at(idx)->estimate());
    priorBlocks.push_back(groundNormalCtrlPts_.at(idx)->parameters());
    priorCtrlIds.push_back(idx);
  }
  const auto priorCost = std::shared_ptr<::ceres::CostFunction>(
      okvis::ceres::GroundNormalLinearizedMarginalPriorFunctor::Create(
          blockSizes, blockTypes, poseRRefs, poseQRefs, ctrlRefs, R, d));
  if(!priorCost) {
    return false;
  }
  const ::ceres::ResidualBlockId priorId =
      problem_->AddResidualBlock(priorCost.get(), nullptr, priorBlocks);
  GroundNormalLinearizedMarginalPriorLink priorLink;
  priorLink.errorTerm = priorCost;
  priorLink.residualBlockId = priorId;
  priorLink.poseStates = priorPoseIds;
  priorLink.ctrlIndices = priorCtrlIds;
  priorLink.seq = ++groundNormalLinearizedMarginalPriorSeq_;
  groundNormalLinearizedMarginalPriors_[priorId] = priorLink;
  for(const StateId id : priorPoseIds) {
    states_.at(id).groundNormalLinearizedMarginalPriorIds.insert(priorId);
  }
  LOG_EVERY_N(INFO, 100)
      << "[GroundNormal][PoseMarg] state=" << pose_id.value()
      << " residuals=" << usedResiduals
      << " robust=" << robustResiduals
      << " keep_dim=" << nKeep
      << " prior_rank=" << priorRank
      << " threshold=" << priorThreshold;
  return true;
}

bool ViGraph::marginalizeGroundNormalCtrlPointsOutside(
    int min_idx_keep, int max_idx_keep)
{
  if(min_idx_keep > max_idx_keep) {
    std::swap(min_idx_keep, max_idx_keep);
  }
  std::vector<::ceres::ResidualBlockId> liveResidualBlocks;
  problem_->GetResidualBlocks(&liveResidualBlocks);
  std::unordered_set<::ceres::ResidualBlockId> liveResidualSet(liveResidualBlocks.begin(),
                                                               liveResidualBlocks.end());
  auto safeRemoveResidual = [&](::ceres::ResidualBlockId id) {
    if(id != nullptr && liveResidualSet.find(id) != liveResidualSet.end()) {
      problem_->RemoveResidualBlock(id);
      liveResidualSet.erase(id);
    }
  };
  auto inKeepRange = [&](int idx) -> bool {
    return idx >= min_idx_keep && idx <= max_idx_keep;
  };
  // Before removing anything, expand keep-range by one local-support hop around
  // the requested interval. This avoids abrupt boundary information loss for factors
  // that are directly coupled to the active band (look-ahead / wheel).
  {
    const int baseMin = min_idx_keep;
    const int baseMax = max_idx_keep;
    int expandedMin = baseMin;
    int expandedMax = baseMax;

    auto touchesBase = [&](int cmin, int cmax) -> bool {
      return !(cmax < baseMin || cmin > baseMax);
    };
    auto min4 = [](int a, int b, int c, int d) -> int {
      return std::min(std::min(a, b), std::min(c, d));
    };
    auto max4 = [](int a, int b, int c, int d) -> int {
      return std::max(std::max(a, b), std::max(c, d));
    };
    auto include4 = [&](int a, int b, int c, int d) {
      const int cmin = min4(a, b, c, d);
      const int cmax = max4(a, b, c, d);
      if(touchesBase(cmin, cmax)) {
        expandedMin = std::min(expandedMin, cmin);
        expandedMax = std::max(expandedMax, cmax);
      }
    };

    // Pose-coupled spline factors.
    for(const auto& stKV : states_) {
      for(const auto& kv : stKV.second.groundNormalSplineMeasLinks) {
        const auto& link = kv.second;
        include4(link.ctrl0, link.ctrl1, link.ctrl2, link.ctrl3);
      }
    }

    // Wheel factors.
    std::set<std::pair<uint64_t, uint64_t>> visitedWheelPairs;
    for(const auto& stKV : states_) {
      const StateId stateId = stKV.first;
      for(const auto& kv : stKV.second.wheelManifoldLinks) {
        const StateId otherId = kv.first;
        const auto key = (stateId.value() <= otherId.value())
                       ? std::make_pair(stateId.value(), otherId.value())
                       : std::make_pair(otherId.value(), stateId.value());
        if(!visitedWheelPairs.insert(key).second) {
          continue;
        }
        const auto& link = kv.second;
        if(link.factorModel != WheelFactorModel::NormalLift) {
          continue; // planar baselines reference no control points
        }
        int cmin = std::numeric_limits<int>::max();
        int cmax = std::numeric_limits<int>::min();
        if(!link.ctrlIndices.empty()) {
          for(const int idx : link.ctrlIndices) {
            cmin = std::min(cmin, idx);
            cmax = std::max(cmax, idx);
          }
        } else {
          const int idxs[8] = {
              link.ci0, link.ci1, link.ci2, link.ci3,
              link.cj0, link.cj1, link.cj2, link.cj3};
          for(const int idx : idxs) {
            cmin = std::min(cmin, idx);
            cmax = std::max(cmax, idx);
          }
        }
        if(cmin <= cmax && touchesBase(cmin, cmax)) {
          expandedMin = std::min(expandedMin, cmin);
          expandedMax = std::max(expandedMax, cmax);
        }
      }
    }

    min_idx_keep = expandedMin;
    max_idx_keep = expandedMax;
  }

  auto pseudoInverseSolveMat = [&](Eigen::MatrixXd A,
                                   const Eigen::MatrixXd& B,
                                   Eigen::MatrixXd& X) -> bool {
    if(A.rows() == 0 || A.cols() == 0) {
      X = Eigen::MatrixXd::Zero(A.cols(), B.cols());
      return true;
    }
    A = 0.5 * (A + A.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(A);
    if(es.info() != Eigen::Success || !es.eigenvalues().allFinite()) {
      return false;
    }
    const double maxEig = std::max(0.0, es.eigenvalues().maxCoeff());
    const double threshold = std::max(1.0e-12, 1.0e-10 * maxEig);
    Eigen::VectorXd invEigenvalues = Eigen::VectorXd::Zero(es.eigenvalues().size());
    for(int i = 0; i < es.eigenvalues().size(); ++i) {
      if(es.eigenvalues()(i) > threshold) {
        invEigenvalues(i) = 1.0 / es.eigenvalues()(i);
      }
    }
    X = es.eigenvectors() * invEigenvalues.asDiagonal()
        * es.eigenvectors().transpose() * B;
    return X.allFinite();
  };
  auto pseudoInverseSolveVec = [&](const Eigen::MatrixXd& A,
                                   const Eigen::VectorXd& b,
                                   Eigen::VectorXd& x) -> bool {
    Eigen::MatrixXd X;
    if(!pseudoInverseSolveMat(A, Eigen::MatrixXd(b), X) || X.cols() != 1) {
      return false;
    }
    x = X.col(0);
    return x.allFinite();
  };
  enum class ParamKind {
    Pose = 0,
    Ctrl = 1
  };
  struct ParamSpec {
    ParamKind kind = ParamKind::Ctrl;
    StateId poseId;
    int ctrlIdx = -1;
    const double* ptr = nullptr;
    int ambientSize = 0;
  };
  struct MargResidualDesc {
    ::ceres::ResidualBlockId residualId = nullptr;
    std::shared_ptr<::ceres::CostFunction> cost;
    std::vector<ParamSpec> params;
  };

  std::vector<MargResidualDesc> margResiduals;
  std::unordered_set<::ceres::ResidualBlockId> margResidualIds;
  std::set<StateId> keepPoseSet;
  std::set<int> keepCtrlSet;
  std::set<int> dropCtrlSet;
  std::vector<::ceres::ResidualBlockId> oldMargPriorIdsForFolding;

  auto markCtrl = [&](int idx) {
    if(inKeepRange(idx)) {
      keepCtrlSet.insert(idx);
    } else {
      dropCtrlSet.insert(idx);
    }
  };
  auto registerMargResidual = [&](MargResidualDesc&& desc) -> bool {
    if(desc.residualId == nullptr || !desc.cost) {
      return false;
    }
    if(liveResidualSet.find(desc.residualId) == liveResidualSet.end()) {
      return false;
    }
    if(!margResidualIds.insert(desc.residualId).second) {
      return false; // deduplicate symmetric bookkeeping links
    }
    for(const auto& p : desc.params) {
      if(p.kind == ParamKind::Pose) {
        keepPoseSet.insert(p.poseId);
      } else if(p.kind == ParamKind::Ctrl) {
        markCtrl(p.ctrlIdx);
      }
    }
    margResiduals.emplace_back(std::move(desc));
    return true;
  };
  auto hasDropCtrlVec = [&](const std::vector<int>& idxs) -> bool {
    for(const int idx : idxs) {
      if(!inKeepRange(idx)) {
        return true;
      }
    }
    return false;
  };

  // Collect all residuals that touch out-of-range CPs (drop set candidate).
  // These are linearized jointly and Schur-condensed in one common system.
  for(const auto& stKV : states_) {
    const StateId sid = stKV.first;
    const auto& st = stKV.second;

    for(const auto& kv : st.groundNormalSplineMeasLinks) {
      const auto& link = kv.second;
      const std::vector<int> cpIdxs = {link.ctrl0, link.ctrl1, link.ctrl2, link.ctrl3};
      if(!hasDropCtrlVec(cpIdxs)) {
        continue;
      }
      MargResidualDesc d;
      d.residualId = link.residualBlockId;
      d.cost = link.errorTerm;
      d.params.push_back(ParamSpec{ParamKind::Pose, sid, -1, st.pose->parameters(), 7});
      for(const int idx : cpIdxs) {
        auto cpIt = groundNormalCtrlPts_.find(idx);
        if(cpIt == groundNormalCtrlPts_.end()) {
          d.params.clear();
          break;
        }
        d.params.push_back(ParamSpec{ParamKind::Ctrl, StateId(), idx, cpIt->second->parameters(), 3});
      }
      if(!d.params.empty()) {
        registerMargResidual(std::move(d));
      }
    }

  }
  // Wheel links are stored symmetrically in both endpoint states; residual-ID dedup handles it.
  for(const auto& stKV : states_) {
    const auto& st = stKV.second;
    for(const auto& kv : st.wheelManifoldLinks) {
      const auto& link = kv.second;
      if(link.factorModel != WheelFactorModel::NormalLift) {
        continue; // planar baselines reference no control points
      }
      std::vector<int> cpIdxs;
      if(!link.ctrlIndices.empty()) {
        cpIdxs = link.ctrlIndices;
      } else {
        cpIdxs = {link.ci0, link.ci1, link.ci2, link.ci3,
                  link.cj0, link.cj1, link.cj2, link.cj3};
      }
      if(!hasDropCtrlVec(cpIdxs)) {
        continue;
      }
      if(!states_.count(link.state0) || !states_.count(link.state1)) {
        continue;
      }
      MargResidualDesc d;
      d.residualId = link.residualBlockId;
      d.cost = link.errorTerm;
      d.params.push_back(ParamSpec{ParamKind::Pose, link.state0, -1, states_.at(link.state0).pose->parameters(), 7});
      d.params.push_back(ParamSpec{ParamKind::Pose, link.state1, -1, states_.at(link.state1).pose->parameters(), 7});
      for(const int idx : cpIdxs) {
        auto cpIt = groundNormalCtrlPts_.find(idx);
        if(cpIt == groundNormalCtrlPts_.end()) {
          d.params.clear();
          break;
        }
        d.params.push_back(ParamSpec{ParamKind::Ctrl, StateId(), idx, cpIt->second->parameters(), 3});
      }
      if(!d.params.empty()) {
        registerMargResidual(std::move(d));
      }
    }
  }
  
  for(const auto& kv : groundNormalPathSlopeSmooth_) {
    const int i0 = std::get<0>(kv.first);
    const int i1 = std::get<1>(kv.first);
    const int i2 = std::get<2>(kv.first);
    const std::vector<int> cpIdxs = {i0, i1, i2};
    if(!hasDropCtrlVec(cpIdxs)) {
      continue;
    }
    MargResidualDesc d;
    d.residualId = kv.second.residualBlockId;
    d.cost = kv.second.errorTerm;
    for(const int idx : cpIdxs) {
      auto cpIt = groundNormalCtrlPts_.find(idx);
      if(cpIt == groundNormalCtrlPts_.end()) {
        d.params.clear();
        break;
      }
      d.params.push_back(ParamSpec{ParamKind::Ctrl, StateId(), idx, cpIt->second->parameters(), 3});
    }
    if(!d.params.empty()) {
      registerMargResidual(std::move(d));
    }
  }

  // Absolute anchors affect the eliminated CP block and therefore the Schur
  // prior on retained boundary CPs through smoothness/measurement coupling.
  
  // Include path_slope c_m=0 priors so the unused third CP entry is not a
  // null direction in the Schur complement.
  for(const auto& kv : groundNormalPathSlopeCZero_) {
    const int idx = kv.first;
    if(inKeepRange(idx)) {
      continue;
    }
    auto cpIt = groundNormalCtrlPts_.find(idx);
    if(cpIt == groundNormalCtrlPts_.end()) {
      continue;
    }
    MargResidualDesc d;
    d.residualId = kv.second.residualBlockId;
    d.cost = kv.second.errorTerm;
    d.params.push_back(ParamSpec{ParamKind::Ctrl, StateId(), idx, cpIt->second->parameters(), 3});
    registerMargResidual(std::move(d));
  }
  // Include path_slope [a,b] magnitude priors so slope magnitude remains bounded
  // through Schur marginalization.
  for(const auto& kv : groundNormalPathSlopeMagnitude_) {
    const int idx = kv.first;
    if(inKeepRange(idx)) {
      continue;
    }
    auto cpIt = groundNormalCtrlPts_.find(idx);
    if(cpIt == groundNormalCtrlPts_.end()) {
      continue;
    }
    MargResidualDesc d;
    d.residualId = kv.second.residualBlockId;
    d.cost = kv.second.errorTerm;
    d.params.push_back(ParamSpec{ParamKind::Ctrl, StateId(), idx, cpIt->second->parameters(), 3});
    registerMargResidual(std::move(d));
  }
  // Include previously-created FEJ priors as part of the new Schur system.
  // This enables prior folding (single-prior maintenance), including pose-only priors.
  // Visit them in creation order: the map key is a pointer and its order would
  // otherwise depend on heap addresses.
  std::vector<const GroundNormalLinearizedMarginalPriorLink*> orderedPriors;
  orderedPriors.reserve(groundNormalLinearizedMarginalPriors_.size());
  for(const auto& kv : groundNormalLinearizedMarginalPriors_) {
    orderedPriors.push_back(&kv.second);
  }
  std::sort(orderedPriors.begin(), orderedPriors.end(),
            [](const GroundNormalLinearizedMarginalPriorLink* a,
               const GroundNormalLinearizedMarginalPriorLink* b) { return a->seq < b->seq; });
  for(const GroundNormalLinearizedMarginalPriorLink* linkPtr : orderedPriors) {
    const auto& link = *linkPtr;
    MargResidualDesc d;
    d.residualId = link.residualBlockId;
    d.cost = link.errorTerm;
    bool ok = true;
    for(const StateId sid : link.poseStates) {
      auto stIt = states_.find(sid);
      if(stIt == states_.end()) {
        ok = false;
        break;
      }
      d.params.push_back(ParamSpec{ParamKind::Pose, sid, -1, stIt->second.pose->parameters(), 7});
    }
    if(!ok) {
      continue;
    }
    for(const int idx : link.ctrlIndices) {
      auto cpIt = groundNormalCtrlPts_.find(idx);
      if(cpIt == groundNormalCtrlPts_.end()) {
        ok = false;
        break;
      }
      d.params.push_back(ParamSpec{ParamKind::Ctrl, StateId(), idx, cpIt->second->parameters(), 3});
    }
    if(ok) {
      registerMargResidual(std::move(d));
      oldMargPriorIdsForFolding.push_back(link.residualBlockId);
    }
  }


  // Build and add one common Schur prior from all selected residuals.
  bool createdNewPrior = false;
  if(!dropCtrlSet.empty()
     && !margResiduals.empty()) {
    std::map<StateId, int> keepPoseOffset; // variable poses only
    std::map<int, int> keepCtrlOffset;     // variable normal/slope CPs only
    std::map<int, int> dropCtrlOffset;     // variable normal/slope CPs only
    std::map<int, int> keepCtrlTangentSize;
    std::map<int, int> dropCtrlTangentSize;

    int nKeep = 0;
    for(const StateId sid : keepPoseSet) {
      if(!states_.count(sid)) {
        continue;
      }
      const double* p = states_.at(sid).pose->parameters();
      if(problem_->IsParameterBlockConstant(p)) {
        continue;
      }
      keepPoseOffset[sid] = nKeep;
      nKeep += 6;
    }
    for(const int idx : keepCtrlSet) {
      if(!groundNormalCtrlPts_.count(idx)) {
        continue;
      }
      const double* p = groundNormalCtrlPts_.at(idx)->parameters();
      if(problem_->IsParameterBlockConstant(p)) {
        continue;
      }
      keepCtrlOffset[idx] = nKeep;
      const int tangentSize = problem_->ParameterBlockTangentSize(p);
      keepCtrlTangentSize[idx] = tangentSize;
      nKeep += tangentSize;
    }
    int nDrop = 0;
    for(const int idx : dropCtrlSet) {
      if(!groundNormalCtrlPts_.count(idx)) {
        continue;
      }
      const double* p = groundNormalCtrlPts_.at(idx)->parameters();
      if(problem_->IsParameterBlockConstant(p)) {
        continue;
      }
      dropCtrlOffset[idx] = nDrop;
      const int tangentSize = problem_->ParameterBlockTangentSize(p);
      dropCtrlTangentSize[idx] = tangentSize;
      nDrop += tangentSize;
    }

    if(nKeep > 0) {
      Eigen::MatrixXd Hrr = Eigen::MatrixXd::Zero(nKeep, nKeep);
      Eigen::VectorXd br = Eigen::VectorXd::Zero(nKeep);
      Eigen::MatrixXd Hrm = Eigen::MatrixXd::Zero(nKeep, nDrop);
      Eigen::MatrixXd Hmm = Eigen::MatrixXd::Zero(nDrop, nDrop);
      Eigen::VectorXd bm = Eigen::VectorXd::Zero(nDrop);

      int usedResiduals = 0;
      for(const auto& desc : margResiduals) {
        if(!desc.cost) {
          continue;
        }
        const int m = desc.cost->num_residuals();
        if(m <= 0 || desc.params.empty()) {
          continue;
        }

        std::vector<double*> problemParams;
        problem_->GetParameterBlocksForResidualBlock(desc.residualId, &problemParams);
        if(problemParams.size() != desc.params.size()) {
          continue;
        }
        bool parameterOrderMatches = true;
        for(size_t i = 0; i < desc.params.size(); ++i) {
          if(problemParams[i] != desc.params[i].ptr) {
            parameterOrderMatches = false;
            break;
          }
        }
        if(!parameterOrderMatches) {
          continue;
        }

        std::vector<Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>> jacLocal(
            desc.params.size());
        std::vector<double*> jacPtrs(desc.params.size(), nullptr);
        for(size_t i = 0; i < desc.params.size(); ++i) {
          if(problem_->IsParameterBlockConstant(desc.params[i].ptr)) {
            jacPtrs[i] = nullptr;
            continue;
          }
          const int tangentSize = problem_->ParameterBlockTangentSize(desc.params[i].ptr);
          if(tangentSize <= 0) {
            parameterOrderMatches = false;
            break;
          }
          jacLocal[i] = Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>::Zero(
              m, tangentSize);
          jacPtrs[i] = jacLocal[i].data();
        }
        if(!parameterOrderMatches) {
          continue;
        }
        Eigen::VectorXd residual = Eigen::VectorXd::Zero(m);
        double robustCost = 0.0;
        if(!problem_->EvaluateResidualBlock(
               desc.residualId, true, &robustCost, residual.data(), jacPtrs.data())) {
          continue;
        }

        Eigen::MatrixXd Jkeep = Eigen::MatrixXd::Zero(m, nKeep);
        Eigen::MatrixXd Jdrop = Eigen::MatrixXd::Zero(m, nDrop);
        for(size_t i = 0; i < desc.params.size(); ++i) {
          const ParamSpec& p = desc.params[i];
          if(p.kind == ParamKind::Pose) {
            auto itPose = keepPoseOffset.find(p.poseId);
            if(itPose == keepPoseOffset.end() || jacLocal[i].cols() != 6) {
              continue;
            }
            Jkeep.block(0, itPose->second, m, 6) += jacLocal[i];
          } else if(p.kind == ParamKind::Ctrl) {
            auto itDrop = dropCtrlOffset.find(p.ctrlIdx);
            if(itDrop != dropCtrlOffset.end()) {
              const int tangentSize = dropCtrlTangentSize.at(p.ctrlIdx);
              if(jacLocal[i].cols() == tangentSize) {
                Jdrop.block(0, itDrop->second, m, tangentSize) += jacLocal[i];
              }
              continue;
            }
            auto itKeep = keepCtrlOffset.find(p.ctrlIdx);
            if(itKeep != keepCtrlOffset.end()) {
              const int tangentSize = keepCtrlTangentSize.at(p.ctrlIdx);
              if(jacLocal[i].cols() == tangentSize) {
                Jkeep.block(0, itKeep->second, m, tangentSize) += jacLocal[i];
              }
            }
          }
        }

        Hrr.noalias() += Jkeep.transpose() * Jkeep;
        br.noalias() -= Jkeep.transpose() * residual;
        if(nDrop > 0) {
          Hmm.noalias() += Jdrop.transpose() * Jdrop;
          bm.noalias() -= Jdrop.transpose() * residual;
          Hrm.noalias() += Jkeep.transpose() * Jdrop;
        }
        ++usedResiduals;
      }

      if(usedResiduals > 0) {
        Eigen::MatrixXd Hc = Hrr;
        Eigen::VectorXd bc = br;
        bool schurOk = true;
        if(nDrop > 0) {
          Eigen::MatrixXd X;
          Eigen::VectorXd y;
          schurOk = pseudoInverseSolveMat(Hmm, Hrm.transpose(), X)
                 && pseudoInverseSolveVec(Hmm, bm, y);
          if(schurOk) {
            Hc = Hrr - Hrm * X;
            bc = br - Hrm * y;
          }
        }
        Hc = 0.5 * (Hc + Hc.transpose());
        if(!schurOk || Hc.rows() == 0 || !Hc.allFinite() || !bc.allFinite()) {
          return false;
        }
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Hc);
        if(es.info() != Eigen::Success || es.eigenvalues().size() == 0 ||
           !es.eigenvalues().allFinite()) {
          return false;
        }

        Eigen::MatrixXd R = Eigen::MatrixXd::Zero(nKeep, nKeep);
        Eigen::VectorXd d = Eigen::VectorXd::Zero(nKeep);
        const Eigen::VectorXd eigenvalues = es.eigenvalues();
        const Eigen::MatrixXd eigenvectors = es.eigenvectors();
        const double maxEig = std::max(0.0, eigenvalues.maxCoeff());
        const double rankThreshold = std::max(1.0e-12, 1.0e-8 * maxEig);
        const Eigen::VectorXd projectedB = eigenvectors.transpose() * bc;
        int priorRank = 0;
        for(int i = 0; i < eigenvalues.size(); ++i) {
          const double lambda = eigenvalues(i);
          if(!(std::isfinite(lambda) && lambda > rankThreshold)) {
            continue;
          }
          const double sqrtLambda = std::sqrt(lambda);
          R.row(i) = sqrtLambda * eigenvectors.col(i).transpose();
          d(i) = projectedB(i) / sqrtLambda;
          ++priorRank;
        }
        const bool haveRankPrior =
            priorRank > 0 && R.allFinite() && d.allFinite();

        if(haveRankPrior) {

          std::vector<int> blockSizes;
          std::vector<int> blockTypes;
          std::vector<Eigen::Vector3d> poseRRefs;
          std::vector<Eigen::Quaterniond> poseQRefs;
          std::vector<Eigen::Vector3d> ctrlRefs;
          std::vector<double*> priorParamBlocks;
          std::vector<StateId> priorPoseStates;
          std::vector<int> priorCtrlIdxs;
          blockSizes.reserve(keepPoseOffset.size() + keepCtrlOffset.size());
          blockTypes.reserve(keepPoseOffset.size() + keepCtrlOffset.size());
          priorParamBlocks.reserve(keepPoseOffset.size() + keepCtrlOffset.size());

          for(const auto& kv : keepPoseOffset) {
            const StateId sid = kv.first;
            if(!states_.count(sid)) {
              continue;
            }
            const auto T_WS_ref = states_.at(sid).pose->estimate();
            blockSizes.push_back(7);
            blockTypes.push_back(okvis::ceres::GroundNormalLinearizedMarginalPriorFunctor::kPoseBlock);
            poseRRefs.push_back(T_WS_ref.r());
            poseQRefs.push_back(T_WS_ref.q());
            priorParamBlocks.push_back(states_.at(sid).pose->parameters());
            priorPoseStates.push_back(sid);
          }
          for(const auto& kv : keepCtrlOffset) {
            const int idx = kv.first;
            if(!groundNormalCtrlPts_.count(idx)) {
              continue;
            }
            blockSizes.push_back(3);
            blockTypes.push_back(
                groundNormalPathSlopeCtrlPts_.count(idx)
                    ? okvis::ceres::GroundNormalLinearizedMarginalPriorFunctor::kPathSlopeCtrlBlock
                    : okvis::ceres::GroundNormalLinearizedMarginalPriorFunctor::kCtrlBlock);
            ctrlRefs.push_back(groundNormalCtrlPts_.at(idx)->estimate());
            priorParamBlocks.push_back(groundNormalCtrlPts_.at(idx)->parameters());
            priorCtrlIdxs.push_back(idx);
          }

          if(!priorParamBlocks.empty()) {
            const auto cost = std::shared_ptr<::ceres::CostFunction>(
                okvis::ceres::GroundNormalLinearizedMarginalPriorFunctor::Create(
                    blockSizes, blockTypes,
                    poseRRefs, poseQRefs, ctrlRefs,
                    R, d));
            if(cost) {
              const ::ceres::ResidualBlockId rb = problem_->AddResidualBlock(
                  cost.get(), nullptr, priorParamBlocks);
              GroundNormalLinearizedMarginalPriorLink priorLink;
              priorLink.errorTerm = cost;
              priorLink.residualBlockId = rb;
              priorLink.poseStates = priorPoseStates;
              priorLink.ctrlIndices = priorCtrlIdxs;
              priorLink.seq = ++groundNormalLinearizedMarginalPriorSeq_;
              groundNormalLinearizedMarginalPriors_[rb] = priorLink;
              for(const StateId sid : priorPoseStates) {
                if(states_.count(sid)) {
                  states_.at(sid).groundNormalLinearizedMarginalPriorIds.insert(rb);
                }
              }
              createdNewPrior = true;
            }
          }
          if(!createdNewPrior) {
            return false;
          }
        }
      } else {
        return false;
      }
    }
  }

  // Prior folding: keep a bounded number of marginalization priors by removing the old ones
  // that were already included in the new Schur system.
  if(createdNewPrior) {
    for(const ::ceres::ResidualBlockId rb : oldMargPriorIdsForFolding) {
      auto itPrior = groundNormalLinearizedMarginalPriors_.find(rb);
      if(itPrior == groundNormalLinearizedMarginalPriors_.end()) {
        continue;
      }
      safeRemoveResidual(rb);
      for(const StateId sid : itPrior->second.poseStates) {
        if(states_.count(sid)) {
          states_.at(sid).groundNormalLinearizedMarginalPriorIds.erase(rb);
        }
      }
      groundNormalLinearizedMarginalPriors_.erase(itPrior);
    }
  }

  // 1) Remove spline look-ahead measurement links that touch out-of-range control points.
  for(auto& stKV : states_) {
    auto& measLinks = stKV.second.groundNormalSplineMeasLinks;
    for(auto it = measLinks.begin(); it != measLinks.end();) {
      const GroundNormalSplineMeasLink& link = it->second;
      const bool keep = inKeepRange(link.ctrl0) && inKeepRange(link.ctrl1)
                     && inKeepRange(link.ctrl2) && inKeepRange(link.ctrl3);
      if(keep) {
        ++it;
        continue;
      }
      safeRemoveResidual(link.residualBlockId);
      it = measLinks.erase(it);
    }
  }

  // 2) Remove wheel-manifold links that touch out-of-range control points.
  std::set<std::pair<uint64_t, uint64_t>> removedPairs;
  for(auto& stKV : states_) {
    const StateId stateId = stKV.first;
    auto& links = stKV.second.wheelManifoldLinks;
    for(auto it = links.begin(); it != links.end();) {
      const StateId otherId = it->first;
      const auto key = (stateId.value() <= otherId.value())
                     ? std::make_pair(stateId.value(), otherId.value())
                     : std::make_pair(otherId.value(), stateId.value());
      if(removedPairs.count(key)) {
        it = links.erase(it);
        continue;
      }

      const WheelManifoldLink link = it->second; // copy for safe erase
      if(link.factorModel != WheelFactorModel::NormalLift) {
        ++it; // planar baselines reference no control points
        continue;
      }
      bool keep = true;
      if(!link.ctrlIndices.empty()) {
        for(const int idx : link.ctrlIndices) {
          if(!inKeepRange(idx)) {
            keep = false;
            break;
          }
        }
      } else {
        const int idxs[8] = {
            link.ci0, link.ci1, link.ci2, link.ci3,
            link.cj0, link.cj1, link.cj2, link.cj3};
        for(const int idx : idxs) {
          if(!inKeepRange(idx)) {
            keep = false;
            break;
          }
        }
      }
      if(keep) {
        ++it;
        continue;
      }
      safeRemoveResidual(link.residualBlockId);
      auto otherStateIt = states_.find(otherId);
      if(otherStateIt != states_.end()) {
        otherStateIt->second.wheelManifoldLinks.erase(stateId);
      }
      it = links.erase(it);
      removedPairs.insert(key);
    }
  }

  // 3b) Remove path_slope [a,b] smoothness priors outside keep range.
  for(auto it = groundNormalPathSlopeSmooth_.begin(); it != groundNormalPathSlopeSmooth_.end();) {
    const int i0 = std::get<0>(it->first);
    const int i1 = std::get<1>(it->first);
    const int i2 = std::get<2>(it->first);
    const bool keep = inKeepRange(i0) && inKeepRange(i1) && inKeepRange(i2);
    if(keep) {
      ++it;
      continue;
    }
    safeRemoveResidual(it->second.residualBlockId);
    it = groundNormalPathSlopeSmooth_.erase(it);
  }

  // 5b) Remove path_slope c_m=0 priors outside keep range.
  for(auto it = groundNormalPathSlopeCZero_.begin(); it != groundNormalPathSlopeCZero_.end();) {
    const bool keep = inKeepRange(it->first);
    if(keep) {
      ++it;
      continue;
    }
    safeRemoveResidual(it->second.residualBlockId);
    it = groundNormalPathSlopeCZero_.erase(it);
  }

  // 5c) Remove path_slope [a,b] magnitude priors outside keep range.
  for(auto it = groundNormalPathSlopeMagnitude_.begin(); it != groundNormalPathSlopeMagnitude_.end();) {
    const bool keep = inKeepRange(it->first);
    if(keep) {
      ++it;
      continue;
    }
    safeRemoveResidual(it->second.residualBlockId);
    it = groundNormalPathSlopeMagnitude_.erase(it);
  }

  // 5g) Remove per-control-point absolute anchors outside keep range.
  // The map is idempotence bookkeeping; leaving a stale entry would prevent
  // a re-created CP with the same spline index from receiving its anchor.

  // 6) Remove FEJ marginal priors that touch out-of-range control points.
  for(auto it = groundNormalLinearizedMarginalPriors_.begin();
      it != groundNormalLinearizedMarginalPriors_.end();) {
    bool keep = true;
    for(const int idx : it->second.ctrlIndices) {
      if(!inKeepRange(idx)) {
        keep = false;
        break;
      }
    }
    if(keep) {
      ++it;
      continue;
    }
    const ::ceres::ResidualBlockId rb = it->second.residualBlockId;
    safeRemoveResidual(rb);
    for(const StateId sid : it->second.poseStates) {
      if(states_.count(sid)) {
        states_.at(sid).groundNormalLinearizedMarginalPriorIds.erase(rb);
      }
    }
    it = groundNormalLinearizedMarginalPriors_.erase(it);
  }

  // 7) Remove out-of-range control-point parameter blocks.
  for(auto it = groundNormalCtrlPts_.begin(); it != groundNormalCtrlPts_.end();) {
    const bool keep = inKeepRange(it->first);
    if(keep) {
      ++it;
      continue;
    }
    groundNormalPathSlopeCtrlPts_.erase(it->first);
    if(problem_->HasParameterBlock(it->second->parameters())) {
      problem_->RemoveParameterBlock(it->second->parameters());
    }
    it = groundNormalCtrlPts_.erase(it);
  }

  return true;
}

void ViGraph::freezeGpsExtrinsics(){
    problem_->SetParameterBlockConstant(states_.begin()->second.T_GW->parameters());
    gpsFixed_ = true;
    LOG(INFO) << "[GPS] Freezing GPS Extrinsics!";
}

void ViGraph::unfreezeGpsExtrinsics(){
    problem_->SetParameterBlockVariable(states_.begin()->second.T_GW->parameters());
    gpsFixed_ = false;
    LOG(INFO) << "[GPS] Unfreezing GPS Extrinsics!";
}

bool ViGraph::setGpsExtrinsics(const kinematics::TransformationCacheless & T_GW){
    states_.begin()->second.T_GW->setEstimate(T_GW);
    return true;
}

bool ViGraph::needsGpsReInit(){
    if(gpsStates_.empty())
        return false;

    StateId lastGpsStateId;
    lastGpsStateId = *(gpsStates_.rbegin());

    if(gpsStatus_ == gpsStatus::Initialised && states_.at(lastGpsStateId).pose->fixed()){
        needsPositionAlignment_ = true;
        gpsDropoutId_ = lastGpsStateId;
        return true;
      }
    if(gpsStatus_ == gpsStatus::ReInitialising  && states_.lower_bound(positionAlignedId_)->second.pose->fixed()){
        needsPositionAlignment_ = true;
        return true;
      }

    return false;
}

void ViGraph::reInitGpsExtrinsics(){

    gpsStatus_ = gpsStatus::ReInitialising;
    needsPositionAlignment_ = true;
}

bool ViGraph::needsFullGpsAlignment(StateId& gpsLossId, StateId& gpsAlignId, okvis::kinematics::Transformation& T_GW_new){
    if(needsFullAlignment_){
      gpsLossId = gpsDropoutId_;
      gpsAlignId = *gpsReInitStates_.rbegin();
      T_GW_new = T_GW_init_;

      return true;
    }
    else{
      return false;
    }
}

bool ViGraph::needsPosGpsAlignment(StateId& gpsLossId, StateId& gpsAlignId, Eigen::Vector3d& posError){

    // For low-grade GPS sensors where robust gps initialization is needed, we should not do a Position-Only Alignment
    if(gpsParametersVec_.back().robustGpsInit){
        return false;
    }

    if(needsPositionAlignment_){

        gpsLossId = gpsDropoutId_;

        // obtain last measurement
        GpsMeasurement lastMeasurement = gpsInitMap_.rbegin()->second;
        if(gpsParametersVec_.back().type == "geodetic" || gpsParametersVec_.back().type == "geodetic-leica") {
          // This measurement is potentially not yet transformed into Cartesian Frame
          double x,y,z;
          globCartesianFrame_.Forward(lastMeasurement.measurement.latitude, lastMeasurement.measurement.longitdue, lastMeasurement.measurement.height,
                                      x, y, z);
          lastMeasurement.measurement.setPosition(x, y, z);
        }
        auto rIter = states_.rbegin();

        while((lastMeasurement.timeStamp < rIter->second.timestamp) && (rIter != states_.rend()))
          ++rIter;

        if(rIter == states_.rend())
          return false;

        okvis::ceres::GpsErrorAsynchronous test(lastMeasurement.measurement.position, lastMeasurement.measurement.covariances.inverse(),
                                                gpsInitImuQueue_, imuParametersVec_.back(), rIter->second.timestamp, lastMeasurement.timeStamp,
                                                gpsParametersVec_.back());
        double* parameters[3];
        parameters[0]=states_.at(rIter->first).pose->parameters();
        parameters[1]=states_.at(rIter->first).speedAndBias->parameters();
        parameters[2]=states_.begin()->second.T_GW->parameters();
        Eigen::Matrix<double,3,1> residuals;
        okvis::kinematics::Transformation T_GW_original = states_.begin()->second.T_GW->estimate();

        test.EvaluateWithMinimalJacobians(parameters, residuals.data(),NULL,NULL);
        Eigen::Vector3d posError_G = test.error();
        /*std::cout << "corresponding uncertainties are: \n" << lastMeasurement.measurement.covariances.diagonal().transpose() << std::endl;
        if(posError_G(0) < std::sqrt(lastMeasurement.measurement.covariances(0,0)) ||
          posError_G(1) < std::sqrt(lastMeasurement.measurement.covariances(1,1)) ||
          posError_G(2) < std::sqrt(lastMeasurement.measurement.covariances(2,2))){
          std::cout << "position alignment not applied. uncertainty too large" << std::endl;
          return false;
        }*/
        //Eigen::Vector3d posError_G(residuals[0], residuals[1], residuals[2]);
        posError = T_GW_original.inverse().C() * posError_G;

        gpsAlignId = rIter->first;
        positionAlignedId_ = rIter->first;

        return true;

      }
    else{
        return false;
      }
}

bool ViGraph::needsInitialGpsAlignment(){
  return needsInitialAlignment_;
}

void ViGraph::resetFullGpsAlignment(){

    gpsReInitialised_ = false;
    needsFullAlignment_ = false;
    needsPositionAlignment_ = false; // for the unlikely case that position and full alignment become available at the same time
    gpsStatus_ = gpsStatus::Initialised;

    gpsInitMap_.clear();
    gpsInitImuQueue_.clear();
    gpsReInitStates_.clear();
}

void ViGraph::resetPosGpsAlignment(){
    needsPositionAlignment_=false;
}

bool ViGraph::addGpsMeasurement(StateId poseId, GpsMeasurement &gpsMeas, const ImuMeasurementDeque &imuMeasurements){

    OKVIS_ASSERT_TRUE(Exception, states_.count(poseId), "stateId " << poseId.value() << " not found")
    OKVIS_ASSERT_TRUE(Exception, (gpsMeas.timeStamp >= states_.at(poseId).timestamp), "GPS measurement too old to add to state" )
    if(!(imuMeasurements.front().timeStamp <= states_.at(poseId).timestamp)){
      LOG(WARNING) << "IMU Measurements for adding GPS error are not old enough" << std::endl;
      return false;
    }
    //OKVIS_ASSERT_TRUE(Exception, (imuMeasurements.front().timeStamp <= states_.at(poseId).timestamp), "IMU Measurements for adding GPS error are not old enough");
    OKVIS_ASSERT_TRUE(Exception, (imuMeasurements.back().timeStamp >= gpsMeas.timeStamp), "IMU measurements do not cover GPS measurement");

    gpsStates_.insert(poseId); // Save states that carry gps measurements
    State & state = states_.at(poseId); // Obtain reference to state
    GpsFactor newGpsFactor; // Create new GPS error term

    // If raw geodetic measurements are fed, convert measurements
    if(gpsParametersVec_.back().type == "geodetic" || gpsParametersVec_.back().type == "geodetic-leica"){
      double x,y,z;
      globCartesianFrame_.Forward(gpsMeas.measurement.latitude, gpsMeas.measurement.longitdue, gpsMeas.measurement.height,
                                  x, y, z);
      gpsMeas.measurement.setPosition(x, y, z);
    }

    newGpsFactor.errorTerm.reset(new ceres::GpsErrorAsynchronous(gpsMeas.measurement.position, gpsMeas.measurement.covariances.inverse(),
                                     imuMeasurements, imuParametersVec_.back(),state.timestamp, gpsMeas.timeStamp, gpsParametersVec_.back()));
    if(gpsStatus_ == gpsStatus::Initialising || gpsStatus_ == gpsStatus::Initialised || gpsStatus_ == gpsStatus::ReInitialising) {
      newGpsFactor.residualBlockId = problem_->AddResidualBlock(newGpsFactor.errorTerm.get(), cauchyGpsLossFunctionPtr_.get(),
                                                                   state.pose->parameters(),state.speedAndBias->parameters(), state.T_GW->parameters());
    }
    state.GpsFactors.push_back(newGpsFactor);

    return true;

}

void ViGraph::gpsMeasurements(StateId stateId, AlignedVector<Eigen::Vector3d>& gpsMeasurements){
  for(auto iter = states_.at(stateId).GpsFactors.begin(); iter != states_.at(stateId).GpsFactors.end(); ++iter){
    gpsMeasurements.push_back(iter->errorTerm->measurement());
  }
}

bool ViGraph::checkForGpsInit(okvis::kinematics::Transformation& T_GW, std::set<StateId> consideredStates, double* yaw_error) {

  if(consideredStates.size() < 2)
    return false;

  std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d> > gpsPoints;
  std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> worldPoints;
  std::vector<Eigen::Matrix<double,3,3>, Eigen::aligned_allocator<Eigen::Matrix<double,3,3>> > covariances;

  // Get all measurements so far as well as corresponding propagated poses
  // Iterate over all occuring states with gps measurements
  auto gpsStateIter = consideredStates.begin();
  if(consideredStates.size() > 100 && gpsParametersVec_.back().robustGpsInit){
    gpsStateIter = std::prev(consideredStates.end(), 100);
  }

  for(; gpsStateIter!= consideredStates.end(); gpsStateIter++){
    auto gpsState = *gpsStateIter;
    //Iterate measurements per state
    okvis::kinematics::Transformation T_WS_state = states_.at(gpsState).pose->estimate();
    okvis::SpeedAndBias sb_state = states_.at(gpsState).speedAndBias->estimate();

    for(auto iter = states_.at(gpsState).GpsFactors.begin(); iter != states_.at(gpsState).GpsFactors.end(); ++iter){
      gpsPoints.push_back(iter->errorTerm->measurement());
      okvis::kinematics::Transformation T_WS_prop;
      iter->errorTerm->applyPreInt(T_WS_state,sb_state,T_WS_prop);
      worldPoints.push_back(T_WS_prop.r() + T_WS_prop.C() * gpsParametersVec_.back().r_SA);
      covariances.push_back(iter->errorTerm->covariance());
    }
  }

  // compute centroids (A <-> world, B <-> gps)
  Eigen::Vector3d centroidGps, centroidWorld;
  Eigen::MatrixXd gpsPtMatrix(3, gpsPoints.size());
  Eigen::MatrixXd worldPtMatrix(3, worldPoints.size());
  centroidGps.setZero();
  centroidWorld.setZero();
  gpsPtMatrix.setZero();
  worldPtMatrix.setZero();

  for(size_t i = 0; i < gpsPoints.size() ; ++i){
    gpsPtMatrix.col(i) = gpsPoints.at(i);
    worldPtMatrix.col(i) = worldPoints.at(i);

    centroidGps += gpsPoints.at(i);
    centroidWorld += worldPoints.at(i);

  }
  centroidGps /= gpsPoints.size();
  centroidWorld /= worldPoints.size();

  // build H matrix
  gpsPtMatrix.colwise() -= centroidGps;
  worldPtMatrix.colwise() -= centroidWorld;

  if(gpsParametersVec_.back().robustGpsInit){
    // RANSAC for robust initialization
    RigidResult ransac_init_result = estimateRigidRansac(gpsPoints, worldPoints, 20, 20, 4.0, 0.7);
    if(ransac_init_result.inlier_ratio < 0.25){
      DLOG(WARNING) << "Rejecting due to ransac_init_result.inlier_ratio < 0.25:  " << ransac_init_result.inlier_ratio << " / " << ransac_init_result.inliers.size()<< " / " << ransac_init_result.t.transpose()<< " / " << gpsPoints.size();
      return false;
    }
    Eigen::Matrix4d T_align;
    T_align.setIdentity();
    T_align.topLeftCorner<3,3>() = ransac_init_result.R;
    T_align.topRightCorner<3,1>() = ransac_init_result.t;
    T_GW.set(T_align);
  }
  else {
    T_GW = umeyamaTransform(gpsPoints, worldPoints);
  }

  // compute yaw uncertainty
  Eigen::Matrix<double,4,4> Hess;
  Hess.setZero();
  // Get all measurements so far as well as corresponding propagated poses
  Eigen::Matrix<double,3,4> Ei;
  Eigen::Matrix<double,4,4> tmp2;
  for(size_t i = 0; i < worldPoints.size(); ++i){

    Eigen::Vector3d pt = worldPoints.at(i);
    Ei.setZero();
    Ei.topLeftCorner<3,3>() = -Eigen::Matrix3d::Identity();
    Eigen::Matrix<double,3,3> tmp = okvis::kinematics::crossMx(T_GW.C()*pt);
    Ei.topRightCorner<3,1>() = tmp.col(2);
    tmp2 = Ei.transpose() * covariances.at(i).inverse() * Ei;
    Hess = Hess + tmp2;
  }

  // invert hessian
  Eigen::Matrix<double,4,4> P = Hess.inverse();
  double yawUncertainty = std::sqrt(P(3,3)) / M_PI * 180.0;
  if(yaw_error) {
    *yaw_error = yawUncertainty;
  }

  if(yawUncertainty < gpsParametersVec_.back().yawErrorThreshold){

    if(gpsParametersVec_.back().robustGpsInit){
      // Do a non-linear refinement in ceres to handle 
      kinematics::Transformation T_GW_refined;
      Align4DoF_Ceres(gpsPoints, worldPoints, T_GW, T_GW_refined);
      DLOG(WARNING) << "Nonlinear refinement of T_GW - starting from :\n " << T_GW.T3x4() << std::endl << " ... ending up at \n" << T_GW_refined.T3x4();
      T_GW = T_GW_refined; 
    }
    return true;
  }
  else{
    DLOG(WARNING) << "[GPS] Rejecting Initialization due to yaw error: " << yawUncertainty;
    return false;
  }
}

int ViGraph::checkValidGpsMeasurements(GpsMeasurementDeque& inputGpsMeasurementDeque, GpsMeasurementDeque& gpsMeasurementDeque){
  
  gpsMeasurementDeque.clear();
  
  // Make sure that IMU measurements span larger time interval
  if(inputGpsMeasurementDeque.size() == 0){
    return 0;
  }

  // Iterator to traverse states backwards
  auto rIterStates = states_.rbegin();

  int countValidMeasurements = 0;
  bool needsReInit = false;
  StateId sid;
  StateId lastGpsStateId;
  if(gpsStatus_ == gpsStatus::Initialised){
    lastGpsStateId = *(gpsStates_.rbegin());
    needsReInit = states_.at(lastGpsStateId).pose->fixed();
  }
  else if (gpsStatus_ == gpsStatus::ReInitialising){
    lastGpsStateId = gpsDropoutId_;
  }
  
  // Reverse iterate measurements
  for(auto rIterMeas = inputGpsMeasurementDeque.rbegin(); rIterMeas != inputGpsMeasurementDeque.rend() ; rIterMeas++){
      // Reverse iterate States to find corresponding state / measurement pairs
      while(rIterStates->second.timestamp > rIterMeas->timeStamp && rIterStates != states_.rend()){
          rIterStates++;
      }

      // If state iterator comes to begin, measurement cannot be added
      if(rIterStates == states_.rend()){
          break;
      }

      // State ID determined where GPS measurement has to be added
      sid = rIterStates->first;

      // Check For Outliers
      
      // When Initializing: Reject measurements that are in general inaccurate
      if (gpsStatus_ == gpsStatus::Off || gpsStatus_ == gpsStatus::Idle || gpsStatus_ == gpsStatus::Initialising){
        if (rIterMeas->measurement.covariances(0,0) > std::pow(6.0,2) || rIterMeas->measurement.covariances(2,2) > std::pow(10.0,2) ){
          continue;
        }
        else {
          countValidMeasurements++;
          gpsMeasurementDeque.push_back(*rIterMeas);
        }
      }
      // When Initialized: Reject Measurements with error >= 3sigma from estimated pose
      if ((gpsStatus_ == gpsStatus::Initialised && !needsReInit)){
        // get current state and T_GW
        okvis::kinematics::Transformation T_WS_state = states_.at(sid).pose->estimate();
        okvis::kinematics::Transformation T_GW_curr_est = states_.at(sid).T_GW->estimate();
        if(gpsParametersVec_.back().type == "geodetic" || gpsParametersVec_.back().type == "geodetic-leica"){
          double x=0,y=0,z=0;
          globCartesianFrame_.Forward(rIterMeas->measurement.latitude, rIterMeas->measurement.longitdue, rIterMeas->measurement.height,
                                      x, y, z);
          rIterMeas->measurement.setPosition(x, y, z);
        }

        Eigen::Vector3d gpsMeasInWorld = T_GW_curr_est.inverse().T3x4() * rIterMeas->measurement.position.homogeneous(); // This is the antenna position in {G} transforemd to {W}
        Eigen::Vector3d error = (T_WS_state.r() + T_WS_state.C() * gpsParametersVec_.back().r_SA) - gpsMeasInWorld;
        double sigma_x = std::sqrt(rIterMeas->measurement.covariances(0,0));
        double sigma_y = std::sqrt(rIterMeas->measurement.covariances(1,1));
        double sigma_z = std::sqrt(rIterMeas->measurement.covariances(2,2));

        if(fabs(error.x()) > 3.0*sigma_x || fabs(error.y()) > 3.0*sigma_y || fabs(error.z()) > 3.0*sigma_z){
          continue;
        }
        else{
          countValidMeasurements++;
          gpsMeasurementDeque.push_back(*rIterMeas);
        }
      }

      // When Re-Initializing: Do not reject measurements
      else if (gpsStatus_ == gpsStatus::ReInitialising || needsReInit){
        // If we apply an position threshold we also need to tailor in the orientation error!!
        countValidMeasurements++;
        gpsMeasurementDeque.push_back(*rIterMeas);
      }
    }
    return countValidMeasurements;
}

bool ViGraph::addGpsMeasurements(GpsMeasurementDeque& gpsMeasurementDeque, ImuMeasurementDeque& imuMeasurementDeque, std::deque<StateId>* sids){

  // Make sure that IMU measurements span larger time interval
  if(gpsMeasurementDeque.size() == 0 || imuMeasurementDeque.size() == 0){
      return false;
  }

  if(!(imuMeasurementDeque.front().timeStamp <= gpsMeasurementDeque.front().timeStamp)){
    LOG(ERROR) << "IMU measurements not old enough for gps measurement. Can happen in beginning.";
    return false;
  }

  OKVIS_ASSERT_TRUE(Exception, (imuMeasurementDeque.front().timeStamp <= gpsMeasurementDeque.front().timeStamp), "IMU measurements not old enough for gps measurement");
  OKVIS_ASSERT_TRUE(Exception, (imuMeasurementDeque.back().timeStamp >= gpsMeasurementDeque.back().timeStamp), "GPS measurement not covered by IMU measurements");

  StateId sid; // IDs of states that GPS Measurements are added to (needed to log for fullgraph optimisation)
  if(sids != nullptr)
      sids->clear();

  if(gpsStatus_ != gpsStatus::Initialised){

      // Save IMU Measurements for observability consideration
      for(auto imuIter = imuMeasurementDeque.begin() ; imuIter != imuMeasurementDeque.end() ; ++imuIter){
          if(!gpsInitImuQueue_.empty() && (imuIter->timeStamp < gpsInitImuQueue_.back().timeStamp))
            continue;
          gpsInitImuQueue_.push_back(*imuIter);
        }
    }

  // Iterator to traverse states backwards
  auto rIterStates = states_.rbegin();
  // Reverse iterate measurements
  for(auto rIterMeas = gpsMeasurementDeque.rbegin(); rIterMeas != gpsMeasurementDeque.rend() ; rIterMeas++){
      // Reverse iterate States to find corresponding state / measurement pairs
      while(rIterStates->second.timestamp > rIterMeas->timeStamp && rIterStates != states_.rend()){
          rIterStates++;
      }

      // If state iterator comes to begin, measurement cannot be added
      if(rIterStates == states_.rend()){
          break;
      }

      // State ID determined where GPS measurement has to be added
      sid = rIterStates->first;
      if(sids != nullptr)
        sids->push_front(sid);

      // Save gps Status for evaluation purposes
      states_.at(sid).gpsMode = gpsStatus_;

      switch(gpsStatus_){

        case gpsStatus::Off : // no GPS measurements received so far

          // Initialize Cartesian reference frame
          globCartesianFrame_.Reset(rIterMeas->measurement.latitude, rIterMeas->measurement.longitdue,
                                    rIterMeas->measurement.height);

          // Save Measurements for observability consideration
          gpsInitMap_.insert({sid, *rIterMeas});
          LOG(INFO) << "[GPS] First measurements added. Starting GPS-VIO Initialisation.";
          gpsStatus_= gpsStatus::Idle;
          break;

        case gpsStatus::Idle: // idle: trying to give coarse initialization for optimization
        
          gpsInitMap_.insert({sid, *rIterMeas});
          addGpsMeasurement(sid, *rIterMeas, imuMeasurementDeque);

          break;

        case gpsStatus::Initialising : // initialization state
        
          gpsInitMap_.insert({sid, *rIterMeas});
          addGpsMeasurement(sid, *rIterMeas, imuMeasurementDeque);

          break;

        case gpsStatus::Initialised : // Initialised state, simply add measurements
          addGpsMeasurement(sid, *rIterMeas, imuMeasurementDeque);
          break;

        case gpsStatus::ReInitialising : // re-initialisation stage

          // Save Measurements for observability consideration
          gpsInitMap_.insert({sid, *rIterMeas});
          gpsReInitStates_.insert(sid);
          // Add Measurement
          addGpsMeasurement(sid, *rIterMeas, imuMeasurementDeque);
          break;

        default:
            LOG(ERROR) << "[GPS] Wrong Mode Configured. Cannot add measurements.";
            return false;
        }

  }

  return true;
}

bool ViGraph::initializationStrategy(kinematics::Transformation& T_GW_est) {

  okvis::kinematics::Transformation T_GW_init;
  bool init_successful = false;
  double yaw_error = 100.0;
  switch(gpsStatus_){

    case gpsStatus::Off: // no GPS measurements received so far
      break;

    case gpsStatus::Idle: // idle state, trying to get a first initialization
      
      checkForGpsInit(T_GW_init,gpsStates_, &yaw_error);
      if(yaw_error < 5.0){
        LOG(WARNING) << "Starting to add measurements to optimization now!";
        T_GW_est = T_GW_init;
        gpsStatus_ = gpsStatus::Initialising;
        init_successful = true;
      }
      break;

    case gpsStatus::Initialising : // initialization state
      gpsObservability_ = checkForGpsInit(T_GW_init,gpsStates_);
      if(gpsObservability_){
        setGpsExtrinsics(T_GW_init);
        gpsStatus_ = gpsStatus::Initialised;
        T_GW_init_ = T_GW_init;
        T_GW_est = T_GW_init;
        needsInitialAlignment_ = true;
        LOG(INFO) << "[GPS] GPS-VIO extrinsics have become observable. Initial Estimate: \n" << T_GW_init.T3x4();
      }
      break;

    case gpsStatus::Initialised: // Initialised state, simply add measurements
      break;

    case gpsStatus::ReInitialising: // re-initialisation stage
      gpsReInitialised_ = checkForGpsInit(T_GW_init,gpsReInitStates_);
      if(gpsReInitialised_){
        
        // Check last state with GPS measurement and also apply a drift heuristic
        double distanceTravelled = 0.0; // just for the heuristic
        kinematics::Transformation T_WS_i = states_.at(gpsDropoutId_).pose->estimate();
        auto iter = states_.find(gpsDropoutId_);
        ++iter;
            
        int num_steps = 0;
        for(; iter != states_.end(); ++iter) {
          kinematics::Transformation T_WS_j = iter->second.pose->estimate();
          const Eigen::Vector3d dsVec = (T_WS_j.r()-T_WS_i.r());
          const double ds = dsVec.norm();
          distanceTravelled += ds;
          T_WS_i = T_WS_j;
          num_steps++;
        }

        // heuristic verification: check relative trajectory errors
        double rel_orientation_error = T_GW().q().angularDistance(T_GW_init.q()) / num_steps;
        double rel_orientation_error_budget = 0.03 + 0.004/sqrt(num_steps); // bias and noise, in rad/steps
    
        if(rel_orientation_error > rel_orientation_error_budget) {
          LOG(ERROR) << "Rejecting new T_GW due to angle error " << (rel_orientation_error * num_steps) * 180.0 / M_PI;
          LOG(ERROR) << "--- Allowed: " << (rel_orientation_error_budget * num_steps) * 180.0 / M_PI;
          gpsReInitialised_ = false;
        }
      } 

      if(gpsReInitialised_){
        needsFullAlignment_ = true;
        T_GW_init_ = T_GW_init;
        LOG(INFO) << "[GPS] GPS fully re-Initialised. Ready to apply global alignment.";
      }

      break;

    default:
      break;
  }

  return init_successful;
  
}

void ViGraph::addGpsInitFactors(){
 
  // Go through buffered GPS Measurements for Initialization
  for(auto& init_measurement : gpsInitMap_){
    // Iterate all measurements for respective state and actually add residuals
    State& state = states_.at(init_measurement.first);
    for (auto& factor : state.GpsFactors) {
      factor.residualBlockId = problem_->AddResidualBlock(factor.errorTerm.get(), cauchyGpsLossFunctionPtr_.get(),
        state.pose->parameters(),state.speedAndBias->parameters(), state.T_GW->parameters());
    }
  }
}

// Obtain the Hessian block for a specific (landmark) parameter block.
void ViGraph::getLandmarkHessian(LandmarkId lmId, Eigen::Matrix3d& H) {
  OKVIS_ASSERT_TRUE_DBG(Exception,landmarks_.count(lmId) ,"parameter block not in map.");
  // Set Hessian initially to 0
  H.setZero();

  // obtain residual blocks for landmark of interest
  // std::vector<::ceres::ResidualBlockId> residualBlocks;
  ::ceres::ResidualBlockId resBlock;
  KeypointIdentifier kid;

  for(auto iter = landmarks_.at(lmId).observations.begin(); iter != landmarks_.at(lmId).observations.end(); ++iter){
      // residual block
      kid = iter->first;
      resBlock = iter->second.residualBlockId;

      // parameters & jacobians
      Eigen::Matrix<double,2,1> residuals;
      //double* residuals;
      std::vector<double*> parametersVec;
      double* parameters[3];
      double* jacobians[3];
      Eigen::Matrix<double,2,7,Eigen::RowMajor> J0;
      Eigen::Matrix<double,2,4,Eigen::RowMajor> J1;
      Eigen::Matrix<double,2,7,Eigen::RowMajor> J2;
      jacobians[0]=J0.data();
      jacobians[1]=J1.data();
      jacobians[2]=J2.data();
      double* jacobiansMinimal[3];
      Eigen::Matrix<double,2,6,Eigen::RowMajor> J0min;
      Eigen::Matrix<double,2,3,Eigen::RowMajor> J1min;
      Eigen::Matrix<double,2,6,Eigen::RowMajor> J2min;
      jacobiansMinimal[0]=J0min.data();
      jacobiansMinimal[1]=J1min.data();
      jacobiansMinimal[2]=J2min.data();
      problem_->GetParameterBlocksForResidualBlock(resBlock,&parametersVec); // fill parameters
      parameters[0] = parametersVec[0];
      parameters[1] = parametersVec[1];
      parameters[2] = parametersVec[2];

      // Evaluate Residualblock
      landmarks_.at(lmId).observations.at(kid).errorTerm->EvaluateWithMinimalJacobians(
                  parameters,residuals.data(), jacobians, jacobiansMinimal);
      Eigen::Map< Eigen::Matrix<double, 2, 3, Eigen::RowMajor> > Jl(jacobiansMinimal[1]);

      // Update Hessian
      H+= Jl.transpose() * Jl;

      // cleanup
//          delete[] parameters;
//          delete[] jacobians;
//          delete[] jacobiansMinimal;
  }
}

bool ViGraph::addSubmapAlignmentConstraints(const SupereightMapType* submap_ptr,
                                            const uint64_t &frame_A_id, const uint64_t frame_B_id,
                                            std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>>& pointCloud,
                                            std::vector<float> sensorError, bool isLidar, const std::string robustFunction) {

  if((states_.count(StateId(frame_A_id)) == 0) || (states_.count(StateId(frame_B_id)) == 0)){
    LOG(ERROR) << "state outside of optimisation window";
    return false;
  }

  State & state_A = states_.at(StateId(frame_A_id));
  State & state_B = states_.at(StateId(frame_B_id));

  size_t non_zero_occupancy = 0;
  size_t non_zero_gradient = 0;
  double total_cost = 0.0;
  double max_residual = 0.0;
  size_t n_big_residuals = 0;
  float gradNorm = 0.0f;  
  float sumGradNorm = 0.0f;
  float maxGradNorm = 0.0f;
  float fieldVal = 0.0f;
  float sumFieldVal = 0.0f;
  float minFieldVal = 0.0f;
  float maxFieldVal = 0.0f;

  std::vector<::ceres::ResidualBlockId> resIds;

  for(uint64_t i = 0; i < pointCloud.size(); i++){
    SubmapAlignmentFactor newSubmapAlignmentFactor;
    Eigen::Vector3f pt = pointCloud.at(i);
    float sigma_i = sensorError.at(i);
    newSubmapAlignmentFactor.errorTerm.reset(new okvis::ceres::SubmapIcpError(*submap_ptr, pt.cast<double>(), sigma_i));
    ::ceres::ResidualBlockId rid;
    if(robustFunction == "Cauchy") {
      rid = problem_->AddResidualBlock(newSubmapAlignmentFactor.errorTerm.get(), cauchyLossFunctionPtr_.get(), state_A.pose->parameters(), state_B.pose->parameters());
      newSubmapAlignmentFactor.residualBlockId = rid;
    }
    else if(robustFunction == "Tukey") {
      if(isLidar) {
        rid = problem_->AddResidualBlock(newSubmapAlignmentFactor.errorTerm.get(), tukeyLidarLossFunctionPtr_.get(), state_A.pose->parameters(), state_B.pose->parameters());
      }
      else {
        rid = problem_->AddResidualBlock(newSubmapAlignmentFactor.errorTerm.get(), tukeyDepthLossFunctionPtr_.get(), state_A.pose->parameters(), state_B.pose->parameters());
      }
      newSubmapAlignmentFactor.residualBlockId = rid;
    }
    else {
      LOG(ERROR) << "Only Cauchy or Tukey robust functions are supported in the submap alignment.";
    }
    state_A.mapResIds.push_back(rid);
    state_A.submapReferenceLinks.push_back(newSubmapAlignmentFactor);
    state_B.mapResIds.push_back(rid);
    state_B.submapLinks.push_back(newSubmapAlignmentFactor);

    if(debugLidarResiduals_){
      resIds.push_back(rid);

      // Get parameter blocks
      std::vector<double*> parameter_blocks;
      problem_->GetParameterBlocksForResidualBlock(rid, &parameter_blocks);
      // Evauate for statistics
      Eigen::Matrix<double, 1, 1> residual;
      double *jacobians[2];
      Eigen::Matrix<double, 1, 7, Eigen::RowMajor> J0;
      Eigen::Matrix<double, 1, 7, Eigen::RowMajor> J1;
      jacobians[0] = J0.data();
      jacobians[1] = J1.data();
      static_cast<okvis::ceres::SubmapIcpError *>(newSubmapAlignmentFactor.errorTerm.get())->EvaluateWithMinimalJacobians(parameter_blocks.data(),
                                                                                              residual.data(), jacobians, nullptr);
      total_cost+=residual.norm();
      if(residual.norm() > max_residual) max_residual = residual.norm();
      if(residual.norm() > 3.0) n_big_residuals++;
      auto nonZeroFieldAndGradient = static_cast<okvis::ceres::SubmapIcpError*>(newSubmapAlignmentFactor.errorTerm.get())->nonZeroFieldAndGradient(parameter_blocks.data(), fieldVal, gradNorm);
      if(nonZeroFieldAndGradient.first) non_zero_occupancy++;
      if(nonZeroFieldAndGradient.second) non_zero_gradient++;

      sumGradNorm+=gradNorm;
      sumFieldVal+=fieldVal;
      if(fieldVal < minFieldVal) minFieldVal = fieldVal;
      if(fieldVal > maxFieldVal) maxFieldVal = fieldVal;
      if(gradNorm > maxGradNorm) maxGradNorm = gradNorm;
    }
  }
  if(debugLidarResiduals_) {
    double mean_cost = 0.0;
    if(pointCloud.size() > 0) mean_cost = total_cost / pointCloud.size();
    lidarDbgInfos_.push_back({frame_B_id, frame_A_id, pointCloud.size(), non_zero_occupancy, non_zero_gradient, mean_cost, max_residual, n_big_residuals,
                              float(sumFieldVal)/pointCloud.size(), minFieldVal, maxFieldVal,
                              float(sumGradNorm)/pointCloud.size(), maxGradNorm});

  }

  return true;
}

const Eigen::Vector4d &ViGraph::landmark(LandmarkId id) const
{
  OKVIS_ASSERT_TRUE_DBG(Exception, landmarks_.count(id), "landmark does not exists")
  return landmarks_.at(id).hPoint->estimate();
}

bool ViGraph::getLandmark(LandmarkId landmarkId, MapPoint2& mapPoint) const
{
  OKVIS_ASSERT_TRUE_DBG(Exception, landmarks_.count(landmarkId), "landmark does not exists")
  std::set<KeypointIdentifier> observations;
  const Landmark & landmark = landmarks_.at(landmarkId);
  for(auto observation : landmark.observations) {
    observations.insert(observation.first);
  }
  mapPoint = MapPoint2{landmarkId, landmark.hPoint->estimate(), observations,
      landmark.hPoint->initialized(), landmark.quality, landmark.classification};
  return true;
}

size_t ViGraph::getLandmarks(MapPoints &landmarks) const
{
  for(auto& landmark : landmarks_) {
    std::set<KeypointIdentifier> observations;
    for(auto observation : landmark.second.observations) {
      observations.insert(observation.first);
    }
    landmarks[landmark.first] = MapPoint2{
        landmark.first, landmark.second.hPoint->estimate(), observations,
        landmark.second.hPoint->initialized(), landmark.second.quality,
        landmark.second.classification};
  }
  return landmarks.size();
}

bool ViGraph::landmarkExists(LandmarkId landmarkId) const
{
  return landmarks_.count(landmarkId) != 0;
}



bool ViGraph::setLandmark(LandmarkId id, const Eigen::Vector4d &homogeneousPoint, bool initialised)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, landmarks_.count(id), "landmark does not exists")
  auto& landmark = landmarks_.at(id).hPoint;
  landmark->setEstimate(homogeneousPoint);
  landmark->setInitialized(initialised);
  return true;
}
bool ViGraph::setLandmark(LandmarkId id, const Eigen::Vector4d &homogeneousPoint)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, landmarks_.count(id), "landmark does not exists")
  auto& landmark = landmarks_.at(id).hPoint;
  landmark->setEstimate(homogeneousPoint);
  return true;
}

bool ViGraph::areLandmarksInFrontOfCameras() const
{
  for (const auto &obs : observations_) {
    Eigen::Vector4d hp_W = landmark(obs.second.landmarkId);
    kinematics::Transformation T_WS, T_SCi;
    const StateId stateId(obs.first.frameId);
    const State &state = states_.at(stateId);
    T_WS = state.pose->estimate();
    T_SCi = state.extrinsics.at(obs.first.cameraIndex)->estimate();
    kinematics::Transformation T_WCi = T_WS * T_SCi;
    Eigen::Vector4d pos_Ci = T_WCi.inverse() * hp_W;
    if (pos_Ci[2] * pos_Ci[3] < 0.0) {
      return false;
    }
    if (fabs(pos_Ci[3]) > 1.0e-16) {
      if (pos_Ci[2] / pos_Ci[3] < 0.05) {
        return false;
      }
    }
  }
  return true;
}

const kinematics::TransformationCacheless & ViGraph::pose(StateId id) const
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(id), "state does not exists")
  return states_.at(id).pose->estimate();
}

const SpeedAndBias &ViGraph::speedAndBias(StateId id) const
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(id), "state does not exists")
  return states_.at(id).speedAndBias->estimate();
}

const kinematics::TransformationCacheless & ViGraph::T_GW() const
{
  return states_.begin()->second.T_GW->estimate();
}

const kinematics::TransformationCacheless & ViGraph::T_GW(StateId id) const
{
  OKVIS_ASSERT_TRUE(Exception, states_.count(id), "state does not exists")
  return states_.at(id).T_GW->estimate();
}

const kinematics::TransformationCacheless &ViGraph::extrinsics(StateId id, uchar camIdx) const
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(id), "state does not exists")
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.at(id).extrinsics.at(camIdx), "extrinsics do not exists")
      return states_.at(id).extrinsics.at(camIdx)->estimate();
}

bool ViGraph::isKeyframe(StateId id) const
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(id), "state does not exists")
  return states_.at(id).isKeyframe;
}

Time ViGraph::timestamp(StateId id) const
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(id), "state does not exists")
  return states_.at(id).timestamp;
}

StateId ViGraph::currentStateId() const
{
  OKVIS_ASSERT_TRUE_DBG(Exception, !states_.empty(), "no states exist")
  return states_.rbegin()->first;
}

StateId ViGraph::stateIdByAge(size_t age) const
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.size()>age, "too few states exist")
  auto iter = states_.rbegin();
  for(size_t k=0; k<age; k++) {
    iter++;
  }
  return iter->first;
}

bool ViGraph::setKeyframe(StateId id, bool isKeyframe)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(id), "state does not exists")
  states_.at(id).isKeyframe = isKeyframe;
  return true;
}

bool ViGraph::setPose(StateId id, const kinematics::TransformationCacheless &pose)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(id), "state does not exists")
  states_.at(id).pose->setEstimate(pose);
  return true;
}

bool ViGraph::setSpeedAndBias(StateId id, const SpeedAndBias &speedAndBias)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(id), "state does not exists")
  states_.at(id).speedAndBias->setEstimate(speedAndBias);
  return true;
}

bool ViGraph::setExtrinsics(StateId id, uchar camIdx,
                            const kinematics::TransformationCacheless &extrinsics) const
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(id), "state does not exists")
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.at(id).extrinsics.at(camIdx), "extrinsics do not exists")
  states_.at(id).extrinsics.at(camIdx)->setEstimate(extrinsics);
  return true;
}

bool ViGraph::setExtrinsicsVariable()
{
  for(size_t i=0; i<cameraParametersVec_.size(); ++i) {
    problem_->SetParameterBlockVariable(states_.begin()->second.extrinsics.at(i)->parameters());
  }
  return true;
}

bool ViGraph::softConstrainExtrinsics(double posStd, double rotStd)
{
  if(states_.begin()->second.extrinsicsPriors.size() == cameraParametersVec_.size())
  for(size_t i=0; i<cameraParametersVec_.size(); ++i) {
    removeResidualBlockIfPresent(problem_.get(),
                                 states_.begin()->second.extrinsicsPriors.at(i).residualBlockId);
  }
  states_.begin()->second.extrinsicsPriors.resize(cameraParametersVec_.size());
  for(size_t i=0; i<cameraParametersVec_.size(); ++i) {
    // add a pose prior
    PosePrior& extrinsicsPrior = states_.begin()->second.extrinsicsPriors.at(i);
    extrinsicsPrior.errorTerm.reset(
          new ceres::PoseError(
            states_.begin()->second.extrinsics.at(i)->estimate(), posStd*posStd, rotStd*rotStd));
    extrinsicsPrior.residualBlockId = problem_->AddResidualBlock(
              extrinsicsPrior.errorTerm.get(), nullptr,
          states_.begin()->second.extrinsics.at(i)->parameters());

  }
  return true;
}



void ViGraph::updateLandmarks()
{
  for (auto it = landmarks_.begin(); it != landmarks_.end(); ++it) {
    Eigen::Vector4d hp_W = it->second.hPoint->estimate();
    const size_t num = it->second.observations.size();
    bool isInitialised = false;
    double quality = 0.0;
    bool behind = false;
    double best_err = 1.0e12;
    Eigen::Vector4d best_pos(0.0,0.0,0.0,0.0);
    if(num>0){
      Eigen::Array<double, 3, Eigen::Dynamic> dirs(3,num);
      int o=0;
      //bool bad = false;
      for(const auto& observation : it->second.observations) {
        kinematics::Transformation T_WS, T_SCi;
        const StateId stateId(observation.first.frameId);
        const State & state = states_.at(stateId);
        T_WS = state.pose->estimate();
        T_SCi = state.extrinsics.at(observation.first.cameraIndex)->estimate();
        kinematics::Transformation T_WCi = T_WS*T_SCi;
        Eigen::Vector4d pos_Ci = T_WCi.inverse()*hp_W;

        if(fabs(pos_Ci[3])>1.0e-12) {
          pos_Ci = pos_Ci/pos_Ci[3];
        }
        Eigen::Vector3d dir_W = (T_WCi.C()*pos_Ci.head<3>()).normalized();
        if(pos_Ci[2]<0.1) {
          behind = true;
        }
        if(pos_Ci[2] < 0.0) {
          dir_W = -dir_W; // reverse!!
        }

        // consider only small reprojection errors
        Eigen::Vector2d err;
        double* params[3];
        params[0] = state.pose->parameters();
        params[1] = it->second.hPoint->parameters();
        params[2] = state.extrinsics.at(observation.first.cameraIndex)->parameters();
        observation.second.errorTerm->Evaluate(params, err.data(), nullptr);
        const double err_norm = err.norm();

        if(err_norm>2.5) {
          //bad = true;
          continue;
        }

        if(err_norm < best_err && pos_Ci.norm()>0.0001) {
          // remember best fit
          // if it was far away, leave it far away; but make sure it's in front
          // of the camera and at least at 10 cm...
          const double dist = std::max(0.1,pos_Ci.norm());
          best_pos.head<3>() = T_WCi.r() + dist*dir_W;
          best_pos[3]=1.0;
          best_err = err_norm;
        }

        dirs.col(o) = dir_W;
        ++o;
      }
      Eigen::Array<double, 3, Eigen::Dynamic> dirso(3,o);
      dirso = dirs.topLeftCorner(3,o);
      Eigen::Vector3d std_dev =
        ((dirso.colwise() - dirso.rowwise().mean()).square().rowwise().sum()).sqrt();
      quality = std_dev.norm();
      if(quality > 0.04) {
        isInitialised = true;
      } else {
        if(behind && best_pos.norm()>1.0e-12) {
          // reset along best ray
          it->second.hPoint->setEstimate(best_pos);
        }
      }
    }
    // update initialisation
    it->second.hPoint->setInitialized(isInitialised);
    it->second.quality = quality;
  }
}

#ifdef USE_OPENMP
void ViGraph::optimise(int maxIterations, int numThreads, bool verbose)
#else
// avoid warning since numThreads unused
void ViGraph::optimise(int maxIterations, int /*numThreads*/, bool verbose)
#warning openmp not detected, your system may be slower than expected
#endif
{
  // assemble options

#ifdef USE_OPENMP
  options_.num_threads = int(numThreads);
#endif
  options_.max_num_iterations = int(maxIterations);

  if (verbose) {
    options_.minimizer_progress_to_stdout = true;
  } else {
    options_.minimizer_progress_to_stdout = false;
  }

  // Compute covariances
//  ::ceres::Covariance::Options covOptions;
//  covOptions.algorithm_type=::ceres::DENSE_SVD;
//  covOptions.null_space_rank=-1;
//  ::ceres::Covariance covariance(covOptions);
//  std::vector<std::pair<const double*, const double*> > covariance_blocks;
//  covariance_blocks.push_back(std::make_pair(states_.at(okvis::StateId(1)).T_GW->parameters(),states_.at(okvis::StateId(1)).T_GW->parameters()));
//  if(covariance.Compute(covariance_blocks, problem_.get())){
//    std::cout << "Covariances successfully computed." << std::endl;
//    double covariance_gg[6*6];
//    covariance.GetCovarianceBlockInTangentSpace(states_.at(okvis::StateId(1)).T_GW->parameters() , states_.at(okvis::StateId(1)).T_GW->parameters() ,covariance_gg);
//    Eigen::Map<Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> covOutput(covariance_gg);
//    std::cout << "Norm of covariance blocks: \n"
//              << covOutput.topLeftCorner<3,3>().norm() << "\n"
//              << covOutput.bottomRightCorner<3,3>().norm() << std::endl;
//  }
//  else
//      std::cout << "Covariance computation failed" << std::endl;

  // call solver
  ::ceres::Solve(options_, problem_.get(), &summary_);

  // summary output
  if (verbose) {
    LOG(INFO) << summary_.FullReport();
  }

}

bool ViGraph::setOptimisationTimeLimit(double timeLimit, int minIterations)
{
  if (ceresCallback_ != nullptr) {
    if (timeLimit < 0.0) {
      // no time limit => set minimum iterations to maximum iterations
      ceresCallback_->setMinimumIterations(options_.max_num_iterations);
      return true;
    }
    ceresCallback_->setTimeLimit(timeLimit);
    ceresCallback_->setMinimumIterations(minIterations);
    return true;
  } else if (timeLimit >= 0.0) {
    ceresCallback_ = std::unique_ptr<okvis::ceres::CeresIterationCallback>(
          new okvis::ceres::CeresIterationCallback(timeLimit, minIterations));
    options_.callbacks.push_back(ceresCallback_.get());
    return true;
  }
  // no callback yet registered with ceres.
  // but given time limit is lower than 0, so no callback needed
  return true;
}

int ViGraph::cleanUnobservedLandmarks(std::map<LandmarkId, std::set<KeypointIdentifier> > *removed)
{
  int ctr = 0;
  for (auto it = landmarks_.begin(); it != landmarks_.end(); ) {
    const auto& lm = it->second;
    if(lm.observations.size()<=1) {
      if(removed) {
        (*removed)[it->first] = std::set<KeypointIdentifier>();
      }
      if(lm.observations.size()==1) {
        if(removed) {
          removed->at(it->first).insert(lm.observations.begin()->first);
        }
        removeObservation(lm.observations.begin()->first);
      }
      problem_->RemoveParameterBlock(lm.hPoint->parameters());
      it = landmarks_.erase(it);
      ctr++;
    }
    else {
      ++it;
    }
  }
  return ctr;
}

void ViGraph::writeLidarDebugStatisticsCsv(const std::string& csvFilePrefix)
{
    // Write per frame: number of lidar residuals | no. of residuals with non-zero occ | no. of residuals with non-zero occ | mean residual value
  std::string csvFileName = csvFilePrefix + "-lidar-info.csv";
  std::fstream csvFile(csvFileName.c_str(), std::ios_base::out);
  bool success = csvFile.good();
  if (!success) {
    return;
  }

  LOG(INFO) << "[DEBUG INFO Lidar Alignment] Dumping debug info to csv file.";

  // write description
  csvFile << "# frame id, reference frame id, n_residual, n_nonzro_occ, n_non_zero_grad, mean res., max res., n_big_residuals, mean occ, min occ, max occ, mean grad norm, max grad norm" << std::endl;

  // Iterate States
  for (auto dbgInfo : lidarDbgInfos_)
  {
    csvFile << dbgInfo.frameId << ", " << dbgInfo.referenceId
            << ", " << dbgInfo.n_residuals
            << ", " << dbgInfo.n_nonzro_occ
            << ", " << dbgInfo.n_non_zero_grad
            << ", " << dbgInfo.mean_res
            << ", " << dbgInfo.max_residual
            << ", " << dbgInfo.n_big_residuals
            << ", " << dbgInfo.meanFieldVal
            << ", " << dbgInfo.minFieldVal
            << ", " << dbgInfo.maxFieldVal 
            << ", " << dbgInfo.meanGradNorm
            << ", " << dbgInfo.maxGradNorm << std::endl;    
  }
  csvFile.close();
}

}  // namespace okvis
