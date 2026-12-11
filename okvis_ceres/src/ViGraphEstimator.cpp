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
 * @file ViGraphEstimator.cpp
 * @brief Implements the ViGraphEstimator class. This does much of the backend work.
 * @author Stefan Leutenegger
 */

#include <algorithm>
#include <cmath>
#include <set>

#include <okvis/ceres/TwoPoseExtrinsicsGraphError.hpp>
#include <okvis/ViGraphEstimator.hpp>
#include <okvis/MstGraph.hpp>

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

bool invertSymmetric6(const Eigen::Matrix<double,6,6>& matrix,
                      Eigen::Matrix<double,6,6>& inverse) {
  Eigen::Matrix<double,6,6> A = 0.5 * (matrix + matrix.transpose());
  const Eigen::Matrix<double,6,6> I = Eigen::Matrix<double,6,6>::Identity();
  const double scale = std::max(1e-12, A.diagonal().cwiseAbs().maxCoeff());
  double lambda = 1e-12 * scale;
  for(int iter = 0; iter < 8; ++iter) {
    Eigen::LDLT<Eigen::Matrix<double,6,6>> ldlt(A + lambda * I);
    if(ldlt.info() == Eigen::Success) {
      inverse = ldlt.solve(I);
      if(inverse.allFinite()) {
        return true;
      }
    }
    lambda *= 10.0;
  }
  return false;
}

// Combine two wheel-preint information hints conservatively after transporting
// the second covariance into the first interval's tangent frame, with a
// per-axis min-information fallback.
//
// Note on effect: WheelManifoldPreintBsplineFunctor recomputes its full sqrt-info
// from spline-propagated covariance at every linearization, and only adds the
// externally supplied `information` as a covariance floor (cov_floor_).
// Therefore this merged hint acts as a floor on the merged factor, not as the
// final weighting.
Eigen::Matrix<double,6,6> composeWheelInfoHintConservative(
    const Eigen::Matrix<double,6,6>& info0,
    const Eigen::Matrix<double,6,6>& info1,
    const Eigen::Matrix3d& C_01,
    const Eigen::Vector3d& r_01) {
  Eigen::Matrix<double,6,6> cov0 = Eigen::Matrix<double,6,6>::Zero();
  Eigen::Matrix<double,6,6> cov1 = Eigen::Matrix<double,6,6>::Zero();
  Eigen::Matrix<double,6,6> infoMerged = Eigen::Matrix<double,6,6>::Identity() * 1e-6;
  const bool ok0 = invertSymmetric6(info0, cov0);
  const bool ok1 = invertSymmetric6(info1, cov1);
  if(ok0 && ok1 && C_01.allFinite() && r_01.allFinite()) {
    // The second floor is expressed in the second interval's start frame.
    // Transport it to the merged factor's start tangent before addition.
    Eigen::Matrix<double,6,6> Ad01 =
        Eigen::Matrix<double,6,6>::Zero();
    Ad01.block<3,3>(0,0) = C_01;
    Ad01.block<3,3>(0,3) = okvis::ceres::skew3(r_01) * C_01;
    Ad01.block<3,3>(3,3) = C_01;
    Eigen::Matrix<double,6,6> covMerged =
        cov0 + Ad01 * cov1 * Ad01.transpose();
    covMerged = 0.5 * (covMerged + covMerged.transpose());
    if(invertSymmetric6(covMerged, infoMerged)) {
      return infoMerged;
    }
  }
  for(int i = 0; i < 6; ++i) {
    const double d0 = std::max(1e-9, info0(i, i));
    const double d1 = std::max(1e-9, info1(i, i));
    infoMerged(i, i) = std::min(d0, d1);
  }
  return infoMerged;
}
}  // namespace

bool ViGraphEstimator::removeAllObservations(StateId stateId)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(stateId), "State ID not found")
  std::map<KeypointIdentifier, Observation> observations = states_.at(stateId).observations;
  for(auto observation : observations) {
    removeObservation(observation.first);
  }
  return true;
}

// hyunho, 2026-08-10 (defer-fix sheet #1): remove every wheel manifold link touching stateId
// from the ceres problem and from BOTH endpoints' bookkeeping (same pattern as
// rollbackMergedWheelLink). Enables the bounded fallback for permanently refused eliminations.
int ViGraphEstimator::dropWheelManifoldLinks(StateId stateId) {
  if(!states_.count(stateId)) {
    return 0;
  }
  int removed = 0;
  auto& links = states_.at(stateId).wheelManifoldLinks;
  for(auto it = links.begin(); it != links.end(); it = links.erase(it)) {
    const ::ceres::ResidualBlockId rid = it->second.residualBlockId;
    removeResidualBlockIfPresent(problem_.get(), rid);
    const StateId other = it->first;
    if(states_.count(other)) {
      states_.at(other).wheelManifoldLinks.erase(stateId);
    }
    ++removed;
  }
  return removed;
}

bool ViGraphEstimator::eliminateStateByImuMerge(StateId stateId, StateId refId)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(stateId), "State ID not found")

  // obtatin state and temporally neighbouring states
  const State & state = states_.at(stateId);
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.at(stateId).twoPoseConstLinks.size()==0,
                        "two pose const links present at state ID=" << stateId.value())
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.at(stateId).twoPoseLinks.size()==0,
                        "two pose links present at state ID=" << stateId.value())
  auto iterPrevious = states_.find(stateId);
  OKVIS_ASSERT_TRUE_DBG(Exception, iterPrevious!=states_.begin(), "cannot eliminate first state")
  iterPrevious--;
  auto iterNext = states_.find(stateId);
  iterNext++;
  OKVIS_ASSERT_TRUE_DBG(Exception, iterNext!=states_.end(), "cannot eliminate last state")
  // Map-adjacent neighbours (used by the IMU/pose merge below). The wheel-link merge computes its
  // own generalized (a,b) endpoints and shadows these names within its block (Commit3).
  State & previousState = iterPrevious->second;
  State & nextState = iterNext->second;

  bool mergedWheelLinkAdded = false;
  // Commit3 (2026-07-27): endpoints of the merged (a->b) wheel link. Generalized bridge
  // selection may merge across a Commit2-skipped freeze-window frame, so (a,b) need not be the
  // map-adjacent (prev,next). Track by id so rollback is independent of the block-local shadows.
  StateId wheelMergedAId;
  StateId wheelMergedBId;
  auto rollbackMergedWheelLink = [&]() {
    if(!mergedWheelLinkAdded) {
      return;
    }
    if(states_.count(wheelMergedAId)) {
      auto& aLinks = states_.at(wheelMergedAId).wheelManifoldLinks;
      auto it = aLinks.find(wheelMergedBId);
      if(it != aLinks.end()) {
        const ::ceres::ResidualBlockId rid = it->second.residualBlockId;
        removeResidualBlockIfPresent(problem_.get(), rid);
        aLinks.erase(it);
      }
    }
    if(states_.count(wheelMergedBId)) {
      states_.at(wheelMergedBId).wheelManifoldLinks.erase(wheelMergedAId);
    }
    mergedWheelLinkAdded = false;
  };

  // Optional wheel-link merge during state elimination:
  // merge (k-1,k) + (k,k+1) preint factors into one (k-1,k+1) factor before dropping state k.
  {
    // --- Commit3 (2026-07-27): generalized bridge selection ---
    // Find state k's UNIQUE incoming (a->k) and outgoing (k->b) wheel links. Commit2 skips the
    // freeze-window frame, so a surviving link can SPAN it (a,b need not be the map-adjacent
    // prev/next). We merge over the actual (a,b). Fall back to map adjacency unless exactly
    // one-in/one-out holds (chain topology); >=2 on a side is a topology violation -> log +
    // legacy path. This changes ONLY which endpoints are bridged; the re-integration math,
    // outlier gate, knot handling, and refusal-reason strings are untouched.
    StateId genPrevId = iterPrevious->first;
    StateId genNextId = iterNext->first;
    {
      const WheelManifoldLink* inLk = nullptr;
      const WheelManifoldLink* outLk = nullptr;
      int nIn = 0, nOut = 0;
      for(const auto& kv : state.wheelManifoldLinks) {
        const WheelManifoldLink& lk = kv.second;
        if(lk.state1 == stateId && lk.state0 != stateId) { ++nIn; inLk = &lk; }
        else if(lk.state0 == stateId && lk.state1 != stateId) { ++nOut; outLk = &lk; }
      }
      if(nIn == 1 && nOut == 1
         && states_.count(inLk->state0) && states_.count(outLk->state1)) {
        // Guard: only adopt the generalized endpoints when both are LIVE states; otherwise a
        // stale link would make states_.at() throw std::out_of_range. Fall back to map-adjacency
        // (iterPrevious/iterNext are always valid), which then fails the bridging test cleanly.
        genPrevId = inLk->state0;
        genNextId = outLk->state1;
      } else if(nIn > 1 || nOut > 1) {
        LOG_EVERY_N(WARNING, 100)
            << "[WheelMerge] state " << stateId.value()
            << " has non-chain wheel topology (in=" << nIn << " out=" << nOut
            << "); using legacy adjacency bridge";
      }
    }
    // Shadow the map-adjacent names within this wheel-merge block ONLY; the outer
    // previousState*/nextState* remain intact for the IMU/pose merge further below.
    const StateId previousStateId = genPrevId;
    const StateId nextStateId = genNextId;
    State & previousState = states_.at(previousStateId);
    State & nextState = states_.at(nextStateId);
    wheelMergedAId = previousStateId;
    wheelMergedBId = nextStateId;
    auto prevLinkIt = previousState.wheelManifoldLinks.find(stateId);
    auto nextLinkIt = state.wheelManifoldLinks.find(nextStateId);
    const bool hasBridgingLinks =
        (prevLinkIt != previousState.wheelManifoldLinks.end())
        && (nextLinkIt != state.wheelManifoldLinks.end());
    const bool hasDirectLinkAlready =
        (previousState.wheelManifoldLinks.count(nextStateId) > 0)
        || (nextState.wheelManifoldLinks.count(previousStateId) > 0);
    if(hasBridgingLinks && !hasDirectLinkAlready) {
      const WheelManifoldLink& linkPrev = prevLinkIt->second;
      const WheelManifoldLink& linkNext = nextLinkIt->second;
      const bool bridgeShapeOk =
          !linkPrev.preintIncs.empty() && !linkNext.preintIncs.empty()
          && linkPrev.state0 == previousStateId && linkPrev.state1 == stateId
          && linkNext.state0 == stateId && linkNext.state1 == nextStateId
          && !imuParametersVec_.empty();
      const bool planarCompatible =
          (linkPrev.factorModel == WheelFactorModel::PlanarSe2
           || linkPrev.factorModel == WheelFactorModel::FlatSe3)
          && linkPrev.factorModel == linkNext.factorModel
          && bridgeShapeOk;
      const bool roseCompatible =
          (linkPrev.factorModel == WheelFactorModel::RoseMinus)
          && linkPrev.factorModel == linkNext.factorModel
          && bridgeShapeOk;
      const bool preintCompatible =
          linkPrev.isPreintegration && linkNext.isPreintegration
          && !linkPrev.preintIncs.empty() && !linkNext.preintIncs.empty()
          && linkPrev.state0 == previousStateId && linkPrev.state1 == stateId
          && linkNext.state0 == stateId && linkNext.state1 == nextStateId
          && std::abs(linkPrev.preintKnotDsM - linkNext.preintKnotDsM) < 1e-6
          && !imuParametersVec_.empty();
      if(roseCompatible) {
        // ROSE merge: concatenate raw increments and re-integrate the ROSE
        // preintegration over the longer window (exact). The merged rose-full
        // link receives a fresh slip variable (zero-prior nuisance; the old
        // per-subwindow slip posteriors are dropped — documented deviation).
        std::vector<ceres::WheelManifoldPreintBsplineFunctor::Inc> mergedIncs =
            linkPrev.preintIncs;
        mergedIncs.reserve(linkPrev.preintIncs.size() + linkNext.preintIncs.size());
        double dsOffset = 0.0;
        for(const auto& inc : linkPrev.preintIncs) dsOffset += inc.ds;
        for(const auto& incNext : linkNext.preintIncs) {
          auto shifted = incNext;
          shifted.s_mid_rel += dsOffset;
          shifted.s_end_rel += dsOffset;
          mergedIncs.push_back(shifted);
        }
        std::string robustMerged = linkPrev.robustFunction;
        if(robustMerged != linkNext.robustFunction) {
          robustMerged =
              (robustMerged == "Cauchy" || linkNext.robustFunction == "Cauchy")
                  ? "Cauchy" : "None";
        }
        const bool addOk = addWheelRoseConstraint(
            previousStateId, nextStateId, mergedIncs,
            linkPrev.roseWheelBaseM,
            linkPrev.roseWheelRadiusLeftM,
            linkPrev.roseWheelRadiusRightM,
            linkPrev.roseParams, robustMerged);
        if(!addOk || previousState.wheelManifoldLinks.count(nextStateId) == 0) {
          LOG(ERROR)
              << "[WheelMerge] refusing state elimination because merged ROSE "
              << "wheel factor could not be added for state "
              << stateId.value() << " (" << previousStateId.value()
              << "->" << nextStateId.value() << ")";
          return false;
        }
        mergedWheelLinkAdded = true;
      } else if(planarCompatible) {
        // Planar baseline merge: concatenate the raw wheel increments and
        // rebuild one (k-1,k+1) factor through the shared composition kernel.
        std::vector<ceres::WheelManifoldPreintBsplineFunctor::Inc> mergedIncs =
            linkPrev.preintIncs;
        mergedIncs.reserve(linkPrev.preintIncs.size() + linkNext.preintIncs.size());
        double dsOffset = 0.0;
        for(const auto& inc : linkPrev.preintIncs) {
          dsOffset += inc.ds;
        }
        for(const auto& incNext : linkNext.preintIncs) {
          auto shifted = incNext;
          shifted.s_mid_rel += dsOffset;
          shifted.s_end_rel += dsOffset;
          mergedIncs.push_back(shifted);
        }
        std::string robustMerged = linkPrev.robustFunction;
        if(robustMerged != linkNext.robustFunction) {
          robustMerged =
              (robustMerged == "Cauchy" || linkNext.robustFunction == "Cauchy")
                  ? "Cauchy"
                  : "None";
        }
        const bool addOk = addWheelPlanarConstraint(
            previousStateId, nextStateId, mergedIncs,
            linkPrev.factorModel == WheelFactorModel::FlatSe3,
            std::max(linkPrev.planarXyStdM, linkNext.planarXyStdM),
            std::max(linkPrev.planarYawStdRad, linkNext.planarYawStdRad),
            std::max(linkPrev.flatZStdM, linkNext.flatZStdM),
            std::max(linkPrev.flatRollStdDeg, linkNext.flatRollStdDeg),
            std::max(linkPrev.flatPitchStdDeg, linkNext.flatPitchStdDeg),
            robustMerged);
        if(!addOk || previousState.wheelManifoldLinks.count(nextStateId) == 0) {
          LOG(ERROR)
              << "[WheelMerge] refusing state elimination because merged planar "
              << "wheel factor could not be added for state "
              << stateId.value() << " (" << previousStateId.value()
              << "->" << nextStateId.value() << ")";
          return false;
        }
        mergedWheelLinkAdded = true;
      } else if(preintCompatible) {
        std::vector<int> mergedCtrlIndices = linkPrev.ctrlIndices;
        mergedCtrlIndices.insert(mergedCtrlIndices.end(),
                                 linkNext.ctrlIndices.begin(),
                                 linkNext.ctrlIndices.end());
        std::sort(mergedCtrlIndices.begin(), mergedCtrlIndices.end());
        mergedCtrlIndices.erase(
            std::unique(mergedCtrlIndices.begin(), mergedCtrlIndices.end()),
            mergedCtrlIndices.end());

        double dsOffset = 0.0;
        double dyawOffset = 0.0;
        for(const auto& inc : linkPrev.preintIncs) {
          dsOffset += inc.ds;
          dyawOffset += inc.dyaw;
        }
        const double expectedS0Next = linkPrev.preintS0Abs + dsOffset;
        const double s0Mismatch = std::abs(linkNext.preintS0Abs - expectedS0Next);
        const double s0Tolerance = std::max(0.20, 0.05 * std::abs(dsOffset));
        {
          const double expectedYawNext = linkPrev.pathYaw0Rad + dyawOffset;
          const double yawMismatch = std::abs(std::remainder(
              linkNext.pathYaw0Rad - expectedYawNext, 2.0 * M_PI));
          if(yawMismatch > 0.02) {
            LOG_EVERY_N(WARNING, 100)
                << "[WheelMerge] path-yaw discontinuity=" << yawMismatch
                << " rad at state " << stateId.value()
                << "; merged factor keeps wheel-integrated yaw continuity";
          }
        }

        if(!mergedCtrlIndices.empty() && s0Mismatch <= s0Tolerance) {
          std::vector<ceres::WheelManifoldPreintBsplineFunctor::Inc> mergedIncs =
              linkPrev.preintIncs;
          mergedIncs.reserve(linkPrev.preintIncs.size() + linkNext.preintIncs.size());
          for(const auto& incNext : linkNext.preintIncs) {
            auto shifted = incNext;
            shifted.s_mid_rel += dsOffset;
            shifted.s_end_rel += dsOffset;
            mergedIncs.push_back(shifted);
          }

          // Merged information acts only as a covariance floor inside the
          // preint functor; the dominant weighting still comes from
          // spline-propagated covariance recomputed at evaluation time.
          const kinematics::Transformation T_SB =
              imuParametersVec_.back().T_BS.inverse();
          const kinematics::Transformation T_WB0 =
              previousState.pose->estimate() * T_SB;
          const kinematics::Transformation T_WB1 =
              state.pose->estimate() * T_SB;
          const Eigen::Matrix3d C_01 =
              T_WB0.C().transpose() * T_WB1.C();
          const Eigen::Vector3d r_01 =
              T_WB0.C().transpose() * (T_WB1.r() - T_WB0.r());
          const Eigen::Matrix<double,6,6> infoMerged =
              composeWheelInfoHintConservative(
                  linkPrev.infoHint, linkNext.infoHint, C_01, r_01);
          const double ctrlStdMerged =
              std::max(linkPrev.preintCtrlPointStd, linkNext.preintCtrlPointStd);
          const bool useCacheMerged =
              linkPrev.preintUseCacheCorrection || linkNext.preintUseCacheCorrection;
          const double cacheRefreshMerged =
              std::max(1e-9,
                       std::min(linkPrev.preintCacheRefreshDgNorm,
                                linkNext.preintCacheRefreshDgNorm));
          std::string robustMerged = linkPrev.robustFunction;
          if(robustMerged != linkNext.robustFunction) {
            robustMerged =
                (robustMerged == "Cauchy" || linkNext.robustFunction == "Cauchy")
                    ? "Cauchy"
                    : "None";
          }

          const bool addOk = addWheelManifoldPreintConstraint(
              previousStateId, nextStateId,
              mergedCtrlIndices, mergedIncs,
              linkPrev.preintS0Abs,
              linkPrev.preintKnotDsM,
              infoMerged, ctrlStdMerged,
              useCacheMerged, cacheRefreshMerged,
              robustMerged,
              linkPrev.pathYaw0Rad);
          if(!addOk || previousState.wheelManifoldLinks.count(nextStateId) == 0) {
            LOG(ERROR)
                << "[WheelMerge] refusing state elimination because merged wheel "
                << "preintegration could not be added for state "
                << stateId.value() << " (" << previousStateId.value()
                << "->" << nextStateId.value() << ")";
            return false;
          }
          mergedWheelLinkAdded = true;
          const WheelManifoldLink& merged =
              previousState.wheelManifoldLinks.at(nextStateId);
          const bool metadataOk =
              std::abs(std::remainder(
                     merged.pathYaw0Rad - linkPrev.pathYaw0Rad,
                     2.0 * M_PI)) < 1.0e-12;
          if(!metadataOk) {
            LOG(ERROR)
                << "[WheelMerge] refusing state elimination because the merged "
                << "factor lost representation metadata";
            rollbackMergedWheelLink();
            return false;
          }
        } else {
          LOG(ERROR)
              << "[WheelMerge] refusing state elimination at state "
              << stateId.value()
              << ": ctrl_empty=" << (mergedCtrlIndices.empty() ? 1 : 0)
              << ", s0_mismatch=" << s0Mismatch
              << ", tol=" << s0Tolerance;
          return false;
        }
      } else {
        LOG(ERROR)
            << "[WheelMerge] refusing state elimination at state "
            << stateId.value()
            << ": non-preint or incompatible link orientation/settings";
        return false;
      }
    } else if(!hasDirectLinkAlready
              && !state.wheelManifoldLinks.empty()) {
      LOG(ERROR)
          << "[WheelMerge] refusing state elimination at state "
          << stateId.value()
          << ": wheel links exist but no predecessor-successor bridge can be built";
      return false;
    }
  }

  // Preserve custom ground/height information before removing the pose.
  // Wheel information is handled independently by raw-increment link merging.
  if(!marginalizeGroundNormalPose(stateId)) {
    LOG(ERROR) << "[GroundNormal][PoseMarg] refusing to remove state "
               << stateId.value() << " because prior transfer failed";
    rollbackMergedWheelLink();
    return false;
  }

  // also remove relative pose links
  auto relativePoseLinks = states_.at(stateId).relativePoseLinks;
  for(auto relativePoseLink : relativePoseLinks) {
    removeRelativePoseConstraint(relativePoseLink.second.state0, relativePoseLink.second.state1);
  }

  // remove ground-normal spline measurement links attached to this state
  for(const auto& kv : states_.at(stateId).groundNormalSplineMeasLinks) {
    removeResidualBlockIfPresent(problem_.get(), kv.second.residualBlockId);
  }
  states_.at(stateId).groundNormalSplineMeasLinks.clear();

  // Remove binary plane-contact links only after their information has been
  // transferred by marginalizeGroundNormalPose above.
  auto binaryPlaneLinks = states_.at(stateId).groundNormalBinaryPlaneContactLinks;
  for(const auto& link : binaryPlaneLinks) {
    removeResidualBlockIfPresent(problem_.get(), link.residualBlockId);
    const StateId otherId =
        link.sourceState == stateId ? link.targetState : link.sourceState;
    if(states_.count(otherId)) {
      auto& otherLinks = states_.at(otherId).groundNormalBinaryPlaneContactLinks;
      otherLinks.erase(
          std::remove_if(otherLinks.begin(), otherLinks.end(),
                         [&](const GroundNormalBinaryPlaneContactLink& candidate) {
                           return candidate.residualBlockId == link.residualBlockId;
                         }),
          otherLinks.end());
    }
  }
  states_.at(stateId).groundNormalBinaryPlaneContactLinks.clear();

  // remove FEJ linearized priors touching this state (and mirrored entries in paired states).
  auto fejPriors = states_.at(stateId).groundNormalLinearizedPosePriorLinks;
  for(const auto& prior : fejPriors) {
    removeResidualBlockIfPresent(problem_.get(), prior.residualBlockId);
    const StateId otherId = (prior.state0 == stateId) ? prior.state1 : prior.state0;
    if(states_.count(otherId)) {
      auto& otherPriors = states_.at(otherId).groundNormalLinearizedPosePriorLinks;
      otherPriors.erase(
          std::remove_if(otherPriors.begin(), otherPriors.end(),
                         [&](const GroundNormalLinearizedPosePriorLink& p) {
                           return p.residualBlockId == prior.residualBlockId;
                         }),
          otherPriors.end());
    }
  }
  states_.at(stateId).groundNormalLinearizedPosePriorLinks.clear();

  // remove general FEJ marginal priors touching this state.
  auto marginalPriorIds = states_.at(stateId).groundNormalLinearizedMarginalPriorIds;
  for(const auto& rbId : marginalPriorIds) {
    auto itPrior = groundNormalLinearizedMarginalPriors_.find(rbId);
    if(itPrior == groundNormalLinearizedMarginalPriors_.end()) {
      continue;
    }
    removeResidualBlockIfPresent(problem_.get(), rbId);
    for(const StateId sid : itPrior->second.poseStates) {
      if(states_.count(sid)) {
        states_.at(sid).groundNormalLinearizedMarginalPriorIds.erase(rbId);
      }
    }
    groundNormalLinearizedMarginalPriors_.erase(itPrior);
  }
  states_.at(stateId).groundNormalLinearizedMarginalPriorIds.clear();

  // remove wheel-manifold links touching this state
  auto wheelLinks = states_.at(stateId).wheelManifoldLinks;
  for(auto& kv : wheelLinks) {
    const StateId otherId = kv.first;
    removeResidualBlockIfPresent(problem_.get(), kv.second.residualBlockId);
    if(states_.count(otherId)) {
      states_.at(otherId).wheelManifoldLinks.erase(stateId);
    }
  }
  states_.at(stateId).wheelManifoldLinks.clear();

  // the IMU link to append
  ImuLink & previousImuLink = previousState.nextImuLink;

  // obtain current estimates
  kinematics::Transformation T_WS = state.pose->estimate();
  SpeedAndBias speedAndBias = state.speedAndBias->estimate();

  const bool haveImuLinks =
      (previousImuLink.errorTerm != nullptr) && (state.nextImuLink.errorTerm != nullptr);

  if(haveImuLinks) {
    if(imuParametersVec_.at(0).use) {
      // append
      std::static_pointer_cast<ceres::ImuError>(previousImuLink.errorTerm)
        ->append(T_WS,
                 speedAndBias,
                 std::static_pointer_cast<ceres::ImuError>(state.nextImuLink.errorTerm)
                   ->imuMeasurements(),
                 state.nextImuLink.errorTerm->t1());
    } else {
      // just extend t1
      previousImuLink.errorTerm->setT1(state.nextImuLink.errorTerm->t1());
    }
  }

  // remove links in ceres
  removeResidualBlockIfPresent(problem_.get(), state.nextImuLink.residualBlockId);
  removeResidualBlockIfPresent(problem_.get(), previousImuLink.residualBlockId);

  // handle GPS terms; to do: for loop over gps factors
//  for(auto facIter = state.GpsFactors.begin(); facIter!= state.GpsFactors.end(); ++facIter){

//      // Delete Residual Block
//      problem_->RemoveResidualBlock(facIter->residualBlockId);

//      // Merge IMU Measurements
//      okvis::ImuMeasurementDeque currentOwnedMeasurements = facIter->errorTerm.get()->imuMeasurements();
//      okvis::ImuMeasurementDeque mergedMeasurements = previousImuLink.errorTerm.get()->imuMeasurements();
//      for(auto iter = currentOwnedMeasurements.begin(); iter!= currentOwnedMeasurements.end(); ++iter){
//          if(iter->timeStamp > mergedMeasurements.back().timeStamp){
//              mergedMeasurements.push_back(*iter);
//          }
//      }

//      Eigen::Vector3d posMeas = facIter->errorTerm.get()->measurement();
//      Eigen::Matrix3d infMeas = facIter->errorTerm.get()->information();
//      okvis::Time tg = facIter->errorTerm.get()->tg();

//      GpsFactor newGpsFac;
//      newGpsFac.errorTerm.reset(new ceres::GpsErrorAsynchronous(posMeas, infMeas,
//                                                                mergedMeasurements, imuParametersVec_.back(),previousState.timestamp, tg, gpsParametersVec_.back()));
//      newGpsFac.residualBlockId = problem_->AddResidualBlock(newGpsFac.errorTerm.get(), nullptr,
//                                                             previousState.pose->parameters(),previousState.speedAndBias->parameters(), previousState.T_GW->parameters());
//      previousState.GpsFactors.push_back(newGpsFac);

//  }

//  problem_->AddResidualBlock(state.GpsFactors.back().errorTerm.get(),nullptr,
//                             previousState.pose->parameters(),previousState.speedAndBias->parameters(), previousState.T_GW->parameters());

  // remove parameter blocks
  problem_->RemoveParameterBlock(state.pose->parameters());  // lose pose
  problem_->RemoveParameterBlock(state.speedAndBias->parameters());  // lose speed and bias

  if(haveImuLinks) {
    // re-add appended IMU error term
    previousImuLink.residualBlockId = problem_->AddResidualBlock(
        previousImuLink.errorTerm.get(), nullptr,
        previousState.pose->parameters(),  previousState.speedAndBias->parameters(),
        nextState.pose->parameters(),  nextState.speedAndBias->parameters());

    OKVIS_ASSERT_TRUE_DBG(Exception,
                          previousState.pose->timestamp() == previousImuLink.errorTerm->t0(),
                          "inconsistent timestamps")
    OKVIS_ASSERT_TRUE_DBG(Exception,
                          nextState.pose->timestamp() == previousImuLink.errorTerm->t1(),
                          "inconsistent timestamps")

    // internal bookkeeping
    nextState.previousImuLink = previousImuLink;
    previousState.nextImuLink = previousImuLink;
  } else {
    // no-IMU mode (pseudo-IMU disabled): keep links empty.
    nextState.previousImuLink = ImuLink();
    previousState.nextImuLink = ImuLink();
  }

  // add remaining error terms of extrinsics.
  for (size_t i = 0; i < state.extrinsics.size(); ++i) {
    if (state.extrinsics.at(i)->fixed()) {
      continue;  // we never eliminate fixed blocks.
    }
    // only get rid of it, if it's a different estimate
    if (state.extrinsics.at(i)->id() == previousState.extrinsics.at(i)->id()) {
      continue;
    }

    OKVIS_THROW(Exception, "varying extrinsics not supported")
  }

  // remember the state correctly in anyStates
  AnyState& anyState = anyState_.at(stateId);
  const StateId keyframeId = refId;
  OKVIS_ASSERT_TRUE(Exception, keyframeId.value(), "no keyframe!")
  anyState.keyframeId = keyframeId;
  State& otherstate = states_.at(keyframeId);
  kinematics::Transformation T_Sk_W = otherstate.pose->estimate().inverse();
  anyState.T_Sk_S = T_Sk_W * states_[stateId].pose->estimate();
  anyState.v_Sk = T_Sk_W.C() * otherstate.speedAndBias->estimate().head<3>();

  // book-keeping
  OKVIS_ASSERT_TRUE(Exception,
                    states_.at(stateId).relativePoseLinks.size() == 0,
                    "relative pose links present")
  states_.erase(stateId);
  gpsStates_.erase(stateId); // if no GPS state, nothing happens
  gpsReInitStates_.erase(stateId);
  gpsInitMap_.erase(stateId);

  return true;
}

bool ViGraphEstimator::mergeLandmark(LandmarkId fromId, LandmarkId intoId,
                                     std::map<StateId, MultiFramePtr> &multiFrames)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, landmarks_.count(fromId), "Landmark ID not found")
  OKVIS_ASSERT_TRUE_DBG(Exception, landmarks_.count(intoId), "Landmark ID not found")

  Landmark & fromLandmark = landmarks_.at(fromId);
  std::map<KeypointIdentifier, Observation> observations = fromLandmark.observations;
  for(auto observation : observations) {
    // remember loss function
    bool useLoss = false;
    if(problem_->GetLossFunctionForResidualBlock(observation.second.residualBlockId)) {
      useLoss = true;
    }

    // now remove
    removeObservation(observation.first);

    // add again
    State & state = states_.at(StateId(observation.first.frameId));
    observation.second.residualBlockId = problem_->AddResidualBlock(
        observation.second.errorTerm.get(), useLoss ? cauchyLossFunctionPtr_.get() : nullptr,
        state.pose->parameters(), landmarks_.at(intoId).hPoint->parameters(),
        state.extrinsics.at(observation.first.cameraIndex)->parameters());
    observation.second.landmarkId = intoId;

    // remember everywhere
    observations_[observation.first] = observation.second;
    landmarks_.at(intoId).observations[observation.first] = observation.second;
    state.observations[observation.first] = observation.second;

    multiFrames.at(StateId(observation.first.frameId))->setLandmarkId(
          observation.first.cameraIndex, observation.first.keypointIndex, intoId.value());
  }

  // also actually remove landmark
  OKVIS_ASSERT_TRUE_DBG(Exception, fromLandmark.observations.size() == 0, "observations present")
  removeLandmark(fromId);
  //checkObservations();

  return true;
}

bool ViGraphEstimator::freezePosesUntil(StateId stateId, bool removeInCeres)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(stateId), "State ID not found")
  bool first = true;
  for(auto iter = states_.find(stateId); ; --iter) {
    if(iter->second.pose->fixed()) {
      if(removeInCeres) {
        if(problem_->HasParameterBlock(iter->second.pose->parameters())) {
          problem_->RemoveParameterBlock(iter->second.pose->parameters());
        }
      }
      break;
    }
    iter->second.pose->setFixed(true);
    if(first || !removeInCeres) {
      problem_->SetParameterBlockConstant(iter->second.pose->parameters());
      first = false;
    } else {
      if(problem_->HasParameterBlock(iter->second.pose->parameters())) {
        problem_->RemoveParameterBlock(iter->second.pose->parameters());
      }
    }
    if(iter==states_.begin()) {
      break;
    }
  }
  return true;
}

bool ViGraphEstimator::unfreezePosesFrom(StateId stateId)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(stateId), "State ID not found")
  for(auto riter = states_.rbegin(); riter != states_.rend(); ++riter) {
    riter->second.pose->setFixed(false);
    problem_->SetParameterBlockVariable(riter->second.pose->parameters());
    if(riter->first == stateId) {
      break;
    }
  }
  return true;
}

bool ViGraphEstimator::freezeSpeedAndBiasesUntil(StateId stateId, bool removeInCeres)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(stateId), "State ID not found")
  bool first = true;
  for(auto iter = states_.find(stateId); ; --iter) {
    if(iter->second.speedAndBias->fixed()) {
      if(removeInCeres) {
        if(problem_->HasParameterBlock(iter->second.speedAndBias->parameters())) {
          problem_->RemoveParameterBlock(iter->second.speedAndBias->parameters());
        }
      }
      break;
    }
    iter->second.speedAndBias->setFixed(true);
    if(first || !removeInCeres) {
      problem_->SetParameterBlockConstant(iter->second.speedAndBias->parameters());
      first = false;
    } else {
      if(problem_->HasParameterBlock(iter->second.speedAndBias->parameters())) {
        problem_->RemoveParameterBlock(iter->second.speedAndBias->parameters());
      }
    }
    if(iter==states_.begin()) {
      break;
    }
  }
  return true;
}

bool ViGraphEstimator::unfreezeSpeedAndBiasesFrom(StateId stateId)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(stateId), "State ID not found")
  for(auto riter = states_.rbegin(); riter != states_.rend(); ++riter) {
    riter->second.speedAndBias->setFixed(false);
    problem_->SetParameterBlockVariable(riter->second.speedAndBias->parameters());
    if(riter->first == stateId) {
      break;
    }
  }
  return true;
}

bool ViGraphEstimator::freezeExtrinsicsUntil(StateId stateId, bool removeInCeres)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(stateId), "State ID not found")
  OKVIS_ASSERT_TRUE(Exception, !removeInCeres, "not supported")
  for(auto iter = states_.find(stateId); ; --iter) {
    for(size_t i=0; i<iter->second.extrinsics.size(); ++i) {
      if(iter->second.extrinsics.at(i)->fixed()) {
        break;
      }
      iter->second.extrinsics.at(i)->setFixed(true);
      problem_->SetParameterBlockConstant(iter->second.extrinsics.at(i)->parameters());
    }
    if(iter==states_.begin()) {
      break;
    }
  }
  return true;
}

bool ViGraphEstimator::unfreezeExtrinsicsFrom(StateId stateId)
{
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.count(stateId), "State ID not found")
  for(auto riter = states_.rbegin(); riter != states_.rend(); ++riter) {
    for(size_t i=0; i<riter->second.extrinsics.size(); ++i) {
      riter->second.extrinsics.at(i)->setFixed(false);
      problem_->SetParameterBlockVariable(riter->second.extrinsics.at(i)->parameters());
    }
    if(riter->first == stateId) {
      break;
    }
  }
  return true;
}

bool ViGraphEstimator::convertToPoseGraphMst(
    const std::set<StateId> & states,
    const std::set<StateId> & statesToConsider,
    std::vector<PoseGraphEdge> * createdPoseGraphEdges,
    std::vector<std::pair<StateId,StateId>> * removedTwoPoseErrors,
    std::vector<KeypointIdentifier> * removedObservations)
{
  // first build the MST
  buildMst(statesToConsider);
  if(mstEdges_.empty()) {
    return false; // nothing to do...
  }

  // get number of edges per node
  std::map<uint64_t, size_t> numEdges;
  for(auto edge : mstEdges_) {
    const uint64_t idFirst = mstFrameIds_.at(size_t(edge.first));
    const uint64_t idSecond = mstFrameIds_.at(size_t(edge.second));
    if(!numEdges.count(idFirst)) {
      numEdges[idFirst] = 1;
    } else {
      numEdges.at(idFirst)++;
    }
    if(!numEdges.count(idSecond)) {
      numEdges[idSecond] = 1;
    } else {
      numEdges.at(idSecond)++;
    }
  }
  std::vector<std::pair<uint64, uint64>> edgesToCreate;
  // create as many two pose links as there are in the MST
  // find connected edges
  for(auto edge : mstEdges_) {
    const uint64_t idFirst = mstFrameIds_.at(size_t(edge.first));
    const uint64_t idSecond = mstFrameIds_.at(size_t(edge.second));
    if(states.count(StateId(idFirst)) || states.count(StateId(idSecond))) {
      edgesToCreate.push_back(edge);
    }
  }

  // always add the longest-term edge
  const StateId idNewest(mstFrameIds_.back());
  const StateId idOldest(mstFrameIds_.front());
  if(states.count(idOldest)) {
    if(covisibilities(idNewest, idOldest) >= 2 && idNewest!=idOldest) {
      bool alreadyCreated = false;
      for(auto edge : edgesToCreate) {
        if(edge.first == mstGraphIdxs_.at(idOldest.value())
           && edge.second == mstGraphIdxs_.at(idNewest.value())) {
          alreadyCreated = true;
          break;
        }
        if(edge.first == mstGraphIdxs_.at(idNewest.value())
           && edge.second == mstGraphIdxs_.at(idOldest.value())) {
          alreadyCreated = true;
          break;
        }
      }
      if(!alreadyCreated) {
        edgesToCreate.push_back(std::make_pair(
                                  mstGraphIdxs_.at(idOldest.value()),
                                  mstGraphIdxs_.at(idNewest.value())));
        if(!numEdges.count(idOldest.value())) {
          numEdges[idOldest.value()] = 1;
        } else {
          numEdges.at(idOldest.value())++;
        }
        if(!numEdges.count(idNewest.value())) {
          numEdges[idNewest.value()] = 1;
        } else {
          numEdges.at(idNewest.value())++;
        }
      }
    }
  }

  // make edges
  for(auto edge : edgesToCreate) {

    // create the link
    TwoPoseLink twoPoseLink;
    StateId referenceStateId =
        StateId(std::min(mstFrameIds_.at(edge.first), mstFrameIds_.at(edge.second)));
    StateId otherStateId =
        StateId(std::max(mstFrameIds_.at(edge.first), mstFrameIds_.at(edge.second)));
    if (cameraParametersVec_.at(0).online_calibration.do_extrinsics) {
      twoPoseLink.errorTerm.reset(
        new ceres::TwoPoseExtrinsicsGraphError(referenceStateId, otherStateId,
                                               cameraParametersVec_.size()));
    } else {
      twoPoseLink.errorTerm.reset(
        new ceres::TwoPoseStandardGraphError(referenceStateId, otherStateId,
                                             cameraParametersVec_.size()));
    }
    twoPoseLink.state0 = referenceStateId;
    twoPoseLink.state1 = otherStateId;
    State & referenceState = states_.at(referenceStateId);
    State & otherState = states_.at(otherStateId);
    OKVIS_ASSERT_TRUE_DBG(Exception, referenceState.isKeyframe, "state must be KF")
    OKVIS_ASSERT_TRUE_DBG(Exception, otherState.isKeyframe, "state must be KF")

    // check if there is already a link and convert it to observations (rare but can happen)
    if(referenceState.twoPoseLinks.count(otherStateId)) {
      std::vector<ceres::TwoPoseGraphError::Observation> obs;
      std::vector<KeypointIdentifier> dup;
      referenceState.twoPoseLinks.at(otherStateId).errorTerm->convertToReprojectionErrors(obs, dup);
      for(auto ob : obs) {
        if(ob.isDuplication) {
          ob.reprojectionError->setInformation(ob.reprojectionError->information());
        }
        twoPoseLink.errorTerm->addObservation(ob.keypointIdentifier, ob.reprojectionError,
                                              ob.lossFunction, ob.pose, ob.hPoint, ob.extrinsics,
                                              ob.isDuplication);
      }
      // remove from problem
      removeResidualBlockIfPresent(problem_.get(),
                                   referenceState.twoPoseLinks.at(otherStateId).residualBlockId);

      // remove from book-keeping
      referenceState.twoPoseLinks.erase(otherStateId);
      otherState.twoPoseLinks.erase(referenceStateId);
      if(removedTwoPoseErrors) {
        removedTwoPoseErrors->push_back(std::pair<StateId,StateId>(referenceStateId, otherStateId));
      }
      OKVIS_ASSERT_TRUE_DBG(Exception,
                            referenceState.twoPoseLinks.count(otherStateId) == 0,
                            "two pose links still present")
    }

    // determine whether to keep observations in the frames
    bool keepReferenceState = (numEdges.at(referenceStateId.value()) > 1);
    bool keepOtherState = (numEdges.at(otherStateId.value()) > 1);
    if(!states.count(referenceStateId)) { // keep if current keyframe...
      keepReferenceState = true;
    }
    if(!states.count(otherStateId)) { // keep if current keyframe...
      keepOtherState = true;
    }

    // find the landmarks observed in *both* frames
    std::map<KeypointIdentifier, Observation> referenceObservations = referenceState.observations;
    std::set<uint64_t> referenceLandmarks;
    for(auto observation : referenceObservations) {
      referenceLandmarks.insert(observation.second.landmarkId.value());
    }
    std::map<KeypointIdentifier, Observation> otherObservations = otherState.observations;
    std::set<uint64_t> otherLandmarks;
    for(auto observation : otherObservations) {
      otherLandmarks.insert(observation.second.landmarkId.value());
    }
    std::set<uint64_t> landmarksConsidered1;
    std::set_intersection(referenceLandmarks.begin(), referenceLandmarks.end(),
                          otherLandmarks.begin(), otherLandmarks.end(),
                          std::inserter(landmarksConsidered1,landmarksConsidered1.begin()));

    // find an adaptive threshold for badly observable depth
    std::vector<std::pair<double, LandmarkId>> qualities;
    for(auto lm : landmarksConsidered1) {
      qualities.push_back(std::pair<double, LandmarkId>(
                            landmarks_.at(LandmarkId(lm)).quality, LandmarkId(lm)));
    }
    //double qualityThreshold = 0.0001;
    std::set<uint64_t> landmarksConsidered;
    if(qualities.size()>=10) {
      std::sort(qualities.begin(),qualities.end());
    }
    for(auto q : qualities) {
      landmarksConsidered.insert(q.second.value());
    }

    // add observations to both states and remove them in the graph
    for(auto observation : referenceObservations) {
      Landmark & landmark = landmarks_.at(observation.second.landmarkId);
      // check if observation needs to be considered
      if(landmarksConsidered.count(observation.second.landmarkId.value())==0) {
        if(!keepReferenceState) {
          removeObservation(observation.first);
          removedObservations->push_back(observation.first);
        }
        continue;
      }
      if(keepReferenceState) {
        // half the information
        // (note that TwoPoseError::addObservation will clone this reprojection error)
        observation.second.errorTerm->setInformation(
              observation.second.errorTerm->information());
      }
      twoPoseLink.errorTerm->addObservation(
            observation.first, observation.second.errorTerm, cauchyLossFunctionPtr_.get(),
            referenceState.pose, landmark.hPoint,
            referenceState.extrinsics.at(observation.first.cameraIndex), keepReferenceState);
      if(!keepReferenceState) {
        // we remove the observation completely
        removeObservation(observation.first);
        removedObservations->push_back(observation.first);
      }
    }
    for(auto observation : otherObservations) {
      Landmark & landmark = landmarks_.at(observation.second.landmarkId);
      // check if observation needs to be considered
      if(landmarksConsidered.count(observation.second.landmarkId.value())==0) {
        if(!keepOtherState) {
          removeObservation(observation.first);
          removedObservations->push_back(observation.first);
        }
        continue;
      }
      if(keepOtherState) {
        // half the information
        // (note that TwoPoseError::addObservation will clone this reprojection error)
        observation.second.errorTerm->setInformation(
              observation.second.errorTerm->information());
      }
      twoPoseLink.errorTerm->addObservation(
            observation.first, observation.second.errorTerm, cauchyLossFunctionPtr_.get(),
            otherState.pose, landmark.hPoint,
            otherState.extrinsics.at(observation.first.cameraIndex), keepOtherState);
      if(!keepOtherState) {
        // we remove the observation completely
        removeObservation(observation.first);
        removedObservations->push_back(observation.first);
      }
    }

    // compute
    if(landmarksConsidered.size()>0) {
      twoPoseLink.errorTerm->compute();

      // add to graph
      if (cameraParametersVec_.at(0).online_calibration.do_extrinsics) {
        std::vector<double *> pars;
        pars.push_back(referenceState.pose->parameters());
        pars.push_back(otherState.pose->parameters());
        for (const auto &extrinsics : referenceState.extrinsics) {
          pars.push_back(extrinsics->parameters());
        }
        twoPoseLink.residualBlockId = problem_->AddResidualBlock(
          std::static_pointer_cast<ceres::TwoPoseExtrinsicsGraphError>(twoPoseLink.errorTerm).get(),
          nullptr,pars);
      } else {
        twoPoseLink.residualBlockId = problem_->AddResidualBlock(
          std::static_pointer_cast<ceres::TwoPoseStandardGraphError>(twoPoseLink.errorTerm).get(),
          nullptr,
          referenceState.pose->parameters(),
          otherState.pose->parameters());
      }

      OKVIS_ASSERT_TRUE_DBG(Exception,
                            referenceState.twoPoseLinks.count(otherStateId) == 0,
                            "two pose links present, ID " << referenceStateId.value() << "<->"
                                                          << otherStateId.value())
      OKVIS_ASSERT_TRUE_DBG(Exception,
                            otherState.twoPoseLinks.count(referenceStateId) == 0,
                            "two pose links present, ID " << referenceStateId.value() << "<->"
                                                          << otherStateId.value())

      // book-keeping
      referenceState.twoPoseLinks[otherStateId] = twoPoseLink;
      otherState.twoPoseLinks[referenceStateId] = twoPoseLink;

      // also remember we got rid of one of the MST edges
      numEdges.at(referenceStateId.value())--;
      numEdges.at(otherStateId.value())--;

      // assign output if required
      if(createdPoseGraphEdges) {
        createdPoseGraphEdges->push_back(
              PoseGraphEdge{twoPoseLink.errorTerm, referenceStateId, otherStateId});
      }
    } else {
      // do nothing, just remember we got rid of one of the MST edges
      numEdges.at(referenceStateId.value())--;
      numEdges.at(otherStateId.value())--;
    }
  }

  return true;
}

bool ViGraphEstimator::obtainPoseGraphMst(
    std::vector<ViGraphEstimator::PoseGraphEdge> &poseGraphEdges)
{
  // first get all the covisibilities
  buildMst(visibleFrames_, false);
  OKVIS_ASSERT_TRUE_DBG(Exception, !mstEdges_.empty() ,"MST not created properly")

  // since this will convert (or remove) all observations, we keep track of the duplications in a
  // local bookkeeping map.
  std::map<KeypointIdentifier, double> weights;

  // get number of edges per node
  std::map<uint64_t, size_t> numEdges;
  for(auto edge : mstEdges_) {
    const uint64_t idFirst = mstFrameIds_.at(size_t(edge.first));
    const uint64_t idSecond = mstFrameIds_.at(size_t(edge.second));
    if(!numEdges.count(idFirst)) {
      numEdges[idFirst] = 1;
    } else {
      numEdges.at(idFirst)++;
    }
    if(!numEdges.count(idSecond)) {
      numEdges[idSecond] = 1;
    } else {
      numEdges.at(idSecond)++;
    }
  }
  std::vector<std::pair<uint64, uint64>> edgesToCreate;
  for(auto edge : mstEdges_) {
    const uint64_t idFirst = mstFrameIds_.at(size_t(edge.first));
    const uint64_t idSecond = mstFrameIds_.at(size_t(edge.second));
    if(visibleFrames_.count(StateId(idFirst)) || visibleFrames_.count(StateId(idSecond))) {
      edgesToCreate.push_back(edge);
    }
  }

  // make edges
  for(auto edge : edgesToCreate) {
    // create the link
    TwoPoseLink twoPoseLink;
    StateId referenceStateId =
        StateId(std::min(mstFrameIds_.at(edge.first), mstFrameIds_.at(edge.second)));
    StateId otherStateId =
        StateId(std::max(mstFrameIds_.at(edge.first), mstFrameIds_.at(edge.second)));
    if (cameraParametersVec_.at(0).online_calibration.do_extrinsics) {
      twoPoseLink.errorTerm.reset(
        new ceres::TwoPoseExtrinsicsGraphError(referenceStateId, otherStateId,
                                               cameraParametersVec_.size()));
    } else {
      twoPoseLink.errorTerm.reset(
        new ceres::TwoPoseStandardGraphError(referenceStateId, otherStateId,
                                             cameraParametersVec_.size()));
    }
    State & referenceState = states_.at(referenceStateId);
    State & otherState = states_.at(otherStateId);

    // determine whether to keep observations in the frames
    bool keepReferenceState = (numEdges.at(referenceStateId.value())>1);
    bool keepOtherState = (numEdges.at(otherStateId.value())>1);
    if(!visibleFrames_.count(referenceStateId)) { // keep if current keyframe...
      keepReferenceState = true;
    }
    if(!visibleFrames_.count(otherStateId)) { // keep if current keyframe...
      keepOtherState = true;
    }

    // find the landmarks observed in *both* frames
    std::map<KeypointIdentifier, Observation> referenceObservations = referenceState.observations;
    std::set<uint64_t> referenceLandmarks;
    for(auto observation : referenceObservations) {
      referenceLandmarks.insert(observation.second.landmarkId.value());
    }
    std::map<KeypointIdentifier, Observation> otherObservations = otherState.observations;
    std::set<uint64_t> otherLandmarks;
    for(auto observation : otherObservations) {
      otherLandmarks.insert(observation.second.landmarkId.value());
    }
    std::set<uint64_t> landmarksConsidered;
    std::set_intersection(referenceLandmarks.begin(), referenceLandmarks.end(),
                          otherLandmarks.begin(), otherLandmarks.end(),
                          std::inserter(landmarksConsidered,landmarksConsidered.begin()));

    // add observations to both states and remove them in the graph
    for(auto observation : referenceObservations) {
      Landmark & landmark = landmarks_.at(observation.second.landmarkId);
      // check if observation needs to be considered
      if(landmarksConsidered.count(observation.second.landmarkId.value())==0) {
        continue;
      }
      twoPoseLink.errorTerm->addObservation(
            observation.first, observation.second.errorTerm, cauchyLossFunctionPtr_.get(),
            referenceState.pose, landmark.hPoint,
            referenceState.extrinsics.at(observation.first.cameraIndex), keepReferenceState,
            1.0);
    }
    for(auto observation : otherObservations) {
      Landmark & landmark = landmarks_.at(observation.second.landmarkId);
      // check if observation needs to be considered
      if(landmarksConsidered.count(observation.second.landmarkId.value())==0) {
        continue;
      }
      twoPoseLink.errorTerm->addObservation(
            observation.first, observation.second.errorTerm, cauchyLossFunctionPtr_.get(),
            otherState.pose, landmark.hPoint,
            otherState.extrinsics.at(observation.first.cameraIndex), keepOtherState, 1.0);
    }

    // compute
    if(landmarksConsidered.size()>0) {
      twoPoseLink.errorTerm->compute();

      // also remember we got rid of one of the MST edges
      numEdges.at(referenceStateId.value())--;
      numEdges.at(otherStateId.value())--;

      // assign output if required
      poseGraphEdges.push_back(
        PoseGraphEdge{twoPoseLink.errorTerm, referenceStateId, otherStateId});
    } else {
      // do nothing, just remember we got rid of one of the MST edges
      numEdges.at(referenceStateId.value())--;
      numEdges.at(otherStateId.value())--;
    }
  }

  return true;
}

bool ViGraphEstimator::addExternalTwoPoseLink(
    const std::shared_ptr<ceres::TwoPoseGraphErrorConst> & twoPoseError,
    StateId referenceId, StateId otherId) {
  // create the link
  TwoPoseConstLink twoPoseConstLink;
  twoPoseConstLink.errorTerm = twoPoseError;
  State & referenceState = states_.at(referenceId);
  State & otherState = states_.at(otherId);
  twoPoseConstLink.state0 = referenceId;
  twoPoseConstLink.state1 = otherId;

  OKVIS_ASSERT_TRUE_DBG(
        Exception, !referenceState.twoPoseConstLinks.count(otherId)
        && !otherState.twoPoseConstLinks.count(referenceId),
        "duplicate two pose error, ID "<<otherId.value() << "<->" << referenceId.value())

  // add to graph
  if (cameraParametersVec_.at(0).online_calibration.do_extrinsics) {
    std::vector<double *> pars;
    pars.push_back(referenceState.pose->parameters());
    pars.push_back(otherState.pose->parameters());
    for (const auto &extrinsics : referenceState.extrinsics) {
      pars.push_back(extrinsics->parameters());
    }
    twoPoseConstLink.residualBlockId
      = problem_->AddResidualBlock(
        std::static_pointer_cast<ceres::TwoPoseExtrinsicsGraphErrorConst>(
          twoPoseConstLink.errorTerm).get(), nullptr, pars);
  } else {
    twoPoseConstLink.residualBlockId
      = problem_->AddResidualBlock(std::static_pointer_cast<ceres::TwoPoseStandardGraphErrorConst>(
          twoPoseConstLink.errorTerm).get(), nullptr, referenceState.pose->parameters(),
          otherState.pose->parameters());
  }

  // book-keeping
  referenceState.twoPoseConstLinks[otherId] = twoPoseConstLink;
  otherState.twoPoseConstLinks[referenceId] = twoPoseConstLink;
  return true;
}

bool ViGraphEstimator::removeTwoPoseConstLinks(StateId convertStateId) {
  // undo pose graph errors into observations
  const std::map<StateId, TwoPoseConstLink> & poseGraphErrorTerms =
      states_.at(convertStateId).twoPoseConstLinks;
  for(auto iter=poseGraphErrorTerms.begin(); iter!=poseGraphErrorTerms.end(); ++iter) {

    // remove from book-keeping in other frames *before* converting
    StateId stateId = iter->first;

    // remove links in connected states
    OKVIS_ASSERT_TRUE_DBG(Exception, states_.at(stateId).twoPoseConstLinks.count(convertStateId),
                          "no two pose const links present at ID " << convertStateId.value())
    states_.at(stateId).twoPoseConstLinks.erase(convertStateId);

    // remove from graph
    removeResidualBlockIfPresent(problem_.get(), iter->second.residualBlockId);
  }

  // erase all pose graph errors for this frame
  states_.at(convertStateId).twoPoseConstLinks.clear();

  return true;
}

bool ViGraphEstimator::removeTwoPoseConstLink(StateId pose_i, StateId pose_j)
{
  // remove links in connected states
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.at(pose_i).twoPoseConstLinks.count(pose_j),
                        "two pose link does not exist")
  OKVIS_ASSERT_TRUE_DBG(Exception, states_.at(pose_j).twoPoseConstLinks.count(pose_i),
                        "two pose link does not exist")
  states_.at(pose_i).twoPoseConstLinks.erase(pose_j);
  removeResidualBlockIfPresent(problem_.get(),
                               states_.at(pose_j).twoPoseConstLinks.at(pose_i).residualBlockId);
  states_.at(pose_j).twoPoseConstLinks.erase(pose_i);
  return true;
}

int ViGraphEstimator::convertToObservations(
    StateId convertStateId, std::set<LandmarkId> *createdLandmarks,
    std::set<StateId> *connectedStates,
    std::vector<ceres::TwoPoseGraphError::Observation> *allObservations)
{

  // undo pose graph errors into observations
  std::map<StateId, TwoPoseLink> & poseGraphErrorTerms =
      states_.at(convertStateId).twoPoseLinks;
  int ctr = 0;
  for(auto iter=poseGraphErrorTerms.begin(); iter!=poseGraphErrorTerms.end(); ++iter) {

    // remove from book-keeping in other frames *before* converting
    std::vector<StateId> stateIds;
    stateIds.push_back(iter->second.errorTerm->referencePoseId());
    stateIds.push_back(iter->second.errorTerm->otherPoseId());

    // remove links in connected states
    if(iter->second.errorTerm->referencePoseId() != convertStateId) {
      StateId stateId = iter->second.errorTerm->referencePoseId();
      if(connectedStates) {
        connectedStates->insert(stateId);  // remember poses if requested
      }
      states_.at(stateId).twoPoseLinks.erase(convertStateId);
    }
    if(iter->second.errorTerm->otherPoseId() != convertStateId) {
      StateId stateId = iter->second.errorTerm->otherPoseId();
      if(connectedStates) {
        connectedStates->insert(stateId);  // remember poses if requested
      }
      states_.at(stateId).twoPoseLinks.erase(convertStateId);
    }

    // convert back to observations and get them
    std::vector<ceres::TwoPoseGraphError::Observation> observations;
    std::vector<KeypointIdentifier> duplicates;
    iter->second.errorTerm->convertToReprojectionErrors(observations, duplicates);

    // add observations and landmarks if needed
    for(size_t i=0; i<observations.size(); ++i) {
      const ceres::TwoPoseGraphError::Observation & obs = observations.at(i);

      if(observations_.count(obs.keypointIdentifier)) {
        // duplication. Just double existing information?
        /// \todo think about re-merging in case the landmark ID has been changed. Very rare though.
        continue;
      }

      LandmarkId landmarkId(obs.hPoint->id());
      if(landmarks_.count(landmarkId) == 0) {
        addLandmark(landmarkId, obs.hPoint->estimate(), obs.hPoint->initialized());
      }
      // remember that this can be used for loop closure matching
      if(createdLandmarks) {
        createdLandmarks->insert(landmarkId);
      }

      // add observation
      const bool useCauchy = obs.lossFunction != nullptr;
      addExternalObservation(obs.reprojectionError, landmarkId,
                             obs.keypointIdentifier, useCauchy);
      if(allObservations) {
        allObservations->push_back(observations.at(i));
      }

      ctr++;
    }

    // remove from graph
    removeResidualBlockIfPresent(problem_.get(), iter->second.residualBlockId);
  }

  // erase all pose graph errors for this frame
  poseGraphErrorTerms.clear();

  return ctr;
}

bool ViGraphEstimator::removeSpeedAndBiasPrior(StateId stateId)
{
  if(states_.at(stateId).speedAndBiasPrior.errorTerm) {
    removeResidualBlockIfPresent(problem_.get(),
                                 states_.at(stateId).speedAndBiasPrior.residualBlockId);
    states_.at(stateId).speedAndBiasPrior.errorTerm.reset();
    return true;
  }
  return false;
}

void ViGraphEstimator::clear()
{
  mstFrameIds_.clear(); // MST frame IDs.
  mstGraphIdxs_.clear(); // MST graph indices.
  mstEdges_.clear(); // MST edges.
  states_.clear(); // Store all states.
  landmarks_.clear(); // Contains all current landmarks.
  observations_.clear(); // Contains all observations.
  groundNormalCtrlPts_.clear();
  groundNormalLinearizedMarginalPriors_.clear();

  // The ceres problem
  ::ceres::Problem::Options problemOptions;
  problemOptions.manifold_ownership =
      ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
  problemOptions.loss_function_ownership =
      ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
  problemOptions.cost_function_ownership =
      ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
  problem_.reset(new ::ceres::Problem(problemOptions));

  coObservationCounts_.clear(); // Covisibilities cached.

  // If computeCovisibilities was called.
  // Init with true since no observations in the beginning.
  covisibilitiesComputed_ = true;
  visibleFrames_.clear(); // Currently visible frames.

  anyState_.clear(); // All states (including non-keyframes).
}

int ViGraphEstimator::buildMst(const std::set<StateId> &states, bool keyframesOnly)
{
  // make sure covisibilities are computed
  const bool success0 = computeCovisibilities();
  OKVIS_ASSERT_TRUE(Exception, success0, "covisibilities could not be computed")

  mstFrameIds_.clear();
  mstGraphIdxs_.clear();
  mstEdges_.clear();

  // build MST
  // fill graph idx to frame id
  int ctr = 0;
  for(auto val : states) {
    mstFrameIds_.push_back(val.value());
    mstGraphIdxs_[val.value()] = size_t(ctr);
    ++ctr;
  }

  // create graph and fill co-observations
  int n2 = 0;
  for(auto i0 = coObservationCounts_.begin(); i0!=coObservationCounts_.end(); ++i0) {
    for(auto i1 = i0->second.begin(); i1!=i0->second.end(); ++i1) {
      bool considerFrame;
      if(keyframesOnly) {
        considerFrame = isKeyframe(StateId(i0->first)) && isKeyframe(StateId(i1->first));
      } else {
        considerFrame = true;
      }
      if(considerFrame && mstGraphIdxs_.count(i0->first) && mstGraphIdxs_.count(i1->first)) {
        n2++;
      }
    }
  }
  MstGraph graph(int(mstGraphIdxs_.size()), n2);
  for(auto i0 = coObservationCounts_.begin(); i0!=coObservationCounts_.end(); ++i0) {
    for(auto i1 = i0->second.begin(); i1!=i0->second.end(); ++i1) {
      bool considerFrame;
      if(keyframesOnly) {
        considerFrame = isKeyframe(StateId(i0->first)) && isKeyframe(StateId(i1->first));
      } else {
        considerFrame = true;
      }
      if(considerFrame && mstGraphIdxs_.count(i0->first) && mstGraphIdxs_.count(i1->first)) {
        const size_t id0 = mstGraphIdxs_.at(i0->first);
        const size_t id1 =mstGraphIdxs_.at(i1->first);
        int weight = -i1->second;
        graph.addEdge(int(id0), int(id1), weight);
      }
    }
  }

  // solve MST
  const bool success = graph.kruskalMst(mstEdges_)>0;
  return success;
}

void ViGraphEstimator::checkSynchedStates(const ViGraphEstimator & other) const
{
  for(auto iter = other.states_.begin(); iter != other.states_.end(); ++iter) {
    OKVIS_ASSERT_TRUE(Exception, states_.count(iter->first) != 0, "inconsistent states")
    const State & otherState = iter->second;
    const State & thisState = states_.at(iter->first);
    OKVIS_ASSERT_TRUE(Exception, thisState.isKeyframe == otherState.isKeyframe,
                      "not same keyframe info")
    OKVIS_ASSERT_TRUE(
          Exception, thisState.pose->estimate().T().isApprox(otherState.pose->estimate().T()),
          "pose difference "<<iter->first.value()<<", Delta_r=" <<
          (thisState.pose->estimate().r()-otherState.pose->estimate().r()).transpose()
           << ", Delta_q=" <<
          (thisState.pose->estimate().q()*otherState.pose->estimate().q().inverse())
          .coeffs().transpose())
    OKVIS_ASSERT_TRUE(
          Exception,
          thisState.speedAndBias->estimate().isApprox(otherState.speedAndBias->estimate()),
          "speed and bias difference")
  }
}

bool ViGraphEstimator::isObservationlessSynched(const ViGraphEstimator & other) const
{
  for(auto iter = other.states_.begin(); iter != other.states_.end(); ++iter) {
    if(states_.count(iter->first) == 0) {
      std::cout << "inconsistent states" << std::endl;
      return false;
    }
    const State & otherState = iter->second;
    const State & thisState = states_.at(iter->first);
    if(thisState.isKeyframe != otherState.isKeyframe) {
      std::cout << "not same keyframe info" << std::endl;
      return false;
    }
    if(thisState.twoPoseLinks.size() != otherState.twoPoseLinks.size()) {
      if(thisState.twoPoseConstLinks.size() != otherState.twoPoseLinks.size()
         && thisState.twoPoseLinks.size() != otherState.twoPoseConstLinks.size()) {
        std::cout << "inconsistent two pose links ID=" << iter->first.value() << std::endl;
        return false;
      }
    }
    if(thisState.relativePoseLinks.size() != otherState.relativePoseLinks.size()) {
      std::cout << "inconsistent relative pose links ID=" << iter->first.value() << std::endl;
      return false;
    }

    if(!thisState.pose->estimate().T().isApprox(otherState.pose->estimate().T())) {
      std::cout << "pose difference "<<iter->first.value()<<", Delta_r="
                << (thisState.pose->estimate().r()-otherState.pose->estimate().r()).transpose()
                << ", Delta_q="
                << (thisState.pose->estimate().q()*otherState.pose->estimate().q().inverse())
                   .coeffs().transpose() << std::endl;
      return false;
    }
    if(!thisState.speedAndBias->estimate().isApprox(otherState.speedAndBias->estimate())) {
      std::cout << "speed and bias difference" << std::endl;
      return false;
    }
  }
  return true;
}

bool ViGraphEstimator::isSynched(const ViGraphEstimator & other) const
{
  // sanity checks
  if(observations_.size() != other.observations_.size()) {
    std::cout << "different number of observations" << std::endl;
    return false;
  }
  for(const auto& obs : observations_) {
    if(!other.observations_.count(obs.first)) {
      std::cout << "inconsistent observations 1 " << observations_.size()
                << " "<< other.observations_.size() << std::endl;
      return false;
    }
  }
  for(const auto& obs : other.observations_) {
    if(!observations_.count(obs.first)) {
      std::cout << "inconsistent observations 2" << observations_.size()
                << " "<< other.observations_.size() << std::endl;
      return false;
    }
    if(!observations_.at(obs.first).errorTerm->information().isApprox(
         obs.second.errorTerm->information())) {
      std::cout << "inconsistent observation information \n"
                << observations_.at(obs.first).errorTerm->information() << "\n"
                << obs.second.errorTerm->information() << std::endl;
      return false;
    }
  }

  int noErrorTerms = 0;

  for(const auto & lm : landmarks_) {
    if(!other.landmarks_.count(lm.first)) {
      std::cout << "inconsistent landmarks" << std::endl;
      return false;
    }
    for(const auto &obs : other.landmarks_.at(lm.first).observations) {
      if(!lm.second.observations.count(obs.first)) {
        std::cout << "inconsistent observations 3" << std::endl;
        return false;
      }
      // also check actual reprojection errors
      Eigen::Vector2d err;
      const double* pars[3];
      pars[0] = other.states_.at(StateId(obs.first.frameId)).pose->parameters();
      pars[1] = other.landmarks_.at(lm.first).hPoint->parameters();
      pars[2] = other.states_.at(StateId(obs.first.frameId)).extrinsics.at(
            obs.first.cameraIndex)->parameters();
      obs.second.errorTerm->Evaluate(pars, err.data(), nullptr);
      const double r0 = err.transpose()*err;
      pars[0] = states_.at(StateId(obs.first.frameId)).pose->parameters();
      pars[1] = landmarks_.at(lm.first).hPoint->parameters();
      pars[2] = states_.at(StateId(obs.first.frameId)).extrinsics.at(
            obs.first.cameraIndex)->parameters();
      lm.second.observations.at(obs.first).errorTerm->Evaluate(pars, err.data(), nullptr);
      const double r1 = err.transpose()*err;
      noErrorTerms++;
      if(fabs(r0-r1)>1.0e-10) {
        std::cout << "inconsistent observations: deviating reprojection error" << std::endl;
        return false;
      }
    }
  }
  for(const auto& lm : other.landmarks_) {
    if(!landmarks_.count(lm.first)) {
      std::cout << "inconsistent landmarks" << std::endl;
      return false;
    }
    if(!landmarks_.at(lm.first).hPoint->estimate().isApprox(lm.second.hPoint->estimate())) {
      std::cout << "landmark difference " << lm.first.value() << std::endl;
      return false;
    }
    for(const auto& obs : landmarks_.at(lm.first).observations) {
      if(!lm.second.observations.count(obs.first)) {
        std::cout << lm.first.value() << " " << lm.second.observations.size()
                  << " " << landmarks_.at(lm.first).observations.size() << std::endl;
        std::cout << "inconsistent observations 4" << std::endl;
        return false;
      }
      // also check actual reprojection errors
      Eigen::Vector2d err;
      const double* pars[3];
      pars[0] = other.states_.at(StateId(obs.first.frameId)).pose->parameters();
      pars[1] = other.landmarks_.at(lm.first).hPoint->parameters();
      pars[2] = other.states_.at(StateId(obs.first.frameId)).extrinsics.at(
            obs.first.cameraIndex)->parameters();
      lm.second.observations.at(obs.first).errorTerm->Evaluate(pars, err.data(), nullptr);
      const double r0 = err.transpose()*err;
      pars[0] = states_.at(StateId(obs.first.frameId)).pose->parameters();
      pars[1] = landmarks_.at(lm.first).hPoint->parameters();
      pars[2] = states_.at(StateId(obs.first.frameId)).extrinsics.at(
            obs.first.cameraIndex)->parameters();
      obs.second.errorTerm->Evaluate(pars, err.data(), nullptr);
      const double r1 = err.transpose()*err;
      if(fabs(r0-r1)>1.0e-10) {
        std::cout << "inconsistent observations: deviating reprojection error" << std::endl;
        return false;
      }
    }
  }
  int noTwoPoseLinks = 0;
  for(auto iter = other.states_.begin(); iter != other.states_.end(); ++iter) {
    if(states_.count(iter->first) == 0) {
      std::cout << "inconsistent states" << std::endl;
      return false;
    }
    const State & otherState = iter->second;
    const State & thisState = states_.at(iter->first);
    if(thisState.isKeyframe != otherState.isKeyframe) {
      std::cout << "not same keyframe info" << std::endl;
      return false;
    }
    if(thisState.twoPoseLinks.size() != otherState.twoPoseLinks.size()) {
      if(thisState.twoPoseConstLinks.size() != otherState.twoPoseLinks.size()
         && thisState.twoPoseLinks.size() != otherState.twoPoseConstLinks.size()) {
        std::cout << "inconsistent two pose links ID=" << iter->first.value() << std::endl;
        return false;
      }
      // also check error term
      std::vector<ceres::ErrorInterface*> thisErrors;
      std::vector<StateId> thisP0, thisP1, otherP0, otherP1;
      std::vector<ceres::ErrorInterface*> otherErrors;
      for(const auto& thisLink : thisState.twoPoseLinks) {
        thisErrors.push_back(thisLink.second.errorTerm.get());
        thisP0.push_back(thisLink.second.state0);
        thisP1.push_back(thisLink.second.state1);
      }
      for(const auto& thisLink : thisState.twoPoseConstLinks) {
        thisErrors.push_back(thisLink.second.errorTerm.get());
        thisP0.push_back(thisLink.second.state0);
        thisP1.push_back(thisLink.second.state1);
      }
      for(const auto& otherLink : otherState.twoPoseLinks) {
        otherErrors.push_back(otherLink.second.errorTerm.get());
        otherP0.push_back(otherLink.second.state0);
        otherP1.push_back(otherLink.second.state1);
      }
      for(const auto& otherLink : otherState.twoPoseConstLinks) {
        otherErrors.push_back(otherLink.second.errorTerm.get());
        otherP0.push_back(otherLink.second.state0);
        otherP1.push_back(otherLink.second.state1);
      }
      for(size_t i = 0; i<thisErrors.size(); ++i) {
        const double* pars[2];
        pars[0]=states_.at(thisP0[i]).pose->parameters();
        pars[1]=states_.at(thisP1[i]).pose->parameters();
        Eigen::Matrix<double,6,1> err;
        thisErrors[i]->EvaluateWithMinimalJacobians(pars, err.data(), nullptr, nullptr);
        const double r0 = err.transpose()*err;
        pars[0]=other.states_.at(otherP0[i]).pose->parameters();
        pars[1]=other.states_.at(otherP1[i]).pose->parameters();
        otherErrors[i]->EvaluateWithMinimalJacobians(pars, err.data(), nullptr, nullptr);
        const double r1 = err.transpose()*err;
        noTwoPoseLinks++;
        if(fabs(r0-r1)>1.0e-10) {
          std::cout << "inconsistent two pose links: deviating error term" << std::endl;
          return false;
        }
      }
    }

    if(thisState.relativePoseLinks.size() != otherState.relativePoseLinks.size()) {
      std::cout << "inconsistent relative pose links ID=" << iter->first.value() << std::endl;
      return false;
    }

    if(!thisState.pose->estimate().T().isApprox(otherState.pose->estimate().T())) {
      std::cout << "pose difference "<<iter->first.value()<<", Delta_r="
                << (thisState.pose->estimate().r()-otherState.pose->estimate().r()).transpose()
                << ", Delta_q="
                << (thisState.pose->estimate().q()*otherState.pose->estimate().q().inverse())
                   .coeffs().transpose() << std::endl;
      return false;
    }
    if(!thisState.speedAndBias->estimate().isApprox(otherState.speedAndBias->estimate())) {
      std::cout << "speed and bias difference" << std::endl;
      return false;
    }

    // check IMU errors
    if(thisState.previousImuLink.errorTerm) {
      const double* pars[4];
      auto iterTmp = iter;
      iterTmp--;
      pars[0] = iterTmp->second.pose->parameters();
      pars[1] = iterTmp->second.speedAndBias->parameters();
      pars[2] = iter->second.pose->parameters();
      pars[3] = iter->second.speedAndBias->parameters();
      Eigen::Matrix<double,15,1> err;
      thisState.previousImuLink.errorTerm->Evaluate(pars,err.data(),nullptr);
      const double r0 = err.transpose()*err;
      otherState.previousImuLink.errorTerm->Evaluate(pars,err.data(),nullptr);
      const double r1 = err.transpose()*err;
      noErrorTerms++;
      if(fabs(r0-r1)>1.0e-10) {
        std::cout << "inconsistent imu error: " << otherState.previousImuLink.residualBlockId
                  << " deviating " << r0-r1 << std::endl;
        return false;
      }
    }

    // check priors
    if(thisState.posePrior.errorTerm) {
      const double* pars[1];
      pars[0] = iter->second.pose->parameters();
      Eigen::Matrix<double,6,1> err;
      thisState.posePrior.errorTerm->Evaluate(pars,err.data(),nullptr);
      const double r0 = err.transpose()*err;
      otherState.posePrior.errorTerm->Evaluate(pars,err.data(),nullptr);
      const double r1 = err.transpose()*err;
      noErrorTerms++;
      if(fabs(r0-r1)>1.0e-10) {
        std::cout << "inconsistent pose prior: deviating error term" << std::endl;
        return false;
      }
    }
    if(thisState.speedAndBiasPrior.errorTerm) {
      const double* pars[1];
      pars[0] = iter->second.speedAndBias->parameters();
      Eigen::Matrix<double,9,1> err;
      thisState.speedAndBiasPrior.errorTerm->Evaluate(pars,err.data(),nullptr);
      const double r0 = err.transpose()*err;
      otherState.speedAndBiasPrior.errorTerm->Evaluate(pars,err.data(),nullptr);
      const double r1 = err.transpose()*err;
      noErrorTerms++;
      if(fabs(r0-r1)>1.0e-10) {
        std::cout << "inconsistent speed and bias prior: deviating error term" << std::endl;
        return false;
      }
    }
  }
  noErrorTerms += noTwoPoseLinks/2; // did them double...!

  if(problem_->NumResidualBlocks() != other.problem_->NumResidualBlocks()){
    std::cout << "unaccounted residual blocks" << std::endl;
    return false;
  }
  if(problem_->NumResidualBlocks() != noErrorTerms){
    std::cout << "unaccounted residual blocks "<< problem_->NumResidualBlocks()
              << " vs " << noErrorTerms << std::endl;
    return false;
  }

  return true;
}

}  // namespace okvis
