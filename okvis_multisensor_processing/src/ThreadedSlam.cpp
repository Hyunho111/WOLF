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
 * @file ThreadedSlam.cpp
 * @brief Source file for the ThreadedSlam3 class.
 * @author Stefan Leutenegger
 * @author Andreas Forster
 */

#include <map>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <limits>
#include <algorithm>
#include <vector>
#include <set>
#include <random>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <optional>

#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>

#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

#include <glog/logging.h>

#include <okvis/ThreadedSlam.hpp>
#include <okvis/assert_macros.hpp>
#include <okvis/ceres/ImuError.hpp>
#include <okvis/ceres/GroundNormalError.hpp>
#include <okvis/LidarMotionUndistortion.hpp>
#include <okvis/cameras/PinholeCamera.hpp>
#include <okvis/kinematics/operators.hpp> // hyunho, 2025-12-29: add wheel encoder measurement

#include <pcl/io/ply_io.h>
#include <pcl/point_types.h>

#include <filesystem>
#include <cmath>
#include <chrono>
#include <Eigen/Cholesky>

/// \brief okvis Main namespace of this package.
namespace okvis
{

static const int cameraInputQueueSize = 2;

// overlap of imu data before and after two consecutive frames [seconds]:
static const double imuTemporalOverlap = 0.02;

static inline uint64_t steadyNowNs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count());
}

// hyunho, 2025-12-29: add wheel encoder measurement

static inline bool wheelIncrementOutlierFromCountDelta(
    const okvis::WheelParameters& wp,
    double dt,
    double dL_counts,
    double dR_counts) {
  
  if(!std::isfinite(dt) || dt <= 1e-9) {
    return true;
  }
  if(wp.encoder_resolution <= 0 || wp.wheel_base <= 1e-9) {
    return true;
  }
  const double cL = M_PI * wp.left_wheel_diameter;
  const double cR = M_PI * wp.right_wheel_diameter;
  const double sL = (dL_counts / double(wp.encoder_resolution)) * cL;
  const double sR = (dR_counts / double(wp.encoder_resolution)) * cR;
  const double ds = 0.5 * (sL + sR);
  const double dyaw = (sR - sL) / wp.wheel_base;
  const double speed = std::abs(ds) / dt;
  const double yawRate = std::abs(dyaw) / dt;

  if(speed > okvis::wolf_runtime::kWheelOutlierMaxSpeedMps) {
    return true;
  }
  if(yawRate > okvis::wolf_runtime::kWheelOutlierMaxYawRateRadps) {
    return true;
  }

  const double minAbsWheel = std::min(std::abs(sL), std::abs(sR));
  const double maxAbsWheel = std::max(std::abs(sL), std::abs(sR));
  if(maxAbsWheel >= okvis::wolf_runtime::kWheelOutlierMaxWheelTravelM
     && minAbsWheel <= okvis::wolf_runtime::kWheelOutlierMinWheelTravelM) {
    return true;
  }
  return false;
}

static double medianOfValues(std::vector<double> values) {
  if(values.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const size_t n = values.size();
  const size_t mid = n / 2;
  std::nth_element(values.begin(), values.begin() + mid, values.end());
  double med = values[mid];
  if((n % 2u) == 0u) {
    std::nth_element(values.begin(), values.begin() + (mid - 1), values.end());
    med = 0.5 * (med + values[mid - 1]);
  }
  return med;
}

static double robustMadSigma(const std::vector<double>& values, double median) {
  if(values.empty() || !std::isfinite(median)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  std::vector<double> absDev;
  absDev.reserve(values.size());
  for(const double v : values) {
    absDev.push_back(std::abs(v - median));
  }
  const double mad = medianOfValues(absDev);
  if(!std::isfinite(mad)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return 1.4826 * mad;
}

static inline bool wheelIncrementOutlierFromRecentHistory(
    const okvis::WheelParameters& wp,
    const okvis::WheelEncoderMeasurementDeque& history,
    double dL_counts_candidate,
    double dR_counts_candidate) {
  
  if(history.size() < 10) {
    return false; // not enough context for robust stats
  }
  if(wp.encoder_resolution <= 0) {
    return false;
  }

  constexpr size_t kHistoryMax = 60;
  constexpr size_t kMinMovingSamples = 8;
  const size_t beginIdx = history.size() > (kHistoryMax + 1) ? (history.size() - (kHistoryMax + 1)) : 0;

  std::vector<double> absDLHist;
  std::vector<double> absDRHist;
  std::vector<double> absDsHist;
  absDLHist.reserve(kHistoryMax);
  absDRHist.reserve(kHistoryMax);
  absDsHist.reserve(kHistoryMax);

  const double cL = M_PI * wp.left_wheel_diameter;
  const double cR = M_PI * wp.right_wheel_diameter;
  const double res = double(wp.encoder_resolution);
  const double movingDsMin = std::max(1e-4, 0.5 * std::max(0.0, okvis::wolf_runtime::kWheelOutlierMinWheelTravelM));

  for(size_t i = beginIdx + 1; i < history.size(); ++i) {
    const auto& m0 = history[i - 1];
    const auto& m1 = history[i];
    const double dt = (m1.timeStamp - m0.timeStamp).toSec();
    if(dt <= 1e-6) {
      continue;
    }
    double dL_counts = double(m1.measurement.left_count) - double(m0.measurement.left_count);
    double dR_counts = double(m1.measurement.right_count) - double(m0.measurement.right_count);

    if(wheelIncrementOutlierFromCountDelta(wp, dt, dL_counts, dR_counts)) {
      continue; // keep reference set clean
    }
    const double sL = (dL_counts / res) * cL;
    const double sR = (dR_counts / res) * cR;
    const double ds = 0.5 * (sL + sR);
    if(std::abs(ds) < movingDsMin) {
      continue; // exclude stop segments from moving-distribution statistics
    }
    absDLHist.push_back(std::abs(dL_counts));
    absDRHist.push_back(std::abs(dR_counts));
    absDsHist.push_back(std::abs(ds));
  }

  if(absDsHist.size() < kMinMovingSamples) {
    return false;
  }

  const double medDL = medianOfValues(absDLHist);
  const double medDR = medianOfValues(absDRHist);
  const double medDs = medianOfValues(absDsHist);
  const double sigDL = robustMadSigma(absDLHist, medDL);
  const double sigDR = robustMadSigma(absDRHist, medDR);
  const double sigDs = robustMadSigma(absDsHist, medDs);
  if(!std::isfinite(medDL) || !std::isfinite(medDR) || !std::isfinite(medDs)) {
    return false;
  }

  const double sLcand = (dL_counts_candidate / res) * cL;
  const double sRcand = (dR_counts_candidate / res) * cR;
  const double dsCand = 0.5 * (sLcand + sRcand);
  const double absDL = std::abs(dL_counts_candidate);
  const double absDR = std::abs(dR_counts_candidate);
  const double absDs = std::abs(dsCand);

  // Hampel-style thresholds with practical floors to reduce false positives.
  const double sigmaDL = std::max(std::isfinite(sigDL) ? sigDL : 0.0, 20.0);
  const double sigmaDR = std::max(std::isfinite(sigDR) ? sigDR : 0.0, 20.0);
  const double sigmaDs = std::max(std::isfinite(sigDs) ? sigDs : 0.0, 0.01);
  const double thDL = medDL + 4.5 * sigmaDL;
  const double thDR = medDR + 4.5 * sigmaDR;
  const double thDs = medDs + 4.5 * sigmaDs;

  const bool wheelLargeOutlier = (absDL > thDL) || (absDR > thDR);
  const bool forwardLargeOutlier = (absDs > thDs);
  return wheelLargeOutlier && forwardLargeOutlier;
}

// hyunho, 2026-01-19: (MINS-style note)
// We avoid "one-shot" integration over a large dt using only total dL/dR.
// Instead, we will integrate across wheel samples and update yaw locally (mid-point),
// which is closer in spirit to continuous-time handling of asynchronous measurements.

static bool interpolateWheelCountsAt(
    const okvis::WheelParameters& wp,
    const okvis::Time& t,
    const okvis::WheelEncoderMeasurementDeque& past,
    threadsafe::Queue<okvis::WheelEncoderMeasurement, Eigen::aligned_allocator<okvis::WheelEncoderMeasurement>>& futureQueue,
    double& left_out,
    double& right_out,
    // hyunho, 2026-07-28 (Commit4 v3): the deque holds CORRECTED counts (raw + synthesis offsets)
    // while the future queue holds RAW counts. Apply the current offsets to the future sample so
    // bracketing interpolation mixes consistent domains. Zero offsets (no synthesis yet) leave the
    // computation bit-identical to the legacy path.
    int64_t futureOffsetLeft = 0,
    int64_t futureOffsetRight = 0) {

  if(past.empty()) {
    return false;
  }
  // Default: last past sample (ZOH), always defined.
  const auto& m_last = past.back();
  left_out = double(m_last.measurement.left_count);
  right_out = double(m_last.measurement.right_count);

  // If we have a future sample that brackets t, do linear interpolation (best for timestamp mismatch).
  okvis::WheelEncoderMeasurement m_future;
  if(futureQueue.getCopyOfFront(&m_future)) {
    m_future.measurement.left_count += futureOffsetLeft;
    m_future.measurement.right_count += futureOffsetRight;
    if(m_last.timeStamp <= t && m_future.timeStamp >= t) {
      const double t0 = m_last.timeStamp.toSec();
      const double t1 = m_future.timeStamp.toSec();
      const double tc = t.toSec();
      const double dt = t1 - t0;
      if(dt > 0.0) {
        const double alpha = (tc - t0) / dt;

        const double l0 = double(m_last.measurement.left_count);
        const double r0 = double(m_last.measurement.right_count);
        double dl = double(m_future.measurement.left_count) - l0;
        double dr = double(m_future.measurement.right_count) - r0;
        
        if(wheelIncrementOutlierFromCountDelta(wp, dt, dl, dr)) {
          // If future sample looks like an encoder spike/dropout, avoid using it for interpolation.
          // Fall through to causal extrapolation / ZOH.
        } else {
          left_out = l0 + alpha * dl;
          right_out = r0 + alpha * dr;
          return true;
        }
      }
    }
  }

  // No valid bracketing future sample: fall back to causal extrapolation if possible.
  // This is more aligned with strict online settings (no future access), but we still return true.
  if(past.size() >= 2) {
    const auto& m0 = past[past.size() - 2];
    const auto& m1 = past[past.size() - 1];
    const double t0 = m0.timeStamp.toSec();
    const double t1 = m1.timeStamp.toSec();
    const double tc = t.toSec();
    const double dt = t1 - t0;
    if(dt > 1e-9 && tc >= t1) {
      const double dtc = tc - t1;
      // hyunho, 2026-07-27 (Commit2 defensive guard): refuse to FABRICATE an extrapolated value
      // across a gap beyond deque coverage (e.g. an encoder-freeze hole). Normal frames lead the
      // last accepted wheel sample by <= ~1 wheel period (~10ms); a freeze leaves the query ~one
      // frame (>=~100ms) past the last accepted sample. Reporting unavailable makes the caller skip
      // the wheel factor rather than build it on invented data. (Root already fixed by the
      // append-reference repair; this is the backstop that turns a residual case into a clean skip.)
      constexpr double kWheelInterpCoverageTolSec = 0.05;
      if(dtc > kWheelInterpCoverageTolSec) {
        LOG_EVERY_N(WARNING, 200)
            << "[WheelInterpGuard] out-of-coverage extrapolation dtc=" << dtc
            << "s (> " << kWheelInterpCoverageTolSec << "s) -> unavailable";
        return false;
      }
      double dl = double(m1.measurement.left_count) - double(m0.measurement.left_count);
      double dr = double(m1.measurement.right_count) - double(m0.measurement.right_count);
      
      // hyunho, 2026-07-27 (Commit2 monotonicity guard): a forward-time query must not imply a
      // backward count. If it does, the reference pair is corrupt -> report unavailable.
      if(dl < 0.0 || dr < 0.0) {
        LOG_EVERY_N(WARNING, 200)
            << "[WheelInterpGuard] non-monotonic extrapolation dl=" << dl
            << " dr=" << dr << " -> unavailable";
        return false;
      }
      if(wheelIncrementOutlierFromCountDelta(wp, dt, dl, dr)) {
        return true; // keep ZOH fallback
      }
      const double vl = dl / dt;
      const double vr = dr / dt;
      left_out = double(m1.measurement.left_count) + vl * dtc;
      right_out = double(m1.measurement.right_count) + vr * dtc;
      return true;
    }
  }

  // hyunho, 2026-08-10 (bracket fix, sheet #1, v2): BOOTSTRAP-ONLY coverage gate on the
  // ZOH fallback. With a single-sample deque (first frames after the init clear), ZOH
  // returned frame-1 counts for frame 2, under-recording the s_2 arc anchor by one frame
  // of motion (~2.7 m at highway launch) — the root of the s0-continuity defer loop.
  // Scope note (first attempt rejected by gates): an unconditional ZOH coverage gate also
  // fired inside freeze windows mid-run, deleting wheel links the freeze-repair design
  // intentionally keeps via ZOH (rel-z 7.5 -> 35, same failure family as dropWheelLinks).
  // Restricting to past.size() < 2 leaves every mid-run path bit-identical.
  if(past.size() < 2) {
    constexpr double kWheelInterpCoverageTolSec = 0.05;
    const double dt_last = std::abs((t - past.back().timeStamp).toSec());
    if(dt_last > kWheelInterpCoverageTolSec) {
      LOG_EVERY_N(WARNING, 200)
          << "[WheelInterpGuard] bootstrap ZOH out of coverage dt=" << dt_last
          << "s (single-sample deque) -> unavailable";
      return false;
    }
  }
  // Otherwise ZOH (already set; mid-run behaviour unchanged).
  return true;
}

static inline bool appendWheelMeasurementWithOutlierCheck(
    const okvis::WheelParameters& wp,
    const okvis::WheelEncoderMeasurement& measurement,
    okvis::WheelEncoderMeasurementDeque& wheelMeasurementDeque,
    // hyunho, 2026-07-27: delta reference = last RECEIVED sample (advanced on accept AND
    // reject by the caller) so a transient freeze cannot poison subsequent clean samples.
    // nullptr => fall back to deque.back() (identical to legacy behaviour; used only when no
    // received reference exists yet, e.g. the very first sample => bit-identical on that sample).
    const okvis::WheelEncoderMeasurement* refSample = nullptr) {
  if(wheelMeasurementDeque.empty()) {
    wheelMeasurementDeque.push_back(measurement);
    return true;
  }

  const auto& last = (refSample != nullptr) ? *refSample : wheelMeasurementDeque.back();
  const double dt = (measurement.timeStamp - last.timeStamp).toSec();
  if(dt <= 0.0) {
    return false;
  }

  double dL_counts = double(measurement.measurement.left_count) -
                     double(last.measurement.left_count);
  double dR_counts = double(measurement.measurement.right_count) -
                     double(last.measurement.right_count);

  if(wheelIncrementOutlierFromCountDelta(wp, dt, dL_counts, dR_counts)
     || wheelIncrementOutlierFromRecentHistory(
         wp, wheelMeasurementDeque, dL_counts, dR_counts)) {
    return false;
  }

  wheelMeasurementDeque.push_back(measurement);
  return true;
}

// hyunho, 2026-07-27: Ingest one received wheel sample into the deque with the append-outlier
// gate, using the last-RECEIVED sample as the delta reference (root fix), plus measurement-only
// instrumentation of reject streaks / per-freeze link-deficit. See docs/wheel_merge_repair_design.
bool okvis::ThreadedSlam::ingestWheelMeasurement(
    const okvis::WheelParameters& wp,
    const okvis::WheelEncoderMeasurement& measurement) {
  // hyunho, 2026-07-28 (Commit4 v3): work in the CORRECTED count domain -- raw counts plus the
  // persistent synthesis offsets accumulated over past one-sided freezes (the raw counter never
  // catches up after a freeze, so the correction must persist for the rest of the run).
  okvis::WheelEncoderMeasurement m = measurement;
  m.measurement.left_count += wheelSynthOffsetLeft_;
  m.measurement.right_count += wheelSynthOffsetRight_;

  // One-sided-freeze synthesis. Detection sits at the SAME point and uses the SAME gate criterion
  // as the legacy reject path (wheelIncrementOutlierFromCountDelta): only samples the gate would
  // reject are candidates. Classification: one wheel essentially stationary (<= the gate's own
  // the minimum travel threshold) while the other advances sanely -> synthesize
  // the frozen wheel's delta from the healthy wheel and APPEND (do not drop). Both-side-abnormal
  // -> unsynthesizable -> legacy reject path + WARNING (must stay observable: silently passing
  // would be indistinguishable from a stop).
  if(hasLastReceivedWheelSample_) {
    const double dt = (m.timeStamp - lastReceivedWheelSample_.timeStamp).toSec();
    double dL = double(m.measurement.left_count)
              - double(lastReceivedWheelSample_.measurement.left_count);
    double dR = double(m.measurement.right_count)
              - double(lastReceivedWheelSample_.measurement.right_count);

    if(dt > 1e-9 && wheelIncrementOutlierFromCountDelta(wp, dt, dL, dR)) {
      const double res = double(std::max(1, wp.encoder_resolution));
      const double sL = (dL / res) * M_PI * wp.left_wheel_diameter;
      const double sR = (dR / res) * M_PI * wp.right_wheel_diameter;
      const double minAbs = std::min(std::abs(sL), std::abs(sR));
      const double maxAbs = std::max(std::abs(sL), std::abs(sR));
      // One-sided classification, broken-side by DEVIATION from the recent per-sample delta.
      // Any gate rejection at driving speed is physically impossible motion (yawRate > 1.5 rad/s
      // would exceed tire limits), i.e. a sensor artefact on ONE wheel: full freeze (delta ~ 0),
      // partial freeze boundary (observed ratios 0.14-0.8, §17/§22), or a transient jitter
      // over/undershoot (e.g. 738 then 228 around a 484 baseline; §22 sweep-2 analysis). The wheel
      // whose delta deviates more from its own recent behaviour is the corrupt one; the other
      // wheel's measurement is kept and copied. Clear deviation asymmetry required (>2x), else
      // both-abnormal -> legacy reject + WARNING. Fallback (no reference yet): freeze-pattern
      // ratio test.
      bool oneSided = false;
      bool leftFrozen = false;
      if(hasLastGoodWheelDelta_) {
        const double devL = std::abs(dL - lastGoodWheelDeltaL_);
        const double devR = std::abs(dR - lastGoodWheelDeltaR_);
        leftFrozen = devL > devR;
        const double devBroken = leftFrozen ? devL : devR;
        const double devHealthy = leftFrozen ? devR : devL;
        const double healthyAbsS = leftFrozen ? std::abs(sR) : std::abs(sL);
        oneSided = devBroken > 2.0 * devHealthy
                   && (healthyAbsS / dt) <= okvis::wolf_runtime::kWheelOutlierMaxSpeedMps;
      } else {
        oneSided = minAbs <= std::max(okvis::wolf_runtime::kWheelOutlierMinWheelTravelM, 0.30 * maxAbs)
                   && maxAbs > okvis::wolf_runtime::kWheelOutlierMinWheelTravelM
                   && (maxAbs / dt) <= okvis::wolf_runtime::kWheelOutlierMaxSpeedMps;
        leftFrozen = std::abs(sL) < std::abs(sR);
      }
      if(oneSided) {
        const double healthyDelta = leftFrozen ? dR : dL;
        const double frozenDelta = leftFrozen ? dL : dR;
        const int64_t add = int64_t(std::llround(healthyDelta - frozenDelta));
        if(leftFrozen) {
          wheelSynthOffsetLeft_ += add;
          m.measurement.left_count += add;
        } else {
          wheelSynthOffsetRight_ += add;
          m.measurement.right_count += add;
        }
        recoveredWheelStampsNs_.insert(m.timeStamp.toNSec());
        ++wheelFreezeSynthSampleCount_;
        if(!wheelSynthEpisodeActive_) {
          wheelSynthEpisodeActive_ = true;
          ++wheelFreezeSynthEpisodeCount_;
          wheelSynthEpisodeStart_ = m.timeStamp;
          wheelSynthEpisodeSamples_ = 0;
          wheelSynthEpisodeDs_ = 0.0;
          wheelSynthEpisodeSide_ = leftFrozen ? 'L' : 'R';
        }
        ++wheelSynthEpisodeSamples_;
        wheelSynthEpisodeDs_ += std::abs(leftFrozen ? sR : sL);
      } else {
        ++wheelBothAbnormalRejectCount_;
        LOG_EVERY_N(WARNING, 20)
            << "[WheelFreezeSynth] UNSYNTHESIZABLE both-side-abnormal sample ts="
            << m.timeStamp.toNSec() << " dL=" << dL << " dR=" << dR << " dt=" << dt
            << " -> legacy reject (count=" << wheelBothAbnormalRejectCount_ << ")";
      }
    } else if(wheelSynthEpisodeActive_) {
      // Episode ended (a normal sample arrived): emit the per-freeze summary (gate a/b evidence).
      const double spanMs = (m.timeStamp - wheelSynthEpisodeStart_).toSec() * 1e3;
      LOG(WARNING) << "[WheelFreezeSynth] episode#" << wheelFreezeSynthEpisodeCount_
                   << " side=" << wheelSynthEpisodeSide_
                   << " samples=" << wheelSynthEpisodeSamples_
                   << " synth_ds=" << wheelSynthEpisodeDs_ << "m"
                   << " span_ms=" << spanMs
                   << " start_ts=" << wheelSynthEpisodeStart_.toNSec()
                   << " offL=" << wheelSynthOffsetLeft_ << " offR=" << wheelSynthOffsetRight_;
      wheelSynthEpisodeActive_ = false;
    }
  }

  const okvis::WheelEncoderMeasurement* ref =
      hasLastReceivedWheelSample_ ? &lastReceivedWheelSample_ : nullptr;
  const bool accepted =
      appendWheelMeasurementWithOutlierCheck(wp, m, wheelMeasurementDeque_, ref);
  // Track the last ACCEPTED per-sample deltas (post-synthesis) as the "recent typical" reference
  // for the deviation-based broken-side classification above.
  if(accepted && hasLastReceivedWheelSample_) {
    double fdL = double(m.measurement.left_count)
               - double(lastReceivedWheelSample_.measurement.left_count);
    double fdR = double(m.measurement.right_count)
               - double(lastReceivedWheelSample_.measurement.right_count);

    lastGoodWheelDeltaL_ = fdL;
    lastGoodWheelDeltaR_ = fdR;
    hasLastGoodWheelDelta_ = true;
  }
  // Advance the received-reference regardless of accept/reject -- this is the core of the fix.
  lastReceivedWheelSample_ = m;
  hasLastReceivedWheelSample_ = true;

  // --- B instrumentation (measurement only, not repair) ---
  if(!accepted) {
    if(!wheelRejectStreakActive_) {
      wheelRejectStreakActive_ = true;
      wheelRejectStreakStartTs_ = measurement.timeStamp;
      wheelRejectStreakCount_ = 0;
    }
    ++wheelRejectStreakCount_;
    // Opposite-risk watch: because the reference now advances every sample, a runaway reject
    // streak (reference chasing a persistently-bad stream) must remain visible.
    if(wheelRejectStreakCount_ == kWheelRejectWarnThresh) {
      LOG(WARNING) << "[WheelAppend] consecutive-reject streak reached "
                   << kWheelRejectWarnThresh << " (start_ts="
                   << wheelRejectStreakStartTs_.toNSec()
                   << ") -- reference-advance opposite-risk watch";
    }
  } else if(wheelRejectStreakActive_) {
    // A streak just ended: report its wall span (= per-freeze link-deficit length, gate i-c).
    const double spanMs = (measurement.timeStamp - wheelRejectStreakStartTs_).toSec() * 1e3;
    LOG(WARNING) << "[WheelFreezeDeficit] reject-streak span_ms=" << spanMs
                 << " n_rejected=" << wheelRejectStreakCount_
                 << " start_ts=" << wheelRejectStreakStartTs_.toNSec()
                 << " recovered_ts=" << measurement.timeStamp.toNSec();
    wheelRejectStreakActive_ = false;
    wheelRejectStreakCount_ = 0;
  }
  return accepted;
}

// hyunho, 2026-02-10: Approximate wheel SE(2) delta from two interpolated count values.




// hyunho, 2026-02-13: Forward arc-length ds from two interpolated count values.
static bool wheelArcLengthFromCountsApprox(
    const okvis::WheelParameters& wp,
    double left0, double right0,
    double left1, double right1,
    double& ds_out) {
  if(wp.encoder_resolution <= 0) {
    return false;
  }
  const double dL_counts = (left1 - left0);
  const double dR_counts = (right1 - right0);
  const double cL = M_PI * wp.left_wheel_diameter;
  const double cR = M_PI * wp.right_wheel_diameter;
  const double sL = (dL_counts / double(wp.encoder_resolution)) * cL;
  const double sR = (dR_counts / double(wp.encoder_resolution)) * cR;
  ds_out = 0.5 * (sL + sR);
  return true;
}

static bool wheelSignedCurvatureFromCountsApprox(
    const okvis::WheelParameters& wp,
    double left0, double right0,
    double left1, double right1,
    double& curvature_out) {
  if(wp.encoder_resolution <= 0 || wp.wheel_base <= 1e-9) {
    return false;
  }
  const double dL_counts = (left1 - left0);
  const double dR_counts = (right1 - right0);
  const double cL = M_PI * wp.left_wheel_diameter;
  const double cR = M_PI * wp.right_wheel_diameter;
  const double sL = (dL_counts / double(wp.encoder_resolution)) * cL;
  const double sR = (dR_counts / double(wp.encoder_resolution)) * cR;
  const double ds = 0.5 * (sL + sR);
  const double dyaw = (sR - sL) / wp.wheel_base;
  if(!std::isfinite(ds) || !std::isfinite(dyaw) || std::abs(ds) <= 1e-9) {
    return false;
  }
  curvature_out = dyaw / ds;
  return std::isfinite(curvature_out);
}



static inline double pathSlopeCZeroPriorWeight(const okvis::GroundNormalParameters& gp) {
  if(!std::isfinite(gp.path_slope_c_prior_sigma) || gp.path_slope_c_prior_sigma <= 0.0) {
    return 0.0;
  }
  return 1.0 / std::max(1.0e-12, gp.path_slope_c_prior_sigma);
}

static inline double pathSlopeMagnitudePriorWeight(const okvis::GroundNormalParameters& gp) {
  if(!std::isfinite(gp.path_slope_magnitude_prior_sigma) ||
     gp.path_slope_magnitude_prior_sigma <= 0.0) {
    return 0.0;
  }
  return 1.0 / std::max(1.0e-12, gp.path_slope_magnitude_prior_sigma);
}

static inline double pathSlopeSmoothnessPriorWeight(const okvis::GroundNormalParameters& gp) {
  if(!std::isfinite(gp.path_slope_smoothness_sigma_u_dd) ||
     gp.path_slope_smoothness_sigma_u_dd <= 0.0 ||
     !std::isfinite(gp.knot_ds_m) || gp.knot_ds_m <= 0.0) {
    return 0.0;
  }
  const double denom = gp.path_slope_smoothness_sigma_u_dd * gp.knot_ds_m * gp.knot_ds_m;
  return 1.0 / std::max(1.0e-12, denom);
}

static inline double yawFromWorldBodyRotation(const Eigen::Matrix3d& C_WB) {
  return std::atan2(C_WB(1, 0), C_WB(0, 0));
}

static inline double pathYawFromSensorPose(
    const okvis::kinematics::Transformation& T_WS,
    const okvis::kinematics::Transformation& T_BS) {
  const okvis::kinematics::Transformation T_SB = T_BS.inverse();
  const Eigen::Matrix3d C_WB = T_WS.C() * T_SB.C();
  return yawFromWorldBodyRotation(C_WB);
}

// Count uncertainty is fixed for count input and derived from speed units by the reader.
static inline double encoderNoiseStdCounts(
    const okvis::WheelParameters& wp,
    TrackingState::WheelEncoderNoiseSource* sourceOut = nullptr) {
  if(sourceOut) {
    *sourceOut = TrackingState::WheelEncoderNoiseSource::Fixed;
  }
  return std::max(wp.encoderDeltaCountStd, 1e-9);
}

static inline bool isBayerPatternEnabled(
    okvis::cameras::NCameraSystem::CameraType::BayerPattern p) {
  return p != okvis::cameras::NCameraSystem::CameraType::BayerNone;
}

static bool debayerToGrayAndBgr(
    const cv::Mat& bayer_raw,
    okvis::cameras::NCameraSystem::CameraType::BayerPattern pattern,
    cv::Mat& gray_out,
    cv::Mat* bgr_out) {
  if (bayer_raw.empty() || bayer_raw.channels() != 1) {
    return false;
  }

  int code_gray = -1;
  int code_bgr = -1;
  switch (pattern) {
    case okvis::cameras::NCameraSystem::CameraType::BayerRGGB:
      code_gray = cv::COLOR_BayerRG2GRAY;
      code_bgr = cv::COLOR_BayerRG2BGR;
      break;
    case okvis::cameras::NCameraSystem::CameraType::BayerBGGR:
      code_gray = cv::COLOR_BayerBG2GRAY;
      code_bgr = cv::COLOR_BayerBG2BGR;
      break;
    case okvis::cameras::NCameraSystem::CameraType::BayerGBRG:
      code_gray = cv::COLOR_BayerGB2GRAY;
      code_bgr = cv::COLOR_BayerGB2BGR;
      break;
    case okvis::cameras::NCameraSystem::CameraType::BayerGRBG:
      code_gray = cv::COLOR_BayerGR2GRAY;
      code_bgr = cv::COLOR_BayerGR2BGR;
      break;
    default:
      return false;
  }

  cv::cvtColor(bayer_raw, gray_out, code_gray);
  if (bgr_out != nullptr) {
    cv::cvtColor(bayer_raw, *bgr_out, code_bgr);
  }
  return true;
}

struct RoiRatios {
  double x0 = 0.0;
  double y0 = 0.0;
  double x1 = 1.0;
  double y1 = 1.0;
};

static inline RoiRatios clampAndSortRoiRatios(
    double x0, double y0, double x1, double y1) {
  RoiRatios out;
  out.x0 = std::clamp(x0, 0.0, 1.0);
  out.y0 = std::clamp(y0, 0.0, 1.0);
  out.x1 = std::clamp(x1, 0.0, 1.0);
  out.y1 = std::clamp(y1, 0.0, 1.0);
  if(out.x0 > out.x1) std::swap(out.x0, out.x1);
  if(out.y0 > out.y1) std::swap(out.y0, out.y1);
  return out;
}

static RoiRatios mapRawRoiRatiosToMetricInputRatios(
    int raw_w,
    int raw_h,
    int input_w,
    int input_h,
    double roi_x0_ratio,
    double roi_y0_ratio,
    double roi_x1_ratio,
    double roi_y1_ratio) {
  const RoiRatios raw_roi = clampAndSortRoiRatios(
      roi_x0_ratio, roi_y0_ratio, roi_x1_ratio, roi_y1_ratio);

  if(raw_w <= 0 || raw_h <= 0 || input_w <= 0 || input_h <= 0) {
    return raw_roi;
  }

  const double scale = std::min(double(input_h) / double(raw_h),
                                double(input_w) / double(raw_w));
  const int resized_w = std::max(1, int(double(raw_w) * scale));
  const int resized_h = std::max(1, int(double(raw_h) * scale));

  const int pad_w = std::max(0, input_w - resized_w);
  const int pad_h = std::max(0, input_h - resized_h);
  const int pad_w_half = pad_w / 2;
  const int pad_h_half = pad_h / 2;

  const auto map_x = [&](double xr) -> double {
    const double x_raw = xr * double(raw_w);
    const double x_model = x_raw * scale + double(pad_w_half);
    return std::clamp(x_model / double(input_w), 0.0, 1.0);
  };
  const auto map_y = [&](double yr) -> double {
    const double y_raw = yr * double(raw_h);
    const double y_model = y_raw * scale + double(pad_h_half);
    return std::clamp(y_model / double(input_h), 0.0, 1.0);
  };

  RoiRatios out;
  out.x0 = map_x(raw_roi.x0);
  out.y0 = map_y(raw_roi.y0);
  out.x1 = map_x(raw_roi.x1);
  out.y1 = map_y(raw_roi.y1);
  if(out.x0 > out.x1) std::swap(out.x0, out.x1);
  if(out.y0 > out.y1) std::swap(out.y0, out.y1);
  return out;
}

static bool undistortForMetric3d(
    const okvis::ViParameters& params,
    size_t cam_idx,
    const cv::Mat& src_bgr,
    cv::Mat& dst_bgr) {
  if(src_bgr.empty()) {
    return false;
  }

  const auto dist_type = params.nCameraSystem.distortionType(cam_idx);
  if(dist_type == okvis::cameras::NCameraSystem::NoDistortion) {
    dst_bgr = src_bgr;
    return true;
  }

  const auto cam = params.nCameraSystem.cameraGeometry(cam_idx);
  const auto pinhole_cam =
      std::dynamic_pointer_cast<const okvis::cameras::PinholeCameraBase>(cam);
  if(!pinhole_cam) {
    return false;
  }
  return pinhole_cam->undistortImage(src_bgr, dst_bgr);
}

static bool computeMetric3dInputIntrinsics(
    const okvis::ViParameters& params,
    size_t cam_idx,
    int src_w,
    int src_h,
    int input_w,
    int input_h,
    bool using_undistorted_source,
    double& fx_out,
    double& fy_out,
    double& cx_out,
    double& cy_out) {
  if(src_w <= 0 || src_h <= 0 || input_w <= 0 || input_h <= 0) {
    return false;
  }
  const auto cam = params.nCameraSystem.cameraGeometry(cam_idx);
  const auto pinhole_cam =
      std::dynamic_pointer_cast<const okvis::cameras::PinholeCameraBase>(cam);
  if(!pinhole_cam) {
    return false;
  }

  double fx_src = pinhole_cam->focalLengthU();
  double fy_src = pinhole_cam->focalLengthV();
  double cx_src = pinhole_cam->imageCenterU();
  double cy_src = pinhole_cam->imageCenterV();
  if(using_undistorted_source) {
    const auto und = pinhole_cam->undistortedPinholeCamera();
    fx_src = und.focalLengthU();
    fy_src = und.focalLengthV();
    cx_src = und.imageCenterU();
    cy_src = und.imageCenterV();
  }
  if(!(std::isfinite(fx_src) && std::isfinite(fy_src) &&
       std::isfinite(cx_src) && std::isfinite(cy_src) &&
       fx_src > 1e-9 && fy_src > 1e-9)) {
    return false;
  }

  const double scale = std::min(double(input_h) / double(src_h),
                                double(input_w) / double(src_w));
  const int resized_w = std::max(1, int(double(src_w) * scale));
  const int resized_h = std::max(1, int(double(src_h) * scale));
  const int pad_w = std::max(0, input_w - resized_w);
  const int pad_h = std::max(0, input_h - resized_h);
  const int pad_w_half = pad_w / 2;
  const int pad_h_half = pad_h / 2;

  fx_out = fx_src * scale;
  fy_out = fy_src * scale;
  cx_out = cx_src * scale + double(pad_w_half);
  cy_out = cy_src * scale + double(pad_h_half);
  return std::isfinite(fx_out) && std::isfinite(fy_out) &&
         std::isfinite(cx_out) && std::isfinite(cy_out);
}

static double groundContactReferenceX(const okvis::GroundNormalParameters& gp) {
  return gp.vehicle_rear_axle_x_m +
      (0.5 * gp.vehicle_wheelbase_m);
}

static Eigen::Vector3d groundContactReferencePointBody(const okvis::GroundNormalParameters& gp) {
  return Eigen::Vector3d(groundContactReferenceX(gp), 0.0, gp.vehicle_contact_z_m);
}

static bool computePatchAnchorConstantsCameraFrame(
    const okvis::GroundNormalParameters& gp,
    const okvis::kinematics::Transformation& T_BC,
    Eigen::Vector3d& p0_C_out,
    Eigen::Vector3d& t_C_out) {
  const Eigen::Matrix3d C_BC = T_BC.C();
  const Eigen::Matrix3d C_CB = C_BC.transpose();

  // Reference ground point in body frame (rear axle or wheelbase midpoint).
  const Eigen::Vector3d p0_B = groundContactReferencePointBody(gp);
  p0_C_out = C_CB * (p0_B - T_BC.r());

  // Progress axis in camera frame: project body-forward onto plane orthogonal to body-up.
  Eigen::Vector3d e_h_C = C_CB * Eigen::Vector3d::UnitZ();
  const double nh = e_h_C.norm();
  if(!std::isfinite(nh) || nh < 1e-9) {
    return false;
  }
  e_h_C /= nh;
  Eigen::Vector3d e_f_C = C_CB * Eigen::Vector3d::UnitX();
  Eigen::Vector3d t_C =
      (Eigen::Matrix3d::Identity() - e_h_C * e_h_C.transpose()) * e_f_C;
  if(t_C.norm() < 1e-9 || !t_C.array().isFinite().all()) {
    // Fallback axis in camera frame.
    t_C = Eigen::Vector3d::UnitX();
  }
  t_C.normalize();
  t_C_out = t_C;
  return p0_C_out.array().isFinite().all() && t_C_out.array().isFinite().all();
}

static bool computeLookAheadDeltaSHeight(
    const okvis::GroundNormalParameters& gp,
    const okvis::cameras::CameraBase& cam,
    const okvis::kinematics::Transformation& T_BC,
    const Eigen::Vector3d& n_hat_C_in,
    double& delta_s_out,
    Eigen::Vector3d* n_hat_C_canonical_out = nullptr) {
  const int w = int(cam.imageWidth());
  const int h = int(cam.imageHeight());
  if(w <= 0 || h <= 0) return false;

  const double cx_ratio = 0.5 * (okvis::wolf_runtime::kGroundNormalRoiX0Ratio + okvis::wolf_runtime::kGroundNormalRoiX1Ratio);
  const double cy_ratio = 0.5 * (okvis::wolf_runtime::kGroundNormalRoiY0Ratio + okvis::wolf_runtime::kGroundNormalRoiY1Ratio);
  const double u = std::min(std::max(cx_ratio, 0.0), 1.0) * double(w - 1);
  const double v = std::min(std::max(cy_ratio, 0.0), 1.0) * double(h - 1);

  Eigen::Vector3d r_C;
  if(!cam.backProject(Eigen::Vector2d(u, v), &r_C)) {
    return false;
  }
  if(r_C.norm() < 1e-9) return false;
  r_C.normalize();

  // normal in body
  Eigen::Vector3d n_hat_C = n_hat_C_in;
  Eigen::Vector3d n_B = T_BC.C() * n_hat_C;
  if(n_B.norm() < 1e-9) return false;
  n_B.normalize();

  // enforce consistent sign: point "up" in body (z>0)
  if(n_B.z() < 0.0) {
    n_B *= -1.0;
    n_hat_C *= -1.0;
  }
  if(n_hat_C_canonical_out) {
    *n_hat_C_canonical_out = n_hat_C;
  }

  const Eigen::Vector3d r_B = T_BC.C() * r_C;
  Eigen::Vector3d p_BC = T_BC.r();
  if(gp.cam_height_override_m > 0.0) {
    p_BC.z() = gp.cam_height_override_m;
  }
  const Eigen::Vector3d p0_B(p_BC.x(), p_BC.y(), gp.vehicle_contact_z_m); // ground point directly below camera (body frame)

  const double denom = n_B.dot(r_B);
  if(std::abs(denom) < 1e-9) {
    return false;
  }
  const double t = n_B.dot(p0_B - p_BC) / denom;
  const Eigen::Vector3d p_int = p_BC + t * r_B;

  // along-track distance (body x-forward)
  delta_s_out = p_int.x() - groundContactReferenceX(gp);
  return std::isfinite(delta_s_out);
}

static Eigen::Matrix<double,3,2> buildTangentBasisAtUnit(const Eigen::Vector3d& n_in) {
  Eigen::Vector3d n = n_in;
  const double nn = n.norm();
  if(!std::isfinite(nn) || nn < 1e-12) {
    n = Eigen::Vector3d(0.0, 0.0, 1.0);
  } else {
    n /= nn;
  }
  Eigen::Vector3d axis = (std::abs(n.z()) < 0.9)
      ? Eigen::Vector3d::UnitZ()
      : Eigen::Vector3d::UnitX();
  Eigen::Vector3d b1 = axis - n * n.dot(axis);
  if(b1.squaredNorm() < 1e-12) {
    axis = Eigen::Vector3d::UnitY();
    b1 = axis - n * n.dot(axis);
  }
  b1.normalize();
  Eigen::Vector3d b2 = n.cross(b1);
  b2.normalize();
  Eigen::Matrix<double,3,2> B;
  B.col(0) = b1;
  B.col(1) = b2;
  return B;
}

static Eigen::Matrix2d transportSigmaTangentS2(
    const Eigen::Vector3d& n_from_in,
    const Eigen::Vector3d& n_to_in,
    const Eigen::Matrix2d& sigma_from) {
  Eigen::Vector3d n_from = n_from_in;
  Eigen::Vector3d n_to = n_to_in;
  const double nfn = n_from.norm();
  const double ntn = n_to.norm();
  if(!(std::isfinite(nfn) && nfn > 1e-12 && std::isfinite(ntn) && ntn > 1e-12)) {
    return sigma_from;
  }
  n_from /= nfn;
  n_to /= ntn;
  const Eigen::Matrix<double,3,2> B_from = buildTangentBasisAtUnit(n_from);
  const Eigen::Matrix<double,3,2> B_to = buildTangentBasisAtUnit(n_to);
  const Eigen::Matrix2d J = B_to.transpose() * B_from;
  Eigen::Matrix2d sigma_to = J * sigma_from * J.transpose();
  sigma_to = 0.5 * (sigma_to + sigma_to.transpose());
  if(!sigma_to.allFinite()) {
    return sigma_from;
  }
  return sigma_to;
}

struct Metric3dRawMaps {
  int h = 0;
  int w = 0;
  std::vector<float> normal4;   // channel-major [4,H,W]
  std::vector<float> depth_z;   // [H,W]
  std::vector<float> depth_conf; // [H,W]
};

struct Metric3dPatchStats {
  bool ok = false;
  std::string reason;
  Eigen::Vector3d n_hat_C = Eigen::Vector3d(0.0, 0.0, 1.0);
  Eigen::Matrix2d sigma_n_hat = Eigen::Matrix2d::Identity();
  double delta_s_hat = 0.0;
  double var_delta_s = 0.0;
  bool has_plane_offset = false;
  Eigen::Vector3d plane_point_C = Eigen::Vector3d::Zero();
  double var_plane_offset = 0.0;
  double mean_conf = 0.0;
  int pixel_count = 0;
  // Depth plane-fit acceptance and band disagreement.
  bool depth_fit_valid = false; ///< fit succeeded and passed the residual gate
  std::string depth_fit_reason = "off"; ///< off | ok | min_pixels | resid | degenerate
  double depth_fit_resid_rms_m = 0.0;
  bool band_valid = false; ///< near/far split fits succeeded
  double band_diff_g_rad = 0.0; ///< far-near normal disagreement, grade direction
  double band_diff_c_rad = 0.0; ///< far-near normal disagreement, camber direction
};

static bool loadMetric3dRawMaps(const std::string& path, Metric3dRawMaps& out) {
  out = Metric3dRawMaps();
  std::ifstream ifs(path, std::ios::binary);
  if(!ifs.is_open()) {
    return false;
  }
  char magic[4] = {0, 0, 0, 0};
  ifs.read(magic, 4);
  if(!ifs || std::strncmp(magic, "M3D1", 4) != 0) {
    return false;
  }
  int32_t h = 0;
  int32_t w = 0;
  ifs.read(reinterpret_cast<char*>(&h), sizeof(int32_t));
  ifs.read(reinterpret_cast<char*>(&w), sizeof(int32_t));
  if(!ifs || h <= 0 || w <= 0) {
    return false;
  }
  const size_t hw = static_cast<size_t>(h) * static_cast<size_t>(w);
  if(hw > static_cast<size_t>(4096u) * static_cast<size_t>(4096u)) {
    return false;
  }
  out.h = static_cast<int>(h);
  out.w = static_cast<int>(w);
  out.normal4.resize(4 * hw);
  out.depth_z.resize(hw);
  out.depth_conf.resize(hw);
  ifs.read(reinterpret_cast<char*>(out.normal4.data()), std::streamsize(sizeof(float) * out.normal4.size()));
  ifs.read(reinterpret_cast<char*>(out.depth_z.data()), std::streamsize(sizeof(float) * out.depth_z.size()));
  ifs.read(reinterpret_cast<char*>(out.depth_conf.data()), std::streamsize(sizeof(float) * out.depth_conf.size()));
  return bool(ifs);
}

static Eigen::Vector3d logMapS2(const Eigen::Vector3d& base_in, const Eigen::Vector3d& x_in) {
  Eigen::Vector3d base = base_in;
  Eigen::Vector3d x = x_in;
  const double bn = base.norm();
  const double xn = x.norm();
  if(!(std::isfinite(bn) && bn > 1e-12 && std::isfinite(xn) && xn > 1e-12)) {
    return Eigen::Vector3d::Zero();
  }
  base /= bn;
  x /= xn;
  const double c = std::min(1.0, std::max(-1.0, base.dot(x)));
  const Eigen::Vector3d v = x - c * base;
  const double s = v.norm();
  if(s < 1e-8) {
    return v;
  }
  const double phi = std::atan2(s, c);
  return (phi / s) * v;
}

static Metric3dPatchStats computeMetric3dPatchStats(
    const okvis::Metric3dRequestMeta& req,
    const Metric3dRawMaps& maps) {
  Metric3dPatchStats out;
  out.var_delta_s = std::pow(std::max(1e-6, okvis::wolf_runtime::kGroundNormalMetric3DPatchDeltaSSigmaFloorM), 2);
  out.sigma_n_hat = std::pow(std::max(1e-6, okvis::wolf_runtime::kGroundNormalMeasAngStdDeg * M_PI / 180.0), 2)
      * Eigen::Matrix2d::Identity();

  if(maps.h <= 0 || maps.w <= 0) {
    out.reason = "empty_maps";
    return out;
  }
  const size_t hw = static_cast<size_t>(maps.h) * static_cast<size_t>(maps.w);
  if(maps.normal4.size() != 4 * hw || maps.depth_z.size() != hw || maps.depth_conf.size() != hw) {
    out.reason = "invalid_map_size";
    return out;
  }

  const int x0 = std::max(0, std::min(maps.w, int(std::clamp(req.roi_x0_ratio, 0.0, 1.0) * double(maps.w))));
  const int x1 = std::max(0, std::min(maps.w, int(std::clamp(req.roi_x1_ratio, 0.0, 1.0) * double(maps.w))));
  const int y0 = std::max(0, std::min(maps.h, int(std::clamp(req.roi_y0_ratio, 0.0, 1.0) * double(maps.h))));
  const int y1 = std::max(0, std::min(maps.h, int(std::clamp(req.roi_y1_ratio, 0.0, 1.0) * double(maps.h))));
  if(!(x0 < x1 && y0 < y1)) {
    out.reason = "empty_roi";
    return out;
  }

  const double fx = std::max(1e-9, std::abs(req.fx));
  const double fy = std::max(1e-9, std::abs(req.fy));
  const double cx = req.cx;
  const double cy = req.cy;
  const double weight_eps = std::max(1e-12, okvis::wolf_runtime::kGroundNormalMetric3DWeightEps);
  const Eigen::Vector3d ref_dir(0.0, -1.0, 0.0);

  struct PixelSample {
    Eigen::Vector3d n;
    Eigen::Vector3d ray;
    int px = 0;
    int py = 0;
    double conf_n = 0.0;
    double depth = 0.0;
    double sigma_n = 0.0;
    double sigma_d = 0.0;
    double beta = 1.0;
    double delta = 0.0;
    double var_delta = 0.0;
  };

  std::vector<PixelSample> samples;
  samples.reserve(static_cast<size_t>(x1 - x0) * static_cast<size_t>(y1 - y0));

  for(int y = y0; y < y1; ++y) {
    for(int x = x0; x < x1; ++x) {
      if(x < req.valid_x0 || x >= req.valid_x1
         || y < req.valid_y0 || y >= req.valid_y1) {
        // Lever B: exclude letterbox padding (model hallucination) from ALL
        // patch quantities (normal/delta_s/plane offset).
        continue;
      }
      const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(maps.w) + static_cast<size_t>(x);
      Eigen::Vector3d n(
          double(maps.normal4[idx]),
          double(maps.normal4[hw + idx]),
          double(maps.normal4[2 * hw + idx]));
      const double conf_n = double(maps.normal4[3 * hw + idx]);
      const double n_norm = n.norm();
      if(!(std::isfinite(n_norm) && n_norm > 1e-12)) {
        continue;
      }
      n /= n_norm;
      if(n.dot(ref_dir) < 0.0) {
        n *= -1.0;
      }

      const double qx = (double(x) - cx) / fx;
      const double qy = (double(y) - cy) / fy;
      const Eigen::Vector3d q(qx, qy, 1.0);
      const double norm_q = std::max(1e-9, q.norm());
      const Eigen::Vector3d ray = q / norm_q;

      const double depth_z = double(maps.depth_z[idx]);
      const double conf_d = double(maps.depth_conf[idx]);
      const double depth = depth_z * norm_q;  // z-depth -> ray depth

      const double sigma_n_raw = okvis::wolf_runtime::kGroundNormalMetric3DNormalSigmaScale / std::sqrt(std::max(0.0, conf_n) + 1e-6);
      const double sigma_n = std::min(okvis::wolf_runtime::kGroundNormalMetric3DNormalSigmaMax, std::max(okvis::wolf_runtime::kGroundNormalMetric3DNormalSigmaMin, sigma_n_raw));
      const double sigma_z_raw = okvis::wolf_runtime::kGroundNormalMetric3DDepthSigmaScale / std::sqrt(std::max(0.0, conf_d) + 1e-6);
      const double sigma_z = std::min(okvis::wolf_runtime::kGroundNormalMetric3DDepthSigmaMax, std::max(okvis::wolf_runtime::kGroundNormalMetric3DDepthSigmaMin, sigma_z_raw));
      double sigma_d = sigma_z * norm_q;
      sigma_d = std::max(sigma_d, okvis::wolf_runtime::kGroundNormalMetric3DDepthRelSigma * std::max(0.0, depth));
      sigma_d = std::min(okvis::wolf_runtime::kGroundNormalMetric3DDepthSigmaMax, std::max(okvis::wolf_runtime::kGroundNormalMetric3DDepthSigmaMin, sigma_d));

      bool valid = true;
      valid = valid && std::isfinite(conf_n) && std::isfinite(conf_d) && std::isfinite(depth);
      if(req.h_cam > 0.1) {
        // Gate against the expected ground height when camera height is available.
        const Eigen::Vector3d nExp(req.n_exp_C[0], req.n_exp_C[1], req.n_exp_C[2]);
        const Eigen::Vector3d pC = depth * ray;
        valid = valid && (std::abs(nExp.dot(pC) + req.h_cam) <= 0.7);
      } else {
        valid = valid && (conf_n >= okvis::wolf_runtime::kGroundNormalMetric3DConfThresh);
        valid = valid && (std::abs(n.y()) >= okvis::wolf_runtime::kGroundNormalMetric3DNyAbsMin);
      }
      
      valid = valid && (depth >= okvis::wolf_runtime::kGroundNormalMetric3DDepthMinM) && (depth <= okvis::wolf_runtime::kGroundNormalMetric3DDepthMaxM);
      if(!valid) {
        continue;
      }

      PixelSample s;
      s.n = n;
      s.ray = ray;
      s.conf_n = conf_n;
      s.depth = depth;
      s.sigma_n = sigma_n;
      s.sigma_d = sigma_d;
      {
        s.beta = 1.0;
      }
      s.px = x;
      s.py = y;
      samples.push_back(s);
    }
  }

  out.pixel_count = int(samples.size());
  if(samples.empty()) {
    out.reason = "not_enough_valid_pixels";
    return out;
  }

  if(int(samples.size()) > okvis::wolf_runtime::kGroundNormalMetric3DMaxSamples) {
    std::mt19937 rng(uint32_t(okvis::wolf_runtime::kGroundNormalMetric3DSampleSeed + req.seed_extra));
    std::shuffle(samples.begin(), samples.end(), rng);
    samples.resize(size_t(okvis::wolf_runtime::kGroundNormalMetric3DMaxSamples));
  }


  double mean_conf = 0.0;
  for(const auto& s : samples) {
    mean_conf += s.conf_n;
  }
  out.mean_conf = mean_conf / std::max(1, int(samples.size()));

  std::vector<double> w_n(samples.size(), 0.0);
  double sw_n = 0.0;
  for(size_t i = 0; i < samples.size(); ++i) {
    w_n[i] = samples[i].beta / (samples[i].sigma_n * samples[i].sigma_n + weight_eps);
    sw_n += w_n[i];
  }
  if(!(std::isfinite(sw_n) && sw_n > 1e-12)) {
    out.reason = "invalid_normal_weights";
    return out;
  }

  Eigen::Vector3d n_hat = Eigen::Vector3d::Zero();
  std::vector<double> alpha_n(samples.size(), 0.0);
  for(size_t i = 0; i < samples.size(); ++i) {
    alpha_n[i] = w_n[i] / sw_n;
    n_hat += alpha_n[i] * samples[i].n;
  }
  const double n_hat_norm = n_hat.norm();
  if(!(std::isfinite(n_hat_norm) && n_hat_norm > 1e-12)) {
    out.reason = "degenerate_patch_normal";
    return out;
  }
  n_hat /= n_hat_norm;

  // Fit a depth-plane normal in the fixed ray-depth band using a fixed
  // centroid and two robust trim passes (|r| < max(2.5*std, 0.05 m)).
  // The final-inlier centroid is used for the in-plane conditioning check.
  bool depthFitReplace = false;
  double fitSigG = 0.0, fitSigC = 0.0;
  Eigen::Vector3d fit_e_long = Eigen::Vector3d::Zero();
  Eigen::Vector3d fit_e_lat = Eigen::Vector3d::Zero();
  {
    out.depth_fit_reason = "min_pixels";
    std::vector<Eigen::Vector3d> pts;
    pts.reserve(samples.size());
    for(const auto& s : samples) {
      // Fit only inside the fixed depth band and valid image region.
      if(s.depth >= okvis::wolf_runtime::kDepthFitRayMinM && s.depth <= okvis::wolf_runtime::kDepthFitRayMaxM
         && s.px >= req.valid_x0 && s.px < req.valid_x1
         && s.py >= req.valid_y0 && s.py < req.valid_y1) {
        pts.push_back(s.depth * s.ray);
      }
    }

    if(int(pts.size()) >= okvis::wolf_runtime::kDepthFitMinPixels) {
      Eigen::Vector3d c0 = Eigen::Vector3d::Zero();
      for(const auto& p : pts) c0 += p;
      c0 /= double(pts.size());
      Eigen::Vector3d n_fit(0.0, -1.0, 0.0);
      bool degenerate = false;
      for(int pass = 0; pass < 2; ++pass) {
        Eigen::Matrix3d S = Eigen::Matrix3d::Zero();
        for(const auto& p : pts) {
          const Eigen::Vector3d q = p - c0;
          S += q * q.transpose();
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(S);
        if(es.info() != Eigen::Success) { degenerate = true; break; }
        n_fit = es.eigenvectors().col(0);
        double var = 0.0;
        std::vector<double> r(pts.size());
        for(size_t i = 0; i < pts.size(); ++i) {
          r[i] = n_fit.dot(pts[i] - c0);
          var += r[i] * r[i];
        }
        const double thr = std::max(2.5 * std::sqrt(var / double(pts.size())), 0.05);
        std::vector<Eigen::Vector3d> kept;
        kept.reserve(pts.size());
        for(size_t i = 0; i < pts.size(); ++i) {
          if(std::abs(r[i]) < thr) kept.push_back(pts[i]);
        }
        if(int(kept.size()) < 100) break;
        pts.swap(kept);
      }
      if(degenerate) {
        out.depth_fit_reason = "degenerate";
      } else {
        n_fit.normalize();
        if(n_fit.y() > 0.0) n_fit = -n_fit;
        double rss = 0.0;
        Eigen::Vector3d c_fin = Eigen::Vector3d::Zero();
        for(const auto& p : pts) c_fin += p;
        c_fin /= double(pts.size());
        for(const auto& p : pts) {
          const double r = n_fit.dot(p - c0);
          rss += r * r;
        }
        out.depth_fit_resid_rms_m = std::sqrt(rss / double(pts.size()));

        if(out.depth_fit_resid_rms_m <= okvis::wolf_runtime::kDepthFitResidGateM) {
          out.depth_fit_valid = true;
          out.depth_fit_reason = "ok";
          {
            // Split near/far samples at the per-frame median ray distance.
            std::vector<double> rr; rr.reserve(pts.size());
            for(const auto& pp : pts) rr.push_back(pp.norm());
            std::vector<double> rs = rr;
            std::nth_element(rs.begin(), rs.begin() + rs.size()/2, rs.end());
            const double medRay = rs[rs.size()/2];
            auto bandFit = [&](bool nearBand, Eigen::Vector3d& n_out) -> bool {
              std::vector<Eigen::Vector3d> bp;
              bp.reserve(pts.size()/2 + 1);
              for(size_t bi = 0; bi < pts.size(); ++bi) {
                if((rr[bi] < medRay) == nearBand) bp.push_back(pts[bi]);
              }
              if(int(bp.size()) < 100) return false;
              Eigen::Vector3d c = Eigen::Vector3d::Zero();
              for(const auto& pp : bp) c += pp;
              c /= double(bp.size());
              for(int pass = 0; pass < 2; ++pass) {
                Eigen::Matrix3d S2 = Eigen::Matrix3d::Zero();
                for(const auto& pp : bp) { const Eigen::Vector3d q = pp - c; S2 += q*q.transpose(); }
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es2(S2);
                if(es2.info() != Eigen::Success) return false;
                n_out = es2.eigenvectors().col(0);
                double var = 0.0;
                std::vector<double> r2(bp.size());
                for(size_t bi = 0; bi < bp.size(); ++bi) { r2[bi] = n_out.dot(bp[bi]-c); var += r2[bi]*r2[bi]; }
                const double thr2 = std::max(2.5*std::sqrt(var/double(bp.size())), 0.05);
                std::vector<Eigen::Vector3d> kept;
                kept.reserve(bp.size());
                for(size_t bi = 0; bi < bp.size(); ++bi) if(std::abs(r2[bi]) < thr2) kept.push_back(bp[bi]);
                if(int(kept.size()) < 60) break;
                bp.swap(kept);
              }
              n_out.normalize();
              if(n_out.y() > 0.0) n_out = -n_out;
              return true;
            };
            Eigen::Vector3d nNear, nFar;
            if(bandFit(true, nNear) && bandFit(false, nFar)) {
              const Eigen::Vector3d fwd2(0.0, 0.0, 1.0);
              Eigen::Vector3d el2 = fwd2 - (fwd2.dot(n_fit))*n_fit;
              if(el2.norm() > 1e-9) {
                el2.normalize();
                const Eigen::Vector3d et2 = n_fit.cross(el2);
                const Eigen::Vector3d dv = nFar - nNear;
                out.band_valid = true;
                out.band_diff_g_rad = dv.dot(el2);
                out.band_diff_c_rad = dv.dot(et2);
              }
            }
          }
          {
            // Check in-plane conditioning before replacing the normal.
            const Eigen::Vector3d fwd(0.0, 0.0, 1.0);
            Eigen::Vector3d el = fwd - (fwd.dot(n_fit)) * n_fit;
            if(el.norm() > 1e-9) {
              el.normalize();
              const Eigen::Vector3d et = n_fit.cross(el);
              double suu = 0.0, suv = 0.0, svv = 0.0;
              for(const auto& p : pts) {
                const Eigen::Vector3d q = p - c_fin;
                const double uu = q.dot(el);
                const double vv = q.dot(et);
                suu += uu * uu; suv += uu * vv; svv += vv * vv;
              }
              const double det = suu * svv - suv * suv;
              if(det > 1e-9) {
                fit_e_long = el;
                fit_e_lat = et;
                depthFitReplace = true;
                n_hat = n_fit;
              }
            }
          }
        } else {
          out.depth_fit_reason = "resid";
        }
      }
    }
    if(!out.depth_fit_valid) {
      // A rejected fit produces no observation; the caller drops failed patch
      // statistics, while the smoothness prior spans the gap.
      out.reason = std::string("depth_fit_") + out.depth_fit_reason;
      return out;
    }
  }
  const Eigen::Matrix<double,3,2> B = buildTangentBasisAtUnit(n_hat);

  double sigma_scalar = 0.0;
  Eigen::Matrix2d sigma_n_hat = Eigen::Matrix2d::Zero();
  for(size_t i = 0; i < samples.size(); ++i) {
    sigma_scalar += alpha_n[i] * alpha_n[i] * samples[i].sigma_n * samples[i].sigma_n;
    const Eigen::Vector2d e = B.transpose() * logMapS2(n_hat, samples[i].n);
    sigma_n_hat += okvis::wolf_runtime::kGroundNormalMetric3DPatchNormalLambda * alpha_n[i] * (e * e.transpose());
  }
  sigma_n_hat += sigma_scalar * Eigen::Matrix2d::Identity();
  sigma_n_hat += std::pow(okvis::wolf_runtime::kGroundNormalMetric3DPatchNormalSigmaFloor, 2) * Eigen::Matrix2d::Identity();
  sigma_n_hat = 0.5 * (sigma_n_hat + sigma_n_hat.transpose());
  if(depthFitReplace) {
    // Per-observation sigma comes from near/far band disagreement.
    // Band-fit failure uses the existing conservative sigma.
    const double floorRad = std::max(1e-6, okvis::wolf_runtime::kDepthFitSigmaFloorGradeDeg * M_PI / 180.0);
    const double floorCRad = std::max(
        1e-6, okvis::wolf_runtime::kDepthFitSigmaFloorCamberDeg * M_PI / 180.0);
    const double fbRad = std::max(1e-6, okvis::wolf_runtime::kDepthFitSigmaFallbackDeg * M_PI / 180.0);
    if(out.band_valid) {
      fitSigG = std::max(floorRad, std::abs(out.band_diff_g_rad) / std::sqrt(2.0));
      fitSigC = std::max(floorCRad, std::abs(out.band_diff_c_rad) / std::sqrt(2.0));
    } else {
      fitSigG = fbRad;
      fitSigC = fbRad;
    }
  }
  if(depthFitReplace) {
    // Replace the head-scatter covariance by the per-frame
    // calibrated fit covariance expressed in the tangent basis of n_fit.
    Eigen::Matrix2d M;
    M.col(0) = B.transpose() * fit_e_long;
    M.col(1) = B.transpose() * fit_e_lat;
    Eigen::Matrix2d D = Eigen::Matrix2d::Zero();
    D(0,0) = fitSigG * fitSigG;
    D(1,1) = fitSigC * fitSigC;
    sigma_n_hat = M * D * M.transpose();
    sigma_n_hat = 0.5 * (sigma_n_hat + sigma_n_hat.transpose());
  }

  // Estimate a metric patch plane n_C^T p_C + d_C = 0. The robust
  // offset is independent of vehicle contact height and is therefore usable
  // as a cross-time measurement when the vehicle later reaches s_target.
  std::vector<double> planeHeights;
  planeHeights.reserve(samples.size());
  for(const auto& s : samples) {
    planeHeights.push_back(n_hat.dot(s.depth * s.ray));
  }
  auto medianValue = [](std::vector<double> values) {
    if(values.empty()) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    const size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + mid, values.end());
    const double upper = values[mid];
    if(values.size() % 2 != 0) {
      return upper;
    }
    std::nth_element(values.begin(), values.begin() + mid - 1, values.end());
    return 0.5 * (values[mid - 1] + upper);
  };
  const double planeMedian = medianValue(planeHeights);
  std::vector<double> planeAbsDeviations;
  planeAbsDeviations.reserve(planeHeights.size());
  for(const double h : planeHeights) {
    planeAbsDeviations.push_back(std::abs(h - planeMedian));
  }
  const double planeMad = medianValue(planeAbsDeviations);
  const double robustSigma = 1.4826 * std::max(0.0, planeMad);
  const double planeGate = std::max(
      okvis::wolf_runtime::kGroundNormalMetric3DPatchPlaneOffsetMinGateM,
      okvis::wolf_runtime::kGroundNormalMetric3DPatchPlaneOffsetMadGateSigma * robustSigma);

  std::vector<double> planeWeights(samples.size(), 0.0);
  std::vector<double> planeVariances(samples.size(), 0.0);
  double planeWeightSum = 0.0;
  int planeInlierCount = 0;
  for(size_t i = 0; i < samples.size(); ++i) {
    if(std::abs(planeHeights[i] - planeMedian) > planeGate) {
      continue;
    }
    const double depthProjection = n_hat.dot(samples[i].ray);
    planeVariances[i] = std::max(
        1.0e-12, depthProjection * depthProjection
            * samples[i].sigma_d * samples[i].sigma_d);
    planeWeights[i] = samples[i].beta / (planeVariances[i] + weight_eps);
    planeWeightSum += planeWeights[i];
    ++planeInlierCount;
  }
  if(planeInlierCount >= 10 && std::isfinite(planeWeightSum) && planeWeightSum > 1.0e-12) {
    Eigen::Vector3d planePoint = Eigen::Vector3d::Zero();
    double planeHeight = 0.0;
    double planeVarDepth = 0.0;
    for(size_t i = 0; i < samples.size(); ++i) {
      if(planeWeights[i] <= 0.0) {
        continue;
      }
      const double alpha = planeWeights[i] / planeWeightSum;
      planePoint += alpha * samples[i].depth * samples[i].ray;
      planeHeight += alpha * planeHeights[i];
      planeVarDepth += alpha * alpha * planeVariances[i];
    }
    double planeSpread = 0.0;
    for(size_t i = 0; i < samples.size(); ++i) {
      if(planeWeights[i] <= 0.0) {
        continue;
      }
      const double alpha = planeWeights[i] / planeWeightSum;
      const double residual = planeHeights[i] - planeHeight;
      planeSpread += alpha * residual * residual;
    }
    const Eigen::Matrix3d sigmaNormal3 = B * sigma_n_hat * B.transpose();
    const double planeVarNormal = std::max(
        0.0, (planePoint.transpose() * sigmaNormal3 * planePoint)(0, 0));
    double planeVariance = planeVarDepth + planeVarNormal;
    planeVariance += okvis::wolf_runtime::kGroundNormalMetric3DPatchPlaneOffsetSpreadLambda * planeSpread;
    planeVariance += std::pow(okvis::wolf_runtime::kGroundNormalMetric3DPatchPlaneOffsetSigmaFloorM, 2);
    if(planePoint.allFinite() && std::isfinite(planeVariance) && planeVariance > 0.0) {
      out.has_plane_offset = true;
      out.plane_point_C = planePoint;

      out.var_plane_offset = planeVariance;

    }
  }

  Eigen::Vector3d t(req.t_C[0], req.t_C[1], req.t_C[2]);
  const double tnorm = t.norm();
  if(!(std::isfinite(tnorm) && tnorm > 1e-12)) {
    out.reason = "invalid_progress_axis";
    return out;
  }
  t /= tnorm;
  const Eigen::Vector3d p0(req.p0_C[0], req.p0_C[1], req.p0_C[2]);

  std::vector<double> w_s(samples.size(), 0.0);
  std::vector<double> alpha_s(samples.size(), 0.0);
  double sw_s = 0.0;
  for(size_t i = 0; i < samples.size(); ++i) {
    samples[i].delta = t.dot(samples[i].depth * samples[i].ray - p0);
    const double proj = t.dot(samples[i].ray);
    samples[i].var_delta = std::max(1e-12, proj * proj * samples[i].sigma_d * samples[i].sigma_d);
    w_s[i] = samples[i].beta / (samples[i].var_delta + weight_eps);
    sw_s += w_s[i];
  }
  if(!(std::isfinite(sw_s) && sw_s > 1e-12)) {
    out.reason = "invalid_delta_weights";
    return out;
  }

  double delta_hat = 0.0;
  for(size_t i = 0; i < samples.size(); ++i) {
    alpha_s[i] = w_s[i] / sw_s;
    delta_hat += alpha_s[i] * samples[i].delta;
  }
  double var_delta = 0.0;
  for(size_t i = 0; i < samples.size(); ++i) {
    var_delta += alpha_s[i] * alpha_s[i] * samples[i].var_delta;
  }
  {
    double spread = 0.0;
    for(size_t i = 0; i < samples.size(); ++i) {
      const double d = samples[i].delta - delta_hat;
      spread += alpha_s[i] * d * d;
    }
    var_delta += okvis::wolf_runtime::kGroundNormalMetric3DPatchDeltaSLambda * spread;
  }
  
  var_delta += std::pow(okvis::wolf_runtime::kGroundNormalMetric3DPatchDeltaSSigmaFloorM, 2);

  out.ok = true;
  out.reason = "ok";
  out.n_hat_C = n_hat;
  out.sigma_n_hat = sigma_n_hat;
  out.delta_s_hat = delta_hat;
  out.var_delta_s = std::max(1e-12, var_delta);
  return out;
}

// Initialise a spline control point from currently optimised neighbours.
// Extrapolate from ci-1/ci-2 when both are finite with nonzero norm; otherwise
// search the previous four, then the next four points. Keep grade/camber and
// set the auxiliary component to zero. Non-finite extrapolation or no usable
// neighbour yields zero grade/camber.
static inline Eigen::Vector3d initGroundNormalCtrlPointForIndex(
    int ci,
    const std::unordered_map<int, std::array<double, 3>>& ctrl_cache) {
  auto fetch = [&](int idx, Eigen::Vector3d& out) -> bool {
    auto it = ctrl_cache.find(idx);
    if(it == ctrl_cache.end()) return false;
    out = Eigen::Vector3d(it->second[0], it->second[1], it->second[2]);
    return out.allFinite() && out.norm() > 1e-9;
  };
  auto normalize_or_fallback = [&](const Eigen::Vector3d& v) -> Eigen::Vector3d {
    if(v.allFinite()) {
      return Eigen::Vector3d(v.x(), v.y(), 0.0);
    }
    return Eigen::Vector3d::Zero();
  };

  {
    Eigen::Vector3d g_m1, g_m2;
    if(fetch(ci - 1, g_m1) && fetch(ci - 2, g_m2)) {
      return normalize_or_fallback(2.0 * g_m1 - g_m2);
    }
    // Search for a usable neighbour when the two preceding points are unavailable.
  }
  {
    Eigen::Vector3d g;
    // try ci-1 first, then ci-2, ..., ci-4
    for(int k = 1; k <= 4; ++k) {
      if(fetch(ci - k, g)) {
        return normalize_or_fallback(g);
      }
    }
    // try forward neighbours as last resort (rare)
    for(int k = 1; k <= 4; ++k) {
      if(fetch(ci + k, g)) {
        return normalize_or_fallback(g);
      }
    }
  }
  // No usable neighbour.
  return Eigen::Vector3d::Zero();
}

static inline void splineIndicesFromS(double s, double knot_ds, int& k_out, double& u_out) {
  if(knot_ds <= 1e-9) {
    k_out = 0;
    u_out = 0.0;
    return;
  }
  const double t = s / knot_ds;
  const int k = int(std::floor(t));
  const double u = t - double(k);
  k_out = std::max(0, k);
  u_out = std::min(std::max(u, 0.0), 1.0);
}

static inline Eigen::Matrix3d skewSymmetric(const Eigen::Vector3d& v) {
  Eigen::Matrix3d S;
  S << 0.0, -v.z(),  v.y(),
       v.z(),  0.0, -v.x(),
      -v.y(),  v.x(), 0.0;
  return S;
}

static inline Eigen::Matrix3d expSO3(const Eigen::Vector3d& w) {
  const double th = w.norm();
  const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
  if(th < 1e-9) {
    const Eigen::Matrix3d W = skewSymmetric(w);
    return I + W + 0.5 * (W * W);
  }
  const Eigen::Matrix3d W = skewSymmetric(w / th);
  return I + std::sin(th) * W + (1.0 - std::cos(th)) * (W * W);
}

static bool evaluateGroundNormalSplineRawAndDeriv(
    const std::unordered_map<int, std::array<double,3>>& ctrl_cache,
    double s_abs,
    double knot_ds_m,
    Eigen::Vector3d& g_raw_W,
    Eigen::Vector3d& gprime_W,
    double path_yaw_rad = 0.0,
    double path_kappa_1pm = 0.0) {
  if(ctrl_cache.empty() || knot_ds_m <= 1e-9 || !std::isfinite(s_abs)) {
    return false;
  }
  const double t = s_abs / knot_ds_m;
  const int k = int(std::floor(t));
  const double u = std::clamp(t - double(k), 0.0, 1.0);
  const int c0 = std::max(0, k - 1);
  const int c1 = std::max(0, k);
  const int c2 = std::max(0, k + 1);
  const int c3 = std::max(0, k + 2);

  const auto it0 = ctrl_cache.find(c0);
  const auto it1 = ctrl_cache.find(c1);
  const auto it2 = ctrl_cache.find(c2);
  const auto it3 = ctrl_cache.find(c3);
  if(it0 == ctrl_cache.end() || it1 == ctrl_cache.end()
     || it2 == ctrl_cache.end() || it3 == ctrl_cache.end()) {
    return false;
  }

  ceres::evalWheelNormalSplineFieldsAtSegment(
      u, it0->second.data(), it1->second.data(),
      it2->second.data(), it3->second.data(),
      knot_ds_m, path_yaw_rad, path_kappa_1pm, g_raw_W, gprime_W);
  return g_raw_W.allFinite() && gprime_W.allFinite();
}

struct WheelSample {
  okvis::Time t;
  double left;
  double right;
};

static bool buildWheelIncrementsMinsStyle(
    const okvis::WheelParameters& wp,
    const okvis::Time& t0, double left0, double right0,
    const okvis::Time& t1, double left1, double right1,
    const okvis::WheelEncoderMeasurementDeque& past,
    std::vector<okvis::ceres::WheelManifoldPreintBsplineFunctor::Inc>& incs_out,
    double& total_ds_out,
    // hyunho, 2026-07-28 (Commit4 v3): timestamps (ns) of deque samples whose frozen-wheel count
    // was SYNTHESIZED at the append layer during a one-sided encoder freeze. Any increment segment
    // touching such a sample gets its yaw covariance greatly inflated (yaw is unobserved during a
    // one-sided freeze; the synthesized counts assume straight-line motion) and a conservative
    // forward inflation. Without this plumbing the factor would over-trust the synthetic segment.
    const std::set<uint64_t>* recoveredStampsNs = nullptr) {
  incs_out.clear();
  total_ds_out = 0.0;
  if(t1 <= t0) return false;

  std::vector<WheelSample> samples;
  samples.reserve(64);
  samples.push_back(WheelSample{t0, left0, right0});
  for(const auto& m : past) {
    if(m.timeStamp > t0 && m.timeStamp < t1) {
      samples.push_back(WheelSample{
            m.timeStamp,
            double(m.measurement.left_count),
            double(m.measurement.right_count)});
    }
  }
  samples.push_back(WheelSample{t1, left1, right1});
  std::sort(samples.begin(), samples.end(), [](const WheelSample& a, const WheelSample& b){
    return a.t < b.t;
  });
  if(samples.size() < 2) return false;

  // Per-increment noise model (same basis as integrateWheelSe2MinsStyle).
  const double var_diam = okvis::wolf_runtime::kWheelWheelDiameterUncertainty * okvis::wolf_runtime::kWheelWheelDiameterUncertainty;
  const double var_base = okvis::wolf_runtime::kWheelWheelBaseUncertainty * okvis::wolf_runtime::kWheelWheelBaseUncertainty;
  const double res = double(wp.encoder_resolution);
  const double Dl = wp.left_wheel_diameter;
  const double Dr = wp.right_wheel_diameter;
  const double wb = wp.wheel_base;

  double s_rel = 0.0;
  for(size_t i = 0; i + 1 < samples.size(); ++i) {
    const auto& a = samples[i];
    const auto& s1 = samples[i+1];
    const double dt = (s1.t - a.t).toSec();
    const double dL_counts = (s1.left - a.left);
    const double dR_counts = (s1.right - a.right);
    if(wheelIncrementOutlierFromCountDelta(wp, dt, dL_counts, dR_counts)) {
      continue;
    }
    const double cL = M_PI * Dl;
    const double cR = M_PI * Dr;
    const double sL = (dL_counts / res) * cL;
    const double sR = (dR_counts / res) * cR;
    const double ds = 0.5 * (sL + sR);
    const double dyaw = (wb > 1e-9) ? ((sR - sL) / wb) : 0.0;

    // Increment covariance on [ds, dyaw]
    const double encoder_noise_std = encoderNoiseStdCounts(wp);
    const double var_count = encoder_noise_std * encoder_noise_std;
    const double var_dcount = 2.0 * var_count;
    const double dsl_dcount = (Dl * M_PI) / res;
    const double dsr_dcount = (Dr * M_PI) / res;
    const double dsl_ddiam = (dL_counts * M_PI) / res;
    const double dsr_ddiam = (dR_counts * M_PI) / res;
    const double var_sl = (dsl_dcount*dsl_dcount)*var_dcount + (dsl_ddiam*dsl_ddiam)*var_diam;
    const double var_sr = (dsr_dcount*dsr_dcount)*var_dcount + (dsr_ddiam*dsr_ddiam)*var_diam;
    const double var_ds = 0.25 * (var_sl + var_sr);
    const double ddth_dsl = (wb > 1e-9) ? (-1.0 / wb) : 0.0;
    const double ddth_dsr = (wb > 1e-9) ? ( 1.0 / wb) : 0.0;
    const double ddth_db = (wb > 1e-9) ? (-(sR - sL) / (wb*wb)) : 0.0;
    const double var_dyaw = ddth_dsl*ddth_dsl*var_sl + ddth_dsr*ddth_dsr*var_sr + ddth_db*ddth_db*var_base;
    const double cov_ds_dyaw = (wb > 1e-9) ? ((var_sr - var_sl) / (2.0 * wb)) : 0.0;

    okvis::ceres::WheelManifoldPreintBsplineFunctor::Inc inc;
    inc.ds = ds;
    inc.dyaw = dyaw;
    inc.s_mid_rel = s_rel + 0.5 * ds;
    inc.s_end_rel = s_rel + ds;
    inc.stamp0_ns = a.t.toNSec();
    inc.stamp1_ns = s1.t.toNSec();
    inc.var_ds = std::max(1e-12, var_ds);
    inc.var_dyaw = std::max(1e-12, var_dyaw);
    inc.cov_ds_dyaw = cov_ds_dyaw;
    // hyunho, 2026-07-28 (Commit4 v3): a segment touching an append-layer-synthesized sample has
    // its frozen-wheel counts copied from the healthy wheel (straight-line assumption). Yaw is
    // unobserved there -> inflate var_dyaw massively; forward travel is real but single-wheel ->
    // conservative 4x inflation. Mandatory plumbing: synthesis without this would make the factor
    // "certain" the vehicle went straight through the freeze.
    if((recoveredStampsNs != nullptr) && ((!recoveredStampsNs->empty()) && (recoveredStampsNs->count(inc.stamp0_ns) || recoveredStampsNs->count(inc.stamp1_ns)))) {
      inc.var_dyaw = std::max(inc.var_dyaw, 0.25);  // (0.5 rad)^2 over the segment
      inc.var_ds = std::max(inc.var_ds * 4.0, 1e-6);
      inc.cov_ds_dyaw = 0.0;
    }
    incs_out.push_back(inc);

    s_rel += ds;
  }
  total_ds_out = s_rel;
  return !incs_out.empty();
}

// hyunho, 2026-01-19: Add wheel SE2 preintegration
// -------------------------
// SE(2) Lie utilities (Barfoot-style)
// -------------------------
static inline Eigen::Matrix2d so2R(double theta) {
  const double c = std::cos(theta);
  const double s = std::sin(theta);
  Eigen::Matrix2d R;
  R << c, -s,
       s,  c;
  return R;
}

static inline Eigen::Matrix2d so2J() {
  Eigen::Matrix2d J;
  J << 0.0, -1.0,
       1.0,  0.0;
  return J;
}

// V(theta) such that Exp([rho, theta]) translation t = V(theta) * rho
static inline Eigen::Matrix2d se2V(double theta) {
  const double eps = 1e-9;
  const Eigen::Matrix2d I = Eigen::Matrix2d::Identity();
  const Eigen::Matrix2d J = so2J();
  if(std::abs(theta) < eps) {
    // series: V ≈ I + 0.5*theta*J + 1/6*theta^2*J^2
    return I + 0.5*theta*J + (theta*theta/6.0)*(J*J);
  }
  const double A = std::sin(theta)/theta;
  const double B = (1.0-std::cos(theta))/theta;
  return A*I + B*J;
}

// SE(2) adjoint for T = (R,t): Ad_T maps twist in local frame.
// For se2 twist [vx, vy, w], Ad_T =
//   [ R, J*t ]
//   [ 0,  1  ]
static inline Eigen::Matrix3d se2Adjoint(const Eigen::Vector2d& t, double theta) {
  const Eigen::Matrix2d R = so2R(theta);
  const Eigen::Vector2d Jt = so2J() * t;
  Eigen::Matrix3d Ad = Eigen::Matrix3d::Identity();
  Ad.block<2,2>(0,0) = R;
  Ad.block<2,1>(0,2) = Jt;
  return Ad;
}

static inline Eigen::Matrix3d se2AdjointInv(const Eigen::Vector2d& t, double theta) {
  // compute Ad_{T^{-1}} via T^{-1} = (R^T, -R^T t)
  const Eigen::Matrix2d R = so2R(theta);
  const Eigen::Vector2d t_inv = -R.transpose() * t;
  return se2Adjoint(t_inv, -theta);
}

// Lie algebra adjoint (ad) for se(2): ad_xi such that [xi, eta] = ad_xi * eta.
static inline Eigen::Matrix3d se2_ad(const Eigen::Vector3d& xi) {
  const double vx = xi(0);
  const double vy = xi(1);
  const double w  = xi(2);
  Eigen::Matrix3d ad = Eigen::Matrix3d::Zero();
  ad(0,1) = -w;
  ad(1,0) =  w;
  ad(0,2) =  vy;
  ad(1,2) = -vx;
  return ad;
}

// hyunho, 2026-01-19: Add wheel SE2 preintegration
// Right Jacobian J_r(xi) using Bernoulli series (good for small/moderate increments):
// J_l(xi) ≈ I - 1/2 ad + 1/12 ad^2 - 1/720 ad^4
// J_r(xi) = J_l(-xi) ≈ I + 1/2 ad + 1/12 ad^2 - 1/720 ad^4
static inline Eigen::Matrix3d se2RightJacobianSeries(const Eigen::Vector3d& xi) {
  const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d ad = se2_ad(xi);
  const Eigen::Matrix3d ad2 = ad * ad;
  const Eigen::Matrix3d ad4 = ad2 * ad2;
  return I + 0.5*ad + (1.0/12.0)*ad2 - (1.0/720.0)*ad4;
}

static bool integrateWheelSe2MinsStyle(
    const okvis::WheelParameters& wp,
    // hyunho, 2026-01-19: add wheel encoder measurements
    const okvis::Time& t0, double left0, double right0,
    const okvis::Time& t1, double left1, double right1,
    const okvis::WheelEncoderMeasurementDeque& past,
    Eigen::Vector3d& meas_dxyyaw_out,
    Eigen::Matrix3d& information_out,
    double* encoderNoiseStdUsedOut = nullptr,
    TrackingState::WheelEncoderNoiseSource* encoderNoiseSourceUsedOut = nullptr) {
  if(encoderNoiseStdUsedOut) {
    *encoderNoiseStdUsedOut = std::max(wp.encoderDeltaCountStd, 1e-9);
  }
  if(encoderNoiseSourceUsedOut) {
    *encoderNoiseSourceUsedOut = TrackingState::WheelEncoderNoiseSource::Fixed;
  }
  if(t1 <= t0) return false;

  // hyunho, 2026-01-19: add wheel encoder measurements
  // Build sample sequence: endpoints at exact state timestamps + intermediate raw wheel readings.
  std::vector<WheelSample> samples;
  samples.reserve(64);
  samples.push_back(WheelSample{t0, left0, right0});
  for(const auto& m : past) {
    if(m.timeStamp > t0 && m.timeStamp < t1) {
      samples.push_back(WheelSample{
            m.timeStamp,
            double(m.measurement.left_count),
            double(m.measurement.right_count)});
    }
  }
  samples.push_back(WheelSample{t1, left1, right1});
  if(samples.size() < 2) return false;

  // Noise parameters.
  const double var_diam = okvis::wolf_runtime::kWheelWheelDiameterUncertainty * okvis::wolf_runtime::kWheelWheelDiameterUncertainty;
  const double var_base = okvis::wolf_runtime::kWheelWheelBaseUncertainty * okvis::wolf_runtime::kWheelWheelBaseUncertainty;

  // hyunho, 2026-01-19: add wheel encoder measurements
  const double res = double(wp.encoder_resolution);
  const double Dl = wp.left_wheel_diameter;
  const double Dr = wp.right_wheel_diameter;
  const double b = wp.wheel_base;

  // State (relative pose in {B0}): [x, y, yaw]
  double x = 0.0, y = 0.0, yaw = 0.0;
  // Covariance on se(2) right-perturbation coordinates (Barfoot-style composition).
  Eigen::Matrix3d P = Eigen::Matrix3d::Zero();
  double lastEncoderNoiseStd = std::max(wp.encoderDeltaCountStd, 1e-9);
  TrackingState::WheelEncoderNoiseSource lastEncoderNoiseSource =
      TrackingState::WheelEncoderNoiseSource::Fixed;
  size_t acceptedSegments = 0;

  // Integrate piecewise (mid-point), updating yaw locally at each wheel segment.
  for(size_t k = 0; k + 1 < samples.size(); ++k) {
    const double dt = (samples[k+1].t - samples[k].t).toSec();

    double dL = samples[k+1].left - samples[k].left;
    double dR = samples[k+1].right - samples[k].right;

    if(wheelIncrementOutlierFromCountDelta(wp, dt, dL, dR)) {
      continue;
    }

    const double sl = (dL / res) * Dl * M_PI;
    const double sr = (dR / res) * Dr * M_PI;
    const double ds = 0.5 * (sl + sr);
    const double dtheta = (sr - sl) / b;

    // Nominal SE(2) composition using Exp([rho, dtheta]) with rho=[ds, 0].
    // Translation in the local (current) frame: t = V(dtheta) * rho
    const Eigen::Vector2d rho(ds, 0.0);
    const Eigen::Vector2d t_body = se2V(dtheta) * rho;
    const Eigen::Matrix2d R_w = so2R(yaw);
    const Eigen::Vector2d t_world = R_w * t_body;

    x += t_world.x();
    y += t_world.y();
    yaw += dtheta;

    // Build per-segment measurement noise covariance on u=[ds, dtheta].
    // Treat absolute count samples as noisy => increment variance approx 2*var_count.
    TrackingState::WheelEncoderNoiseSource segNoiseSource =
        TrackingState::WheelEncoderNoiseSource::None;
    const double encoder_noise_std =
        encoderNoiseStdCounts(wp, &segNoiseSource);
    lastEncoderNoiseStd = encoder_noise_std;
    lastEncoderNoiseSource = segNoiseSource;
    const double var_count = encoder_noise_std * encoder_noise_std;
    const double var_dcount = 2.0 * var_count;
    const double dsl_dcount = (Dl * M_PI) / res;
    const double dsr_dcount = (Dr * M_PI) / res;
    const double dsl_ddiam = (dL * M_PI) / res;
    const double dsr_ddiam = (dR * M_PI) / res;
    const double var_sl = (dsl_dcount*dsl_dcount)*var_dcount + (dsl_ddiam*dsl_ddiam)*var_diam;
    const double var_sr = (dsr_dcount*dsr_dcount)*var_dcount + (dsr_ddiam*dsr_ddiam)*var_diam;
    const double var_ds = 0.25 * (var_sl + var_sr);

    const double ddth_dsl = -1.0 / b;
    const double ddth_dsr =  1.0 / b;
    const double ddth_db = -(sr - sl) / (b*b);
    const double var_dtheta = ddth_dsl*ddth_dsl*var_sl + ddth_dsr*ddth_dsr*var_sr + ddth_db*ddth_db*var_base;

    // hyunho, 2026-01-19: Add wheel SE2 preintegration
    // Input covariance Q on [ds, dtheta]. Include cross-covariance induced by shared wheel noises:
    // ds = 0.5(sl+sr), dtheta = (sr-sl)/b  => Cov(ds,dtheta) = (Var(sr)-Var(sl)) / (2b) (assuming sl,sr independent).
    Eigen::Matrix2d Q = Eigen::Matrix2d::Zero();
    Q(0,0) = std::max(var_ds, 1e-10);
    Q(1,1) = std::max(var_dtheta, 1e-10);

    // hyunho, 2026-01-19: Add wheel SE2 preintegration
    const double cov_ds_dth = (var_sr - var_sl) / (2.0 * b);
    Q(0,1) = cov_ds_dth;
    Q(1,0) = cov_ds_dth;

    // --- Barfoot-style: Adjoint + right-Jacobian uncertainty propagation on SE(2) ---
    // Control parameter noise on (ds, dtheta) -> Lie algebra noise on xi=[rho_x, rho_y, theta]
    Eigen::Matrix3d Sigma_xi = Eigen::Matrix3d::Zero();
    Sigma_xi(0,0) = Q(0,0);
    Sigma_xi(0,2) = Q(0,1);
    Sigma_xi(2,0) = Q(1,0);
    Sigma_xi(2,2) = Q(1,1);
    // rho_y is 0 by model, so it remains 0.

    // Mean increment in se(2) (parameterized by xi=[rho_x, rho_y, theta], with rho=[ds,0]).
    const Eigen::Vector3d xi(ds, 0.0, dtheta);

    // Map parameter covariance to right-perturbation covariance using J_r^{-1}(xi):
    const Eigen::Matrix3d Jr = se2RightJacobianSeries(xi);
    const Eigen::Matrix3d Jr_inv = Jr.inverse();
    const Eigen::Matrix3d Sigma_u = Jr_inv * Sigma_xi * Jr_inv.transpose();

    // Compose covariance through T <- T * Exp(xi): right-invariant error propagation
    // ε_{k+1} = Ad_{Exp(xi)^{-1}} ε_k + ε_u
    const Eigen::Matrix3d Ad_inv = se2AdjointInv(t_body, dtheta);
    P = Ad_inv * P * Ad_inv.transpose() + Sigma_u;
    ++acceptedSegments;
  }
  if(acceptedSegments == 0u) {
    return false;
  }

  // Wrap yaw measurement to (-pi, pi] for numerical stability.
  while(yaw > M_PI) yaw -= 2.0*M_PI;
  while(yaw <= -M_PI) yaw += 2.0*M_PI;

  meas_dxyyaw_out = Eigen::Vector3d(x, y, yaw);

  // Convert covariance to information (regularized).
  const double eps = 1e-9;
  Eigen::Matrix3d Preg = P + eps * Eigen::Matrix3d::Identity();
  information_out = Preg.inverse();
  // clamp if numeric issues
  for(int i=0;i<3;i++){
    if(!std::isfinite(information_out(i,i)) || information_out(i,i) < eps) {
      information_out(i,i) = 1.0/eps;
    }
  }
  if(encoderNoiseStdUsedOut) {
    *encoderNoiseStdUsedOut = lastEncoderNoiseStd;
  }
  if(encoderNoiseSourceUsedOut) {
    *encoderNoiseSourceUsedOut = lastEncoderNoiseSource;
  }
  return true;
}



static bool propagateNoImuWithWheelSe2MinsStyle(
    const okvis::WheelParameters& wp,
    const okvis::kinematics::Transformation& T_BS,
    const okvis::kinematics::Transformation& T_WS_prev,
    const okvis::Time& t_prev,
    double left_prev, double right_prev,
    const okvis::Time& t_cur,
    double left_cur, double right_cur,
    const okvis::WheelEncoderMeasurementDeque& past,
    okvis::kinematics::Transformation& T_WS_out) {
  Eigen::Vector3d dxyyaw = Eigen::Vector3d::Zero();
  Eigen::Matrix3d information = Eigen::Matrix3d::Identity();
  if(!integrateWheelSe2MinsStyle(
         wp,
         t_prev, left_prev, right_prev,
         t_cur, left_cur, right_cur,
         past,
         dxyyaw, information,
         nullptr, nullptr)) {
    return false;
  }

  const kinematics::Transformation T_SB = T_BS.inverse();
  const kinematics::Transformation T_WB_prev = T_WS_prev * T_SB;

  kinematics::Transformation dT_Bk_Bkp1;
  dT_Bk_Bkp1.set(
      Eigen::Vector3d(dxyyaw.x(), dxyyaw.y(), 0.0),
      Eigen::Quaterniond(Eigen::AngleAxisd(dxyyaw.z(), Eigen::Vector3d::UnitZ())));

  const kinematics::Transformation T_WB_cur = T_WB_prev * dT_Bk_Bkp1;
  T_WS_out = T_WB_cur * T_BS;
  return true;
}

// Constructor.
ThreadedSlam::ThreadedSlam(ViParameters &parameters, std::string dBowDir, se::SubMapConfig subMapConfig) :
  visualizer_(parameters),
  hasStarted_(false),
  frontend_(parameters.nCameraSystem.numCameras(), dBowDir),
  parameters_(parameters),
  submapConfig_(subMapConfig),
  useAlignmentFactors_(submapConfig_.useMap2LiveFactors)
{
  setBlocking(false);
  init();
  
  ///// HACK: multi-session and multi-agent //////
  //frontend_.loadComponent(
  //  "/Users/leuteneg/Documents/datasets/euroc/V2_03_difficult/mav0/okvis2-slam-final_map.g2o",
  //  parameters_.imu, parameters_.nCameraSystem);
  ////////////////////////////////////////////////
}

// Initialises settings and calls startThreads().
void ThreadedSlam::init()
{
  assert(parameters_.nCameraSystem.numCameras() > 0);
  const size_t numCameras = parameters_.nCameraSystem.numCameras();
  shutdown_ = false;

  {
    // Deterministic replay contract: no OpenCV-internal thread pools.
    cv::setNumThreads(1);
    LOG(INFO) << "[Deterministic] serialized pipeline + cv::setNumThreads(1)";
  }

  // setup frontend
  frontend_.setBriskDetectionOctaves(size_t(parameters_.frontend.octaves));
  frontend_.setBriskDetectionThreshold(parameters_.frontend.detection_threshold);
  frontend_.setBriskDetectionAbsoluteThreshold(parameters_.frontend.absolute_threshold);
  frontend_.setBriskMatchingThreshold(parameters_.frontend.matching_threshold);
  frontend_.setBriskDetectionMaximumKeypoints(size_t(parameters_.frontend.max_num_keypoints));
  frontend_.setKeyframeInsertionOverlapThreshold(float(parameters_.frontend.keyframe_overlap));

  // setup estimator
  estimator_.addImu(parameters_.imu);
  for (size_t im = 0; im < numCameras; ++im) {
    // parameters_.camera_extrinsics is never set (default 0's)...
    // do they ever change?
    estimator_.addCamera(parameters_.camera);
  }
  if(parameters_.gps){
    estimator_.addGps(*parameters_.gps);
  }
  estimator_.setDetectorUniformityRadius(parameters_.frontend.detection_threshold);

  // time limit if requested
  if(parameters_.estimator.enforce_realtime) {
    estimator_.setOptimisationTimeLimit(
          parameters_.estimator.realtime_time_limit,
          parameters_.estimator.realtime_min_iterations);
  }

  // Set calibration parameters for live-to-map factor
  // TODO: generalize to n > 1 mapping camera
  if(parameters_.output.enable_submapping) {
    if(parameters_.lidar){
      T_SD_ = parameters_.lidar.value().T_SL;
    }
    else{
      std::shared_ptr<const cameras::CameraBase> camera;
      kinematics::Transformation T_SD;
      bool mapping_camera_found = false;
      for(size_t i = 0; i < parameters_.nCameraSystem.numCameras(); i++){
        if(parameters_.nCameraSystem.cameraType(i).isUsedMapping) {
          mapping_camera_found = true;
          if (!parameters_.nCameraSystem.cameraType(i).depthType.needRectify) {
            camera = parameters_.nCameraSystem.cameraGeometry(i);
            T_SD = *parameters_.nCameraSystem.T_SC(i);
          } else {
            camera = parameters_.nCameraSystem.rectifyCameraGeometry(i);
            T_SD = *parameters_.nCameraSystem.rectifyT_SC(i);
            T_rect_ = parameters_.nCameraSystem.T_SC(i)->inverse() * T_SD;
          }
          break;
        }
      }
      if(!mapping_camera_found){
        LOG(WARNING) << "Neither LiDAR nor camera for mapping specified! Running in VI mode without depth." \
        "If you want to run without depth specify enabling_submapping: false in the okvis_config. If you want to use" \
        "the LiDAR, please specify a lidar section in the okvis_config. If you wanted to use depth from cameras " \
        ", please specify mapping: true for the camera from which depth will be integrated.";
        useAlignmentFactors_ = false;
      } else {
        se::PinholeCamera::Config depthCameraConfig;
        Eigen::VectorXd intrinsics;
        camera->getIntrinsics(intrinsics);
        depthCameraConfig.fx = intrinsics(0);
        depthCameraConfig.fy = intrinsics(1);
        depthCameraConfig.cx = intrinsics(2);
        depthCameraConfig.cy = intrinsics(3);
        depthCameraConfig.T_BS = T_SD.T().cast<float>();
        depthCameraConfig.width = camera->imageWidth();
        depthCameraConfig.height = camera->imageHeight();
        depthCameraConfig.near_plane = submapConfig_.near_plane;
        depthCameraConfig.far_plane = submapConfig_.far_plane;
        depthCamera_.reset(new se::PinholeCamera(depthCameraConfig, submapConfig_.depthImageResDownsampling));
        T_SD_ = T_SD;
      }
    }
  } else if(useAlignmentFactors_){
    useAlignmentFactors_ = false;
    LOG(WARNING) << "Alignment factors have been set in the se2_config but the enable_submapping in the okvis_config is set to false." \
    " Due to this inconsistency you will be running VI mode no submap constraints.";
  }

  if(useAlignmentFactors_ && parameters_.output.enable_submapping){
    LOG(INFO) << "[Info SLAM] SLAM will be using Submap Alignment Constraints.";
  }

  // Ground normal Metric3D worker (optional, online).
  if(parameters_.ground_normal && (*parameters_.ground_normal).use) {
    const auto& gp = *parameters_.ground_normal;
    metric3dNormalWorker_.reset(new okvis::Metric3dNormalWorker(gp));
    if(!metric3dNormalWorker_->start()) {
      LOG(ERROR) << "[GroundNormal] Failed to start Metric3D worker; disabling ground normal constraints.";
      metric3dNormalWorker_.reset();
      parameters_.ground_normal.reset();
    }
  }

  // Reset arc-length bookkeeping.
  arcLengthByStateId_.clear();
  keyframeIdsByArc_.clear();
  lastArcLengthStateId_ = StateId(0);
  lastArcLength_ = 0.0;
  observedLookAheadMaxDeltaS_ = 0.0;
  metric3dRequestedStates_.clear();
  metric3dEnqueueSteadyNsByPoseId_.clear();
  metric3dRequestByPoseId_.clear();
  metric3dEnqueueCount_ = 0;
  metric3dPopCount_ = 0;
  metric3dOkCount_ = 0;
  metric3dFailCount_ = 0;
  metric3dAcceptedCount_ = 0;
  metric3dDropNoArcCount_ = 0;
  metric3dDropNoCameraCount_ = 0;
  metric3dDropLookAheadCount_ = 0;
  metric3dDropBusyCount_ = 0;
  metric3dDropStaleLatencyCount_ = 0;
  leverbFitOk_ = 0;
  leverbFitRejResid_ = 0;
  leverbFitRejMinPx_ = 0;
  leverbObsDropped_ = 0;
  metric3dWorkerTotalMsSum_ = 0.0;
  metric3dWorkerTotalMsMax_ = 0.0;
  metric3dE2eLatencyCount_ = 0;
  metric3dE2eLatencyMsSum_ = 0.0;
  metric3dE2eLatencyMsMax_ = 0.0;
  {
    std::lock_guard<std::mutex> lk(metric3dImageCacheMutex_);
    metric3dBgrImageByStampNs_.clear();
  }
  wheelAnchor_.valid = false;
  hasCurrentWheelEncoderNoiseStd_ = false;
  currentWheelEncoderNoiseStd_ = 0.0;
  currentWheelEncoderNoiseSource_ = TrackingState::WheelEncoderNoiseSource::None;
  initMetric3dLookAheadPlaneOffsets();

  startThreads();
}

void ThreadedSlam::initMetric3dLookAheadPlaneOffsets() {
  metric3dLookAheadPlaneAnchors_.clear();
  metric3dLookAheadPlaneSourceReleaseAfterPoseId_.clear();
  metric3dLookAheadPlaneStoredCount_ = 0;
  metric3dLookAheadPlaneAppliedCount_ = 0;
  metric3dLookAheadPlaneDroppedCount_ = 0;
}

void ThreadedSlam::closeMetric3dLookAheadPlaneOffsets() {
  LOG(INFO) << "[GroundNormal][AblationCounters] normal_meas_added="
            << metric3dNormalMeasAddedCount_
            << " contact_added=" << metric3dContactAddedCount_
            << " anchors_stored=" << metric3dLookAheadPlaneStoredCount_
            << " drops_lookahead=" << metric3dDropLookAheadCount_;
  metric3dLookAheadPlaneSourceReleaseAfterPoseId_.clear();
  metric3dLookAheadPlaneAnchors_.clear();
}

void ThreadedSlam::maybeApplyMetric3dLookAheadPlaneOffsets(
    StateId poseId, double poseArcLength) {
  if(!(parameters_.ground_normal && (*parameters_.ground_normal).use)) {
    return;
  }
  const auto& gp = *parameters_.ground_normal;
  if(metric3dLookAheadPlaneAnchors_.empty() || !std::isfinite(poseArcLength)) {
    return;
  }

  kinematics::Transformation T_WS;
  try {
    T_WS = estimator_.pose(poseId);
  } catch(...) {
    return;
  }
  const kinematics::Transformation T_SB = parameters_.imu.T_BS.inverse(); // S <- B
  const kinematics::Transformation T_SC = *parameters_.nCameraSystem.T_SC(0); // S <- C
  const kinematics::Transformation T_WB = T_WS * T_SB;
  const Eigen::Vector3d q_B = groundContactReferencePointBody(gp);
  const Eigen::Vector3d pContactW = T_WB.r() + T_WB.C() * q_B;

  for(auto it = metric3dLookAheadPlaneAnchors_.begin();
      it != metric3dLookAheadPlaneAnchors_.end();) {
    if(poseArcLength < it->targetS) {
      ++it;
      continue;
    }
    const double travel = poseArcLength - it->sourceS;
    const double overshoot = poseArcLength - it->targetS;
    const double unaryResidual = it->n_W.dot(pContactW - it->planePoint_W);

    bool sourcePoseAvailable = false;
    kinematics::Transformation T_WS_source;
    try {
      T_WS_source = estimator_.pose(it->sourcePoseId);
      sourcePoseAvailable = true;
    } catch(...) {
      sourcePoseAvailable = false;
    }

    const bool samePose = poseId == it->sourcePoseId;
    const bool insufficientTravel =
        travel < okvis::wolf_runtime::kGroundNormalLookaheadPlaneOffsetMinSourceTargetM;
    const bool excessiveOvershoot =
        overshoot > okvis::wolf_runtime::kGroundNormalLookaheadPlaneOffsetMaxOvershootM;
    // Preserve the fixed-plane initial-residual gate for binary contact.
    const bool excessiveResidual = !std::isfinite(unaryResidual) ||
        std::abs(unaryResidual) > okvis::wolf_runtime::kGroundNormalLookaheadPlaneOffsetMaxInitialResidualM;

    const char* reason = "ok";
    if(samePose) {
      reason = "same_pose_forbidden";
    } else if(insufficientTravel) {
      reason = "insufficient_source_target_travel";
    } else if(excessiveOvershoot) {
      reason = "association_overshoot";
    } else if(excessiveResidual) {
      reason = "initial_residual_gate";
    } else if(!sourcePoseAvailable) {
      reason = "source_pose_unavailable";
    }

    bool added = false;
    if(std::string(reason) == "ok") {
      const double info = 1.0 / std::max(1.0e-12, it->sigmaM * it->sigmaM);
      added = estimator_.addGroundNormalBinaryPlaneContactOnAllGraphs(
          it->sourcePoseId, poseId, it->n_C, it->d_C, q_B,
          T_SC.C(), T_SC.r(), T_SB.C(), T_SB.r(), info, std::string("Cauchy"));
      if(!added) {
        reason = "factor_add_failed";
      }
    }

    if(added) {
      ++metric3dContactAddedCount_;
    }
    if(added) {
      metric3dLookAheadPlaneSourceReleaseAfterPoseId_[it->sourcePoseId] =
          poseId.value();
    }
    if(added) {
      ++metric3dLookAheadPlaneAppliedCount_;
    } else {
      ++metric3dLookAheadPlaneDroppedCount_;
    }
    it = metric3dLookAheadPlaneAnchors_.erase(it);
  }
}

void ThreadedSlam::attachMetric3dDisplayNormal(State& state) {
  std::lock_guard<std::mutex> lk(metric3dDisplayNormalMutex_);
  const auto it = metric3dDisplayNormalByStateId_.find(state.id.value());
  if(it == metric3dDisplayNormalByStateId_.end()) {
    return;
  }
  state.hasMetric3dGroundNormal = true;
  state.metric3dGroundNormalC = it->second.n_meas_C;
  state.metric3dGroundNormalW = it->second.has_meas_W
      ? it->second.n_meas_W
      : Eigen::Vector3d::Zero();
  state.metric3dGroundNormalSTarget = it->second.s_target;
}

// Start all threads.
void ThreadedSlam::startThreads()
{

  // visualisation
  if(parameters_.output.display_matches) {
    visualisationThread_ = std::thread(&ThreadedSlam::visualisationLoop, this);
  }

  //setMainThreadPriority(SCHED_RR, 99);

  // publishing
  publishingThread_ = std::thread(&ThreadedSlam::publishingLoop, this);

}

// Destructor. This calls Shutdown() for all threadsafe queues and joins all threads.
ThreadedSlam::~ThreadedSlam()
{

  // shutdown and join threads
  stopThreading();
}

// Add a new image.
bool ThreadedSlam::addImages(const okvis::Time & stamp,
                             const std::map<size_t, cv::Mat> & images,
                             const std::map<size_t, cv::Mat> & depthImages)
{
  // remove image delay:
  // timestamp_camera_correct = timestamp_camera - image_delay
  const Time stampCorrected = stamp - Duration(parameters_.camera.image_delay);

  // assemble frame
  const size_t numCameras = parameters_.nCameraSystem.numCameras();
  std::vector<okvis::CameraMeasurement> frames(numCameras);
  frames.at(0).timeStamp = stampCorrected; // slight hack -- always have the timestamp here.

  bool useFrame = false;
  for(const auto & image : images) {
    if(parameters_.nCameraSystem.isCameraConfigured(image.first) &&
       parameters_.nCameraSystem.cameraType(image.first).isUsed) {
      const auto cameraType = parameters_.nCameraSystem.cameraType(image.first);
      cv::Mat gray_for_tracking;
      cv::Mat bgr_for_metric3d;

      if(image.second.channels() == 1) {
        if(isBayerPatternEnabled(cameraType.bayerPattern)) {
          if(!debayerToGrayAndBgr(image.second, cameraType.bayerPattern,
                                  gray_for_tracking, &bgr_for_metric3d)) {
            LOG(WARNING) << "[Image] Bayer debayer failed for camera " << image.first
                         << ". Falling back to raw mono.";
            gray_for_tracking = image.second;
            cv::cvtColor(image.second, bgr_for_metric3d, cv::COLOR_GRAY2BGR);
          }
        } else {
          gray_for_tracking = image.second;
          cv::cvtColor(image.second, bgr_for_metric3d, cv::COLOR_GRAY2BGR);
        }
      } else {
        if(isBayerPatternEnabled(cameraType.bayerPattern)) {
          LOG_FIRST_N(WARNING, 1)
              << "[Image] bayer_pattern is set, but input already has "
              << image.second.channels()
              << " channels. Skipping Bayer conversion.";
        }
        cv::cvtColor(image.second, gray_for_tracking, cv::COLOR_BGR2GRAY);
        bgr_for_metric3d = image.second;
      }

      frames.at(image.first).measurement.image = gray_for_tracking;
      frames.at(image.first).measurement.classificationImage = bgr_for_metric3d;
      frames.at(image.first).timeStamp = stampCorrected;
      frames.at(image.first).sensorId = image.first;
      frames.at(image.first).measurement.deliversKeypoints = false;
      useFrame = true;

      if(image.first == 0
         && parameters_.ground_normal
         && (*parameters_.ground_normal).use
         && metric3dNormalWorker_
         && !bgr_for_metric3d.empty()) {
        const uint64_t stamp_ns = stampCorrected.toNSec();
        std::lock_guard<std::mutex> lk(metric3dImageCacheMutex_);
        metric3dBgrImageByStampNs_[stamp_ns] = bgr_for_metric3d.clone();
        while(metric3dBgrImageByStampNs_.size() > 16) {
          metric3dBgrImageByStampNs_.erase(metric3dBgrImageByStampNs_.begin());
        }
      }
    }
  }

  for(const auto & depthImage : depthImages) {
    if(parameters_.nCameraSystem.cameraType(depthImage.first).isUsed) {
      frames.at(depthImage.first).measurement.depthImage = depthImage.second;
      frames.at(depthImage.first).timeStamp = stampCorrected;
      frames.at(depthImage.first).sensorId = depthImage.first;
      frames.at(depthImage.first).measurement.deliversKeypoints = false;
    }
  }

  if(!useFrame) {
    return true; // the frame is not used, so quitely ignore.
  }

  if (blocking_)
  {
    return cameraMeasurementsReceived_.PushBlockingIfFull(frames,1);
  }
  else
  {
    if(cameraMeasurementsReceived_.PushNonBlockingDroppingIfFull(frames, cameraInputQueueSize)) {
      LOG(WARNING) << "frame drop ";
      return false;
    }
    return true;
  }
}

// Add an IMU measurement.
bool ThreadedSlam::addImuMeasurement(const okvis::Time& stamp,
                                     const Eigen::Vector3d& alpha,
                                     const Eigen::Vector3d& omega)
{
  static bool warnOnce = true;
  if (!parameters_.imu.use) {
    if (warnOnce) {
      LOG(WARNING) << "imu measurement added, but IMU disabled";
      warnOnce = false;
    }
    return false;
  }
  okvis::ImuMeasurement imu_measurement;
  imu_measurement.measurement.accelerometers.x() = parameters_.imu.s_a.x() * alpha.x();
  imu_measurement.measurement.accelerometers.y() = parameters_.imu.s_a.y() * alpha.y();
  imu_measurement.measurement.accelerometers.z() = parameters_.imu.s_a.z() * alpha.z();
  imu_measurement.measurement.gyroscopes = omega;
  imu_measurement.timeStamp = stamp;

  const int imuQueueSize = 5000;

  if (blocking_)
  {
    return imuMeasurementsReceived_.PushBlockingIfFull(imu_measurement, size_t(imuQueueSize));
  }
  else
  {
    if(imuMeasurementsReceived_.PushNonBlockingDroppingIfFull(
         imu_measurement, size_t(imuQueueSize))) {
      LOG(WARNING) << "imu measurement drop ";
      return false;
    }
    return true;
  }

}

// Add a LiDAR measurement.
bool ThreadedSlam::addLidarMeasurement(const okvis::Time &stamp,
                                       const Eigen::Vector3d &rayMeasurement)
{
  if(!useAlignmentFactors_){
    return false;
  }

  okvis::LidarMeasurement lidarMeasurement;
  lidarMeasurement.measurement.rayMeasurement = rayMeasurement;
  lidarMeasurement.measurement.intensity = 0;
  lidarMeasurement.timeStamp = stamp;

  const int lidarQueueSize = 500000;
  sensorMeasurementDownsamplingCounter_ ++;
  bool drop = false;
  if(sensorMeasurementDownsamplingCounter_ % submapConfig_.sensorMeasurementDownsampling == 0){
    if (blocking_)
    {
      return lidarMeasurementsReceived_.PushBlockingIfFull(lidarMeasurement, size_t(lidarQueueSize));
    }
    else
    {
      drop = lidarMeasurementsReceived_.PushNonBlockingDroppingIfFull(
              lidarMeasurement, size_t(lidarQueueSize));
      if(drop)
        LOG(WARNING) << "lidar measurement drop ";
    }
    return drop;
  }
  return true;
}

bool ThreadedSlam::addDepthMeasurement(const okvis::Time &stamp,
                                       const cv::Mat &depthImage,
                                       const std::optional<cv::Mat> &sigmaImage) {
  CameraMeasurement depthMeasurement;
  
  // This assumes the image_delay is also applied to the depth camera.
  // That is valid for most of RGB-D cameras and network depths.
  // But, caution is needed if a depth camera has a different timestamp delay than gray (or RGB) camera.
  depthMeasurement.timeStamp = stamp - Duration(parameters_.camera.image_delay);
  depthMeasurement.measurement.depthImage = submapConfig_.depthScalingFactor*depthImage;
  if (sigmaImage) {
    depthMeasurement.measurement.sigmaImage = sigmaImage.value();
  }

  // We want to buffer 4 depth images to give OKVIS to have time to compute the states
  const size_t depthQueueSize = 4;
  sensorMeasurementDownsamplingCounter_ ++;
  bool drop = false;
  if(sensorMeasurementDownsamplingCounter_ % submapConfig_.sensorMeasurementDownsampling == 0){
    sensorMeasurementDownsamplingCounter_ = 0;
    if (blocking_) {
      return depthMeasurementsReceived_.PushBlockingIfFull(depthMeasurement, depthQueueSize);
    }
    else {
      drop = depthMeasurementsReceived_.PushNonBlockingDroppingIfFull(depthMeasurement, depthQueueSize);
      if (drop) 
        LOG(WARNING) << "Depth measurement drop ";
    }
    return drop;
  }
  return true;
}

// Add a GPS measurement.
bool ThreadedSlam::addGpsMeasurement(const okvis::Time& stamp,
                                     const Eigen::Vector3d& pos,
                                     const Eigen::Vector3d& err)
{
  okvis::GpsMeasurement  gps_measurement;
  okvis::GpsSensorReadings gpsReading(pos, err(0), err(1), err(2));
  gps_measurement.timeStamp = stamp;
  gps_measurement.measurement = gpsReading;
  const int gpsQueueSize = 5000;

  if (blocking_)
  {
    return gpsMeasurementsReceived_.PushBlockingIfFull(gps_measurement, size_t(gpsQueueSize));
  }
  else
  {
    if(gpsMeasurementsReceived_.PushNonBlockingDroppingIfFull(gps_measurement, size_t(gpsQueueSize))) {
      LOG(WARNING) << "gps measurement drop ";
      return false;
    }

    return true;
  }

}

// Add a GPS measurement (geodetic input).
bool ThreadedSlam::addGeodeticGpsMeasurement(const okvis::Time& stamp,
                                             double lat, double lon, double height,
                                             double hAcc, double vAcc)
{

  okvis::GpsMeasurement  gps_measurement;
  okvis::GpsSensorReadings gpsReading(lat, lon, height, hAcc, vAcc);
  gps_measurement.timeStamp = stamp;
  gps_measurement.measurement = gpsReading;
  const int gpsQueueSize = 5000;

  if (blocking_)
  {
    return gpsMeasurementsReceived_.PushBlockingIfFull(gps_measurement, size_t(gpsQueueSize));
  }
  else
  {
    if(gpsMeasurementsReceived_.PushNonBlockingDroppingIfFull(gps_measurement, size_t(gpsQueueSize))) {
      LOG(WARNING) << "gps measurement drop ";
      return false;
    }

    return true;
  }

}

// hyunho, 2025-12-29: add wheel encoder measurement
bool ThreadedSlam::addWheelEncoderMeasurement(const okvis::Time& stamp,
                                              const int64_t& left_count,
                                              const int64_t& right_count)
{
  if(!parameters_.wheel || !(*parameters_.wheel).use) {
    return false;
  }
  okvis::WheelEncoderMeasurement meas;
  meas.timeStamp = stamp;
  meas.measurement = okvis::WheelEncoderReadings(left_count, right_count);
  const int wheelQueueSize = 50000;
  if (blocking_) {
    return wheelMeasurementsReceived_.PushBlockingIfFull(meas, size_t(wheelQueueSize));
  } else {
    if(wheelMeasurementsReceived_.PushNonBlockingDroppingIfFull(meas, size_t(wheelQueueSize))) {
      LOG(WARNING) << "wheel measurement drop ";
      return false;
    }
    return true;
  }
}

// Add Submap alignment constraints to estimator
bool ThreadedSlam::addSubmapAlignmentConstraints(const SupereightMapType* submap_A_ptr,
                                                 const SupereightMapType* submap_B_ptr,
                                                 const uint64_t& frame_A_id, const uint64_t& frame_B_id,
                                                 std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>>& pointCloud,
                                                 std::vector<float> sensorError) {

  submapAlignmentFactorsReceived_.PushNonBlocking(
          AlignmentTerm(submap_A_ptr, submap_B_ptr,frame_A_id,frame_B_id, pointCloud, sensorError));

  return true;
}

// Set the blocking variable that indicates whether the addMeasurement() functions
// should return immediately (blocking=false), or only when the processing is complete.
void ThreadedSlam::setBlocking(bool blocking)
{
  blocking_ = blocking;
  // disable time limit for optimization
  if(blocking_)
  {
    /// \todo Lock estimator
    //estimator_.setOptimizationTimeLimit(-1.0,parameters_.optimization.max_iterations);
  }
}

bool ThreadedSlam::getNextFrame(MultiFramePtr &multiFrame) {
  std::vector<okvis::CameraMeasurement> frames;
  if(!cameraMeasurementsReceived_.getCopyOfFront(&frames)) {
    return false;
  }
  const size_t numCameras = frames.size();
  multiFrame.reset(new okvis::MultiFrame(parameters_.nCameraSystem, frames.at(0).timeStamp, 0));
  bool success = false;
  for(size_t im = 0; im < numCameras; ++im)
  {
    cv::Mat filtered = frames.at(im).measurement.image;
    if(!filtered.empty()) {
      success = true; // require at least one image, depth-only is not considered a success.
    }
    multiFrame->setImage(im, filtered);
    multiFrame->setClassificationImage(im, frames.at(im).measurement.classificationImage);
    multiFrame->setDepthImage(im, frames.at(im).measurement.depthImage);
  }
  return success;
}

bool ThreadedSlam::processFrame() {
  MultiFramePtr multiFrame;
  ImuMeasurement imuMeasurement;
  LidarMeasurement lidarMeasurement;
  GpsMeasurement gpsMeasurement;
  CameraMeasurement depthMeasurement;
  WheelEncoderMeasurement wheelMeasurement; // hyunho, 2025-12-29: add wheel encoder measurement
  const size_t numCameras = parameters_.nCameraSystem.numCameras();

  kinematics::Transformation T_WS;
  SpeedAndBias speedAndBias;
  bool hasNoImuWheelVelocityGuess = false;
  Eigen::Vector3d noImuWheelVelocityGuess_W = Eigen::Vector3d::Zero();

  bool ranDetection = false;
  if(firstFrame_) {
    // in the very beginning, we need to wait for the IMU
    if(parameters_.imu.use && !imuMeasurementsReceived_.getCopyOfFront(&imuMeasurement)) {
      return false;
    }

    // now get the frames (synchronised timestamp)
    if(!getNextFrame(multiFrame)) {
      return false;
    }

    if(parameters_.imu.use) {
      if(multiFrame->timestamp()-Duration(imuTemporalOverlap) <= imuMeasurement.timeStamp) {
        // that's bad, we have frames without IMU measurements. Discard too old frames
        LOG(WARNING) << "startup: dropping frame because IMU measurements are newer, t="
                     << imuMeasurement.timeStamp;
        std::vector<okvis::CameraMeasurement> frames;
        cameraMeasurementsReceived_.PopBlocking(&frames);
        return false;
      }

      // also make sure we have enough IMU measuerements
      if(!imuMeasurementsReceived_.getCopyOfBack(&imuMeasurement)) {
        return false;
      }
      if(imuMeasurement.timeStamp < multiFrame->timestamp() + Duration(imuTemporalOverlap)) {
        return false; // wait for more IMU measurements
      }

      // now get all relevant IMU measurements we have received thus far
      do {
        if(imuMeasurementsReceived_.PopNonBlocking(&imuMeasurement))
        {
          imuMeasurementDeque_.push_back(imuMeasurement);
        } else {
          return false;
        }
      } while(imuMeasurementDeque_.back().timeStamp
              < multiFrame->timestamp() + Duration(imuTemporalOverlap));
    }

    // Drop LiDAR MEasurements before first frame ToDo: is this necessary?
    while(!lidarMeasurementsReceived_.Empty()
      && lidarMeasurementsReceived_.queue_.front().timeStamp < multiFrame->timestamp()){
      lidarMeasurementsReceived_.PopBlocking(&lidarMeasurement);
    }

    // Drop GPS Measurements that are older than the first frame (= first state)
    while(!gpsMeasurementsReceived_.Empty() && gpsMeasurementsReceived_.queue_.front().timeStamp < multiFrame ->timestamp()){
        gpsMeasurementsReceived_.PopBlocking(&gpsMeasurement);
    } // nothing else to do here for GPS

    // hyunho, 2025-12-29: Drop wheel measurements older than the first frame (but keep the latest as baseline)
    if(parameters_.wheel && (*parameters_.wheel).use) {
      WheelEncoderMeasurement lastBefore;
      bool hasLast = false;
      while(!wheelMeasurementsReceived_.Empty() && wheelMeasurementsReceived_.queue_.front().timeStamp <= multiFrame->timestamp()){
        if(wheelMeasurementsReceived_.PopBlocking(&wheelMeasurement)) {
          lastBefore = wheelMeasurement;
          hasLast = true;
        }
      }
      if(hasLast) {
        // initialise anchor with the first state's wheel reading
        wheelAnchor_.valid = false; // will be set once the first state is created
        hasCurrentWheelEncoderNoiseStd_ = false;
        currentWheelEncoderNoiseStd_ = 0.0;
        currentWheelEncoderNoiseSource_ = TrackingState::WheelEncoderNoiseSource::None;
        wheelMeasurementDeque_.clear();
        wheelMeasurementDeque_.push_back(lastBefore);
        // hyunho, 2026-07-27: seed the received-reference to the same baseline sample so the
        // first drained sample diffs against it (identical to legacy deque.back()); reset trackers.
        lastReceivedWheelSample_ = lastBefore;
        hasLastReceivedWheelSample_ = true;
        wheelRejectStreakActive_ = false;
        wheelRejectStreakCount_ = 0;
        // Commit4 v3: reset synthesis state (offsets start at zero; corrected == raw until the
        // first one-sided freeze).
        wheelSynthOffsetLeft_ = 0;
        wheelSynthOffsetRight_ = 0;
        recoveredWheelStampsNs_.clear();
        wheelSynthEpisodeActive_ = false;
        hasLastGoodWheelDelta_ = false;
      }
    }

    firstFrame_ = false;
  } else {
    // wait for next frame
    if(!getNextFrame(multiFrame)) {
      if(optimisationThread_.joinable()) {
        // in the very beginning, we can't join because it was not started
        optimisationThread_.join();
      }

      return false;
    }
    // now get all relevant IMU measurements we have received thus far
    if(parameters_.imu.use) {
      while(!shutdown_ && imuMeasurementDeque_.back().timeStamp <
            multiFrame->timestamp() + Duration(imuTemporalOverlap))
      {
        if(imuMeasurementsReceived_.PopNonBlocking(&imuMeasurement))
        {
          imuMeasurementDeque_.push_back(imuMeasurement);
        } else {
          return false;
        }
      }
    }
  }
  if (!lastOptimisedState_.id.isInitialised()) {
    // initial state
    if (parameters_.imu.use) {
      bool success = ceres::ImuError::initPose(imuMeasurementDeque_, T_WS);
      OKVIS_ASSERT_TRUE_DBG(Exception,
                            success,
                            "pose could not be initialized from imu measurements.")
      (void) (success); // avoid warning on unused variable
    } else {
      // otherwise we assume the camera is vertical & upright
      kinematics::Transformation T_WC;
      T_WC.set(T_WC.r(), T_WC.q() * Eigen::Quaterniond(-sqrt(2), sqrt(2), 0, 0));
      T_WS = T_WC * parameters_.nCameraSystem.T_SC(0)->inverse();
    }

    // detection -- needed to check if we can start up
    TimerSwitchable detectTimer("1 DetectAndDescribe");
    if(parameters_.frontend.parallelise_detection) {
      std::vector<std::shared_ptr<std::thread>> detectionThreads;
      for(size_t im = 1; im < numCameras; ++im) {
        kinematics::Transformation T_WC = T_WS * (*parameters_.nCameraSystem.T_SC(im));
        if(!multiFrame->image(im).empty()) {
          detectionThreads.emplace_back(
              new std::thread(&Frontend::detectAndDescribe, &frontend_,
                              im,  multiFrame, T_WC, nullptr));
        }
      }
      kinematics::Transformation T_WC0 = T_WS * (*parameters_.nCameraSystem.T_SC(0));
      if(!multiFrame->image(0).empty()) {
        frontend_.detectAndDescribe(0, multiFrame, T_WC0, nullptr);
      }
      for(size_t i = 0; i < detectionThreads.size(); ++i) {
        detectionThreads[i]->join();
      }
    } else {
      for(size_t im = 0; im < numCameras; ++im) {
        kinematics::Transformation T_WC = T_WS * (*parameters_.nCameraSystem.T_SC(im));
        if(!multiFrame->image(im).empty()) {
          frontend_.detectAndDescribe(im,  multiFrame, T_WC, nullptr);
        }
      }
    }
    if(!frontend_.isInitialized() && multiFrame->numKeypoints() < 15) {
      LOG(WARNING) << "Not enough keypoints (" << multiFrame->numKeypoints()
                   << ") -- cannot initialise yet.";
      std::vector<okvis::CameraMeasurement> frames;
      cameraMeasurementsReceived_.PopBlocking(&frames);
      return false;
    }
    ranDetection = true;
    detectTimer.stop();

  } else {
    // propagate to have a sensible pose estimate (as needed for detection)
    if (parameters_.imu.use) {
      // NOTE: we are not allowed to access the Estimator object here, as optimisation might run.
      T_WS = lastOptimisedState_.T_WS;
      kinematics::Transformation T_WS_prev = T_WS;
      speedAndBias.head<3>() = lastOptimisedState_.v_W;
      speedAndBias.segment<3>(3) = lastOptimisedState_.b_g;
      speedAndBias.tail<3>() = lastOptimisedState_.b_a;
      ceres::ImuError::propagation(imuMeasurementDeque_,
                                           parameters_.imu,
                                           T_WS,
                                           speedAndBias,
                                           lastOptimisedState_.timestamp,
                                           multiFrame->timestamp());
    } else {
      T_WS = lastOptimisedState_.T_WS;
      bool propagatedNoImu = false;
      if(parameters_.wheel && (*parameters_.wheel).use) {
        const okvis::WheelParameters& wp = *parameters_.wheel;
        // For MINS-style SE2 propagation, ingest wheel samples up to current frame
        // before integration so that intermediate segments are available in deque.
        {
          while(!shutdown_ && !wheelMeasurementsReceived_.Empty()
                && wheelMeasurementsReceived_.queue_.front().timeStamp <= multiFrame->timestamp())
          {
            if(wheelMeasurementsReceived_.PopBlocking(&wheelMeasurement)) {
              if(!ingestWheelMeasurement(wp, wheelMeasurement)) {
                LOG_EVERY_N(WARNING, 200)
                    << "Dropped wheel sample during no-IMU propagation due to outlier gating.";
              }
            }
          }
        }
        double left_prev = 0.0, right_prev = 0.0;
        double left_cur = 0.0, right_cur = 0.0;

        bool has_prev = false;
        auto itPrev = wheelCountsByStateId_.find(lastOptimisedState_.id.value());
        if(itPrev != wheelCountsByStateId_.end() && itPrev->second.valid) {
          left_prev = itPrev->second.left;
          right_prev = itPrev->second.right;
          has_prev = true;
        } else {
          has_prev = interpolateWheelCountsAt(wp,
                                              lastOptimisedState_.timestamp,
                                              wheelMeasurementDeque_,
                                              wheelMeasurementsReceived_,
                                              left_prev, right_prev,
                                              wheelSynthOffsetLeft_, wheelSynthOffsetRight_);
        }

        const bool has_cur = interpolateWheelCountsAt(wp,
                                                      multiFrame->timestamp(),
                                                      wheelMeasurementDeque_,
                                                      wheelMeasurementsReceived_,
                                                      left_cur, right_cur,
                                                      wheelSynthOffsetLeft_, wheelSynthOffsetRight_);

        if(has_prev && has_cur) {
          {
            propagatedNoImu = propagateNoImuWithWheelSe2MinsStyle(
                wp,
                parameters_.imu.T_BS,
                lastOptimisedState_.T_WS,
                lastOptimisedState_.timestamp,
                left_prev, right_prev,
                multiFrame->timestamp(),
                left_cur, right_cur,
                wheelMeasurementDeque_,
                T_WS);
          }
        }
      }

      // If wheel propagation succeeded, derive a velocity guess from the propagated pose.
      // This replaces the default no-IMU constant-velocity carry-over at state creation.
      if(propagatedNoImu) {
        const double dt_wheel = (multiFrame->timestamp() - lastOptimisedState_.timestamp).toSec();
        if(dt_wheel > 1e-6) {
          const Eigen::Vector3d v_guess_W = (T_WS.r() - lastOptimisedState_.T_WS.r()) / dt_wheel;
          if(v_guess_W.array().isFinite().all()) {
            hasNoImuWheelVelocityGuess = true;
            noImuWheelVelocityGuess_W = v_guess_W;

          }
        }
      }

      // Fallback: previous constant-velocity extrapolation.
      if(!propagatedNoImu && preLastOptimisedState_.id.isInitialised()) {
        const double dt_last =
            (lastOptimisedState_.timestamp - preLastOptimisedState_.timestamp).toSec();
        if(dt_last > 1e-6) {
          const double r = (multiFrame->timestamp() - lastOptimisedState_.timestamp).toSec() / dt_last;
          kinematics::Transformation T_WS_m1 = preLastOptimisedState_.T_WS;
          Eigen::Vector3d dr = r * (T_WS.r() - T_WS_m1.r());
          Eigen::AngleAxisd daa(T_WS.q() * T_WS_m1.q().inverse());
          daa.angle() *= r;
          T_WS.set(T_WS.r() + dr, T_WS.q() * Eigen::Quaterniond(daa));
        }
      }
    }
    // now also get all relevant GPS measurements received thus far
    while(!shutdown_ && !gpsMeasurementsReceived_.Empty() && gpsMeasurementsReceived_.queue_.front().timeStamp < multiFrame->timestamp())
    {
        if(gpsMeasurementsReceived_.PopBlocking(&gpsMeasurement))
        {
          gpsMeasurementDeque_.push_back(gpsMeasurement);
        }
    }

    // now also get all relevant LiDAR measurements received thus far
    while(!shutdown_ && !lidarMeasurementsReceived_.Empty() && lidarMeasurementsReceived_.queue_.front().timeStamp < multiFrame->timestamp())
    {
      if(lidarMeasurementsReceived_.PopBlocking(&lidarMeasurement))
      {
        lidarMeasurementDeque_.push_back(lidarMeasurement);
      }
    }

    // Get depth measurements: in stereo network, depth and multiFrame are perfectly synced.
    while(!shutdown_ && !depthMeasurementsReceived_.Empty() && depthMeasurementsReceived_.queue_.front().timeStamp <= multiFrame->timestamp())
    {
      if (depthMeasurementsReceived_.PopBlocking(&depthMeasurement))
      {
        depthMeasurementDeque_.push_back(depthMeasurement);
      }
    }

    // hyunho, 2025-12-29: Wheel measurements up to current frame time
    if(parameters_.wheel && (*parameters_.wheel).use) {
      const okvis::WheelParameters& wp = *parameters_.wheel;
      while(!shutdown_ && !wheelMeasurementsReceived_.Empty()
            && wheelMeasurementsReceived_.queue_.front().timeStamp <= multiFrame->timestamp())
      {
        if(wheelMeasurementsReceived_.PopBlocking(&wheelMeasurement)) {
          if(!ingestWheelMeasurement(wp, wheelMeasurement)) {
            LOG_EVERY_N(WARNING, 200)
                << "Dropped wheel sample due to outlier gating.";
          }
        }
      }
    }
  }

  // success, frame processed. Need to remove from the queue, as getNextFrame only obtains a copy.
  std::vector<okvis::CameraMeasurement> frames;
  cameraMeasurementsReceived_.PopBlocking(&frames);

  // detection
  if(!ranDetection) {
    TimerSwitchable detectTimer("1 DetectAndDescribe");
    if(parameters_.frontend.parallelise_detection) {
      std::vector<std::shared_ptr<std::thread>> detectionThreads;
      for(size_t im = 1; im < numCameras; ++im) {
        kinematics::Transformation T_WC = T_WS * (*parameters_.nCameraSystem.T_SC(im));
        if(!multiFrame->image(im).empty()) {
          detectionThreads.emplace_back(
              new std::thread(&Frontend::detectAndDescribe, &frontend_,
                              im,  multiFrame, T_WC, nullptr));
        }
      }
      kinematics::Transformation T_WC0 = T_WS * (*parameters_.nCameraSystem.T_SC(0));
      if(!multiFrame->image(0).empty()) {
        frontend_.detectAndDescribe(0, multiFrame, T_WC0, nullptr);
      }
      for(size_t i = 0; i < detectionThreads.size(); ++i) {
        detectionThreads[i]->join();
      }
    } else {
      for(size_t im = 0; im < numCameras; ++im) {
        kinematics::Transformation T_WC = T_WS * (*parameters_.nCameraSystem.T_SC(im));
        if(!multiFrame->image(im).empty()) {
          frontend_.detectAndDescribe(im,  multiFrame, T_WC, nullptr);
        }
      }
    }
    if(!frontend_.isInitialized() && multiFrame->numKeypoints() < 15) {
      LOG(WARNING) << "Not enough keypoints (" << multiFrame->numKeypoints()
                   << ") -- cannot initialise yet.";
      return true;
    }
    detectTimer.stop();
  }

  // IMPORTANT: the matcher needs the optimiser to be finished:
  if(optimisationThread_.joinable()) {
    // in the very beginning, we can't join because it was not started
    optimisationThread_.join();
  }

  // Ground-normal spline control-point lifecycle:
  // Execute explicit CP marginalization only after the previous optimisation cycle
  // (including applyStrategy) has completed.
  if(parameters_.ground_normal && (*parameters_.ground_normal).use) {
    const okvis::GroundNormalParameters& gp = *parameters_.ground_normal;
    if(gp.knot_ds_m > 1e-9) {
      double s_min = std::numeric_limits<double>::infinity();
      double s_max = -std::numeric_limits<double>::infinity();
      size_t activeCount = 0;

      for(const auto& kv : arcLengthByStateId_) {
        const StateId sid(kv.first);
        bool inImuWindow = false;
        try {
          inImuWindow = estimator_.isInImuWindow(sid);
        } catch(...) {
          inImuWindow = false;
        }
        if(!inImuWindow) {
          continue;
        }
        s_min = std::min(s_min, kv.second);
        s_max = std::max(s_max, kv.second);
        ++activeCount;
      }

      if(activeCount >= 2 && std::isfinite(s_min) && std::isfinite(s_max)) {
        const double lookahead_keep =
            std::max(std::max(0.0, gp.match_s_epsilon_m), observedLookAheadMaxDeltaS_);
        double forwardKeep = 0.0;
        double supportMargin = 0.0;
        double safetyMargin = 0.0;
        {
          // Bound forward support by the fixed retention cap.
          forwardKeep = std::min(okvis::wolf_runtime::kGroundNormalCtrlPointForwardKeepCapM,
                                 std::max(0.0, lookahead_keep));
        }
        const double s_max_keep =
            s_max + forwardKeep + supportMargin + safetyMargin;
        int k_min = 0, k_max = 0;
        double u_tmp = 0.0;
        splineIndicesFromS(s_min, gp.knot_ds_m, k_min, u_tmp);
        splineIndicesFromS(s_max_keep, gp.knot_ds_m, k_max, u_tmp);
        const int margin = std::max(0, okvis::wolf_runtime::kGroundNormalCtrlPointWindowMarginKnots);
        const int min_keep = std::max(0, k_min - 1 - margin);
        const int max_keep = std::max(0, k_max + 2 + margin);

        // Event-based throttling: only run CP marginalization when keep-range changes
        // in a way that could actually drop control points.
        const bool haveLast = (lastGroundNormalMinKeep_ >= 0 && lastGroundNormalMaxKeep_ >= 0);
        const bool rangeChanged = (!haveLast)
                               || (min_keep != lastGroundNormalMinKeep_)
                               || (max_keep != lastGroundNormalMaxKeep_);
        const bool mayDrop = (!haveLast)
                          || (min_keep > lastGroundNormalMinKeep_)
                          || (max_keep < lastGroundNormalMaxKeep_);
        if(rangeChanged && mayDrop) {
          estimator_.marginalizeGroundNormalCtrlPointsOutsideOnAllGraphs(
              min_keep, max_keep);
          lastGroundNormalMinKeep_ = min_keep;
          lastGroundNormalMaxKeep_ = max_keep;
        }
      }

      // Keep arc-length bookkeeping bounded to active states.
      for(auto it = arcLengthByStateId_.begin(); it != arcLengthByStateId_.end();) {
        bool inImuWindow = false;
        try {
          inImuWindow = estimator_.isInImuWindow(StateId(it->first));
        } catch(...) {
          inImuWindow = false;
        }
        if(inImuWindow) {
          ++it;
        } else {
          it = arcLengthByStateId_.erase(it);
        }
      }
      for(auto it = keyframeIdsByArc_.begin(); it != keyframeIdsByArc_.end();) {
        if(arcLengthByStateId_.count(it->value()) > 0) {
          ++it;
        } else {
          it = keyframeIdsByArc_.erase(it);
        }
      }
    }
  }

  // now store last optimised state for later use
  if (estimator_.numFrames() > 0) {
    const StateId currentId = estimator_.currentStateId();
    lastOptimisedState_.T_WS = estimator_.pose(currentId);
    SpeedAndBias speedAndBias = estimator_.speedAndBias(currentId);
    lastOptimisedState_.v_W = speedAndBias.head<3>();
    lastOptimisedState_.b_g = speedAndBias.segment<3>(3);
    lastOptimisedState_.b_a = speedAndBias.tail<3>();
    lastOptimisedState_.id = currentId;
    lastOptimisedState_.timestamp = estimator_.timestamp(currentId);
    if (estimator_.numFrames() > 1) {
      const StateId previousId(currentId.value() - 1);
      // hyunho, 2026-07-28 (defer-churn robustness, gdb-located crash site): consecutive ids are
      // NOT guaranteed to exist -- deferred eliminations reorder marginalisation, so id-1 can be
      // removed while id exists. pose(previousId) then throws std::out_of_range (map::at) and
      // aborts the process. Guard and keep the previous preLastOptimisedState_ instead.
      if(estimator_.hasState(previousId)) {
        preLastOptimisedState_.T_WS = estimator_.pose(previousId);
        preLastOptimisedState_.id = previousId;
        preLastOptimisedState_.timestamp = estimator_.timestamp(previousId);
      } else {
        LOG_EVERY_N(WARNING, 100)
            << "[StateGuard] previous state " << previousId.value()
            << " not in graph (defer churn); keeping stale preLastOptimisedState";
      }
    }
  }

  if(parameters_.ground_normal && (*parameters_.ground_normal).use) {
    std::map<int, std::array<double,3>> ctrlSnapshot;
    estimator_.getGroundNormalCtrlPointEstimatesRealtime(ctrlSnapshot);
    groundNormalCtrlCache_.clear();
    for(const auto& kv : ctrlSnapshot) {
      groundNormalCtrlCache_[kv.first] = kv.second;
    }
  }

  // break here since all local threads joined
  if(shutdown_) {
    return false;
  }

  // remove imuMeasurements from deque
  if (estimator_.numFrames() > 0) {
    if(parameters_.imu.use) {
      while (!shutdown_
             && (imuMeasurementDeque_.front().timeStamp
                 < lastOptimisedState_.timestamp - Duration(imuTemporalOverlap))) {
        auto imuMeasurement = imuMeasurementDeque_.front();
        imuMeasurementDeque_.pop_front();
        if ((imuMeasurementDeque_.empty()) || (imuMeasurementDeque_.front().timeStamp
                > lastOptimisedState_.timestamp - Duration(imuTemporalOverlap))) {
          imuMeasurementDeque_.push_front(imuMeasurement); // re-add
          break; // finished popping
        }
      }
    }
  }

  // start the matching
  Time matchingStart = Time::now();
  TimerSwitchable matchTimer("2 Match");
  bool asKeyframe = false;

  {
    LOG(INFO) << "[DetProbe] addstates id=" << multiFrame->id() << " "
              << std::setprecision(17) << T_WS.r().transpose() << " "
              << T_WS.q().coeffs().transpose();
  }
  if (!estimator_.addStates(multiFrame, imuMeasurementDeque_, asKeyframe)) {
    LOG(ERROR)<< "Failed to add state! will drop multiframe.";
    matchTimer.stop();
    return true;
  }
  else{
    if(!parameters_.imu.use) {
      // Replace no-IMU default constant-velocity initial state with wheel(+normal) propagated guess.
      estimator_.setPose(StateId(multiFrame->id()), T_WS);
      if(hasNoImuWheelVelocityGuess) {
        SpeedAndBias sb_guess = estimator_.speedAndBias(StateId(multiFrame->id()));
        sb_guess.head<3>() = noImuWheelVelocityGuess_W;
        estimator_.setSpeedAndBias(StateId(multiFrame->id()), sb_guess);
      }
      
    }
    // Also add Lidar Measurements as Live Factors; doing it here before the dataAssociationAndInitialization
    // ensures that we can add the factors before the first optimization

    if(useAlignmentFactors_)
    {
      TimerSwitchable tProcessLiveDepthLidar("8 Processing data for map-to-frame factors");

      // Motion Compensation of LiDAR Point Cloud
      kinematics::Transformation T_WS_live = estimator_.pose(StateId(multiFrame->id()));
      if(parameters_.lidar) {
        if(previousSubmap_){
          TimerSwitchable tLiveUndistortion("8.1 Live undistortion");
          LidarMotionUndistortion motionUndistortion(lastOptimisedState_, T_WS_live, T_SD_,
                                                    lidarMeasurementDeque_, imuMeasurementDeque_);
          motionUndistortion.deskew();
          tLiveUndistortion.stop();

          //ToDo: Two-State downsampling!! (or think about it more carefully) => otherwise determining observed points quite slow
          TimerSwitchable tFilterObserved("8.2 Filter observed points");
          size_t observed_points = motionUndistortion.filterObserved(previousSubmap_, estimator_.pose(StateId(previousSubmapId_)));
          if(observed_points < submapConfig_.numSubmapFactors){
              noOverlapCounter_++;
          }
          else{
              noOverlapCounter_ = 0;
          }
          tFilterObserved.stop();
          TimerSwitchable tDownsampling("8.3 Downsampling");
          motionUndistortion.downsample(submapConfig_.numSubmapFactors, submapConfig_.voxelGridResolution);
          tDownsampling.stop();

          if(alignmentPublishCallback_){
            alignmentPublishCallback_(multiFrame->timestamp(), T_WS_live, motionUndistortion.deskewedDownsampledPointCloud(), false);
          } 

          // Also add LiDAR Factors (live factors only)
          std::vector<float> sensorErrors(motionUndistortion.deskewedDownsampledPointCloud().size());
          std::fill(sensorErrors.begin(), sensorErrors.end(), submapConfig_.sensorError);
          estimator_.addSubmapAlignmentConstraints(
                  previousSubmap_, previousSubmapId_, multiFrame->id(),
                  motionUndistortion.deskewedDownsampledPointCloud(), sensorErrors, true, "Tukey");
        }
      }
      else {
        std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>> livePoints;
        std::vector<float> liveSigmas;
        computeLiveDepthMeasurements(T_WS_live, multiFrame->timestamp(), livePoints, liveSigmas);

        if (livePoints.size() > 0.05*submapConfig_.numSubmapFactors) {
          if(alignmentPublishCallback_){
            alignmentPublishCallback_(multiFrame->timestamp(), T_WS_live, livePoints, false);
          }

          estimator_.addSubmapAlignmentConstraints(previousSubmap_, previousSubmapId_, multiFrame->id(),
                                                    livePoints, liveSigmas, false, "Tukey");
          float sigmaMean = 0;
          for (size_t ii = 0; ii < liveSigmas.size(); ii++) {
            sigmaMean += liveSigmas[ii];
          }
          DLOG(INFO) << "Map-to-frame factor added "<< previousSubmapId_ << "-" 
            << multiFrame->id() << " with " << livePoints.size()
            << " with uncertainty " << sigmaMean / liveSigmas.size() << std::endl;
          // saveAlignedPoints(multiFrame->id(), livePoints,
          //                   "frame2map_"+std::to_string(previousSubmapId_));
        }  
      }
      tProcessLiveDepthLidar.stop();
    }
  }
  imuMeasurementsByFrame_[StateId(multiFrame->id())] = imuMeasurementDeque_;

  // Check if we need new kf due to lidar overlap
  bool kfPrior = false;
  if(submapConfig_.useMap2LiveFactors && parameters_.lidar){
    kfPrior = needsNewLidarKeyframe();
    if(kfPrior) {
      lidarKeyframes_.insert(StateId(multiFrame->id()));
    }
  }



  // call the matcher
  if(!frontend_.dataAssociationAndInitialization(
        estimator_, parameters_, multiFrame, kfPrior, &asKeyframe) && !frontend_.isInitialized()) {
    LOG(WARNING) << "Not enough matches, cannot initialise";
    frontend_.clear();
    estimator_.clear();
    return false;
  }
  {
    try {
      const kinematics::Transformation T_assoc = estimator_.pose(StateId(multiFrame->id()));
      LOG(INFO) << "[DetProbe] assoc id=" << multiFrame->id() << " "
                << std::setprecision(17) << T_assoc.r().transpose() << " "
                << T_assoc.q().coeffs().transpose();
    } catch(...) {}
  }
  estimator_.setKeyframe(StateId(multiFrame->id()), asKeyframe);
  matchTimer.stop();

  // hyunho, 2025-12-29: Add Wheel Odometry as relative pose constraints (optional)
  if(parameters_.wheel && (*parameters_.wheel).use) {
    const okvis::WheelParameters& wp = *parameters_.wheel;

    // hyunho, 2026-01-19: add wheel encoder measurements
    // Interpolate wheel counts at exact pose timestamp to avoid timestamp mismatch.
    const okvis::Time t_cur = multiFrame->timestamp();
    const StateId curId(multiFrame->id());
    double left_cur = 0.0;
    double right_cur = 0.0;
    const bool has_interp = interpolateWheelCountsAt(
          wp, t_cur, wheelMeasurementDeque_, wheelMeasurementsReceived_, left_cur, right_cur,
          wheelSynthOffsetLeft_, wheelSynthOffsetRight_);

    // Store interpolated counts for ground-normal arc-length tracking.
    if(has_interp) {
      WheelCountsAtState cs;
      cs.stamp = t_cur;
      cs.left = left_cur;
      cs.right = right_cur;
      cs.valid = true;
      wheelCountsByStateId_[multiFrame->id()] = cs;

      // Update arc-length (s) bookkeeping for ground-normal look-ahead matching.
      if(!lastArcLengthStateId_.isInitialised()) {
        lastArcLengthStateId_ = curId;
        // Define s origin at the wheelbase-midpoint contact point (vehicle 4-wheel center).
        // This makes "current ground normal" correspond to that contact reference.
        double s0 = 0.0;
        if(parameters_.ground_normal && (*parameters_.ground_normal).use) {
          const okvis::GroundNormalParameters& gp = *parameters_.ground_normal;
          s0 = groundContactReferenceX(gp);
        }
        lastArcLength_ = s0;
        arcLengthByStateId_[curId.value()] = lastArcLength_;
      } else if(wheelCountsByStateId_.count(lastArcLengthStateId_.value())) {
        const auto& prev = wheelCountsByStateId_.at(lastArcLengthStateId_.value());
        double ds = 0.0;
        if(prev.valid && wheelArcLengthFromCountsApprox(wp, prev.left, prev.right, left_cur, right_cur, ds)) {
          const double s_cur = lastArcLength_ + ds;
          arcLengthByStateId_[curId.value()] = s_cur;
          lastArcLength_ = s_cur;
          lastArcLengthStateId_ = curId;
          if(curId.value() <= 12) {
            LOG(INFO) << "[WheelBootstrapProbe] arc id=" << curId.value()
                      << " s=" << s_cur << " ds=" << ds
                      << " L=" << left_cur << " R=" << right_cur;
          }
        } else {
          // Reset if we cannot compute increment.
          lastArcLengthStateId_ = curId;
          arcLengthByStateId_[curId.value()] = lastArcLength_;
        }
      }

      if(asKeyframe) {
        keyframeIdsByArc_.push_back(StateId(multiFrame->id()));
      }
    }

    if(has_interp) {
      const auto itArc = arcLengthByStateId_.find(curId.value());
      if(itArc != arcLengthByStateId_.end()) {
        maybeApplyMetric3dLookAheadPlaneOffsets(curId, itArc->second);
      }
    }

    // hyunho, 2026-01-19: add wheel encoder measurements
    // Determine whether this frame should be a wheel anchor

    if(has_interp) {
      if(!wheelAnchor_.valid) {
        wheelAnchor_.id = StateId(multiFrame->id());
        wheelAnchor_.stamp = t_cur;
        wheelAnchor_.left = left_cur;
        wheelAnchor_.right = right_cur;
        wheelAnchor_.valid = true;
        // hyunho, 2026-08-10 (bootstrap-hole probe): early-state coverage forensics.
        LOG(INFO) << "[WheelBootstrapProbe] anchor SEED id=" << multiFrame->id()
                  << " t=" << t_cur.toNSec() << " L=" << left_cur << " R=" << right_cur;
        hasCurrentWheelEncoderNoiseStd_ = true;
        currentWheelEncoderNoiseSource_ = TrackingState::WheelEncoderNoiseSource::Fixed;
        currentWheelEncoderNoiseStd_ = std::max(wp.encoderDeltaCountStd, 1e-9);
      } else {
        const okvis::Time t0 = wheelAnchor_.stamp;
        const okvis::Time t1 = t_cur;
        const double dt = (t1 - t0).toSec();
        const StateId pose_i = wheelAnchor_.id;
        const StateId pose_j = StateId(multiFrame->id());
        if(dt <= okvis::wolf_runtime::kWheelMaxDt) {
          const bool useManifold =
              (parameters_.ground_normal && (*parameters_.ground_normal).use);
          double encoderNoiseStdUsed = std::max(wp.encoderDeltaCountStd, 1e-9);
          TrackingState::WheelEncoderNoiseSource encoderNoiseSourceUsed =
              TrackingState::WheelEncoderNoiseSource::Fixed;
          encoderNoiseStdUsed = encoderNoiseStdCounts(wp, &encoderNoiseSourceUsed);

          // A(기존 wheel SE2 between factor)는 완전히 제거: ground-normal manifold가 켜진 경우에만 6D preint factor를 추가한다.
          // Planar wheel baselines (planar_se2 / flat_se3): encoder-only
          // between factor from the same increment builder, no ground-normal
          // state. Selected via wheel_parameters.wheel_factor_model.
          const std::string& wheelFactorModel = wp.wheel_factor_model;
          const bool planarBaselineMode =
              (wheelFactorModel == "planar_se2" || wheelFactorModel == "flat_se3");
          const bool roseMode =
              (wheelFactorModel == "rose_minus");
          if(planarBaselineMode || roseMode) {
            std::vector<okvis::ceres::WheelManifoldPreintBsplineFunctor::Inc> incs;
            double total_ds = 0.0;
            if(pose_i != pose_j
               && buildWheelIncrementsMinsStyle(
                    wp,
                    t0, wheelAnchor_.left, wheelAnchor_.right,
                    t1, left_cur, right_cur,
                    wheelMeasurementDeque_,
                    incs, total_ds, &recoveredWheelStampsNs_)
               && !incs.empty()) {
              bool addOk = false;
              if(roseMode) {
                okvis::ViGraph::RoseLinkParams rlp;
                rlp.sigma_rad_s = wp.rose_sigma_rad_s;
                rlp.sigma_wx = wp.rose_sigma_wx;
                rlp.sigma_wy = wp.rose_sigma_wy;
                rlp.sigma_vy = wp.rose_sigma_vy;
                rlp.sigma_vz = wp.rose_sigma_vz;
                addOk = estimator_.addWheelRoseConstraintOnAllGraphs(
                      pose_i, pose_j, incs,
                      wp.wheel_base,
                      0.5 * wp.left_wheel_diameter,
                      0.5 * wp.right_wheel_diameter,
                      rlp, wp.rose_robust_function);
              } else {
                addOk = estimator_.addWheelPlanarConstraintOnAllGraphs(
                      pose_i, pose_j, incs,
                      wheelFactorModel == "flat_se3",
                      wp.planar_xy_std_m, wp.planar_yaw_std_rad,
                      wp.flat_z_std_m, wp.flat_roll_std_deg, wp.flat_pitch_std_deg,
                      wp.planar_robust_function);
              }
              if(addOk) {
                affectedStates_.insert(pose_i);
                affectedStates_.insert(pose_j);
              } else {
                LOG_EVERY_N(WARNING, 200)
                    << "[WheelPlanar] failed to add " << wheelFactorModel
                    << " factor pose_i=" << pose_i.value()
                    << " pose_j=" << pose_j.value();
              }
            }
          } else if(useManifold) {
            // MINS-style: integrate across wheel samples to obtain per-interval SE2 information (length/sample-count aware).
            Eigen::Vector3d meas_dxyyaw(0.0, 0.0, 0.0);
            Eigen::Matrix3d information = Eigen::Matrix3d::Identity();
            const bool ok_int = integrateWheelSe2MinsStyle(
                  wp,
                  t0, wheelAnchor_.left, wheelAnchor_.right,
                  t1, left_cur, right_cur,
                  wheelMeasurementDeque_,
                  meas_dxyyaw, information,
                  &encoderNoiseStdUsed, &encoderNoiseSourceUsed);

            if(ok_int && pose_i != pose_j) {
              const okvis::GroundNormalParameters& gp = *parameters_.ground_normal;

              const auto itSi = arcLengthByStateId_.find(pose_i.value());
              const auto itSj = arcLengthByStateId_.find(pose_j.value());
              if(itSi != arcLengthByStateId_.end() && itSj != arcLengthByStateId_.end()) {
                const double s_i = itSi->second;
                const double s_j = itSj->second;

                // Build wheel increments for true 6D preintegration (re-integrate in factor).
                // Commit4 v3: the deque already carries synthesized (freeze-corrected) counts; the
                // marker set inflates yaw covariance on segments touching synthesized samples.
                std::vector<okvis::ceres::WheelManifoldPreintBsplineFunctor::Inc> incs;
                double total_ds = 0.0;
                if(!buildWheelIncrementsMinsStyle(
                      wp,
                      t0, wheelAnchor_.left, wheelAnchor_.right,
                      t1, left_cur, right_cur,
                      wheelMeasurementDeque_,
                      incs, total_ds, &recoveredWheelStampsNs_)) {
                  incs.clear();
                  total_ds = 0.0;
                }

                // Determine required control point indices that may be touched during integration (mid/end of each inc).
                std::set<int> ctrlSet;
                const double s0 = s_i;
                const auto addCtrlAroundS = [&](double s_abs) {
                  int k = 0; double u = 0.0;
                  splineIndicesFromS(s_abs, gp.knot_ds_m, k, u);
                  ctrlSet.insert(std::max(0, k - 1));
                  ctrlSet.insert(std::max(0, k));
                  ctrlSet.insert(std::max(0, k + 1));
                  ctrlSet.insert(std::max(0, k + 2));
                };
                addCtrlAroundS(s0);
                addCtrlAroundS(s_j);
                if(!incs.empty()) {
                  for(const auto& inc : incs) {
                    addCtrlAroundS(s0 + inc.s_mid_rel);
                    addCtrlAroundS(s0 + inc.s_end_rel);
                  }
                  addCtrlAroundS(s0 + total_ds);
                }
                std::vector<int> ctrlIndices(ctrlSet.begin(), ctrlSet.end());

                // Path-frame yaw at the observation pose.
                double pathYaw0Rad = 0.0;

                {
                  try {
                    pathYaw0Rad = pathYawFromSensorPose(estimator_.pose(pose_i), parameters_.imu.T_BS);
                  } catch(...) {
                    pathYaw0Rad = 0.0;
                  }

                }
                for(const int ci : ctrlIndices) {
                  Eigen::Vector3d init_n_W;
                  init_n_W = initGroundNormalCtrlPointForIndex(
                      ci, groundNormalCtrlCache_);
                  estimator_.ensureGroundNormalCtrlPointOnAllGraphs(ci, init_n_W);
                  groundNormalCtrlCache_[ci] = {init_n_W.x(), init_n_W.y(), init_n_W.z()};

                  {
                    const double c_w = pathSlopeCZeroPriorWeight(gp);
                    if(c_w > 0.0) {
                      estimator_.addGroundNormalPathSlopeCZeroPriorOnAllGraphs(ci, c_w);
                    }
                    const double mag_w = pathSlopeMagnitudePriorWeight(gp);
                    if(mag_w > 0.0) {
                      estimator_.addGroundNormalPathSlopeMagnitudePriorOnAllGraphs(ci, mag_w);
                    }
                  }
                }
                if(ctrlIndices.size() >= 3) {
                  // Add smoothness on consecutive triplets present.
                  {
                    const double sm_w = pathSlopeSmoothnessPriorWeight(gp);
                    if(sm_w > 0.0) {
                      for(size_t ii = 1; ii + 1 < ctrlIndices.size(); ++ii) {
                        const int a = ctrlIndices[ii-1], b = ctrlIndices[ii], c = ctrlIndices[ii+1];
                        if(b == a + 1 && c == b + 1) {
                          estimator_.addGroundNormalPathSlopeSmoothnessPriorOnAllGraphs(a, b, c, sm_w);
                        }
                      }
                    }
                  }
                }

                // The preintegration functor already propagates every Inc's
                // [var_ds, var_dyaw, cov_ds_dyaw]. Keep this external
                // covariance strictly for unmodelled/model-floor terms;
                // seeding it with information.inverse() would count the same
                // encoder uncertainty a second time.
                Eigen::Matrix3d cov3 = Eigen::Matrix3d::Zero();
                {
                  const double st = std::max(1e-9, okvis::wolf_runtime::kGroundNormalWheelXyStdM);
                  const double syaw = std::max(1e-9, okvis::wolf_runtime::kGroundNormalWheelYawStdRad);
                  cov3(0,0) = st*st;
                  cov3(1,1) = st*st;
                  cov3(2,2) = syaw*syaw;
                }
                const double N = std::max<double>(1.0, double(incs.size()));
                // Conservative accumulation for heuristic z/roll/pitch floors:
                // integration uncertainty should not shrink with sample count.
                const double N_eff = std::min<double>(N, 50.0);
                const double sigma_scale = std::sqrt(N_eff);
                const double sigma_z = std::max(1e-9, okvis::wolf_runtime::kGroundNormalWheelZStdM) * sigma_scale;
                const double sigma_roll =
                    std::max(1e-9, okvis::wolf_runtime::kGroundNormalAlignRollStdDeg * M_PI/180.0) * sigma_scale;
                const double sigma_pitch =
                    std::max(1e-9, okvis::wolf_runtime::kGroundNormalAlignPitchStdDeg * M_PI/180.0) * sigma_scale;

                Eigen::Matrix<double,6,6> cov6 = Eigen::Matrix<double,6,6>::Zero();
                cov6.block<2,2>(0,0) = cov3.block<2,2>(0,0);
                cov6.block<2,1>(0,5) = cov3.block<2,1>(0,2);
                cov6.block<1,2>(5,0) = cov3.block<1,2>(2,0);
                cov6(5,5) = cov3(2,2);
                cov6(2,2) = sigma_z*sigma_z;
                cov6(3,3) = sigma_roll*sigma_roll;
                cov6(4,4) = sigma_pitch*sigma_pitch;
                cov6.diagonal().array() += 1e-12; // numerical safety

                const Eigen::Matrix<double,6,6> info6 = cov6.inverse();

                if(!incs.empty() && !ctrlIndices.empty()) {
                  // hyunho, 2026-08-10 (defer root fix, sheet 2b): bootstrap head-gap
                  // re-registration. At a moving launch the first link's increments cannot
                  // cover the arc travelled before wheel preintegration starts; anchoring
                  // s0 at s_i then mis-registers the increments on the spline AND leaves a
                  // permanent s0-continuity gap that the merge check (rightly) refuses
                  // forever (observed constant s0_mismatch 2.63-2.87 m, state 3, WO only).
                  // Anchor s0 where the increments actually begin (s_j - total_ds). The
                  // >0.2 m guard (same base as the merge tolerance) makes this a no-op on
                  // every healthy link, keeping system-level replays bit-identical.
                  double s0_abs_link = s_i;
                  const double headGap = (s_j - s_i) - total_ds;
                  // hyunho, 2026-08-10 (bootstrap-hole probe): first links — compare the
                  // deque-integrated total_ds against the pure count-difference arc to
                  // locate where coverage is lost (deque vs counts vs anchors).
                  if(pose_j.value() <= 12) {
                    double countDs = 0.0;
                    wheelArcLengthFromCountsApprox(wp, wheelAnchor_.left, wheelAnchor_.right,
                                                   left_cur, right_cur, countDs);
                    LOG(INFO) << "[WheelBootstrapProbe] link " << pose_i.value() << "->"
                              << pose_j.value() << " s_i=" << s_i << " s_j=" << s_j
                              << " total_ds=" << total_ds << " count_ds=" << countDs
                              << " t0=" << t0.toNSec() << " t1=" << t1.toNSec()
                              << " n_incs=" << incs.size();
                  }
                  if(std::abs(headGap) > 0.2) {
                    s0_abs_link = s_j - total_ds;
                    LOG(WARNING) << "[WheelMerge] bootstrap head-gap " << headGap
                                 << " m at link " << pose_i.value() << "->"
                                 << pose_j.value() << "; s0 re-registered to "
                                 << s0_abs_link;
                  }
                  estimator_.addWheelManifoldPreintConstraintOnAllGraphs(
                        pose_i, pose_j,
                        ctrlIndices, incs,
                        s0_abs_link, gp.knot_ds_m,
                        info6, okvis::wolf_runtime::kGroundNormalCtrlPointStd,
                        true,
                        okvis::wolf_runtime::kGroundNormalWheelPreintCacheRefreshDgNorm,
                        std::string("Cauchy"), pathYaw0Rad);
                  affectedStates_.insert(pose_i);
                  affectedStates_.insert(pose_j);
                }
              }
            }
          }
          hasCurrentWheelEncoderNoiseStd_ = true;
          currentWheelEncoderNoiseStd_ = encoderNoiseStdUsed;
          currentWheelEncoderNoiseSource_ = encoderNoiseSourceUsed;

          // Advance anchor
          wheelAnchor_.id = pose_j;
          wheelAnchor_.stamp = t_cur;
          wheelAnchor_.left = left_cur;
          wheelAnchor_.right = right_cur;
          wheelAnchor_.valid = true;
        } else {
          // Gap too large -> reset anchor to avoid a giant constraint after dropout
          wheelAnchor_.id = StateId(multiFrame->id());
          wheelAnchor_.stamp = t_cur;
          wheelAnchor_.left = left_cur;
          wheelAnchor_.right = right_cur;
          wheelAnchor_.valid = true;
        }
      }
    }

    // hyunho, 2026-01-19: add wheel encoder measurements
    // Keep wheel buffer bounded (avoid unbounded growth).
    const double keepSec = std::max(5.0, okvis::wolf_runtime::kWheelMaxDt + 0.5);
    while(!wheelMeasurementDeque_.empty()
          && (t_cur - wheelMeasurementDeque_.front().timeStamp).toSec() > keepSec) {
      // Commit4 v3: keep the synthesized-sample marker set bounded alongside the deque.
      recoveredWheelStampsNs_.erase(wheelMeasurementDeque_.front().timeStamp.toNSec());
      wheelMeasurementDeque_.pop_front();
    }
  }

  // Enqueue one normal observation for each keyframe.
  if(parameters_.ground_normal && (*parameters_.ground_normal).use
     && metric3dNormalWorker_) {
    const okvis::GroundNormalParameters& gp = *parameters_.ground_normal;
    if(asKeyframe) {
      const StateId pose_i(multiFrame->id());
      const int maxOutstanding = okvis::wolf_runtime::kGroundNormalMetric3DMaxOutstandingRequests;
      const size_t outstanding = metric3dRequestByPoseId_.size();
      if(outstanding >= static_cast<size_t>(maxOutstanding)) {
        metric3dDropBusyCount_++;
        {
          LOG_EVERY_N(INFO, 50)
              << "[GroundNormal][Metric3D] skip enqueue: worker busy"
              << " poseId=" << pose_i.value()
              << " outstanding=" << outstanding
              << " max_outstanding=" << maxOutstanding
              << " pending_req=" << metric3dNormalWorker_->pendingRequestCount()
              << " pending_res=" << metric3dNormalWorker_->pendingResultCount();
        }
      } else if(metric3dRequestedStates_.insert(pose_i.value()).second) {
        try {
          std::filesystem::create_directories(gp.tmp_dir);
          const uint64_t stamp_ns = multiFrame->timestamp().toNSec();
          const std::string tag = ("gn_" + std::to_string(pose_i.value()) + "_" + std::to_string(stamp_ns));
          const std::string imgPath = (std::filesystem::path(gp.tmp_dir) / (tag + "_cam0.png")).string();

          cv::Mat bgr;
          {
            std::lock_guard<std::mutex> lk(metric3dImageCacheMutex_);
            auto it = metric3dBgrImageByStampNs_.find(stamp_ns);
            if(it != metric3dBgrImageByStampNs_.end()) {
              bgr = it->second;
              metric3dBgrImageByStampNs_.erase(it);
            }
          }
          if(bgr.empty()) {
            // 2026-09-24: cache miss -> the worker gets a GRAY2BGR copy of the tracking image (no colour). Logged so a
            // colour-input run can prove from run.log that every request used the cached colour frame.
            LOG_EVERY_N(WARNING, 1) << "[GroundNormal][Metric3D] colour image cache miss for stamp " << stamp_ns
                                    << " -> using GRAY2BGR of the tracking image";
            if(multiFrame->image(0).channels() == 1) {
              cv::cvtColor(multiFrame->image(0), bgr, cv::COLOR_GRAY2BGR);
            } else {
              bgr = multiFrame->image(0);
            }
          }

          const RoiRatios worker_roi = mapRawRoiRatiosToMetricInputRatios(
              bgr.cols, bgr.rows,
              gp.metric3d_input_w, gp.metric3d_input_h,
              okvis::wolf_runtime::kGroundNormalRoiX0Ratio, okvis::wolf_runtime::kGroundNormalRoiY0Ratio, okvis::wolf_runtime::kGroundNormalRoiX1Ratio, okvis::wolf_runtime::kGroundNormalRoiY1Ratio);

          cv::Mat bgr_for_metric3d;
          bool useUndistortedIntrinsics = false;
          if(!undistortForMetric3d(parameters_, 0, bgr, bgr_for_metric3d)) {
            {
              LOG_FIRST_N(WARNING, 1)
                  << "[GroundNormal] Metric3D undistort unavailable for cam0. "
                  << "Falling back to distorted image.";
            }
            bgr_for_metric3d = bgr;
            useUndistortedIntrinsics = false;
          } else {
            useUndistortedIntrinsics = true;
          }

          cv::imwrite(imgPath, bgr_for_metric3d);

          okvis::Metric3dNormalWorker::Request req;
          req.poseId = pose_i;
          req.stamp_ns = stamp_ns;
          req.imagePath = imgPath;
          req.roi_x0_ratio = worker_roi.x0;
          req.roi_y0_ratio = worker_roi.y0;
          req.roi_x1_ratio = worker_roi.x1;
          req.roi_y1_ratio = worker_roi.y1;
          // Sampling and path anchors stay in C++; workers only need image geometry.
          Metric3dRequestMeta meta;
          meta.seed_extra = int(stamp_ns & 0xFFFFFFFFu);
          // K in Metric3D input image coordinates (used by worker for z-depth -> ray-depth conversion).
          double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
          if(computeMetric3dInputIntrinsics(
                parameters_, 0,
                bgr_for_metric3d.cols, bgr_for_metric3d.rows,
                gp.metric3d_input_w, gp.metric3d_input_h,
                useUndistortedIntrinsics, fx, fy, cx, cy)) {
            req.fx = fx;
            req.fy = fy;
            req.cx = cx;
            req.cy = cy;
          } else {
            req.fx = std::max(1.0, 0.5 * double(gp.metric3d_input_w));
            req.fy = std::max(1.0, 0.5 * double(gp.metric3d_input_h));
            req.cx = 0.5 * double(gp.metric3d_input_w);
            req.cy = 0.5 * double(gp.metric3d_input_h);
          }
          // Measurement-side constants for projection-based delta_s in camera frame.
          {
            const kinematics::Transformation T_SC0 = *parameters_.nCameraSystem.T_SC(0); // S <- C
            const kinematics::Transformation T_BC0 = parameters_.imu.T_BS * T_SC0;       // B <- C
            Eigen::Vector3d p0_C = Eigen::Vector3d::Zero();
            Eigen::Vector3d t_C = Eigen::Vector3d::UnitX();
            if(computePatchAnchorConstantsCameraFrame(gp, T_BC0, p0_C, t_C)) {
              meta.p0_C = {p0_C.x(), p0_C.y(), p0_C.z()};
              meta.t_C = {t_C.x(), t_C.y(), t_C.z()};
            }
          }
          metric3dNormalWorker_->enqueue(req);
          metric3dEnqueueCount_++;
          // Record arc-length at this enqueue so arc-stride gate measures
          // motion since this attempt rather than since the previous *success*.
          
          metric3dEnqueueSteadyNsByPoseId_[pose_i.value()] = steadyNowNs();
          meta.roi_x0_ratio = req.roi_x0_ratio;
          meta.roi_y0_ratio = req.roi_y0_ratio;
          meta.roi_x1_ratio = req.roi_x1_ratio;
          meta.roi_y1_ratio = req.roi_y1_ratio;
          meta.fx = req.fx;
          meta.fy = req.fy;
          meta.cx = req.cx;
          meta.cy = req.cy;
          {
            // Height-prior gate anchors: vehicle-up in camera frame + mount height.
            const kinematics::Transformation T_BC0 =
                parameters_.imu.T_BS * (*parameters_.nCameraSystem.T_SC(0));
            const Eigen::Vector3d nExpC = T_BC0.C().transpose() * Eigen::Vector3d::UnitZ();
            meta.n_exp_C = {nExpC.x(), nExpC.y(), nExpC.z()};
            meta.h_cam = (gp.cam_height_override_m > 0.0) ? gp.cam_height_override_m
                                                          : T_BC0.r().z();
          }
          {
            // Letterbox geometry (mirrors computeMetric3dInputIntrinsics/worker
            // preprocess): image-valid region on the padded model canvas.
            const double sw = double(bgr_for_metric3d.cols);
            const double sh = double(bgr_for_metric3d.rows);
            if(sw > 0.0 && sh > 0.0) {
              const double scl = std::min(double(gp.metric3d_input_h) / sh,
                                          double(gp.metric3d_input_w) / sw);
              const int rw = std::max(1, int(sw * scl));
              const int rh = std::max(1, int(sh * scl));
              meta.valid_x0 = std::max(0, (gp.metric3d_input_w - rw) / 2);
              meta.valid_y0 = std::max(0, (gp.metric3d_input_h - rh) / 2);
              meta.valid_x1 = meta.valid_x0 + rw;
              meta.valid_y1 = meta.valid_y0 + rh;
            }
          }
          metric3dRequestByPoseId_[pose_i.value()] = meta;
        } catch (const std::exception& e) {
          {
            LOG(WARNING) << "[GroundNormal] Failed to enqueue Metric3D request: " << e.what();
          }
        }
      }
    }
  }

  // Ground normal Metric3D: consume results and add spline measurement factors (optional).
  if(metric3dNormalWorker_
     && parameters_.ground_normal && (*parameters_.ground_normal).use) {
    const okvis::GroundNormalParameters& gp = *parameters_.ground_normal;
    okvis::Metric3dNormalWorker::Result gres;
    while(metric3dNormalWorker_->tryPopResult(gres)) {
      metric3dPopCount_++;
      metric3dWorkerTotalMsSum_ += std::max(0.0, gres.total_ms);
      metric3dWorkerTotalMsMax_ = std::max(metric3dWorkerTotalMsMax_, std::max(0.0, gres.total_ms));

      double e2eLatencyMs = -1.0;
      {
        const auto itEnq = metric3dEnqueueSteadyNsByPoseId_.find(gres.poseId.value());
        if(itEnq != metric3dEnqueueSteadyNsByPoseId_.end()) {
          const uint64_t nowNs = steadyNowNs();
          const uint64_t enqNs = itEnq->second;
          if(nowNs >= enqNs) {
            e2eLatencyMs = double(nowNs - enqNs) * 1.0e-6;
            metric3dE2eLatencyCount_++;
            metric3dE2eLatencyMsSum_ += e2eLatencyMs;
            metric3dE2eLatencyMsMax_ = std::max(metric3dE2eLatencyMsMax_, e2eLatencyMs);
          }
          metric3dEnqueueSteadyNsByPoseId_.erase(itEnq);
        }
      }

      Metric3dRequestMeta reqMeta;
      bool hasReqMeta = false;
      {
        const auto itReq = metric3dRequestByPoseId_.find(gres.poseId.value());
        if(itReq != metric3dRequestByPoseId_.end()) {
          reqMeta = itReq->second;
          metric3dRequestByPoseId_.erase(itReq);
          hasReqMeta = true;
        }
      }
      const std::string rawMapPath = gres.raw_map_path;
      const auto cleanupRawMap = [&rawMapPath]() {
        if(rawMapPath.empty()) {
          return;
        }
        std::error_code ec;
        (void)std::filesystem::remove(rawMapPath, ec);
      };

      if(!gres.ok) {
        metric3dFailCount_++;
        {
          LOG_EVERY_N(WARNING, 20)
              << "[GroundNormal][Metric3D] worker returned invalid result"
              << " poseId=" << gres.poseId.value()
              << " stamp_ns=" << gres.stamp_ns
              << " worker_total_ms=" << gres.total_ms
              << " e2e_latency_ms=" << e2eLatencyMs;
        }
        cleanupRawMap();
        continue;
      }
      metric3dOkCount_++;
      if(e2eLatencyMs >= 0.0 &&
         e2eLatencyMs > okvis::wolf_runtime::kGroundNormalMetric3DMaxResultLatencyMs) {
        metric3dDropStaleLatencyCount_++;
        {
          LOG_EVERY_N(INFO, 50)
              << "[GroundNormal][Metric3D] drop stale result by latency"
              << " poseId=" << gres.poseId.value()
              << " stamp_ns=" << gres.stamp_ns
              << " e2e_latency_ms=" << e2eLatencyMs
              << " max_latency_ms=" << okvis::wolf_runtime::kGroundNormalMetric3DMaxResultLatencyMs;
        }
        cleanupRawMap();
        continue;
      }
      if(parameters_.nCameraSystem.numCameras() == 0) {
        metric3dDropNoCameraCount_++;
        {
          LOG_EVERY_N(WARNING, 50)
              << "[GroundNormal][Metric3D] drop result: no camera configured"
              << " poseId=" << gres.poseId.value()
              << " stamp_ns=" << gres.stamp_ns
              << " e2e_latency_ms=" << e2eLatencyMs;
        }
        cleanupRawMap();
        continue;
      }
      // Need arc-length s(stateId) to map look-ahead distance into spline domain.
      const StateId pose_i = gres.poseId;
      const auto itS = arcLengthByStateId_.find(pose_i.value());
      if(itS == arcLengthByStateId_.end()) {
        metric3dDropNoArcCount_++;
        {
          LOG_EVERY_N(WARNING, 20)
              << "[GroundNormal][Metric3D] late/drop result: state not in active arc-length window"
              << " poseId=" << pose_i.value()
              << " stamp_ns=" << gres.stamp_ns
              << " e2e_latency_ms=" << e2eLatencyMs
              << " pending_req="
              << (metric3dNormalWorker_ ? metric3dNormalWorker_->pendingRequestCount() : 0u)
              << " pending_res="
              << (metric3dNormalWorker_ ? metric3dNormalWorker_->pendingResultCount() : 0u);
        }
        cleanupRawMap();
        continue;
      }
      const double s_i = itS->second;

      // Build measurement-side quantities in C++ from raw Metric3D outputs:
      // - patch representative normal n_hat_C
      // - patch normal covariance sigma_n_hat (2x2 on measurement tangent plane)
      // - patch anchor delta_s with variance var_delta_s
      const kinematics::Transformation T_SC = *parameters_.nCameraSystem.T_SC(0); // S <- C
      const kinematics::Transformation T_BC = parameters_.imu.T_BS * T_SC; // B <- C
      const auto cam = parameters_.nCameraSystem.cameraGeometry(0);
      double delta_s = 0.0;
      double var_delta_s = std::pow(std::max(1e-6, okvis::wolf_runtime::kGroundNormalMetric3DPatchDeltaSSigmaFloorM), 2);
      const double sigma_rad_nom = std::max(1e-6, okvis::wolf_runtime::kGroundNormalMeasAngStdDeg * M_PI / 180.0);
      Eigen::Matrix2d sigma_n_hat = Eigen::Matrix2d::Identity() * (sigma_rad_nom * sigma_rad_nom);
      Eigen::Vector3d n_hat_C = gres.n_C;
      bool hasPatchStats = false;
      bool hasPlaneOffset = false;
      Eigen::Vector3d planePointC = Eigen::Vector3d::Zero();
      double planeOffsetVariance = std::numeric_limits<double>::quiet_NaN();
      double measMeanConf = gres.mean_conf;
      int measPixelCount = gres.pixel_count;
      if(hasReqMeta && !rawMapPath.empty()) {
        Metric3dRawMaps rawMaps;
        Metric3dPatchStats patchStats;
        if(loadMetric3dRawMaps(rawMapPath, rawMaps)) {
          patchStats = computeMetric3dPatchStats(reqMeta, rawMaps);
        } else {
          patchStats.reason = "load_raw_map_failed";
        }
        if(patchStats.ok) {
          hasPatchStats = true;
          n_hat_C = patchStats.n_hat_C;
          sigma_n_hat = patchStats.sigma_n_hat;
          delta_s = patchStats.delta_s_hat;
          var_delta_s = std::max(patchStats.var_delta_s, 1e-12);
          measMeanConf = patchStats.mean_conf;
          measPixelCount = patchStats.pixel_count;
          hasPlaneOffset = patchStats.has_plane_offset;
          planePointC = patchStats.plane_point_C;
          planeOffsetVariance = patchStats.var_plane_offset;
        } else {
          LOG_EVERY_N(WARNING, 20)
              << "[GroundNormal][Metric3D] patch stats failed in C++"
              << " poseId=" << pose_i.value()
              << " reason=" << patchStats.reason
              << " raw_map_path=" << rawMapPath;
        }
        // Depth plane-fit observation counters.
        {
          if(patchStats.depth_fit_valid) {
            leverbFitOk_++;
          } else if(patchStats.depth_fit_reason == "resid") {
            leverbFitRejResid_++;
          } else if(patchStats.depth_fit_reason == "min_pixels"
                    || patchStats.depth_fit_reason == "degenerate") {
            leverbFitRejMinPx_++;
          }
          if(!patchStats.depth_fit_valid) {
            leverbObsDropped_++;
          }

        }
      } else {
        LOG_EVERY_N(WARNING, 50)
            << "[GroundNormal][Metric3D] missing request metadata or raw map path"
            << " poseId=" << pose_i.value()
            << " has_req_meta=" << hasReqMeta
            << " raw_map_path_empty=" << rawMapPath.empty();
      }
      Eigen::Vector3d n_hat_C_canonical = n_hat_C;
      if(cam) {
        double delta_dummy = 0.0;
        (void)computeLookAheadDeltaSHeight(
            gp, *cam, T_BC, n_hat_C, delta_dummy, &n_hat_C_canonical);
      }
      sigma_n_hat = transportSigmaTangentS2(n_hat_C, n_hat_C_canonical, sigma_n_hat);
      n_hat_C = n_hat_C_canonical;

      bool haveDelta = false;
      if(hasPatchStats) {
        haveDelta = std::isfinite(delta_s) && std::isfinite(var_delta_s);
      }
      if(!haveDelta && cam) {
        haveDelta = computeLookAheadDeltaSHeight(
            gp, *cam, T_BC, n_hat_C, delta_s, nullptr);
      }
      if(!hasPatchStats) {
        metric3dDropLookAheadCount_++;
        cleanupRawMap();
        continue;
      }
      const bool deltaSInRange =
          (delta_s >= okvis::wolf_runtime::kGroundNormalLookaheadDeltaSMinM &&
           delta_s <= okvis::wolf_runtime::kGroundNormalLookaheadDeltaSMaxM);
      if(!(haveDelta && std::isfinite(delta_s) && deltaSInRange)) {
        metric3dDropLookAheadCount_++;
        {
          LOG_EVERY_N(INFO, 50)
              << "[GroundNormal][Metric3D] drop result: invalid look-ahead geometry"
              << " poseId=" << pose_i.value()
              << " stamp_ns=" << gres.stamp_ns
              << " mean_conf=" << measMeanConf
              << " pixel_count=" << measPixelCount
              << " has_patch=" << hasPatchStats
              << " e2e_latency_ms=" << e2eLatencyMs;
        }
        cleanupRawMap();
        continue;
      }
      // Track decayed upper envelope of observed look-ahead distance.
      // This is used by control-point window support when deciding safe marginalization bounds.
      observedLookAheadMaxDeltaS_ = std::max(0.95 * observedLookAheadMaxDeltaS_, delta_s);

      const double s_target = s_i + delta_s;
      int k = 0;
      double u = 0.0;
      splineIndicesFromS(s_target, gp.knot_ds_m, k, u);
      const int c0 = std::max(0, k - 1);
      const int c1 = std::max(0, k);
      const int c2 = std::max(0, k + 1);
      const int c3 = std::max(0, k + 2);

      double pathYawAtSi = 0.0;

      // Path-frame yaw at the observation pose.

      try {
        const kinematics::Transformation T_WS = estimator_.pose(pose_i);
        pathYawAtSi = pathYawFromSensorPose(T_WS, parameters_.imu.T_BS);

      } catch(...) {
        pathYawAtSi = 0.0;

      }

      for(int ci : {c0,c1,c2,c3}) {
        Eigen::Vector3d init_n_W;
        init_n_W = initGroundNormalCtrlPointForIndex(
            ci, groundNormalCtrlCache_);
        estimator_.ensureGroundNormalCtrlPointOnAllGraphs(ci, init_n_W);
        groundNormalCtrlCache_[ci] = {init_n_W.x(), init_n_W.y(), init_n_W.z()};
        
        {
          const double c_w = pathSlopeCZeroPriorWeight(gp);
          if(c_w > 0.0) {
            estimator_.addGroundNormalPathSlopeCZeroPriorOnAllGraphs(ci, c_w);
          }
          const double mag_w = pathSlopeMagnitudePriorWeight(gp);
          if(mag_w > 0.0) {
            estimator_.addGroundNormalPathSlopeMagnitudePriorOnAllGraphs(ci, mag_w);
          }
        }
      }
      {
        const double sm_w = pathSlopeSmoothnessPriorWeight(gp);
        if(sm_w > 0.0) {
          estimator_.addGroundNormalPathSlopeSmoothnessPriorOnAllGraphs(c0, c1, c2, sm_w);
          estimator_.addGroundNormalPathSlopeSmoothnessPriorOnAllGraphs(c1, c2, c3, sm_w);
        }
      }

      // D3: explicit pose-ground alignment at the current contact position s_i.
      {
        int kc = 0;
        double uc = 0.0;
        splineIndicesFromS(s_i, gp.knot_ds_m, kc, uc);
        const int a0 = std::max(0, kc - 1);
        const int a1 = std::max(0, kc);
        const int a2 = std::max(0, kc + 1);
        const int a3 = std::max(0, kc + 2);
        for(int ci : {a0,a1,a2,a3}) {
          Eigen::Vector3d init_n_W;
          init_n_W = initGroundNormalCtrlPointForIndex(
              ci, groundNormalCtrlCache_);
          estimator_.ensureGroundNormalCtrlPointOnAllGraphs(ci, init_n_W);
          groundNormalCtrlCache_[ci] = {init_n_W.x(), init_n_W.y(), init_n_W.z()};
          
          {
            const double c_w = pathSlopeCZeroPriorWeight(gp);
            if(c_w > 0.0) {
              estimator_.addGroundNormalPathSlopeCZeroPriorOnAllGraphs(ci, c_w);
            }
            const double mag_w = pathSlopeMagnitudePriorWeight(gp);
            if(mag_w > 0.0) {
              estimator_.addGroundNormalPathSlopeMagnitudePriorOnAllGraphs(ci, mag_w);
            }
          }
        }
        {
          const double sm_w = pathSlopeSmoothnessPriorWeight(gp);
          if(sm_w > 0.0) {
            estimator_.addGroundNormalPathSlopeSmoothnessPriorOnAllGraphs(a0, a1, a2, sm_w);
            estimator_.addGroundNormalPathSlopeSmoothnessPriorOnAllGraphs(a1, a2, a3, sm_w);
          }
        }
        
      }

      double pathKappaForNormal = 0.0;
      if(parameters_.wheel) {
        const auto itCurCounts = wheelCountsByStateId_.find(pose_i.value());
        const auto itCurArc = arcLengthByStateId_.find(pose_i.value());
        if(itCurCounts != wheelCountsByStateId_.end() && itCurCounts->second.valid &&
           itCurArc != arcLengthByStateId_.end()) {
          const double sCur = itCurArc->second;
          double bestPrevS = -std::numeric_limits<double>::infinity();
          const WheelCountsAtState* bestPrevCounts = nullptr;
          for(const auto& kvArc : arcLengthByStateId_) {
            if(kvArc.first == pose_i.value() || !std::isfinite(kvArc.second)) {
              continue;
            }
            if(kvArc.second < sCur && kvArc.second > bestPrevS) {
              const auto itCounts = wheelCountsByStateId_.find(kvArc.first);
              if(itCounts != wheelCountsByStateId_.end() && itCounts->second.valid) {
                bestPrevS = kvArc.second;
                bestPrevCounts = &itCounts->second;
              }
            }
          }
          if(bestPrevCounts) {
            double kappa = std::numeric_limits<double>::quiet_NaN();
            if(wheelSignedCurvatureFromCountsApprox(
                   *parameters_.wheel,
                   bestPrevCounts->left, bestPrevCounts->right,
                   itCurCounts->second.left, itCurCounts->second.right,
                   kappa)) {
              pathKappaForNormal = kappa;
            }
          }
        }
      }
      const double pathYawAtTarget = pathYawAtSi + pathKappaForNormal * delta_s;

      const Eigen::Matrix3d C_SC_rot = parameters_.nCameraSystem.T_SC(0)->C(); // S <- C rotation
      Eigen::Vector3d n_pred_W = Eigen::Vector3d::Zero();
      Eigen::Vector3d n_s_W = Eigen::Vector3d::Zero();
      const bool haveSplinePred = evaluateGroundNormalSplineRawAndDeriv(
          groundNormalCtrlCache_, s_target, gp.knot_ds_m, n_pred_W, n_s_W, pathYawAtTarget, pathKappaForNormal);
      if(haveSplinePred) {
        try {
          const kinematics::Transformation T_WS_meas = estimator_.pose(pose_i);
          Eigen::Vector3d n_meas_W = T_WS_meas.C() * C_SC_rot * n_hat_C;
          const double nn = n_meas_W.norm();
          if(std::isfinite(nn) && nn > 1e-9) {
            n_meas_W /= nn;
            if(n_meas_W.dot(n_pred_W) < 0.0) {
              const Eigen::Vector3d n_prev = n_hat_C;
              n_hat_C *= -1.0;
              sigma_n_hat = transportSigmaTangentS2(n_prev, n_hat_C, sigma_n_hat);
            }
          }
        } catch(...) {
          // Pose might be unavailable; skip sign consistency in this case.
        }
      }

      const Eigen::Matrix<double,3,2> Bk = buildTangentBasisAtUnit(n_hat_C);
      Eigen::Vector2d J_s = Eigen::Vector2d::Zero();
      if(haveSplinePred) {
        try {
          const kinematics::Transformation T_WS = estimator_.pose(pose_i);
          const Eigen::Matrix3d C_CW = C_SC_rot.transpose() * T_WS.C().transpose();
          J_s = Bk.transpose() * (C_CW * n_s_W);
        } catch(...) {
          J_s.setZero();
        }
      }

      sigma_n_hat = 0.5 * (sigma_n_hat + sigma_n_hat.transpose());
      const double sigma_r_min = std::max(1e-6, okvis::wolf_runtime::kGroundNormalLookaheadResidualSigmaMin);
      Eigen::Matrix2d sigma_r =
          sigma_n_hat + var_delta_s * (J_s * J_s.transpose())
          + (sigma_r_min * sigma_r_min) * Eigen::Matrix2d::Identity();
      sigma_r = 0.5 * (sigma_r + sigma_r.transpose());
      sigma_r.diagonal().array() += 1e-12;
      Eigen::Matrix2d information = Eigen::Matrix2d::Identity();
      {
        Eigen::LDLT<Eigen::Matrix2d> ldlt(sigma_r);
        if(ldlt.info() == Eigen::Success && ldlt.isPositive()) {
          information = ldlt.solve(Eigen::Matrix2d::Identity());
        } else {
          const Eigen::Matrix2d reg = sigma_r + 1e-6 * Eigen::Matrix2d::Identity();
          information = reg.inverse();
        }
      }
      estimator_.addGroundNormalSplineMeasurementOnAllGraphs(
            pose_i, c0, c1, c2, c3, u, n_hat_C, information, C_SC_rot,
            std::string("Cauchy"), pathYawAtTarget);
      ++metric3dNormalMeasAddedCount_;

      if(hasPlaneOffset) {
        okvis::ceres::Metric3dPlaneOffsetCalibration planeCalibration;
        const bool calibrationOk = okvis::ceres::calibrateMetric3dPlaneOffset(
            n_hat_C, planePointC, planeOffsetVariance,
            planeCalibration);
        const std::string offsetMode = "raw";
        const double sigmaPlane = std::max(
            okvis::wolf_runtime::kGroundNormalLookaheadPlaneOffsetStdFloorM,
            std::sqrt(std::max(1.0e-12, planeCalibration.varianceCalibratedM2)));
        
        const double sourceTargetTravel = s_target - s_i;
        const bool validPlane = calibrationOk &&
            std::isfinite(sigmaPlane) &&
            sigmaPlane <= okvis::wolf_runtime::kGroundNormalLookaheadPlaneOffsetMaxStdM &&
            sourceTargetTravel >= okvis::wolf_runtime::kGroundNormalLookaheadPlaneOffsetMinSourceTargetM;
        if(validPlane) {
          try {
            const kinematics::Transformation T_WS_plane = estimator_.pose(pose_i);
            const kinematics::Transformation T_WC_plane = T_WS_plane * T_SC;
            Eigen::Vector3d n_W_plane = T_WC_plane.C() * n_hat_C;
            const double nNorm = n_W_plane.norm();
            if(std::isfinite(nNorm) && nNorm > 1.0e-9) {
              n_W_plane /= nNorm;

              Metric3dLookAheadPlaneAnchor anchor;
              anchor.sourcePoseId = pose_i;
              anchor.sourceS = s_i;
              anchor.targetS = s_target;
              anchor.n_C = n_hat_C;
              anchor.d_C = planeCalibration.dCalibratedC;
              anchor.offsetMode = offsetMode;
              anchor.dRawC = planeCalibration.dRawC;
              anchor.dCalibratedC = planeCalibration.dCalibratedC;
              anchor.n_W = n_W_plane;
              anchor.planePoint_W = T_WC_plane.r() +
                  T_WC_plane.C() * planeCalibration.planePointCalibratedC;
              anchor.sigmaM = sigmaPlane;
              metric3dLookAheadPlaneAnchors_.push_back(anchor);
              ++metric3dLookAheadPlaneStoredCount_;
              LOG_EVERY_N(INFO, 100)
                  << "[GroundNormal][PlaneOffsetMap] stored source_pose="
                  << pose_i.value() << " source_s=" << s_i
                  << " target_s=" << s_target << " sigma_m=" << sigmaPlane
                  << " d_C_raw=" << anchor.dRawC
                  << " d_C_calibrated=" << anchor.dCalibratedC
                  << " mode=" << anchor.offsetMode;
            }
          } catch(const std::exception& e) {
            ++metric3dLookAheadPlaneDroppedCount_;
            LOG_EVERY_N(WARNING, 100)
                << "[GroundNormal][PlaneOffsetMap] failed to store source_pose="
                << pose_i.value() << " reason=" << e.what();
          } catch(...) {
            ++metric3dLookAheadPlaneDroppedCount_;
          }
        } else {
          ++metric3dLookAheadPlaneDroppedCount_;
        }

        const StateId latestPoseId(multiFrame->id());
        const auto latestArcIt = arcLengthByStateId_.find(latestPoseId.value());
        if(latestArcIt != arcLengthByStateId_.end()) {
          maybeApplyMetric3dLookAheadPlaneOffsets(latestPoseId, latestArcIt->second);
        }
      }
      affectedStates_.insert(pose_i);
      {
        GroundNormalDisplaySample displaySample;
        displaySample.n_meas_C = n_hat_C;
        displaySample.s_target = s_target;
        try {
          const kinematics::Transformation T_WS_meas = estimator_.pose(pose_i);
          Eigen::Vector3d n_meas_W = T_WS_meas.C() * C_SC_rot * n_hat_C;
          const double nn = n_meas_W.norm();
          if(std::isfinite(nn) && nn > 1e-9) {
            displaySample.n_meas_W = n_meas_W / nn;
            displaySample.has_meas_W = true;
          }
        } catch(...) {
          displaySample.has_meas_W = false;
        }
        std::lock_guard<std::mutex> lk(metric3dDisplayNormalMutex_);
        metric3dDisplayNormalByStateId_[pose_i.value()] = displaySample;
        if(metric3dDisplayNormalByStateId_.size() > 4096) {
          metric3dDisplayNormalByStateId_.erase(metric3dDisplayNormalByStateId_.begin());
        }
      }
      
      cleanupRawMap();
      metric3dAcceptedCount_++;
    }

    if(metric3dEnqueueCount_ > 0 || metric3dPopCount_ > 0) {
      const double avgWorkerMs =
          (metric3dPopCount_ > 0)
          ? (metric3dWorkerTotalMsSum_ / static_cast<double>(metric3dPopCount_))
          : 0.0;
      const double avgE2eMs =
          (metric3dE2eLatencyCount_ > 0)
          ? (metric3dE2eLatencyMsSum_ / static_cast<double>(metric3dE2eLatencyCount_))
          : 0.0;
      const double lateDropRate =
          (metric3dOkCount_ > 0)
          ? (100.0 * static_cast<double>(metric3dDropNoArcCount_) / static_cast<double>(metric3dOkCount_))
          : 0.0;
      LOG_EVERY_N(INFO, 60)
          << "[GroundNormal][Metric3D] stats"
          << " enq=" << metric3dEnqueueCount_
          << " pop=" << metric3dPopCount_
          << " ok=" << metric3dOkCount_
          << " fail=" << metric3dFailCount_
          << " accepted=" << metric3dAcceptedCount_
          << " drop_no_arc=" << metric3dDropNoArcCount_
          << " drop_no_cam=" << metric3dDropNoCameraCount_
          << " drop_lookahead=" << metric3dDropLookAheadCount_
          << " drop_busy=" << metric3dDropBusyCount_
          << " drop_stale_latency=" << metric3dDropStaleLatencyCount_
          << " leverb_fit_ok=" << leverbFitOk_
          << " leverb_rej_resid=" << leverbFitRejResid_
          << " leverb_rej_minpx=" << leverbFitRejMinPx_
          << " leverb_dropped=" << leverbObsDropped_
          << " drop_no_arc_rate_pct=" << lateDropRate
          << " worker_ms_avg=" << avgWorkerMs
          << " worker_ms_max=" << metric3dWorkerTotalMsMax_
          << " e2e_ms_avg=" << avgE2eMs
          << " e2e_ms_max=" << metric3dE2eLatencyMsMax_
          << " pending_req="
          << (metric3dNormalWorker_ ? metric3dNormalWorker_->pendingRequestCount() : 0u)
          << " pending_res="
          << (metric3dNormalWorker_ ? metric3dNormalWorker_->pendingResultCount() : 0u);
    }
  }

  // Add GPS Measurements
  estimator_.addGpsMeasurementsOnAllGraphs(gpsMeasurementDeque_, imuMeasurementDeque_);

  // remove gpsMeasurements from deque
  while(!shutdown_ && !gpsMeasurementDeque_.empty() && gpsMeasurementDeque_.front().timeStamp < multiFrame->timestamp() )
  {
    gpsMeasurementDeque_.pop_front();
  }

  // remove lidarMeasurements from deque
  while(!shutdown_ && !lidarMeasurementDeque_.empty() && lidarMeasurementDeque_.front().timeStamp < multiFrame->timestamp() )
  {
    lidarMeasurementDeque_.pop_front();
  }

  // remove depthMeasurements from deque
  while(!shutdown_ && !depthMeasurementDeque_.empty() && depthMeasurementDeque_.front().timeStamp <= multiFrame->timestamp() ) {
    depthMeasurementDeque_.pop_front();
  }

  // Map to Map Alignment Factors are added here...
  AlignmentTerm alignmentTerm;
  while(!shutdown_ && !submapAlignmentFactorsReceived_.Empty())
  {
    submapAlignmentFactorsReceived_.PopNonBlocking(&alignmentTerm);

    // Set reference submap for live constraints
    // Prioritize the older submap
    if(parameters_.lidar) {
      // add submap alignment constraints between map keyframes A and B
      estimator_.addSubmapAlignmentConstraints(alignmentTerm.submap_A_ptr, alignmentTerm.frame_A_id,
                                               alignmentTerm.frame_B_id, alignmentTerm.pointCloud_B,
                                               alignmentTerm.sensorError, true, "Tukey");
      
      previousSubmap_ = alignmentTerm.submap_B_ptr;
      previousSubmapId_ = alignmentTerm.frame_B_id;
    }
    else {
      // add submap alignment constraints between map keyframes A and B
      if (alignmentTerm.submap_A_ptr) {
        estimator_.addSubmapAlignmentConstraints(alignmentTerm.submap_A_ptr, alignmentTerm.frame_A_id,
                                                alignmentTerm.frame_B_id, alignmentTerm.pointCloud_B,
                                                alignmentTerm.sensorError, false, "Tukey");
        // saveAlignedPoints(alignmentTerm.frame_B_id, alignmentTerm.pointCloud_B,
        //                 "map2map_"+std::to_string(alignmentTerm.frame_A_id));
      }
      if (alignmentTerm.frame_A_id != 0) {
        previousSubmap_ = alignmentTerm.submap_A_ptr;
        previousSubmapId_ = alignmentTerm.frame_A_id;
      }
      else {
        previousSubmap_ = alignmentTerm.submap_B_ptr;
        previousSubmapId_ = alignmentTerm.frame_B_id;
      }
    }
    LOG(INFO) << "[ThreadedSlam] Registered new reference submap with ID " << previousSubmapId_;
  }

  // start optimise, publish&visualise, marginalise:
  Eigen::Vector3d gyr(0,0,0);
  auto riter = imuMeasurementDeque_.rbegin();
  while(riter!=imuMeasurementDeque_.rend() && riter->timeStamp > multiFrame->timestamp()) {
    gyr = riter->measurement.gyroscopes;
    ++riter;
  }
  Time now = Time::now();
  double dt = parameters_.estimator.realtime_time_limit-(now-matchingStart).toSec();
  if(dt < 0.0) {
    dt = 0.01;
  }
  if(parameters_.estimator.enforce_realtime) {
    estimator_.setOptimisationTimeLimit(dt,
          parameters_.estimator.realtime_min_iterations);
  }
  optimisationThread_ = std::thread(&ThreadedSlam::optimisePublishMarginalise,
                                    this, multiFrame, gyr);

  // kick off posegraph optimisation, if needed, too...
  if(estimator_.needsFullGraphOptimisation()) {
    if(fullGraphOptimisationThread_.joinable()) {
      fullGraphOptimisationThread_.join();
    }
    //std::cout << "launching full graph optimisation" << std::endl;
    // hack: call full graph optimisation
    fullGraphOptimisationThread_ = std::thread(
          &ViSlamBackend::optimiseFullGraph, &estimator_,
          parameters_.estimator.full_graph_iterations,
          std::ref(posegraphOptimisationSummary_),
          parameters_.estimator.full_graph_num_threads, false);
  }

  // Deterministic replay contract: serialize the pipeline so no optimisation
  // overlaps the next frame's prediction/detection.
  {
    if(optimisationThread_.joinable()) {
      optimisationThread_.join();
    }
    if(fullGraphOptimisationThread_.joinable()) {
      fullGraphOptimisationThread_.join();
    }
  }

  return true;
}

void ThreadedSlam::optimisePublishMarginalise(MultiFramePtr multiFrame,
                                              const Eigen::Vector3d& gyroReading) {
  kinematics::Transformation T_WS;
  SpeedAndBias speedAndBiases;
  const size_t numCameras = parameters_.nCameraSystem.numCameras();

  // optimise (if initialised)
  TimerSwitchable optimiseTimer("3 Optimise");
  std::vector<StateId> updatedStatesRealtime;
  {
    try {
      const kinematics::Transformation T_pre = estimator_.pose(StateId(multiFrame->id()));
      LOG(INFO) << "[DetProbe] pre id=" << multiFrame->id() << " "
                << std::setprecision(17) << T_pre.r().transpose() << " "
                << T_pre.q().coeffs().transpose();
    } catch(...) {}
  }
  estimator_.optimiseRealtimeGraph(
      parameters_.estimator.realtime_max_iterations, updatedStatesRealtime,
      parameters_.estimator.realtime_num_threads,
      false, false, frontend_.isInitialized());
  {
    try {
      const kinematics::Transformation T_post = estimator_.pose(StateId(multiFrame->id()));
      LOG(INFO) << "[DetProbe] post id=" << multiFrame->id() << " "
                << std::setprecision(17) << T_post.r().transpose() << " "
                << T_post.q().coeffs().transpose();
    } catch(...) {}
  }
  optimiseTimer.stop();
  // Wheel fallback poses are initial guesses and diagnostics only. Do not
  // overwrite the optimised state here; wheel influence should come through
  // residual weights in the graph.

  // import pose graph optimisation
  std::vector<StateId> updatedStatesSync;
  if(estimator_.isLoopClosureAvailable()) {
    OKVIS_ASSERT_TRUE(Exception,
                      !estimator_.isLoopClosing(),
                      "loop closure available, but still loop closing -- bug")
    TimerSwitchable synchronisationTimer("5 Import full optimisation");
    estimator_.synchroniseRealtimeAndFullGraph(updatedStatesSync);
    synchronisationTimer.stop();
  }

  // prepare for publishing
  TimerSwitchable publishTimer("4 Prepare publishing");
  T_WS = estimator_.pose(StateId(multiFrame->id()));
  speedAndBiases = estimator_.speedAndBias(StateId(multiFrame->id()));
  StateId id(multiFrame->id());
  State state;
  state.id = id;
  state.T_WS = T_WS;
  state.v_W = speedAndBiases.head<3>();
  state.b_g = speedAndBiases.segment<3>(3);
  state.b_a = speedAndBiases.tail<3>();
  state.omega_S = gyroReading - speedAndBiases.segment<3>(3);
  state.timestamp = multiFrame->timestamp();
  state.previousImuMeasurements = imuMeasurementsByFrame_.at(id);
  state.isKeyframe = estimator_.isKeyframe(id);
  attachMetric3dDisplayNormal(state);
  state.isOnlineExtrinsics = parameters_.camera.online_calibration.do_extrinsics;
  if (state.isOnlineExtrinsics && depthCamera_) {
    for (size_t camIndex = 0; camIndex < numCameras; ++camIndex) {
      if (parameters_.nCameraSystem.cameraType(camIndex).isUsedMapping) {
        if (parameters_.nCameraSystem.cameraType(camIndex).depthType.needRectify) {
          state.extrinsics[camIndex] = estimator_.extrinsics(id, camIndex) * T_rect_;
        }
        else {
          state.extrinsics[camIndex] = estimator_.extrinsics(id, camIndex);
        }
        T_SD_ = state.extrinsics[camIndex]; // update T_SD (D: corresponding camera)
      }
    }
  }

  AlignedMap<uint64_t, kinematics::Transformation> T_AiW;
  if (estimator_.T_AiS_.count(id)) {
    AlignedMap<uint64_t, kinematics::Transformation> T_AiS = estimator_.T_AiS_.at(id);
    for (const auto &T_AS : T_AiS) {
      T_AiW[T_AS.first] = T_AS.second * T_WS.inverse();
    }
  }
  state.T_AiW = T_AiW;
  estimator_.getObservedIds(state.id, state.covisibleFrameIds);

  TrackingState trackingState;
  if(lidarKeyframes_.count(id) == 0){
    trackingState.isLidarKeyframe = false;
  }
  else{
    trackingState.isLidarKeyframe = true;
  }
  trackingState.id = id;
  trackingState.isKeyframe = estimator_.isKeyframe(id);
  trackingState.recognisedPlace = estimator_.closedLoop(id);
  const double trackingQuality = estimator_.trackingQuality(id);
  if(trackingQuality < 0.01) {
    trackingState.trackingQuality = TrackingQuality::Lost;
  } else if (trackingQuality < 0.3){
    trackingState.trackingQuality = TrackingQuality::Marginal;
  } else {
    trackingState.trackingQuality = TrackingQuality::Good;
  }
  trackingState.currentKeyframeId = estimator_.mostOverlappedStateId(id, false);
  trackingState.hasWheelEncoderNoiseStd = hasCurrentWheelEncoderNoiseStd_;
  trackingState.wheelEncoderNoiseStd = currentWheelEncoderNoiseStd_;
  trackingState.wheelEncoderNoiseSource = currentWheelEncoderNoiseSource_;
  trackingState.hasMetric3dGroundNormal = state.hasMetric3dGroundNormal;
  trackingState.metric3dGroundNormalC = state.metric3dGroundNormalC;
  trackingState.metric3dGroundNormalW = state.metric3dGroundNormalW;
  trackingState.metric3dGroundNormalSTarget = state.metric3dGroundNormalSTarget;

  // re-propagate
  hasStarted_.store(true);

  // now publish
  if(optimisedGraphCallback_) {
    // current state & tracking info via State and Tracking State.
    // the graph:
    std::vector<StateId> updatedStateIds;
    PublicationData publicationData;
    publicationData.state = state;
    publicationData.trackingState = trackingState;
    publicationData.updatedStates.reset(new AlignedMap<StateId, State>());
    if(updatedStatesSync.size()>0) {
      updatedStateIds = updatedStatesSync;
    } else {
      updatedStateIds = updatedStatesRealtime;
    }
    for(const auto & id : updatedStateIds) {
      kinematics::Transformation T_WS = estimator_.pose(id);
      SpeedAndBias speedAndBias = estimator_.speedAndBias(id);
      Time timestamp = estimator_.timestamp(id);
      const bool isKeyframe = estimator_.isKeyframe(id);
      ImuMeasurementDeque imuMeasurements = imuMeasurementsByFrame_.at(id);
      Eigen::Vector3d omega_S(0.0, 0.0, 0.0); // get this for real now:
      for(auto riter = imuMeasurements.rbegin(); riter!=imuMeasurements.rend(); ++riter) {
        if(riter->timeStamp < timestamp) {
          omega_S = riter->measurement.gyroscopes - speedAndBias.segment<3>(3);
          break;
        }
      }

      std::set<StateId> observedIds;
      estimator_.getObservedIds(id, observedIds);
      AlignedVector<Eigen::Vector3d> gpsPoints;
      estimator_.gpsMeasurements(id, gpsPoints);
      (*publicationData.updatedStates)[id] = State{T_WS, speedAndBias.head<3>(),
                                    speedAndBias.segment<3>(3), speedAndBias.tail<3>(),
                                    omega_S, timestamp, id, imuMeasurements, isKeyframe,
                                    AlignedMap<uint64_t, kinematics::Transformation>(),
                                    observedIds, true,
                                    false, AlignedMap<uint64_t, kinematics::Transformation>(),
                                    estimator_.T_GW(), gpsPoints};
      attachMetric3dDisplayNormal((*publicationData.updatedStates)[id]);
    }
    for (const auto &id : affectedStates_) {
      kinematics::Transformation T_WS = estimator_.pose(id);
      SpeedAndBias speedAndBias = estimator_.speedAndBias(id);
      Time timestamp = estimator_.timestamp(id);
      ImuMeasurementDeque imuMeasurements = imuMeasurementsByFrame_.at(id);
      Eigen::Vector3d omega_S(0.0, 0.0, 0.0); // get this for real now:
      for (auto riter = imuMeasurements.rbegin(); riter != imuMeasurements.rend(); ++riter) {
        if (riter->timeStamp < timestamp) {
          omega_S = riter->measurement.gyroscopes - speedAndBias.segment<3>(3);
          break;
        }
      }
      std::set<StateId> observedIds;
      estimator_.getObservedIds(id, observedIds);
      AlignedVector<Eigen::Vector3d> gpsPoints;
      estimator_.gpsMeasurements(id, gpsPoints);
      (*publicationData.updatedStates)[id]
        = State{T_WS,
                speedAndBias.head<3>(),
                speedAndBias.segment<3>(3),
                speedAndBias.tail<3>(),
                omega_S,
                timestamp,
                id,
                imuMeasurements,
                estimator_.isKeyframe(id),
                AlignedMap<uint64_t, kinematics::Transformation>(),
                observedIds, false,
                false, AlignedMap<uint64_t, kinematics::Transformation>(),
                estimator_.T_GW(), gpsPoints};
      attachMetric3dDisplayNormal((*publicationData.updatedStates)[id]);
    }
    affectedStates_.clear();

    // landmarks:
    publicationData.landmarksPublish.reset(new MapPointVector());
    MapPoints landmarks;
    estimator_.getLandmarks(landmarks);
    publicationData.landmarksPublish->reserve(landmarks.size());
    for(const auto & lm : landmarks) {
      auto latestObservedFrameId = *lm.second.observations.rbegin();
      publicationData.landmarksPublish->push_back(
            MapPoint(lm.first.value(), lm.second.point, lm.second.quality,
                     latestObservedFrameId.getFrameId()));
    }

    // now publish in separate thread. queue size 3 to ensure nothing ever lost.
    if(blocking_){
      // in blocked processing, we also want to be able to block the okvis-estimator from outside
      publicationQueue_.PushBlockingIfFull(publicationData,1);
    }
    else{
      const bool overrun = publicationQueue_.PushNonBlockingDroppingIfFull(publicationData,3);
      if(overrun) {
        LOG(ERROR) << "publication (full update) overrun: dropping";
      }
    }

    // if(realtimePropagation_) {
    //   // pass on into IMU processing loop for realtime propagation later.
    //   // queue size 1 because we can afford to lose them; re-prop. just needs newest stuff.
    //   const bool overrun2 = lastOptimisedQueue_.PushNonBlockingDroppingIfFull(publicationData,3);
    //   if(overrun2) {
    //     LOG(WARNING) << "publication (full update) overrun 2: dropping";
    //   }
    // }

    // Update Realtime Trajectory object
    std::set<StateId> affectedStateIds;
    trajectory_.update(publicationData.trackingState, publicationData.updatedStates, affectedStateIds);
  }
  publishTimer.stop();

  // visualise
  TimerSwitchable visualisationTimer("6 Visualising");
  if(parameters_.output.display_overhead) {
    TimerSwitchable visualisation1Timer("6.1 Visualising overhead");
    // draw debug overhead image
    cv::Mat image(580, 580, CV_8UC3);
    image.setTo(cv::Scalar(10, 10, 10));
    estimator_.drawOverheadImage(image);
    overheadImages_.PushNonBlockingDroppingIfFull(image,1);
    visualisation1Timer.stop();
  }
  if(parameters_.output.display_matches) {
    TimerSwitchable visualisation2Timer("6.2 Prepare visualising matches");
    // draw matches
    // fill in information that requires access to estimator.
    ViVisualizer::VisualizationData::Ptr visualizationDataPtr(
          new ViVisualizer::VisualizationData());
    visualizationDataPtr->observations.resize(multiFrame->numKeypoints());
    okvis::MapPoint2 landmark;
    okvis::ObservationVector::iterator it = visualizationDataPtr
        ->observations.begin();
    for (size_t camIndex = 0; camIndex < numCameras; ++camIndex) {
      visualizationDataPtr->T_SCi.push_back(
        estimator_.extrinsics(estimator_.currentStateId(), camIndex));
      for (size_t k = 0; k < multiFrame->numKeypoints(camIndex); ++k) {
        OKVIS_ASSERT_TRUE_DBG(Exception,it != visualizationDataPtr->observations.end(),
                              "Observation-vector not big enough")
        it->keypointIdx = k;
        multiFrame->getKeypoint(camIndex, k, it->keypointMeasurement);
        multiFrame->getKeypointSize(camIndex, k, it->keypointSize);
        it->cameraIdx = camIndex;
        it->frameId = multiFrame->id();
        it->landmarkId = multiFrame->landmarkId(camIndex, k);
        const bool displayAsTracked =
            it->landmarkId != 0;
        if (displayAsTracked && estimator_.isLandmarkAdded(LandmarkId(it->landmarkId)) &&
            estimator_.isObserved(KeypointIdentifier(it->frameId, camIndex, k))) {
          estimator_.getLandmark(LandmarkId(it->landmarkId), landmark);
          it->landmark_W = landmark.point;
          it->classification = landmark.classification;
          if (estimator_.isLandmarkInitialised(LandmarkId(it->landmarkId)))
            it->isInitialized = true;
          else
            it->isInitialized = false;
        } else {
          if(!displayAsTracked) {
            it->landmarkId = 0;
          }
          it->landmark_W = Eigen::Vector4d(0, 0, 0, 0);
          // set to infinity to tell visualizer that landmark is not added...
        }
        ++it;
      }
    }
    visualizationDataPtr->T_WS = estimator_.pose(estimator_.currentStateId());
    visualizationDataPtr->currentFrames = multiFrame;
    visualizationDataPtr->isKeyframe = trackingState.isKeyframe;
    visualizationDataPtr->recognisedPlace = trackingState.recognisedPlace;
    if(trackingState.trackingQuality == TrackingQuality::Lost) {
      visualizationDataPtr->trackingQuality =
          ViVisualizer::VisualizationData::TrackingQuality::Lost;
    } else if(trackingState.trackingQuality == TrackingQuality::Marginal) {
      visualizationDataPtr->trackingQuality =
          ViVisualizer::VisualizationData::TrackingQuality::Marginal;
    }
    visualisation2Timer.stop();
    visualisationData_.PushNonBlockingDroppingIfFull(visualizationDataPtr,1);
  }
  visualisationTimer.stop();

  // apply marginalisation strategy
  std::set<StateId> planeSourceProtectedStates;
  if(parameters_.ground_normal && (*parameters_.ground_normal).use) {
    const uint64_t currentPoseValue = multiFrame->id();
    for(auto it = metric3dLookAheadPlaneSourceReleaseAfterPoseId_.begin();
        it != metric3dLookAheadPlaneSourceReleaseAfterPoseId_.end();) {
      if(currentPoseValue > it->second) {
        it = metric3dLookAheadPlaneSourceReleaseAfterPoseId_.erase(it);
      } else {
        planeSourceProtectedStates.insert(it->first);
        ++it;
      }
    }
    for(const auto& anchor : metric3dLookAheadPlaneAnchors_) {
      planeSourceProtectedStates.insert(anchor.sourcePoseId);
    }
  
  }
  estimator_.setStrategyProtectedStates(planeSourceProtectedStates);
  bool expand = true;
  TimerSwitchable marginaliseTimer("7 Marginalise");
  estimator_.applyStrategy(
        size_t(parameters_.estimator.num_keyframes),
        size_t(parameters_.estimator.num_loop_closure_frames),
    size_t(parameters_.estimator.num_imu_frames), affectedStates_, expand);
  marginaliseTimer.stop();

}

bool ThreadedSlam::needsNewLidarKeyframe()
{
  if(previousSubmap_){
    if(noOverlapCounter_ > 1){
      DLOG(INFO) << "Manually triggering new KF for lidar tracking!!! For lastOptimisedState.id = " << lastOptimisedState_.id.value();
      noOverlapCounter_ = 0;
      return true;
    }
  }
  return false;
}

// Loop to process visualisations.
void ThreadedSlam::visualisationLoop()
{
  while (!shutdown_) {
    ViVisualizer::VisualizationData::Ptr visualisationData;
    if(visualisationData_.PopBlocking(&visualisationData)) {
      std::vector<cv::Mat> outImages(parameters_.nCameraSystem.numCameras());
      for (size_t i = 0; i < parameters_.nCameraSystem.numCameras(); ++i) {
        if(parameters_.nCameraSystem.cameraType(i).isUsed
           && !visualisationData->currentFrames->image(i).empty()) {
          outImages[i] = visualizer_.drawMatches(visualisationData, i);
        }
      }
      visualisationImages_.PushNonBlockingDroppingIfFull(outImages,1);
    } else {
      return;
    }
  }
}

// Loop to process publishing.
void ThreadedSlam::publishingLoop()
{
  while (!shutdown_) {
    PublicationData publicationData;
    if(publicationQueue_.PopBlocking(&publicationData)) {
      if(optimisedGraphCallback_) {
        optimisedGraphCallback_(publicationData.state, publicationData.trackingState,
                                publicationData.updatedStates, publicationData.landmarksPublish);
      }
    } else {
      return;
    }
  }
}

// trigger display (needed because OSX won't allow threaded display)
void ThreadedSlam::display(std::map<std::string, cv::Mat> &images)
{

  std::vector<cv::Mat> outImages(parameters_.nCameraSystem.numCameras());
  if(visualisationImages_.PopNonBlocking(&outImages)) {
    // draw
    for (size_t i = 0; i < parameters_.nCameraSystem.numCameras(); i++) {
      std::string name;
      if(parameters_.nCameraSystem.cameraType(i).isColour) {
        name = "rgb"+std::to_string(i);
      } else {
        name = "cam"+std::to_string(i);
      }
      if(!outImages[i].empty()) {
        images[name] = outImages[i];
      }
    }
  }

  // top view
  cv::Mat topDebugImg;
  if(overheadImages_.PopNonBlocking(&topDebugImg)) {
    if(!topDebugImg.empty()) {
      images["Top Debug View"] = topDebugImg;
    }
  }
}

void ThreadedSlam::stopThreading() {
  if (shutdown_) {
    return;
  }

  // process all received
  while (processFrame()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  // stop CNN stuff
  frontend_.endCnnThreads();

  if(optimisationThread_.joinable()) {
    optimisationThread_.join(); // this should not be necessary after having called processFrame.
  }

  // shutdown queues
  imuMeasurementsReceived_.Shutdown();
  cameraMeasurementsReceived_.Shutdown();
  gpsMeasurementsReceived_.Shutdown();
  lidarMeasurementsReceived_.Shutdown();
  submapAlignmentFactorsReceived_.Shutdown();
  visualisationImages_.Shutdown();
  visualisationData_.Shutdown();
  publicationQueue_.Shutdown();
  lastOptimisedQueue_.Shutdown();

  // force background optimisation to finish
  if(fullGraphOptimisationThread_.joinable()) {
    LOG(INFO) << "wait for background optimisation to finish...";
    fullGraphOptimisationThread_.join();
    // import pose graph optimisation
    if (estimator_.isLoopClosureAvailable()) {
      OKVIS_ASSERT_TRUE(Exception,
                        !estimator_.isLoopClosing(),
                        "loop closure available, but still loop closing -- bug")
      LOG(INFO) << "import final background optimisation and publish...";
      TimerSwitchable synchronisationTimer("5 Import full optimisation");
      std::vector<StateId> updatedStates;
      estimator_.synchroniseRealtimeAndFullGraph(updatedStates);
      synchronisationTimer.stop();

      // prepare publishing
      StateId currentId = estimator_.currentStateId();
      kinematics::Transformation T_WS = estimator_.pose(currentId);
      SpeedAndBias speedAndBiases = estimator_.speedAndBias(currentId);
      State state;
      state.id = currentId;
      state.T_WS = T_WS;
      state.v_W = speedAndBiases.head<3>();
      state.b_g = speedAndBiases.segment<3>(3);
      state.b_a = speedAndBiases.tail<3>();
      state.omega_S.setZero(); // FIXME: use actual value
      state.timestamp = estimator_.timestamp(currentId);
      state.previousImuMeasurements = imuMeasurementsByFrame_.at(currentId);
      state.isKeyframe = estimator_.isKeyframe(currentId);
      attachMetric3dDisplayNormal(state);
      TrackingState trackingState;
      trackingState.id = currentId;
      trackingState.isKeyframe = estimator_.isKeyframe(currentId);
      trackingState.recognisedPlace = estimator_.closedLoop(currentId);
      const double trackingQuality = estimator_.trackingQuality(currentId);
      if (trackingQuality < 0.01) {
        trackingState.trackingQuality = TrackingQuality::Lost;
      } else if (trackingQuality < 0.3) {
        trackingState.trackingQuality = TrackingQuality::Marginal;
      } else {
        trackingState.trackingQuality = TrackingQuality::Good;
      }
      trackingState.currentKeyframeId = estimator_.mostOverlappedStateId(currentId, false);
      trackingState.hasWheelEncoderNoiseStd = hasCurrentWheelEncoderNoiseStd_;
      trackingState.wheelEncoderNoiseStd = currentWheelEncoderNoiseStd_;
      trackingState.wheelEncoderNoiseSource = currentWheelEncoderNoiseSource_;
      trackingState.hasMetric3dGroundNormal = state.hasMetric3dGroundNormal;
      trackingState.metric3dGroundNormalC = state.metric3dGroundNormalC;
      trackingState.metric3dGroundNormalW = state.metric3dGroundNormalW;
      trackingState.metric3dGroundNormalSTarget = state.metric3dGroundNormalSTarget;
      hasStarted_.store(true);

      // now publish
      if (optimisedGraphCallback_) {
        // current state & tracking info via State and Tracking State.
        PublicationData publicationData;
        publicationData.state = state;
        publicationData.trackingState = trackingState;
        publicationData.updatedStates.reset(new AlignedMap<StateId, State>());
        for (const auto &id : updatedStates) {
          kinematics::Transformation T_WS = estimator_.pose(id);
          SpeedAndBias speedAndBias = estimator_.speedAndBias(id);
          Time timestamp = estimator_.timestamp(id);
          ImuMeasurementDeque imuMeasurements = imuMeasurementsByFrame_.at(id);
          Eigen::Vector3d omega_S(0.0, 0.0, 0.0); // get this for real now:
          for (auto riter = imuMeasurements.rbegin(); riter != imuMeasurements.rend(); ++riter) {
            if (riter->timeStamp < timestamp) {
              omega_S = riter->measurement.gyroscopes - speedAndBias.segment<3>(3);
              break;
            }
          }
          std::set<StateId> observedIds;
          estimator_.getObservedIds(id, observedIds);
          (*publicationData.updatedStates)[id] =
            State{T_WS, speedAndBias.head<3>(), speedAndBias.segment<3>(3), speedAndBias.tail<3>(),
                  omega_S, timestamp, id, imuMeasurements, estimator_.isKeyframe(id),
                  AlignedMap<uint64_t, kinematics::Transformation>(), observedIds, true,
                  false, AlignedMap<uint64_t, kinematics::Transformation>(),
                  kinematics::Transformation::Identity(), AlignedVector<Eigen::Vector3d>()};
          attachMetric3dDisplayNormal((*publicationData.updatedStates)[id]);
          affectedStates_.erase(id); // do not separately publish as affected state...
        }
        for (const auto &id : affectedStates_) {
          kinematics::Transformation T_WS = estimator_.pose(id);
          SpeedAndBias speedAndBias = estimator_.speedAndBias(id);
          Time timestamp = estimator_.timestamp(id);
          ImuMeasurementDeque imuMeasurements = imuMeasurementsByFrame_.at(id);
          Eigen::Vector3d omega_S(0.0, 0.0, 0.0); // get this for real now:
          for (auto riter = imuMeasurements.rbegin(); riter != imuMeasurements.rend(); ++riter) {
            if (riter->timeStamp < timestamp) {
              omega_S = riter->measurement.gyroscopes - speedAndBias.segment<3>(3);
              break;
            }
          }
          std::set<StateId> observedIds;
          estimator_.getObservedIds(id, observedIds);
          (*publicationData.updatedStates)[id]
            = State{T_WS,
                    speedAndBias.head<3>(),
                    speedAndBias.segment<3>(3),
                    speedAndBias.tail<3>(),
                    omega_S,
                    timestamp,
                    id,
                    imuMeasurements,
                    estimator_.isKeyframe(id),
                    AlignedMap<uint64_t, kinematics::Transformation>(),
                    observedIds, false,
                    false, AlignedMap<uint64_t, kinematics::Transformation>(),
                    kinematics::Transformation::Identity(), AlignedVector<Eigen::Vector3d>()};
          attachMetric3dDisplayNormal((*publicationData.updatedStates)[id]);
        }
        affectedStates_.clear();

        // landmarks:
        publicationData.landmarksPublish.reset(new MapPointVector());
        MapPoints landmarks;
        estimator_.getLandmarks(landmarks);
        publicationData.landmarksPublish->reserve(landmarks.size());
        for (const auto &lm : landmarks) {
          publicationData.landmarksPublish->push_back(
            MapPoint(lm.first.value(), lm.second.point, lm.second.quality));
        }

        // and publish
        optimisedGraphCallback_(publicationData.state,
                                publicationData.trackingState,
                                publicationData.updatedStates,
                                publicationData.landmarksPublish);
      }
    }
  }

  // end remaining threads
  shutdown_ = true;
  if(visualisationThread_.joinable()) {
    visualisationThread_.join();
  }
  if(publishingThread_.joinable()) {
    publishingThread_.join();
  }
  closeMetric3dLookAheadPlaneOffsets();
}

void ThreadedSlam::writeFinalTrajectoryCsv()
{
  // thread safety -- join running stuff
  stopThreading();

  // trajectory writing
  if(!finalTrajectoryCsvFileName_.empty()) {
    estimator_.writeFinalCsvTrajectory(finalTrajectoryCsvFileName_, rpg_);
  }
}

void ThreadedSlam::writeGlobalTrajectoryCsv(const std::string& csvFileName)
{

  estimator_.writeGlobalCsvTrajectory(csvFileName);
}

void ThreadedSlam::doFinalBa()
{
  // Check if there are still alignment factors to be added.
  // Map to Map Alignment Factors are added here...
  AlignmentTerm alignmentTerm;
  while(!submapAlignmentFactorsReceived_.Empty())
  {

    submapAlignmentFactorsReceived_.PopNonBlocking(&alignmentTerm);
    LOG(WARNING) << "Remaining Map-to-Map Contstraints are added between " << alignmentTerm.frame_A_id << " and " << alignmentTerm.frame_B_id;
    // add submap alignment constraints between map keyframes A and B
    if (parameters_.lidar) {
      estimator_.addSubmapAlignmentConstraints(alignmentTerm.submap_A_ptr, alignmentTerm.frame_A_id,
        alignmentTerm.frame_B_id, alignmentTerm.pointCloud_B,
        alignmentTerm.sensorError, true, "Tukey");
    }
    else {
      estimator_.addSubmapAlignmentConstraints(alignmentTerm.submap_A_ptr, alignmentTerm.frame_A_id,
        alignmentTerm.frame_B_id, alignmentTerm.pointCloud_B,
        alignmentTerm.sensorError, false, "Tukey");
    }

    // Set reference submap for live constraints to recently finished submap
    previousSubmap_ = alignmentTerm.submap_B_ptr;
    previousSubmapId_ = alignmentTerm.frame_B_id;
  }

  // thread safety -- join running stuff
  stopThreading();

  // now call it
  const int numThreads = parameters_.estimator.realtime_num_threads
      +parameters_.estimator.full_graph_num_threads;
  const bool do_extrinsics_final_ba =
      parameters_.camera.online_calibration.do_extrinsics_final_ba;
  const double sigma_r = do_extrinsics_final_ba ?
                         parameters_.camera.online_calibration.sigma_r_final_ba :
                         0.0;
  const double sigma_alpha = do_extrinsics_final_ba ?
                             parameters_.camera.online_calibration.sigma_alpha_final_ba :
                             0.0;
  std::set<StateId> updatedStatesBa;
  estimator_.doFinalBa(100, posegraphOptimisationSummary_, updatedStatesBa,
      sigma_r, sigma_alpha, numThreads, true);

  // prepare publishing
  StateId currentId = estimator_.currentStateId();
  kinematics::Transformation T_WS = estimator_.pose(currentId);
  SpeedAndBias speedAndBiases = estimator_.speedAndBias(currentId);
  State state;
  state.id = currentId;
  state.T_WS = T_WS;
  state.v_W = speedAndBiases.head<3>();
  state.b_g = speedAndBiases.segment<3>(3);
  state.b_a = speedAndBiases.tail<3>();
  state.omega_S.setZero(); // FIXME: use actual value
  state.timestamp = estimator_.timestamp(currentId);
  state.previousImuMeasurements = imuMeasurementsByFrame_.at(currentId);
  state.isKeyframe = estimator_.isKeyframe(currentId);
  attachMetric3dDisplayNormal(state);
  TrackingState trackingState;
  trackingState.id = currentId;
  trackingState.isKeyframe = estimator_.isKeyframe(currentId);
  trackingState.recognisedPlace = estimator_.closedLoop(currentId);
  const double trackingQuality = estimator_.trackingQuality(currentId);
  if(trackingQuality < 0.01) {
    trackingState.trackingQuality = TrackingQuality::Lost;
  } else if (trackingQuality < 0.3){
    trackingState.trackingQuality = TrackingQuality::Marginal;
  } else {
    trackingState.trackingQuality = TrackingQuality::Good;
  }
  trackingState.currentKeyframeId = estimator_.mostOverlappedStateId(currentId, false);
  trackingState.hasWheelEncoderNoiseStd = hasCurrentWheelEncoderNoiseStd_;
  trackingState.wheelEncoderNoiseStd = currentWheelEncoderNoiseStd_;
  trackingState.wheelEncoderNoiseSource = currentWheelEncoderNoiseSource_;
  trackingState.hasMetric3dGroundNormal = state.hasMetric3dGroundNormal;
  trackingState.metric3dGroundNormalC = state.metric3dGroundNormalC;
  trackingState.metric3dGroundNormalW = state.metric3dGroundNormalW;
  trackingState.metric3dGroundNormalSTarget = state.metric3dGroundNormalSTarget;
  hasStarted_.store(true);

  // now publish
  if(optimisedGraphCallback_) {
    // current state & tracking info via State and Tracking State.
    std::vector<StateId> updatedStateIds;
    PublicationData publicationData;
    publicationData.state = state;
    publicationData.trackingState = trackingState;
    publicationData.updatedStates.reset(new AlignedMap<StateId, State>());
    for(const auto & id : updatedStatesBa) {
      kinematics::Transformation T_WS = estimator_.pose(id);
      SpeedAndBias speedAndBias = estimator_.speedAndBias(id);
      Time timestamp = estimator_.timestamp(id);
      ImuMeasurementDeque imuMeasurements = imuMeasurementsByFrame_.at(id);
      Eigen::Vector3d omega_S(0.0, 0.0, 0.0); // get this for real now:
      for(auto riter = imuMeasurements.rbegin(); riter!=imuMeasurements.rend(); ++riter) {
        if(riter->timeStamp < timestamp) {
          omega_S = riter->measurement.gyroscopes - speedAndBias.segment<3>(3);
          break;
        }
      }
      std::set<StateId> observedIds;
      estimator_.getObservedIds(id, observedIds);
      (*publicationData.updatedStates)[id] =
          State{T_WS, speedAndBias.head<3>(),speedAndBias.segment<3>(3),
          speedAndBias.tail<3>(),omega_S, timestamp, id, imuMeasurements,
          estimator_.isKeyframe(id),
          AlignedMap<uint64_t, kinematics::Transformation>(), observedIds, true,
          false, AlignedMap<uint64_t, kinematics::Transformation>(),
          kinematics::Transformation::Identity(), AlignedVector<Eigen::Vector3d>()};
          attachMetric3dDisplayNormal((*publicationData.updatedStates)[id]);
    }
    for (const auto &id : affectedStates_) {
      kinematics::Transformation T_WS = estimator_.pose(id);
      SpeedAndBias speedAndBias = estimator_.speedAndBias(id);
      Time timestamp = estimator_.timestamp(id);
      ImuMeasurementDeque imuMeasurements = imuMeasurementsByFrame_.at(id);
      Eigen::Vector3d omega_S(0.0, 0.0, 0.0); // get this for real now:
      for (auto riter = imuMeasurements.rbegin(); riter != imuMeasurements.rend(); ++riter) {
        if (riter->timeStamp < timestamp) {
          omega_S = riter->measurement.gyroscopes - speedAndBias.segment<3>(3);
          break;
        }
      }
      std::set<StateId> observedIds;
      estimator_.getObservedIds(id, observedIds);
      (*publicationData.updatedStates)[id]
        = State{T_WS,
                speedAndBias.head<3>(),
                speedAndBias.segment<3>(3),
                speedAndBias.tail<3>(),
                omega_S,
                timestamp,
                id,
                imuMeasurements,
                estimator_.isKeyframe(id),
                AlignedMap<uint64_t, kinematics::Transformation>(),
                observedIds, false,
                false, AlignedMap<uint64_t, kinematics::Transformation>(),
                kinematics::Transformation::Identity(), AlignedVector<Eigen::Vector3d>()};
          attachMetric3dDisplayNormal((*publicationData.updatedStates)[id]);
    }
    affectedStates_.clear();

    // landmarks:
    publicationData.landmarksPublish.reset(new MapPointVector());
    MapPoints landmarks;
    estimator_.getLandmarks(landmarks);
    publicationData.landmarksPublish->reserve(landmarks.size());
    for(const auto & lm : landmarks) {
      publicationData.landmarksPublish->push_back(
            MapPoint(lm.first.value(), lm.second.point, lm.second.quality));
    }

    // and publish
    optimisedGraphCallback_(publicationData.state, publicationData.trackingState,
                            publicationData.updatedStates, publicationData.landmarksPublish);
  }
}

bool ThreadedSlam::saveMap() {
  // thread safety -- join running stuff
  stopThreading();

  // now call it
  if(!finalTrajectoryCsvFileName_.empty()) {
    return estimator_.saveMap(mapCsvFileName_);
  }
  return false;
}

void ThreadedSlam::dumpGpsResiduals(const std::string &gpsResCsvFileName)
{
  // thread safety -- join running stuff
  stopThreading();

  // call residual writer on graph
  estimator_.dumpGpsResiduals(gpsResCsvFileName);

}

void ThreadedSlam::computeLiveDepthMeasurements(
  const kinematics::Transformation& T_WS_live,
  const okvis::Time& curTime,
  std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>>& livePoints,
  std::vector<float>& liveSigmas) {

  livePoints.clear();
  liveSigmas.clear();

  if (previousSubmap_ && !depthMeasurementDeque_.empty()) {
    // {M}: previous submap pose
    // {D}: depth camera pose in multiFrame
    const kinematics::Transformation T_WD = T_WS_live * T_SD_;
    const kinematics::Transformation T_WM = estimator_.pose(StateId(previousSubmapId_));
    const kinematics::Transformation T_MD = T_WM.inverse() * T_WD;

    for (size_t i = 0; i < depthMeasurementDeque_.size(); i ++) {
      CameraMeasurement liveDepth = depthMeasurementDeque_[i];

      // Precompute point in depth camera frame
      cv::Mat lowDepth, lowSigma;
      cv::resize(liveDepth.measurement.depthImage, lowDepth, cv::Size(),
        1.0 / submapConfig_.depthImageResDownsampling, 
        1.0 / submapConfig_.depthImageResDownsampling, cv::INTER_NEAREST);

      if (submapConfig_.useUncertainty && !liveDepth.measurement.sigmaImage.empty()) {
        cv::resize(liveDepth.measurement.sigmaImage, lowSigma, cv::Size(), 
          1.0 / submapConfig_.depthImageResDownsampling,
          1.0 / submapConfig_.depthImageResDownsampling, cv::INTER_NEAREST);
      }

      int depthWidth = lowDepth.cols;
      int depthHeight = lowDepth.rows;

      // T_delta = T_{D}{D_meas} where the latter is depth frame when measurement actually happens.
      kinematics::Transformation T_delta(Eigen::Matrix4d::Identity());
      if (depthMeasurementDeque_[i].timeStamp != curTime) {
        // Pose interpolation 
        okvis::State stateMeas;
        if (!trajectory_.getState(depthMeasurementDeque_[i].timeStamp, stateMeas)) {
          okvis::State latestTrajState;
          const std::set<StateId> allIds = trajectory_.stateIds();
          if (!allIds.empty()) {
            StateId latestTrajId = *allIds.rbegin(); // get the most recently added id
            trajectory_.getState(latestTrajId, latestTrajState);
            double deltaTime = (curTime-latestTrajState.timestamp).toSec();
            double deltaTime0 = (depthMeasurementDeque_[i].timeStamp-latestTrajState.timestamp).toSec();
            float interpWeight = deltaTime0/deltaTime;
            if (interpWeight > 0 && interpWeight < 1) {
              Eigen::Vector3d interpPos = (1-interpWeight)*latestTrajState.T_WS.r() + interpWeight*T_WS_live.r();
              Eigen::Quaterniond interpQuat = latestTrajState.T_WS.q().slerp(interpWeight, T_WS_live.q());
              okvis::kinematics::Transformation T_interp(interpPos, interpQuat);
              stateMeas.T_WS = T_interp;
            }
          }
        }
        T_delta = T_WD.inverse() * (stateMeas.T_WS * T_SD_);
      }

      std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>> observedPoints;
      std::vector<float> observedSigmas;

      // Uniformly sample depths and sigmas
      for (int x = 0; x < depthWidth; x+=10) {
        for (int y = 0; y < depthHeight; y+=10) {
          Eigen::Vector2f imagePoint_xy(static_cast<float>(x), static_cast<float>(y));
          Eigen::Vector3f cameraPoint;
          depthCamera_->model.backProject(imagePoint_xy, &cameraPoint);

          float pointZ = lowDepth.at<float>(y,x);
          float sigmaZ = submapConfig_.sensorError;
          if (submapConfig_.useUncertainty && !lowSigma.empty()) {
            sigmaZ = lowSigma.at<float>(y,x);
          }

          if (pointZ < submapConfig_.near_plane || pointZ > submapConfig_.far_plane || sigmaZ > 3.0) continue;
          
          cameraPoint = cameraPoint * pointZ;

          Eigen::Vector3f p_M = (T_MD*T_delta).T3x4().cast<float>() * cameraPoint.homogeneous();
          std::optional<float> occ = okvis::interpFieldMeanOccup<se::Safe::On>(*previousSubmap_, p_M);
          std::optional<Eigen::Vector3f> gradf = okvis::gradFieldMeanOccup<se::Safe::On>(*previousSubmap_, p_M);
          const float occ_margin = 2.0f;
          if (occ && gradf) {
            if (occ.value() > -occ_margin && occ.value() < occ_margin && gradf.value().norm() >= 1e-03) {
              Eigen::Vector3f p_S = (T_SD_*T_delta).T3x4().cast<float>() * cameraPoint.homogeneous();
              observedPoints.push_back(p_S);
              observedSigmas.push_back(sigmaZ);
            }
          } 
        }
      }
      // Downample points based on uncertainty
      if (observedPoints.size() > submapConfig_.numSubmapFactors) {
        okvis::downsamplePointsUncertainty(observedPoints, observedSigmas, 
                                    livePoints, liveSigmas,
                                    submapConfig_.numSubmapFactors);
      } 
      else {
        livePoints = observedPoints;
        liveSigmas = observedSigmas;
      }     
    }
  }
}

void ThreadedSlam::saveAlignedPoints(size_t id,
                                     std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>> points,
                                     std::string type) {
  kinematics::Transformation T_WS = estimator_.pose(StateId(id));
  size_t Npoints = points.size();
  pcl::PointCloud<pcl::PointXYZ> cloud;
  cloud.width = Npoints;
  cloud.height = 1;
  cloud.is_dense = false;
  cloud.resize (cloud.width * cloud.height);
  size_t tmpCnt = 0;
  for (auto& point: cloud) {
    Eigen::Vector3d point_S = points[tmpCnt].cast<double>();
    Eigen::Vector3d point_W = (T_WS.T() * point_S.homogeneous()).head<3>();
    point.x = point_W(0);
    point.y = point_W(1);
    point.z = point_W(2);
    tmpCnt ++;
  }
  
  std::string mesh_numbering;
  if (id < 10) {
    mesh_numbering = "00000" + std::to_string(id);
  }
  else if (id < 100) {
    mesh_numbering = "0000" + std::to_string(id);
  }
  else if (id < 1000) {
    mesh_numbering = "000" + std::to_string(id);
  }
  else if (id < 10000) {
    mesh_numbering = "00" + std::to_string(id);
  }
  else if (id < 100000) {
    mesh_numbering = "0" + std::to_string(id);
  }
  else if (id < 1000000) {
    mesh_numbering = std::to_string(id);
  }
  
  std::string saveName = finalTrajectoryCsvFileName_.substr(0, finalTrajectoryCsvFileName_.find("okvis2"))
    + type + '_' + mesh_numbering + ".ply";
  pcl::io::savePLYFileASCII (saveName, cloud);
}

void ThreadedSlam::writeDebugStatisticsCsv(const std::string& csvFilePrefix)
{

  estimator_.writeLidarDebugStatisticsCsv(csvFilePrefix);
 
}

}  // namespace okvis
