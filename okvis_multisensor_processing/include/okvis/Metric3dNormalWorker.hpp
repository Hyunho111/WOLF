/**
 * OKVIS2-wheel - Metric3D ground normal integration (external worker)
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <Eigen/Core>

#include <okvis/FrameTypedefs.hpp>
#include <okvis/Parameters.hpp>
#include <okvis/Measurements.hpp>
#include <okvis/threadsafe/ThreadsafeQueue.hpp>

namespace okvis {

/// @brief Runs a persistent Python worker for Metric3D ground-normal inference.
class Metric3dNormalWorker {
 public:
  OKVIS_DEFINE_EXCEPTION(Exception, std::runtime_error)
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  struct Request {
    StateId poseId;           ///< Keyframe state id the measurement belongs to.
    uint64_t stamp_ns = 0;    ///< Timestamp [ns] (for debugging / matching).
    std::string imagePath;    ///< Path to image file (cam0) to run Metric3D on.
    double roi_x0_ratio = 0.2;
    double roi_y0_ratio = 0.7;
    double roi_x1_ratio = 1.0;
    double roi_y1_ratio = 1.0;
    // Pinhole intrinsics corresponding to Metric3D input image coordinates.
    // q = K^{-1}[u,v,1]^T is used for z-depth -> ray-depth conversion.
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
  };

  struct Result {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    StateId poseId;
    uint64_t stamp_ns = 0;
    bool ok = false;
    Eigen::Vector3d n_C = Eigen::Vector3d(0.0, 0.0, 1.0); ///< Unit-ish normal in camera frame {C}.
    double mean_conf = 0.0;
    int pixel_count = 0;
    double total_ms = 0.0;
    std::string raw_map_path; ///< Worker-dumped raw map file (normal/depth/depth_conf) for C++-side patch computation.
  };

  explicit Metric3dNormalWorker(const GroundNormalParameters& params);
  ~Metric3dNormalWorker();

  Metric3dNormalWorker(const Metric3dNormalWorker&) = delete;
  Metric3dNormalWorker& operator=(const Metric3dNormalWorker&) = delete;

  /// @brief Start the worker process and internal thread.
  bool start();

  /// @brief Stop and cleanup.
  void stop();

  /// @brief Enqueue an inference request (non-blocking).
  void enqueue(const Request& req);

  /// @brief Pop one available result (non-blocking). Returns true if a result was popped.
  bool tryPopResult(Result& out);

  /// @brief Number of requests waiting to be processed.
  size_t pendingRequestCount() const;

  /// @brief Number of results waiting to be consumed.
  size_t pendingResultCount() const;

  /// @brief Returns whether worker is enabled (params.use).
  bool enabled() const { return params_.use; }

 private:
  struct Proc;
  std::unique_ptr<Proc> proc_;

  void loop();

  GroundNormalParameters params_;
  std::atomic_bool running_{false};
  std::thread thread_;

  threadsafe::Queue<Request> requests_;
  threadsafe::Queue<Result, Eigen::aligned_allocator<Result>> results_;
};

}  // namespace okvis
