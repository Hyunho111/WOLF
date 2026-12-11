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
 * @file ThreadedSlam.hpp
 * @brief Header file for the ThreadedSlam3 class.
 * @author Stefan Leutenegger
 * @author Andreas Forster
 */

#ifndef INCLUDE_OKVIS_THREADEDSLAM3_HPP_
#define INCLUDE_OKVIS_THREADEDSLAM3_HPP_

#include <thread>
#include <atomic>
#include <algorithm>
#include <array>
#include <map>
#include <deque>
#include <fstream>
#include <mutex>
#include <set>
#include <limits>

#include <opencv2/core/core.hpp>

#include <okvis/cameras/NCameraSystem.hpp>
#include <okvis/Measurements.hpp>
#include <okvis/Frontend.hpp>
#include <okvis/MultiFrame.hpp>
#include <okvis/Parameters.hpp>
#include <okvis/assert_macros.hpp>

#include <okvis/ViVisualizer.hpp>
#include <okvis/timing/Timer.hpp>
#include <okvis/threadsafe/ThreadsafeQueue.hpp>
#include <okvis/ViSlamBackend.hpp>
#include <okvis/ViInterface.hpp>
#include <okvis/Metric3dNormalWorker.hpp>

#include <se/supereight.hpp>
#include <okvis/config_mapping.hpp>
#include <okvis/mapTypedefs.hpp>
#include <okvis/SubmappingInterface.hpp>
#include <Eigen/StdVector>
#include <unordered_map>
#include <unordered_set>

/// \brief okvis Main namespace of this package.
namespace okvis {

struct Metric3dRequestMeta {
  double roi_x0_ratio = 0.0;
  double roi_y0_ratio = 0.0;
  double roi_x1_ratio = 1.0;
  double roi_y1_ratio = 1.0;
  int seed_extra = 0;
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  std::array<double, 3> p0_C{{0.0, 0.0, 0.0}};
  std::array<double, 3> t_C{{1.0, 0.0, 0.0}};
  // Image-valid region on the letterboxed model canvas (padding excluded).
  // Lever B fit only; the legacy head patch keeps full-ROI behavior.
  int valid_x0 = 0;
  int valid_y0 = 0;
  int valid_x1 = 1 << 30;
  int valid_y1 = 1 << 30;
  // Height-prior gate anchors: vehicle-up in camera frame (R_BC^T)
  // and camera mount height, used by the height gate.
  std::array<double, 3> n_exp_C{{0.0, 0.0, 0.0}};
  double h_cam = 0.0;
};

/**
 *  \brief
 *  This class manages the complete data flow in and out of the algorithm, as well as
 *  between the processing threads.
 *
 *  To ensure fast return from user callbacks, new data are collected in thread save
 *  input queues and are processed in data consumer threads, one for each data source.
 *  The algorithm tasks are running in individual threads with thread save queue for
 *  message passing.
 *  For sending back data to the user, publisher threads are created for each output
 *  which ensure that the algorithm is not being blocked by slow users.
 *
 *  All the queues can be limited to size 1 to back propagate processing congestions
 *  to the user callback.
 */
class ThreadedSlam : public ViInterface {
 public:

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  OKVIS_DEFINE_EXCEPTION(Exception, std::runtime_error)

  /**
   * \brief Constructor.
   * \param parameters Parameters and settings.
   * @param dBowDir The directory to the DBoW vocabulary.
   */
  ThreadedSlam(okvis::ViParameters& parameters, std::string dBowDir, se::SubMapConfig submapConfig = se::SubMapConfig());

  /// \brief Destructor. This calls Shutdown() for all threadsafe queues and joins all threads.
  virtual ~ThreadedSlam() override;

  /// \name Add measurements to the algorithm
  /// \{
  /**
   * \brief             Add a set of new image.
   * \param stamp       The image timestamp.
   * \warning           This is the original timestamp -- this function will compensate the
   *                    image delay as timestamp_camera_correct = stamp - image_delay!
   * \param images      The images. Can be gray (8UC1) or RGB (8UC3).
   * \param depthImages The depth images as float32, in [m]
   * \return            Returns true normally. False, if previous one not processed yet.
   */
  virtual bool addImages(const okvis::Time & stamp,
                         const std::map<size_t, cv::Mat> & images,
                         const std::map<size_t, cv::Mat> & depthImages
                         = std::map<size_t, cv::Mat>()) override final;

  /**
   * \brief          Add an IMU measurement.
   * \param stamp    The measurement timestamp.
   * \param alpha    The acceleration measured at this time.
   * \param omega    The angular velocity measured at this time.
   * \return Returns true normally. False if the previous one has not been processed yet.
   */
  virtual bool addImuMeasurement(const okvis::Time & stamp,
                                 const Eigen::Vector3d & alpha,
                                 const Eigen::Vector3d & omega) override final;

  /**
   * \brief          Add a LiDAR measurement.
   * \param stamp    The measurement timestamp.
   * \param rayMeasurement The ray measurement (cartesian coordinates).
   * \return Returns true normally. False if the previous one has not been processed yet.
   */
  virtual bool addLidarMeasurement(const okvis::Time & stamp,
                                   const Eigen::Vector3d & rayMeasurement) override final;

  /**
   * @brief Adds a depth image image to the measurement Queue
   * @param[in] stamp The timestamp
   * @param[in] depthImage The depth image
   * @param[in] sigmaImage The 1-sigma image
   * 
   * @return True if successful
  */
  bool addDepthMeasurement(const okvis::Time &stamp,
                           const cv::Mat &depthImage,
                           const std::optional<cv::Mat> &sigmaImage = std::nullopt) override final;

  /**
   * \brief          Add a GPS measurement.
   * \param stamp    The measurement timestamp.
   * \param posGps   The position measured at this time.
   * \param errGps   Standard deviation (error) of measurement.
   * \return Returns true normally. False if the previous one has not been processed yet.
   */
  virtual bool addGpsMeasurement(const okvis::Time & stamp,
                                 const Eigen::Vector3d & posGps,
                                 const Eigen::Vector3d & errGps);

  /**
   * \brief          Add a GPS measurement with geodetic coordinates.
   * \param stamp    The measurement timestamp.
   * \param lat      Latitude Measurement.
   * \param lon      Longitude Measurement.
   * \param height   Height Measurement.
   * \param hAcc     Horizontal Measurement accuracy.
   * \param vAcc     Vertical Measurement Accuracy.
   * \return Returns true normally. False if the previous one has not been processed yet.
   */
  virtual bool addGeodeticGpsMeasurement(const okvis::Time & stamp,
                                         double lat, double lon, double height,
                                         double hAcc, double vAcc);

  /** hyunho, 2025-12-29: add wheel encoder measurement
   * \brief Add a wheel encoder measurement (absolute counts).
   * \param stamp The measurement timestamp.
   * \param left_count Absolute left encoder count.
   * \param right_count Absolute right encoder count.
   */
  bool addWheelEncoderMeasurement(const okvis::Time& stamp,
                                  const int64_t& left_count,
                                  const int64_t& right_count);

    /**
   * \brief             Add alignment constraint
   * @param submap_A_ptr  pointer to map {A}
   * @param submap_B_ptr  pointer to map {B}
   * @param frame_A_id  ID of frame {A}
   * @param frame_B_id  ID of frame {B}
   * @param pointCloud  Point Cloud in {B} that adds constraints w.r.t. {B}
   * @param sensorError 1-sigma of incoming measurements
   * @return Returns true normally.
   */
    bool addSubmapAlignmentConstraints(const SupereightMapType* submap_A_ptr,
                                       const SupereightMapType* submap_B_ptr,
                                       const uint64_t& frame_A_id, const uint64_t& frame_B_id,
                                       std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>>& pointCloud,
                                       std::vector<float> sensorError);

  /// \}
  /// \name Setters
  /// \{
  /**
   * \brief Set the blocking variable that indicates whether the addMeasurement() functions
   *        should return immediately (blocking=false), or only when the processing is complete.
   */
  virtual void setBlocking(bool blocking) override final;

  /// \brief Runs main processing iteration, call in your main loop.
  bool processFrame();

  /// \brief Trigger display (needed because OSX won't allow threaded display).
  void display(std::map<std::string, cv::Mat> & images) override final;

  /// \brief Set the final trajectory CSV file.
  /// \param finalTrajectoryCsvFileName File name.
  /// \param rpg Use RPG format?
  void setFinalTrajectoryCsvFile(const std::string & finalTrajectoryCsvFileName, bool rpg = false) {
    finalTrajectoryCsvFileName_ = finalTrajectoryCsvFileName;
    rpg_ = rpg;
  }

  /// \brief Set the map CSV file.
  /// \param mapCsvFileName File name.
  void setMapCsvFile(const std::string & mapCsvFileName) {
    mapCsvFileName_ = mapCsvFileName;
  }
  
  /// \brief Stops all threading.
  void stopThreading();

  /// \brief Writes the final trajectory CSV file.
  void writeFinalTrajectoryCsv();

  /// \brief  Writes final trajectory in the global reference frame to a csv File
  /// \param csvFileName name of the output file
  void writeGlobalTrajectoryCsv(const std::string& csvFileName);

  /// \brief Write some debug information to csv file
  /// \param csvFilePrefix File Prefix vor csv files
  void writeDebugStatisticsCsv(const std::string& csvFilePrefix);

  /// \brief Performs a final Bundle Adjustment.
  void doFinalBa();

  /// \brief Save the map to CSV.
  bool saveMap();

  /// \brief Export SE2 maps.
  bool exportSe2Map();
  /// \brief Create SE2 maps at very end with bundle-adjusted best-possible trajectory.
  bool createFinalSe2Map();

  /// \}
  /// \brief Write Value of GPS residuals to a file
  /// \param gpsResCsvFileName Name of the file
  void dumpGpsResiduals(const std::string & gpsResCsvFileName);

  /// \brief Check if a new estimator keyframe is needed based on LiDAR overlap
  /// \return True if not enough LiDAR points can be tracked in the current submap
  bool needsNewLidarKeyframe();

  /// \brief Callback to publish Submap alignment Points
  typedef std::function<void(const okvis::Time&, const okvis::kinematics::Transformation&,
                              const std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>>&, bool)> AlignmentPublishCallback;

  /// \brief Set Submap Alignment Points Publishing Callback
  void setAlignmentPublishCallback(const AlignmentPublishCallback& alignPublishCallback){
      alignmentPublishCallback_ = alignPublishCallback;
  }
 /// \}

private:
  /// \brief Start all threads.
  void startThreads();
  /// \brief Initialises settings and calls startThreads().
  void init();

  void initMetric3dLookAheadPlaneOffsets();
  void closeMetric3dLookAheadPlaneOffsets();
  void maybeApplyMetric3dLookAheadPlaneOffsets(StateId poseId, double poseArcLength);
  void attachMetric3dDisplayNormal(State& state);
  /// Add/query the fixed wheel-path frame as one global arc-length field.
  void recordPathFrameAtArcLength(
      double s_arc_m, double yaw_rad, double curvature_1pm);
  bool lookupPathFrameAtArcLength(
      double s_arc_m, double& yaw_rad, double& curvature_1pm) const;

  /// \brief Wait (blocking) for next synchronised multiframe.
  bool getNextFrame(MultiFramePtr &multiFrame);

  /// \brief Performs the optimisation, publishing&visualisation preps, and marginalisation.
  void optimisePublishMarginalise(MultiFramePtr multiFrame, const Eigen::Vector3d& gyroReading);

  /// \brief Performs visualisation in the background.
  void visualisationLoop();

  /// \brief Performs publishing in the background.
  void publishingLoop();

  /// \brief Process depth measurement deque to obtain proper input for frame-to-map factors
  void computeLiveDepthMeasurements(const kinematics::Transformation& T_WS_live, const okvis::Time& curTime,
                                    std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>>& observedPoints, std::vector<float>& observedSigmas);

  std::atomic_bool blocking_; ///< Blocking or non-blocking operation mode?

  /// @name Measurement input queues
  /// @{

  /// Camera measurement input queues. For each camera in the configuration one.
  threadsafe::Queue<std::vector<okvis::CameraMeasurement> > cameraMeasurementsReceived_;

  /// IMU measurement input queue.
  threadsafe::Queue<okvis::ImuMeasurement, Eigen::aligned_allocator<okvis::ImuMeasurement>>
      imuMeasurementsReceived_;

  /// Lidar measurement input queue.
  threadsafe::Queue<okvis::LidarMeasurement , Eigen::aligned_allocator<okvis::LidarMeasurement>>
      lidarMeasurementsReceived_;

  /// Depth-sigma measurement input queue.
  threadsafe::Queue<okvis::CameraMeasurement, Eigen::aligned_allocator<okvis::CameraMeasurement>>
      depthMeasurementsReceived_;

  /// hyunho, 2025-12-29: Wheel encoder measurement input queue.
  threadsafe::Queue<okvis::WheelEncoderMeasurement, Eigen::aligned_allocator<okvis::WheelEncoderMeasurement>>
      wheelMeasurementsReceived_;

  /// Input Queue of Submap alignment measurements
  struct AlignmentTerm{
      EIGEN_MAKE_ALIGNED_OPERATOR_NEW
      const SupereightMapType* submap_A_ptr; ///< Reference Submap
      const SupereightMapType* submap_B_ptr; ///< Recently finished submap
      uint64_t frame_A_id; ///< ID of keyframe A (submap to be referred to (previous submap))
      uint64_t frame_B_id; ///< ID of keyframe B  (current new submap)
      std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>> pointCloud_B; ///< Point cloud with points in keyframe B that are aligned to submap in frame A
      std::vector<float> sensorError; ///< Uncertainty value for the LiDAR / Depth Sensor [in meters]

      AlignmentTerm()
      {};

      AlignmentTerm(const SupereightMapType* submap_A_ptr,
                    const SupereightMapType* submap_B_ptr,
                    const uint64_t& frame_A_id, const uint64_t& frame_B_id,
                    std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>>& pointCloud_B,
                    std::vector<float> sensorError)
              :  submap_A_ptr(submap_A_ptr), submap_B_ptr(submap_B_ptr),
              frame_A_id(frame_A_id), frame_B_id(frame_B_id), pointCloud_B(pointCloud_B), sensorError(sensorError)
      {
      };
  };
  threadsafe::Queue<AlignmentTerm, Eigen::aligned_allocator<AlignmentTerm>>
      submapAlignmentFactorsReceived_;

  /// GPS measurement input queue
  threadsafe::Queue<okvis::GpsMeasurement> gpsMeasurementsReceived_;

  /// The queue containing the matching data
  threadsafe::Queue<ViVisualizer::VisualizationData::Ptr> visualisationData_;

  /// The queue containing the actual overhead display images
  threadsafe::Queue<cv::Mat> overheadImages_;

  /// The queue containing the actual matching display images
  threadsafe::Queue<std::vector<cv::Mat>> visualisationImages_;

  ViVisualizer visualizer_; ///< The matching visualiser.

  /// @}

  /// @name Consumer threads
  /// @{

  std::thread visualisationThread_; ///< Thread running visualisation.
  std::thread publishingThread_; ///< Thread running publishing.

  /// @}
  /// @name Algorithm threads
  /// @{

  std::thread optimisationThread_; ///< Thread running optimisation.
  std::thread fullGraphOptimisationThread_; ///< Thread running loopclosure full graph optimisation.

  /// @}

  // publishing:
  /// \brief Realtime publishing data struct.
  struct PublicationData {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    State state; ///< The current state.
    TrackingState trackingState; ///< The tracking state.
    std::shared_ptr<AlignedMap<StateId, State>> updatedStates; ///< Updated states (may be empty).
    std::shared_ptr<MapPointVector> landmarksPublish; ///< The landmarks.
  };
  threadsafe::Queue<PublicationData> lastOptimisedQueue_; ///< Queue of last optimised results.
  threadsafe::Queue<PublicationData> publicationQueue_; ///< Publication queue.
  std::set<StateId> affectedStates_; ///< Affected states (changed pose graph edges) since pub.

  // realtime publishing:
  std::atomic_bool hasStarted_; ///< Has it started yet?

  // processing loop variables:
  bool firstFrame_ = true; ///< Is it the first frame?
  ImuMeasurementDeque imuMeasurementDeque_;  ///< Stored IMU measurements to be used next.
  GpsMeasurementDeque gpsMeasurementDeque_;  ///< Stored GPS Measurements to be used next.
  LidarMeasurementDeque lidarMeasurementDeque_;  ///< Stored lidar Measurements to be used next.
  DepthMeasurementDeque depthMeasurementDeque_; ///< Stored depth Measurements to be used next.
  WheelEncoderMeasurementDeque wheelMeasurementDeque_; ///< hyunho, 2025-12-29: Stored wheel encoder measurements to be used next.

  // hyunho, 2026-07-27: wheel-merge root fix. The append-outlier gate must diff each
  // incoming sample against the last RECEIVED sample (advanced on accept AND reject), not
  // against the last accepted deque-back. Otherwise a transient single-encoder freeze pins
  // the reference and cascades into a multi-second append-reject lockout (see
  // docs/wheel_merge_regression_diag.md §17).
  okvis::WheelEncoderMeasurement lastReceivedWheelSample_; ///< last received wheel sample (delta reference).
  bool hasLastReceivedWheelSample_ = false;
  // B-instrumentation (measurement only, not repair): observe reject streaks / freeze deficit.
  bool wheelRejectStreakActive_ = false;
  okvis::Time wheelRejectStreakStartTs_;
  size_t wheelRejectStreakCount_ = 0;
  static constexpr size_t kWheelRejectWarnThresh = 12; ///< ~1 nominal freeze (>100ms @100Hz) -> WARN.
  // hyunho, 2026-07-28 (Commit4 v3): append-layer one-sided-freeze SYNTHESIS state.
  // On a one-sided freeze (one encoder frozen, other advancing; detected at the same point and
  // by the same gate criterion as the reject path), the frozen wheel's count delta is synthesized
  // from the healthy wheel and the sample is APPENDED (not dropped). Because the raw counter never
  // catches up (permanent count loss), the synthesized surplus is carried as a persistent offset
  // applied to all subsequent raw samples, keeping the corrected count stream consistent.
  int64_t wheelSynthOffsetLeft_ = 0;   ///< persistent correction added to raw left counts.
  int64_t wheelSynthOffsetRight_ = 0;  ///< persistent correction added to raw right counts.
  std::set<uint64_t> recoveredWheelStampsNs_; ///< stamps (ns) of synthesized samples (marker for covariance inflation downstream).
  size_t wheelFreezeSynthSampleCount_ = 0;   ///< total synthesized samples.
  size_t wheelFreezeSynthEpisodeCount_ = 0;  ///< contiguous synthesis episodes (== per-sequence freeze count, gate a).
  bool wheelSynthEpisodeActive_ = false;
  okvis::Time wheelSynthEpisodeStart_;
  size_t wheelSynthEpisodeSamples_ = 0;
  double wheelSynthEpisodeDs_ = 0.0;
  char wheelSynthEpisodeSide_ = '?';
  size_t wheelBothAbnormalRejectCount_ = 0;  ///< unsynthesizable (both-side abnormal) rejects -> WARN.
  double lastGoodWheelDeltaL_ = 0.0;  ///< last ACCEPTED per-sample left delta (typical reference).
  double lastGoodWheelDeltaR_ = 0.0;  ///< last ACCEPTED per-sample right delta (typical reference).
  bool hasLastGoodWheelDelta_ = false;
  /// hyunho, 2026-07-27: ingest one received wheel sample with reference-tracking + instrumentation.
  bool ingestWheelMeasurement(const okvis::WheelParameters& wp,
                              const okvis::WheelEncoderMeasurement& measurement);

  /// hyunho, 2025-12-29: Wheel anchor struct
  struct WheelAnchor {
    StateId id;
    okvis::Time stamp;
    // hyunho, 2026-01-19: Add wheel encoder measurements
    double left = 0.0;
    double right = 0.0;
    bool valid = false;
    double path_yaw_rad = 0.0; ///< Fixed wheel-dead-reckoned path yaw at this anchor.
    bool path_yaw_valid = false;
  };
  WheelAnchor wheelAnchor_;
  bool hasCurrentWheelEncoderNoiseStd_ = false;
  double currentWheelEncoderNoiseStd_ = 0.0;
  TrackingState::WheelEncoderNoiseSource currentWheelEncoderNoiseSource_ =
      TrackingState::WheelEncoderNoiseSource::None;

  /// Interpolated wheel counts per state id for ground-normal arc-length tracking.
  struct WheelCountsAtState {
    okvis::Time stamp;
    double left = 0.0;
    double right = 0.0;
    bool valid = false;
  };
  std::unordered_map<uint64_t, WheelCountsAtState> wheelCountsByStateId_;

  /// Ground normal (look-ahead) Metric3D worker + bookkeeping.
  std::unique_ptr<okvis::Metric3dNormalWorker> metric3dNormalWorker_;
  std::unordered_set<uint64_t> metric3dRequestedStates_; ///< poseId.value() set
  std::mutex metric3dImageCacheMutex_; ///< Protects metric3dBgrImageByStampNs_.
  std::map<uint64_t, cv::Mat> metric3dBgrImageByStampNs_; ///< Cache BGR images by corrected stamp [ns].
  std::unordered_map<uint64_t, uint64_t> metric3dEnqueueSteadyNsByPoseId_; ///< poseId -> enqueue steady timestamp [ns].
  std::unordered_map<uint64_t, Metric3dRequestMeta> metric3dRequestByPoseId_; ///< poseId -> request metadata for C++ patch computation.
  uint64_t metric3dEnqueueCount_ = 0;
  uint64_t metric3dPopCount_ = 0;
  uint64_t metric3dOkCount_ = 0;
  uint64_t metric3dFailCount_ = 0;
  uint64_t metric3dAcceptedCount_ = 0;
  uint64_t metric3dDropNoArcCount_ = 0;
  uint64_t metric3dDropNoCameraCount_ = 0;
  uint64_t metric3dDropLookAheadCount_ = 0;
  uint64_t metric3dNormalMeasAddedCount_ = 0; ///< factor-count audit
  uint64_t metric3dContactAddedCount_ = 0;    ///< factor-count audit
  uint64_t metric3dDropBusyCount_ = 0;
  uint64_t metric3dDropStaleLatencyCount_ = 0;
  // Lever B: depth plane-fit observation counters.
  uint64_t leverbFitOk_ = 0;
  uint64_t leverbFitRejResid_ = 0;
  uint64_t leverbFitRejMinPx_ = 0;
  uint64_t leverbObsDropped_ = 0;
  double metric3dWorkerTotalMsSum_ = 0.0;
  double metric3dWorkerTotalMsMax_ = 0.0;
  uint64_t metric3dE2eLatencyCount_ = 0;
  double metric3dE2eLatencyMsSum_ = 0.0;
  double metric3dE2eLatencyMsMax_ = 0.0;

  std::unordered_map<uint64_t, double> arcLengthByStateId_; // s(stateId)
  std::vector<StateId> keyframeIdsByArc_; // in insertion order (monotonic s)
  std::unordered_map<uint64_t, double> pathYawByStateId_; ///< Fixed wheel path yaw psi_F(s_k).
  std::unordered_map<uint64_t, double> pathCurvatureByStateId_; ///< Latest signed wheel curvature at state k.
  struct PathFrameArcSample {
    double yaw_rad = 0.0;
    double curvature_1pm = 0.0;
  };
  mutable std::mutex pathFrameArcMutex_; ///< Protects the shared path-frame field.
  std::map<double, PathFrameArcSample> pathFrameByArc_; ///< Shared psi_F(s), kappa_F(s) provider.
  StateId lastArcLengthStateId_{0};
  double lastArcLength_ = 0.0;
  double observedLookAheadMaxDeltaS_ = 0.0; ///< Decayed max of accepted look-ahead distance.
  std::unordered_map<int, std::array<double,3>> groundNormalCtrlCache_; ///< Last optimised control points snapshot.
  struct GroundNormalDisplaySample {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d n_meas_C = Eigen::Vector3d::Zero();
    Eigen::Vector3d n_meas_W = Eigen::Vector3d::Zero();
    bool has_meas_W = false;
    double s_target = std::numeric_limits<double>::quiet_NaN();
  };
  std::mutex metric3dDisplayNormalMutex_;
  std::unordered_map<uint64_t, GroundNormalDisplaySample> metric3dDisplayNormalByStateId_;

  struct Metric3dLookAheadPlaneAnchor {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    StateId sourcePoseId{0};
    double sourceS = 0.0;
    double targetS = 0.0;
    Eigen::Vector3d n_C = Eigen::Vector3d(0.0, -1.0, 0.0);
    double d_C = 0.0;
    std::string offsetMode = "raw";
    double dRawC = 0.0;
    double dCalibratedC = 0.0;
    Eigen::Vector3d n_W = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d planePoint_W = Eigen::Vector3d::Zero();
    double sigmaM = 0.0;

  };
  std::deque<Metric3dLookAheadPlaneAnchor,
             Eigen::aligned_allocator<Metric3dLookAheadPlaneAnchor>>
      metric3dLookAheadPlaneAnchors_;
  std::map<StateId, uint64_t> metric3dLookAheadPlaneSourceReleaseAfterPoseId_; ///< Keep matched sources through one target optimisation.
  uint64_t metric3dLookAheadPlaneStoredCount_ = 0;
  uint64_t metric3dLookAheadPlaneAppliedCount_ = 0;
  uint64_t metric3dLookAheadPlaneDroppedCount_ = 0;

  // CP window marginalization throttling (event-based): only run when keep-range changes.
  int lastGroundNormalMinKeep_ = -1;
  int lastGroundNormalMaxKeep_ = -1;

  /// \brief Stored IMU measurements by frame.
  AlignedMap<StateId, ImuMeasurementDeque> imuMeasurementsByFrame_;

  /// @name Algorithm objects.
  /// @{

  okvis::ViSlamBackend estimator_;    ///< The backend estimator.
  okvis::Frontend frontend_;      ///< The frontend.
  okvis::Trajectory trajectory_;
  std::ofstream trajectory_debug_output_;
  std::ofstream base_frame_debug_output_;
  /// @}

  okvis::ViParameters parameters_; ///< The parameters and settings.

  std::string finalTrajectoryCsvFileName_; ///< File name of final trajectory log.
  bool rpg_ = false; ///< Use the RPG format for logs rather than EuRoC.
  std::string mapCsvFileName_; ///< The map file name.
  
  ::ceres::Solver::Summary posegraphOptimisationSummary_; ///< Posegraph optimisation summary.

  State lastOptimisedState_; ///< Store at least pose/id/timestamp here to avoid race on estimator_.
  State preLastOptimisedState_; ///< Store at previous to last state here to avoid race.

  std::atomic_bool shutdown_; ///< Has shutdown been called?

  se::SubMapConfig submapConfig_; ///< Submapping Config (e.g. alignment settings, kf thresholds,...)
  okvis::kinematics::Transformation T_SD_; /// < Transformation {S} IMU <-> {D} Depth source (Lidar or Camera)
  okvis::kinematics::Transformation T_rect_; ///< T_{D}{D_rectification}
  bool useAlignmentFactors_;
  const SupereightMapType* previousSubmap_ = nullptr; ///< Always have a reference to the most recent completed submap
  uint64_t previousSubmapId_ = -1;
  size_t previouslyObservedLidarPoints_ = 0;
  size_t noOverlapCounter_ = 0;
  std::set<StateId> lidarKeyframes_;

  AlignmentPublishCallback alignmentPublishCallback_;

  int sensorMeasurementDownsamplingCounter_ = 0;
  std::shared_ptr<se::PinholeCamera> depthCamera_;

  void saveAlignedPoints(size_t id,
    std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>> points,
    std::string type);
};

}  // namespace okvis

#endif /* INCLUDE_OKVIS_THREADEDSLAM3_HPP_ */
