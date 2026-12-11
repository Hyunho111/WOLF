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
 * @file Parameters.hpp
 * @brief This file contains struct definitions that encapsulate parameters and settings.
 * @author Stefan Leutenegger
 * @author Andreas Forster
 */

#ifndef INCLUDE_OKVIS_PARAMETERS_HPP_
#define INCLUDE_OKVIS_PARAMETERS_HPP_

#include <set>
#include <string>
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Woverloaded-virtual"
#include <opencv2/core.hpp>
#pragma GCC diagnostic pop
#include <Eigen/Dense>
#include <okvis/Time.hpp>
#include <okvis/cameras/NCameraSystem.hpp>
#include <okvis/kinematics/Transformation.hpp>
#include <optional>
#include <okvis/WolfRuntimeConstants.hpp>

/// \brief okvis Main namespace of this package.
namespace okvis {

/// @brief Struct that contains all the camera calibration information.
struct CameraCalibration {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  okvis::kinematics::Transformation T_SC;   ///< Transformation from camera to sensor (IMU) frame.
  Eigen::Vector2i imageDimension;           ///< Image dimension. [pixels]
  Eigen::VectorXd distortionCoefficients;   ///< Distortion Coefficients.
  Eigen::Vector2d focalLength;              ///< Focal length.
  Eigen::Vector2d principalPoint;           ///< Principal point.
  std::string cameraModel;                  ///< camera model. ('pinhole' 'eucm')
  Eigen::Vector2d eucmParameters;           ///< alpha, beta eucm parameters

  /// \brief Distortion type. ('radialtangential' 'radialtangential8' 'equdistant')
  std::string distortionType;

  cameras::NCameraSystem::CameraType cameraType; ///< Some additional info about the camera.
};

/*!
 * \brief Camera parameters.
 *
 * A simple struct to specify properties of a Camera.
 *
 */
struct CameraParameters{
  double timestamp_tolerance; ///< Stereo frame out-of-sync tolerance. [s]
  std::set<size_t> sync_cameras; ///< The cameras that will be synchronised.
  std::vector<size_t> stereo_indices; ///< camera indices for the left and right camera for the stereo network

  /// \brief Image timestamp error. [s] timestamp_camera_correct = timestamp_camera - image_delay.
  double image_delay;

  /// \brief 2026-09-24: read cam*/ images as 3-channel BGR in the dataset reader (default false = grayscale).
  /// Tracking still uses BGR2GRAY of the same image; the depth/normal worker receives the colour image.
  bool read_color_images = false;

  /**
   * @brief Some parameters to set the online calibrator.
   */
  struct OnlineCalibrationParameters {
    bool do_extrinsics; ///< Do we online-calibrate extrinsics?
    bool do_extrinsics_final_ba; ///< Do we calibrate extrinsics in final BA?
    double sigma_r; ///< T_SCi position prior stdev [m]
    double sigma_alpha; ///< T_SCi orientation prior stdev [rad]
    double sigma_r_final_ba; ///< T_SCi position prior stdev in final BA [m]
    double sigma_alpha_final_ba; ///< T_SCi orientation prior stdev in final BA [rad]
  };

  OnlineCalibrationParameters online_calibration; ///< Online calibration parameters.
};

/*!
 * \brief IMU parameters.
 *
 * A simple struct to specify properties of an IMU.
 *
 */
struct ImuParameters{
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  bool use; ///< Use the IMU at all?

  okvis::kinematics::Transformation T_BS; ///< Transform from Body frame to IMU (sensor frame S).
  double a_max;  ///< Accelerometer saturation. [m/s^2]
  double g_max;  ///< Gyroscope saturation. [rad/s]
  double sigma_g_c;  ///< Gyroscope noise density.
  double sigma_bg;  ///< Initial gyroscope bias.
  double sigma_a_c;  ///< Accelerometer noise density.
  double sigma_ba;  ///< Initial accelerometer bias
  double sigma_gw_c; ///< Gyroscope drift noise density.
  double sigma_aw_c; ///< Accelerometer drift noise density.
  Eigen::Vector3d g0;  ///< Mean of the prior gyro bias.
  Eigen::Vector3d a0;  ///< Mean of the prior accelerometer bias.
  double g;  ///< Earth acceleration.
  Eigen::Vector3d s_a; ///< Scale factor for accelerometer measurements
};

/**
 * @brief Parameters for detection etc.
 */
struct FrontendParameters {
  double detection_threshold; ///< Detection threshold. By default the uniformity radius in pixels.
  double absolute_threshold; ///< Absolute Harris corner threshold (noise floor).
  double matching_threshold; ///< BRISK descriptor matching threshold.
  int octaves; ///< Number of octaves for detection. 0 means single-scale at highest resolution.
  int max_num_keypoints; ///< Restrict to a maximum of this many keypoints per img (strongest ones).
  double keyframe_overlap; ///< Minimum field-of-view overlap.
  bool use_cnn; ///< Use the CNN (if available) to filter out dynamic content / sky.
  bool parallelise_detection; ///< Run parallel detect & describe.
  int num_matching_threads; ///< Parallelise matching with this number of threads.
};

/**
 * @brief Parameters regarding the estimator.
 */
struct EstimatorParameters {
  int num_keyframes; ///< Number of keyframes in optimisation window.
  int num_loop_closure_frames; ///< Number of loop closure frames in optimisation window.
  int num_imu_frames; ///< Number of frames linked by most recent nonlinear IMU error terms.
  bool do_loop_closures; ///< Whether to do VI-SLAM or VIO.
  bool do_final_ba; ///< Whether to run a final full BA.
  bool enforce_realtime; ///< Whether to limit the time budget for optimisation.
  int realtime_min_iterations; ///< Minimum number of iterations always performed.
  int realtime_max_iterations; ///< Never do more than these, even if not converged.
  double realtime_time_limit; ///< Time budget for realtime optimisation. [s]
  int realtime_num_threads; ///< Number of threads for the realtime optimisation.
  int full_graph_iterations; ///< Don't do more than these for the full (background) optimisation.
  int full_graph_num_threads; ///< Number of threads for the full (background) optimisation.
  double p_dbow; ///< Match threshold for dBoW -- unfortunately this varies with setups.
  double drift_percentage_heuristic; ///< % allowed drift in loop closures rel. to dist. travelled.
};

/**
 * @brief Some options for how and what to output.
 */
struct OutputParameters {
    bool display_topview; ///< Displays top view (Non-causal part might be slow).
    bool display_matches; ///< Displays debug video and matches. May be slow.
    bool display_overhead; ///< Debug overhead image. Is slow.
    bool enable_submapping; //< Whether or not is submapping enabled
};
/**
  * @brief Struct to specify parameters of GPS sensor
  */
struct GpsParameters {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    std::string type; ///< Format of GPS data: "cartesian" | "geodetic" | "geodetic-leica":
    Eigen::Vector3d r_SA; ///< Translation IMU sensor to GPS antenna; known from calibration
    double yawErrorThreshold; /// < Threshold on maximum estimated yaw error [degree] for initialization
    bool robustGpsInit; /// < Flag if robust initialization is needed (low-grade GPS sensor)

    /// Default Constructor (no GPS)
    GpsParameters() : type("none"), r_SA(Eigen::Vector3d(0., 0., 0.)),
                      yawErrorThreshold(0.), robustGpsInit(false)
                      {}
};

/// @brief  Struct to specify the parameters of a LiDAR sensor
struct LidarParameters {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    okvis::kinematics::Transformation T_SL;   ///< Transformation from LiDAR to sensor (IMU) frame.
    float elevation_resolution_angle; ///< Resolution angle for the elevation of the LiDAR sensor
    float azimuth_resolution_angle; ///< Resolution angle for the azimuth of the LiDAR sensor
};

/** hyunho, 2025-12-29: add wheel parameters
 * @brief Parameters for wheel encoder / wheel odometry constraints.
 *
 * The wheel measurements are assumed to describe planar motion of the vehicle/body frame {B}.
 * They will be converted internally to constraints on the IMU frame {S} using imu_parameters.T_BS.
 */
struct WheelParameters {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  bool use = true; ///< Enable wheel constraints.
  int encoder_resolution = 4096; ///< counts per revolution
  double left_wheel_diameter = 0.623479; ///< [m]
  double right_wheel_diameter = 0.622806; ///< [m]
  double wheel_base = 1.52439; ///< [m]
  std::string wheel_input_mode = "counts"; ///< "counts" (default) | "speed"
  double wheel_speed_noise_std_mps = 0.05; ///< [m/s] per-sample wheel speed noise, speed mode only
  double wheel_speed_internal_resolution_m = 1e-6; ///< [m] internal distance quantum (1 count) in speed mode
  double wheel_speed_nominal_dt_s = 0.01; ///< [s] nominal sample interval used to map speed noise to a per-sample distance noise
  double encoderDeltaCountStd = 0.001;
  std::string wheel_factor_model = "normal_lift";
  double planar_xy_std_m = 0.05; ///< [m] x/y model floor added to composed SE(2) covariance.
  double planar_yaw_std_rad = 0.5; ///< [rad] yaw model floor added to composed SE(2) covariance.
  double flat_z_std_m = 0.005; ///< [m] flat_se3 per-interval z floor (scaled by sqrt(N_eff)).
  double flat_roll_std_deg = 3.0; ///< [deg] flat_se3 per-interval roll floor (scaled by sqrt(N_eff)).
  double flat_pitch_std_deg = 3.0; ///< [deg] flat_se3 per-interval pitch floor (scaled by sqrt(N_eff)).
  std::string planar_robust_function = "Cauchy"; ///< "None" | "Cauchy" for planar wheel factors.
  double rose_sigma_rad_s = 0.2;   ///< [rad/s] per-wheel encoder rate noise.
  double rose_sigma_wx = 0.02;     ///< [rad/s] roll-rate mean-zero prior (Sigma_a).
  double rose_sigma_wy = 0.02;     ///< [rad/s] pitch-rate mean-zero prior (Sigma_a).
  double rose_sigma_vy = 0.18;     ///< [m/s] lateral-velocity mean-zero prior (Sigma_l).
  double rose_sigma_vz = 0.05;     ///< [m/s] vertical-velocity mean-zero prior (Sigma_l).
  std::string rose_robust_function = "None"; ///< original ROSE wheel factor is not robustified.
};

/** Ground normal (look-ahead) parameters
 * @brief Parameters for using predicted ground normals (e.g., Metric3D) as constraints.
 *
 * The design assumes a monocular normal prediction per image (in camera frame).
 * The normal is treated as "look-ahead": measured at a forward ground patch, then matched
 * to a future keyframe based on wheel-integrated arc length.
 */
struct GroundNormalParameters {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  bool use = false; ///< Enable ground normal constraints.
  double vehicle_wheelbase_m = 2.78; ///< [m] front-axle center to rear-axle center distance (wheelbase).
  double vehicle_rear_axle_x_m = 0.0; ///< [m] rear axle center x in body/vehicle frame.
  double vehicle_contact_z_m = 0.0; ///< [m] wheel contact z in body/vehicle frame.
  std::string python_executable = "python3"; ///< Python executable in the Metric3D environment.
  std::string worker_script = ""; ///< Path to tools/metric3d_ground_normal_worker.py
  std::string metric3d_root = ""; ///< If non-empty, worker will chdir here before imports (Metric3D repo root).
  std::string metric3d_cfg_file = "mono/configs/HourglassDecoder/vit.raft5.small.py";
  std::string metric3d_ckpt_file = "weight/metric_depth_vit_small_800k.pth";
  std::string metric3d_trt_engine_file = ""; ///< TensorRT engine path used when backend=trt/auto.
  int metric3d_input_h = 616;
  int metric3d_input_w = 1064;
  std::string tmp_dir = "/tmp/okvis_metric3d"; ///< Temp directory for passing keyframe images to worker.
  double knot_ds_m = 0.5; ///< [m] Uniform knot spacing in arc length for normal profile.
  double path_slope_c_prior_sigma = 1.0e-6;
  double path_slope_magnitude_prior_sigma = 0.20;
  double path_slope_smoothness_sigma_u_dd = 0.005;
  double cam_height_override_m = 0.0; ///< If >0, use this camera height [m]; otherwise use z of T_BC.
  double match_s_epsilon_m = 0.5;
};

// Runtime constants are separate from user-configurable hardware/model settings.

/// @brief Struct to combine all parameters and settings.
struct ViParameters {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  okvis::cameras::NCameraSystem nCameraSystem;  ///< Camera extrinsics and intrinsics.
  CameraParameters camera; ///< Camera parameters.
  ImuParameters imu; ///< Imu parameters.
  std::optional<GpsParameters> gps; ///< Gps parameters.
  std::optional<LidarParameters> lidar; ///< LiDAR parameters
  std::optional<WheelParameters> wheel; ///< hyunho, 2025-12-29: Wheel encoder parameters (optional)
  std::optional<GroundNormalParameters> ground_normal; ///< Ground normal constraints (optional)
  FrontendParameters frontend; ///< Frontend parameters.
  EstimatorParameters estimator; ///< Estimator parameters.
  OutputParameters output; ///< Output parameters.
  CameraCalibration rgb;  ///< RGB parameters.
};

} // namespace okvis

#endif // INCLUDE_OKVIS_PARAMETERS_HPP_
