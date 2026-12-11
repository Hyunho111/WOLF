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
 * @file DatasetReader.hpp
 * @brief Header file for the DatasetReader class.
 * @author Stefan Leutenegger
 */

#ifndef INCLUDE_OKVIS_DATASETREADER_HPP_
#define INCLUDE_OKVIS_DATASETREADER_HPP_

#include <fstream>
#include <atomic>
#include <thread>

#include <glog/logging.h>

#include <okvis/assert_macros.hpp>
#include <okvis/Parameters.hpp>
#include <okvis/FrameTypedefs.hpp>
#include <okvis/Measurements.hpp>
#include <okvis/ViSensorBase.hpp>

/// \brief okvis Main namespace of this package.
namespace okvis {

/// @brief Reader class acting like a VI sensor.
/// @warning Make sure to use this in combination with synchronous
/// processing, as there is no throttling of the reading process.
class DatasetReader : public DatasetReaderBase {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  OKVIS_DEFINE_EXCEPTION(Exception, std::runtime_error)

  /// @brief Disallow default construction.
  DatasetReader() = delete;

  /// @brief Construct pointing to dataset.
  /// @param path The absolute or relative path to the dataset.
  /// @param numCameras The total number of cameras.
  /// @param syncCameras Camera group to force synchronisation.
  /// @param deltaT Duration [s] to skip in the beginning.
  DatasetReader(const std::string& path, size_t numCameras, const std::set<size_t> & syncCameras,
                const Duration & deltaT = Duration(0.0), const std::optional<GpsParameters>& gpsParameters = std::nullopt);

  /// @brief Destructor: stops streaming.
  virtual ~DatasetReader();

  /// @brief (Re-)setting the dataset path.
  /// @param path The absolute or relative path to the dataset.
  /// @return True, if the dateset folder structure could be created.
  virtual bool setDatasetPath(const std::string & path) final;

  /// @brief Setting skip duration in the beginning.
  /// deltaT Duration [s] to skip in the beginning.
  virtual bool setStartingDelay(const okvis::Duration & deltaT) final;

  /// @brief Starts reading the dataset.
  /// @return True, if successful
  virtual bool startStreaming() final;

  /// @brief Stops reading the dataset.
  /// @return True, if successful
  virtual bool stopStreaming() final;

  /// @brief Check if currently reading the dataset.
  /// @return True, if reading.
  virtual bool isStreaming() final;

  /// @brief Get the completion fraction read already.
  /// @return Fraction read already.
  virtual double completion() const final;

private:

  /// @brief Read the camera csv file, that maps image filenames to timestamps.
  int readCameraImageCsv(std::string folderString, size_t camIdx,
                         std::vector < std::pair<std::string, std::string> >& imageNames) const;

  /// @brief Main processing loop.
  void processing();
  std::thread processingThread_; ///< Thread running processing loop.

  std::string path_; ///< Dataset path.

  std::atomic_bool streaming_; ///< Are we streaming?
  std::atomic_int counter_; ///< Number of images read yet.
  size_t numImages_ = 0; ///< Number of images to read.

  std::ifstream imuFile_; ///< Imu csv file.
  std::ifstream wheelFile_; ///< hyunho, 2025-12-29: Wheel encoder csv file (optional).
  std::atomic_bool wheelFlag_ = false; ///< hyunho, 2025-12-29: Flag specifying if wheel data is available / used.

  /// @brief The times and names of all images (gray & rgb) by camera.
  std::map <size_t, std::vector < std::pair<std::string, std::string> > > allImageNames_;

  /// @brief The times and names of all depth images.
  std::map <size_t, std::vector < std::pair<std::string, std::string> > > allDepthImageNames_;

  size_t numCameras_ = 0; ///< Total number of cameras.
  std::set<size_t> syncCameras_; ///< Camera group to force synchronisation.

  Duration deltaT_ = okvis::Duration(0.0); ///< Skip duration [s].

  // gps stuff...
  std::atomic_bool gpsFlag_; ///< Flag specifying if gps data is available / used.
  std::string gpsDataType_; ///< GPS data type: "cartesian" | "geodetic" | "geodetic-leica"
  okvis::Time t_gps_; ///< Timestamp of the last gps signal received
  std::ifstream gpsFile_; ///< Gps csv file.

  // hyunho, 2025-12-29: wheel stuff...
  okvis::Time t_wheel_; ///< hyunho, 2025-12-29: Timestamp of the last wheel signal received

  // 2026-09-15: optional speed input mode (wheel0/speed.csv). Each wheel speed is integrated causally into an
  // internal count (quantum wheelSpeedResM_) so that the wheel callback and everything downstream are unchanged.
  bool wheelSpeedMode_ = false; ///< true: read wheel0/speed.csv (v_left, v_right [m/s]) instead of wheel0/data.csv
  double wheelSpeedResM_ = 1e-6; ///< [m] internal count quantum in speed mode
  double wheelSpeedSL_ = 0.0; ///< [m] integrated left distance (speed mode)
  double wheelSpeedSR_ = 0.0; ///< [m] integrated right distance (speed mode)
  bool wheelSpeedHavePrev_ = false; ///< first speed sample seen?
  okvis::Time wheelSpeedTPrev_; ///< timestamp of the previous speed sample

 public:
  /// \brief 2026-09-15: select the wheel input mode before startStreaming(). Default: counts (wheel0/data.csv).
  void setWheelInputMode(const std::string& mode, double internalResolutionM) {
    wheelSpeedMode_ = (mode == "speed");
    wheelSpeedResM_ = internalResolutionM;
  }

  /// \brief 2026-09-24: read cam*/ images as 3-channel BGR (IMREAD_COLOR) instead of forcing grayscale.
  void setReadColorImages(bool on) { readColorImages_ = on; }

 private:
  bool readColorImages_ = false; ///< 2026-09-24: true -> cam images delivered as BGR (tracking converts to gray downstream).

};

}

#endif // INCLUDE_OKVIS_DATASETREADER_HPP_
