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
 * @file DatasetReader.cpp
 * @brief Source file for the DatasetReader class.
 * @author Stefan Leutenegger
 */
 
#include <limits>

#include <boost/filesystem.hpp>
#include <opencv2/core/core.hpp>
#include <opencv2/imgcodecs/imgcodecs.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include <okvis/ViInterface.hpp>
#include <okvis/DatasetReader.hpp>

namespace okvis {

DatasetReader::DatasetReader(
  const std::string& path, size_t numCameras, const std::set<size_t> &syncCameras,
  const Duration & deltaT, const std::optional<GpsParameters>& gpsParameters) :
  numCameras_(numCameras), syncCameras_(syncCameras), deltaT_(deltaT) {
 
  if(gpsParameters) {
    gpsFlag_ = true;
    gpsDataType_ = (*gpsParameters).type;
    OKVIS_ASSERT_TRUE(Exception, gpsDataType_=="cartesian" || gpsDataType_=="geodetic" || gpsDataType_=="geodetic-leica",
                      "Unknown GPS data type specified")
  }
  else {
    gpsFlag_ = false;
  }
  streaming_ = false;
  setDatasetPath(path);
  counter_ = 0;
  t_gps_ = okvis::Time(0.0);
  t_wheel_ = okvis::Time(0.0); // hyunho, 2025-12-29: add wheel timestamp
}

DatasetReader::~DatasetReader() {
  stopStreaming();
}

bool DatasetReader::setDatasetPath(const std::string & path) {
  path_ = path;
  return true;
}

bool DatasetReader::setStartingDelay(const Duration &deltaT)
{
  if(streaming_) {
    LOG(WARNING)<< "starting delay ignored, because streaming already started";
    return false;
  }
  deltaT_ = deltaT;
  return true;
}

bool DatasetReader::isStreaming()
{
  return streaming_;
}

double DatasetReader::completion() const {
  if(streaming_) {
    return double(counter_)/double(numImages_);
  }
  return 0.0;
}

bool DatasetReader::startStreaming() {
  OKVIS_ASSERT_TRUE(Exception, !imagesCallbacks_.empty(), "no add image callback registered")
  // OKVIS_ASSERT_TRUE(Exception, !imuCallbacks_.empty(), "no add IMU callback registered") // hyunho, 2026-02-10: IMU is optional
  if(gpsFlag_)
          OKVIS_ASSERT_TRUE(Exception, geodeticGpsCallback_ || gpsCallback_, "no add GPS callback registered")
  
  // hyunho, 2026-02-10: IMU is optional:
  // - If no IMU callback is registered (e.g. imu_parameters.use=false in config),
  //   we do not open/read imu0/data.csv and run in vision-only mode.
  std::string line;
  if (!imuCallbacks_.empty()) {
    // open the IMU file
    imuFile_.open(path_ + "/imu0/data.csv");
    OKVIS_ASSERT_TRUE(Exception, imuFile_.good(), "no imu file found at " << path_+"/imu0/data.csv");
    int number_of_lines = 0;
    while (std::getline(imuFile_, line))
      ++number_of_lines;
    LOG(INFO)<< "No. IMU measurements: " << number_of_lines-1;
    if (number_of_lines - 1 <= 0) {
      LOG(ERROR)<< "no imu messages present in " << path_+"/imu0/data.csv";
      return -1;
    }
    // set reading position to second line
    imuFile_.clear();
    imuFile_.seekg(0, std::ios::beg);
    std::getline(imuFile_, line);
  } else {
    LOG(INFO) << "No IMU callback registered. Skipping imu0/data.csv (IMU disabled).";
  }

  if(gpsFlag_)
  {
      // open the GPS file
      std::string gline;
      if(gpsDataType_ =="cartesian")
        gpsFile_.open(path_ + "/gps0/data.csv");
      else if(gpsDataType_=="geodetic")
        gpsFile_.open(path_ + "/gps0/data_raw.csv");
      else if(gpsDataType_ == "geodetic-leica")
        gpsFile_.open(path_+"gnss.csv");
      OKVIS_ASSERT_TRUE(Exception, gpsFile_.good(), "no gps file found at " << path_+"/gps0/");
      int gnumber_of_lines = 0;
      while (std::getline(gpsFile_, gline))
        ++gnumber_of_lines;
      LOG(INFO)<< "No. GPS measurements: " << gnumber_of_lines-1;
      if (gnumber_of_lines - 1 <= 0) {
        LOG(ERROR)<< "no gps messages present in " << path_+"/gps0/data.csv";
        return -1;
      }
      // set reading position to second line
      gpsFile_.clear();
      gpsFile_.seekg(0, std::ios::beg);
      std::getline(gpsFile_, gline);

  }

  // hyunho, 2025-12-29: open the wheel encoder file (optional): expects wheel0/data.csv
  wheelFlag_ = false;
  if (wheelCallback_) {
    // 2026-09-15: speed mode reads wheel0/speed.csv (#timestamp[ns],v_left[m/s],v_right[m/s]); counts mode is unchanged.
    const std::string wheelPath = path_ + (wheelSpeedMode_ ? "/wheel0/speed.csv" : "/wheel0/data.csv");
    if(wheelSpeedMode_) {
      wheelSpeedSL_ = 0.0; wheelSpeedSR_ = 0.0; wheelSpeedHavePrev_ = false;
      LOG(INFO) << "wheel input mode: speed (" << wheelPath << ", internal quantum " << wheelSpeedResM_ << " m)";
    }
    wheelFile_.open(wheelPath);
    if (wheelFile_.good()) {
      std::string wline;
      int wnumber_of_lines = 0;
      while (std::getline(wheelFile_, wline)) {
        ++wnumber_of_lines;
      }
      LOG(INFO) << "No. wheel encoder measurements: " << wnumber_of_lines - 1;
      wheelFile_.clear();
      wheelFile_.seekg(0, std::ios::beg);
      // If the first line is a header, skip it. Otherwise keep it as data.
      std::streampos pos = wheelFile_.tellg();
      if (std::getline(wheelFile_, wline)) {
        const bool isHeader = (!wline.empty() && (wline[0] == '#' || wline.find("timestamp") != std::string::npos));
        if (!isHeader) {
          // rewind: treat this as data
          wheelFile_.clear();
          wheelFile_.seekg(pos, std::ios::beg);
        }
      }
      wheelFlag_ = true;
      t_wheel_ = okvis::Time(0.0);
    } else {
      if (wheelFile_.is_open()) {
        wheelFile_.close();
      }
    }
  }

  // now open camera files
  std::vector<okvis::Time> times;
  okvis::Time latest(0);
  for(size_t i=0; i<numCameras_; ++i) {
    std::vector < std::pair<std::string, std::string> > imageNames;
    // first try gray
    int num_camera_images = readCameraImageCsv("cam", i, imageNames);
    if (num_camera_images <= 0) {
      // try also RGB
      num_camera_images = readCameraImageCsv("rgb", i, imageNames);
      OKVIS_ASSERT_TRUE(Exception, num_camera_images>0, "no images found for camera " << i)
      LOG(INFO)<< "No. cam " << i << " RGB images: " << num_camera_images;
    } else {
      LOG(INFO)<< "No. cam " << i << " images: " << num_camera_images;
    }
    if(i==0) {
      numImages_ = num_camera_images;
    }
    allImageNames_[i] = imageNames;

    // now also see if there might be depth images
    std::vector < std::pair<std::string, std::string> > depthImageNames;
    int num_depth_camera_images = readCameraImageCsv("depth", i, depthImageNames);
    if(num_depth_camera_images>0) {
      allDepthImageNames_[i] = depthImageNames;
      LOG(INFO)<< "No. cam " << i << " depth images: " << num_depth_camera_images;
    }
  }

  counter_ = 0;
  streaming_ = true;
  processingThread_ = std::thread(&DatasetReader::processing, this);

  return true;
}

int DatasetReader::readCameraImageCsv(std::string folderString, size_t camIdx,
    std::vector < std::pair<std::string, std::string> >& imageNames) const
{
  const std::string filename = path_ + "/" + folderString + std::to_string(camIdx) + "/data.csv";
  std::ifstream camDataFile(filename);
  std::string line;
  if(!camDataFile.good()) {
    return -1;
  }

  int num_camera_images = 0;
  std::getline(camDataFile, line);
  while (std::getline(camDataFile, line)) {
    ++num_camera_images;
    std::stringstream stream(line);
    std::string s0, s1;
    if (!std::getline(stream, s0, ',')) {
      break;
    }
    if (!std::getline(stream, s1)) {
      break;
    }
    if(s1[0]==' ') {
      s1 = s1.substr(1,s1.size()); // handle stupid extra whitespace in some datasets...!
    }
    if(s1[s1.size()-1]=='\r') {
      s1 = s1.substr(0,s1.size()-1); // handle stupid Windows file endings...!
    }
    imageNames.push_back(
      std::make_pair(s0, path_ + "/" + folderString + std::to_string(camIdx) + "/data/" + s1));
  }
  return num_camera_images;
}

bool DatasetReader::stopStreaming() {
  // Stop the pipeline
  if(processingThread_.joinable()) {
    processingThread_.join();
    streaming_ = false;
  }
  // hyunho, 2025-12-29: close the files
  if(imuFile_.is_open()) {
    imuFile_.close();
  }
  if(gpsFile_.is_open()) {
    gpsFile_.close();
  }
  if(wheelFile_.is_open()) {
    wheelFile_.close();
  }
  return true;
}

/// \brief Helper struct for image iterators.
struct ImageIterators {
  /// \brief Camera iterators.
  std::vector<std::vector<std::pair<std::string, std::string>>::iterator> cam_iterators;
  /// \brief Depth camera iterators.
  std::map<size_t, std::vector<std::pair<std::string, std::string>>::iterator> depthCam_iterators;
  /// \brief Camera iterator ends.
  std::vector<std::vector<std::pair<std::string, std::string>>::iterator> cam_ends;
  /// \brief Depth camera iterator ends.
  std::map<size_t, std::vector<std::pair<std::string, std::string>>::iterator> depthCam_ends;
  const uint64_t tolNSec = 10000000; ///< Sync time tolerance in nano-seconds.

  /// \brief Arg min of the timestamps in current iterators.
  /// @param[out] timestamp The smallest timestamp in current iterators.
  /// @param[out] isDepth If it is a depth camera.
  /// \return The arg min (idx).
  int argMinTime(uint64_t& timestamp, bool& isDepth) {
    timestamp = std::numeric_limits<uint64_t>::max();
    int i_min = -1;
    for(size_t i = 0; i<cam_iterators.size(); ++i) {
      if(cam_iterators.at(i) == cam_ends.at(i)) continue;
      uint64_t timestamp_tmp = std::atol(cam_iterators.at(i)->first.c_str());
      if(timestamp_tmp < timestamp) {
        i_min = i;
        timestamp = timestamp_tmp;
        isDepth = false;
      }
      /// \todo Fixme: reading async depth only frames is broken with the following:
      /*if (depthCam_iterators.count(i)) {
        if (depthCam_iterators.at(i) != depthCam_ends.at(i)) {
          uint64_t timestamp_tmp = std::atol(depthCam_iterators.at(i)->first.c_str());
          if (timestamp_tmp < timestamp) {
            i_min = i;
            timestamp = timestamp_tmp;
            isDepth = true;
          }
        }
      }*/
    }
    return i_min;
  }

  /// \brief Arg min of the timestamps in current iterators.
  /// @param[in] syncGroup Set of camera indices to treat as synced.
  /// @param[out] timestamp The smallest timestamp in current iterators.
  /// @param[out] isDepth If it is a depth camera.
  /// \return The arg min (idx).
  int argMinTime(const std::set<size_t>& syncGroup, uint64_t& timestamp, bool& isDepth) {
    timestamp = std::numeric_limits<uint64_t>::max();
    size_t i_min = *syncGroup.begin();
    for(size_t i = 0; i<cam_iterators.size(); ++i) {
      if(!syncGroup.count(i)) continue;
      if(cam_iterators.at(i) == cam_ends.at(i)) return -1;
      uint64_t timestamp_tmp = std::atol(cam_iterators.at(i)->first.c_str());
      if(timestamp_tmp < timestamp) {
        i_min = i;
        timestamp = timestamp_tmp;
        isDepth = false;
      }
    }
    return i_min;
  }

  /// \brief Check if sync group is indeed synced.
  /// @param[in] syncGroup Set of camera indices to treat as synced.
  /// \return True if synced.
  bool isSynched(const std::set<size_t>& syncGroup) {
    uint64_t timestamp_min;
    bool isDepth_min;
    int i_min = argMinTime(syncGroup, timestamp_min, isDepth_min);
    if(i_min == -1) return false;
    for(size_t i : syncGroup) {
      if(cam_iterators.at(i) == cam_ends.at(i)) return false;
      uint64_t timestamp = std::atol(cam_iterators.at(i)->first.c_str());
      if(timestamp-timestamp_min > tolNSec) {
        return false;
      }
    }
    return true;
  }
};

void  DatasetReader::processing() {
  std::string line;
  okvis::Time start(0.0);
  const size_t numCameras = allImageNames_.size();
  ImageIterators iterators;
  iterators.cam_iterators.resize(numCameras);
  iterators.cam_ends.resize(numCameras);
  for (size_t i = 0; i < numCameras; ++i) {
    iterators.cam_iterators.at(i) = allImageNames_.at(i).begin();
    iterators.cam_ends.at(i) = allImageNames_.at(i).end();
    if(allDepthImageNames_.count(i)){
      iterators.depthCam_iterators[i] = allDepthImageNames_.at(i).begin();
      iterators.depthCam_ends[i] = allDepthImageNames_.at(i).end();
    }
  }

  while (streaming_) {

    // outer sync loop: add whatever has the smallest timestamp, unless sync needed
    int i_min = 0;
    bool needSync = false;
    uint64_t timestamp_min = 0;
    bool isDepthCam = false;
    do {
      i_min = iterators.argMinTime(timestamp_min, isDepthCam);
      if(i_min == -1) {
        streaming_ = false;
        return; // all processed, finished
      }
      if(syncCameras_.count(i_min)) {
        needSync = !iterators.isSynched(syncCameras_);
      }
      if(allDepthImageNames_.count(i_min)) {
        std::set<size_t> depthGroup;
        depthGroup.insert(i_min);
        needSync |= !iterators.isSynched(depthGroup);
      }
      if(needSync) {
        if(isDepthCam) {
          LOG(WARNING)
              << "depth image at t=" << timestamp_min << " without correspondence -- dropping";
          iterators.depthCam_iterators.at(i_min)++;
          if(iterators.depthCam_iterators.at(i_min) == allDepthImageNames_.at(i_min).end()) {
            streaming_ = false;
            return; // finished!
          }
        } else {
          LOG(WARNING)
              << "image at t=" << timestamp_min << " without correspondence -- dropping";
          iterators.cam_iterators.at(i_min)++;
          if(iterators.cam_iterators.at(i_min) == allImageNames_.at(i_min).end()) {
            streaming_ = false;
            return; // finished!
          }
        }
      }
    } while (needSync);

    // add (unless at the end)...
    std::map<size_t, cv::Mat> images;
    std::map<size_t, cv::Mat> depthImages;
    if(syncCameras_.count(i_min)) {
      if(iterators.cam_iterators.at(i_min) == allImageNames_.at(i_min).end()) {
        streaming_ = false;
        return; // finished!
      }
      for(size_t i : syncCameras_) {
        const std::string & filename = iterators.cam_iterators.at(i)->second;
        cv::Mat filtered;
        boost::filesystem::path p(filename);
        std::string directory = p.parent_path().parent_path().filename().string();
        if(directory.size() > 3 && directory.substr(0,3).compare("cam") == 0) {
          filtered = cv::imread(filename, readColorImages_ ? cv::IMREAD_COLOR : cv::IMREAD_GRAYSCALE); // 2026-09-24: colour optional
        } else {
          filtered = cv::imread(filename); // colour
        }
        OKVIS_ASSERT_TRUE(
              Exception, !filtered.empty(),
              "cam " << i << " missing image :" << std::endl << filename)
        LOG_FIRST_N(INFO, 1) << "cam " << i << " image read as " << filtered.channels() << " channel(s) (read_color_images=" << (readColorImages_ ? "true" : "false") << ")";
        images[i] = filtered;
        iterators.cam_iterators.at(i)++; // advance to next
      }
    } else {
      const std::string & filename = iterators.cam_iterators.at(i_min)->second;
      cv::Mat filtered;
      boost::filesystem::path p(filename);
      std::string directory = p.parent_path().parent_path().filename().string();
      if(directory.size() > 3 && directory.substr(0,3).compare("cam") == 0) {
        filtered = cv::imread(filename, readColorImages_ ? cv::IMREAD_COLOR : cv::IMREAD_GRAYSCALE); // 2026-09-24: colour optional
      } else {
        filtered = cv::imread(filename); // colour
      }
      OKVIS_ASSERT_TRUE(
        Exception, !filtered.empty(),
        "cam " << i_min << " missing image :" << std::endl << filename)
      LOG_FIRST_N(INFO, 1) << "cam " << i_min << " image read as " << filtered.channels() << " channel(s) (read_color_images=" << (readColorImages_ ? "true" : "false") << ")";
      images[i_min] = filtered;
      iterators.cam_iterators.at(i_min)++; // advance to next
    }
    if(allDepthImageNames_.count(i_min)) {
      if(iterators.depthCam_iterators.at(i_min) == allDepthImageNames_.at(i_min).end()) {
        streaming_ = false;
        return; // finished!
      }
      const std::string & depthFilename = iterators.depthCam_iterators.at(i_min)->second;
      cv::Mat depthImg = cv::imread(depthFilename, cv::IMREAD_UNCHANGED);
      OKVIS_ASSERT_TRUE(
            Exception, !depthImg.empty(),
            "cam " << i_min << " missing depth image :" << std::endl << depthFilename)

      // convert back
      if(depthImg.type() == CV_32FC1) {
        logImageTransform(depthImg);
      } else {
        depthImg.convertTo(depthImg,  CV_32F, 0.001);
      }

      depthImages[i_min] = depthImg;
      iterators.depthCam_iterators.at(i_min)++; // advance to next


      // next also read synced image, if not already added from sync group above.
      if(!syncCameras_.count(i_min)) {
        const std::string & filename = iterators.cam_iterators.at(i_min)->second;
        cv::Mat filtered;
        if(filename.substr(filename.size()-3,filename.size()).compare("png") == 0) {
          filtered = cv::imread(filename, readColorImages_ ? cv::IMREAD_COLOR : cv::IMREAD_GRAYSCALE); // 2026-09-24: colour optional
        } else {
          filtered = cv::imread(filename); // colour
        }

        OKVIS_ASSERT_TRUE(
            Exception, !filtered.empty(),
            "cam " << i_min << " missing image :" << std::endl << filename)
        images[i_min] = filtered;
        iterators.cam_iterators.at(i_min)++; // advance to next
      }
    }

    // time
    Time t;
    t.fromNSec(timestamp_min);
    if (start == okvis::Time(0.0)) {
      start = t;
    }

    // hyunho, 2026-02-10: get all IMU measurements till then (optional)
    if (!imuCallbacks_.empty()) {
      okvis::Time t_imu = start;
      do {
        if (!std::getline(imuFile_, line)) {
          streaming_ = false;
          return;
        }

        std::stringstream stream(line);
        std::string s;
        std::getline(stream, s, ',');
        uint64_t nanoseconds = std::stol(s.c_str());

        Eigen::Vector3d gyr;
        for (int j = 0; j < 3; ++j) {
          std::getline(stream, s, ',');
          gyr[j] = std::stof(s);
        }

        Eigen::Vector3d acc;
        for (int j = 0; j < 3; ++j) {
          std::getline(stream, s, ',');
          acc[j] = std::stof(s);
        }

        t_imu.fromNSec(nanoseconds);

        // add the IMU measurement for (blocking) processing
        if (t_imu - start + okvis::Duration(1.0) > deltaT_) {
          for (auto &imuCallback : imuCallbacks_) {
            imuCallback(t_imu, acc, gyr);
          }
        }

      } while (t_imu <= t + okvis::Duration(0.021));
    }

      if(gpsFlag_){
          std::string gline;
          while(t_gps_ <= t)/*do*/ {
            if (!std::getline(gpsFile_, gline)) {
              streaming_ = false;
              return;
            }

            std::stringstream gstream(gline);
            std::string gs;

            // Distinguish GPS data type
            if(gpsDataType_ == "cartesian"){

              std::getline(gstream, gs, ',');
              uint64_t gnanoseconds = std::stol(gs.c_str()) - GNSS_LEAP_NANOSECONDS;

              Eigen::Vector3d pos;
              for (int j = 0; j < 3; ++j) {
                std::getline(gstream, gs, ',');
                pos[j] = std::stof(gs);
              }

              Eigen::Vector3d err;
              for (int j = 0; j < 3; ++j) {
                std::getline(gstream, gs, ',');
                err[j] = std::stof(gs);
              }

              t_gps_.fromNSec(gnanoseconds);

              // add the GPS measurement for (blocking) processing
              if (t_gps_ - start + okvis::Duration(1.0) > deltaT_) {
                gpsCallback_(t_gps_, pos, err);
              }

            }
            else if (gpsDataType_ == "geodetic"){

              // 1st entry timestamp
              std::getline(gstream, gs, ',');
              uint64_t gnanoseconds = std::stol(gs.c_str()) - GNSS_LEAP_NANOSECONDS;

              // 2nd entry latitude
              std::getline(gstream, gs, ',');
              double lat = std::stod(gs.c_str());

              // 3rd entry longitude
              std::getline(gstream, gs, ',');
              double lon = std::stod(gs.c_str());

              // 4th entry height / altitude
              std::getline(gstream, gs, ',');
              double alt = std::stod(gs.c_str());

              // 5th horizontal error
              std::getline(gstream, gs, ',');
              double hErr = std::stod(gs.c_str());

              // 6th vertical error
              std::getline(gstream, gs, ',');
              double vErr = std::stod(gs.c_str());

              t_gps_.fromNSec(gnanoseconds);

              // add the GPS measurement for (blocking) processing
              if (t_gps_ - start + okvis::Duration(1.0) > deltaT_) {
                geodeticGpsCallback_(t_gps_, lat, lon, alt, hErr, vErr);
              }
            }
            else if (gpsDataType_ == "geodetic-leica"){

              // 1st entry timestamp
              std::getline(gstream, gs, ',');
              uint64_t gnanoseconds = std::stol(gs.c_str()) - GNSS_LEAP_NANOSECONDS;

              // 2nd entry date
              std::getline(gstream, gs, ',');
              // 3rd entry time
              std::getline(gstream, gs, ',');
              // 4th entry fix
              std::getline(gstream, gs, ',');
              // 5th entry rtk
              std::getline(gstream, gs, ',');
              // 6th entry num_sv
              std::getline(gstream, gs, ',');

              // 7th entry latitude
              std::getline(gstream, gs, ',');
              double lat = std::stod(gs.c_str());

              // 8th entry longitude
              std::getline(gstream, gs, ',');
              double lon = std::stod(gs.c_str());

              // 9th entry height / altitude
              std::getline(gstream, gs, ',');
              double alt = std::stod(gs.c_str());

              // 10th entry hmsl
              std::getline(gstream, gs, ',');

              // 11th horizontal error
              std::getline(gstream, gs, ',');
              double hErr = std::stod(gs.c_str());

              // 12th vertical error
              std::getline(gstream, gs, ',');
              double vErr = std::stod(gs.c_str());

              t_gps_.fromNSec(gnanoseconds);

              // add the GPS measurement for (blocking) processing
              if (t_gps_ - start + okvis::Duration(1.0) > deltaT_) {
                geodeticGpsCallback_(t_gps_, lat, lon, alt, hErr, vErr);
              }
            }

          } /*while (t_gps <= t);*/
      }

      // hyunho, 2025-12-29: read wheel encoder data (optional)
      if(wheelFlag_){
        std::string wline;
        // hyunho, 2026-01-19: Read a bit ahead to allow interpolation at exact frame timestamps (similar to IMU overlap).
        while(t_wheel_ <= t + okvis::Duration(0.021)) {
          if (!std::getline(wheelFile_, wline)) {
            // end of wheel file
            wheelFlag_ = false;
            break;
          }
          if(wline.empty() || wline[0] == '#') {
            continue;
          }
          std::stringstream wstream(wline);
          std::string ws;
          std::getline(wstream, ws, ',');
          if(ws.empty()) {
            continue;
          }
          uint64_t wnanoseconds = std::stoull(ws.c_str());
          std::getline(wstream, ws, ',');
          if(ws.empty()) {
            continue;
          }
          int64_t left = 0;
          int64_t right = 0;
          if(wheelSpeedMode_) {
            // 2026-09-15 speed mode: v_left, v_right [m/s] -> causal integration into internal counts.
            const double vL = std::stod(ws.c_str());
            std::getline(wstream, ws, ',');
            if(ws.empty()) {
              continue;
            }
            const double vR = std::stod(ws.c_str());
            okvis::Time tw; tw.fromNSec(wnanoseconds);
            if(wheelSpeedHavePrev_) {
              const double dt = (tw - wheelSpeedTPrev_).toSec();
              if(dt > 0.0) {
                wheelSpeedSL_ += vL * dt;
                wheelSpeedSR_ += vR * dt;
              }
            }
            wheelSpeedTPrev_ = tw;
            wheelSpeedHavePrev_ = true;
            left = int64_t(std::llround(wheelSpeedSL_ / wheelSpeedResM_));
            right = int64_t(std::llround(wheelSpeedSR_ / wheelSpeedResM_));
          } else {
            left = std::stoll(ws.c_str());
            std::getline(wstream, ws, ',');
            if(ws.empty()) {
              continue;
            }
            right = std::stoll(ws.c_str());
          }
          t_wheel_.fromNSec(wnanoseconds);
          if (t_wheel_ - start + okvis::Duration(1.0) > deltaT_) {
            wheelCallback_(t_wheel_, left, right);
          }
        }
      }

    // finally we are ready to call the callback
    for (auto& imagesCallback : imagesCallbacks_) {
      imagesCallback(t, images, depthImages);
    }
    if(images.count(0) && !images.at(0).empty()) {
      ++counter_; // reference for counter is always image 0.
    }
  }

  return;
}

}
