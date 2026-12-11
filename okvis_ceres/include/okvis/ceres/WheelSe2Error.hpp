// hyunho, 2026-01-19: add wheel encoder error term

/**
 * OKVIS2-X - Open Keyframe-based Visual-Inertial SLAM Configurable with Dense
 * Depth or LiDAR, and GNSS
 *
 * SPDX-License-Identifier: BSD-3-Clause, see LICENESE file for details
 */
/**
 * @file WheelSe2Error.hpp
 * @brief SE(2) wheel odometry between-factor on IMU poses, using 3D->2D projection in body frame.
 *
 * The residual compares:
 * - measured planar relative motion in {B_i}: (dx, dy, dyaw)
 * - predicted planar relative motion from estimated 3D poses via:
 *     T_WB = T_WS * T_SB
 *     T_BiBj = T_WB_i^{-1} * T_WB_j
 *     project to SE2: (x, y, yaw)
 *
 * This matches the "3D state, 2D measurement" handling commonly used in wheel-aided inertial nav.
 */

#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <ceres/autodiff_cost_function.h>
#include <ceres/jet.h>  // for ceres::{sin,cos,atan2} with Jet types

namespace okvis {
namespace ceres {

struct WheelSe2ErrorFunctor {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  WheelSe2ErrorFunctor(const Eigen::Vector3d& meas_dxyyaw,
                       const Eigen::Matrix3d& information,
                       const Eigen::Vector3d& r_SB,
                       const Eigen::Quaterniond& q_SB)
      : meas_(meas_dxyyaw),
        sqrt_info_(information.llt().matrixL().transpose()),
        r_SB_(r_SB),
        q_SB_(q_SB.normalized()) {}

  template <typename T>
  bool operator()(const T* const pose_i, const T* const pose_j, T* residuals) const {
    // Pose parameter layout is consistent with OKVIS: [rx, ry, rz, qx, qy, qz, qw]
    Eigen::Matrix<T,3,1> r_WSi(pose_i[0], pose_i[1], pose_i[2]);
    Eigen::Quaternion<T> q_WSi(pose_i[6], pose_i[3], pose_i[4], pose_i[5]);
    q_WSi.normalize();

    Eigen::Matrix<T,3,1> r_WSj(pose_j[0], pose_j[1], pose_j[2]);
    Eigen::Quaternion<T> q_WSj(pose_j[6], pose_j[3], pose_j[4], pose_j[5]);
    q_WSj.normalize();

    // constant T_SB
    const Eigen::Matrix<T,3,1> r_SB = r_SB_.cast<T>();
    const Eigen::Quaternion<T> q_SB(T(q_SB_.w()), T(q_SB_.x()), T(q_SB_.y()), T(q_SB_.z()));

    const Eigen::Matrix<T,3,3> C_WSi = q_WSi.toRotationMatrix();
    const Eigen::Matrix<T,3,3> C_WSj = q_WSj.toRotationMatrix();
    const Eigen::Matrix<T,3,3> C_SB = q_SB.toRotationMatrix();

    // compose T_WB = T_WS * T_SB
    const Eigen::Matrix<T,3,1> r_WBi = r_WSi + C_WSi * r_SB;
    const Eigen::Matrix<T,3,1> r_WBj = r_WSj + C_WSj * r_SB;
    const Eigen::Matrix<T,3,3> C_WBi = C_WSi * C_SB;
    const Eigen::Matrix<T,3,3> C_WBj = C_WSj * C_SB;

    // relative in body i: T_BiBj = T_WBi^{-1} * T_WBj
    const Eigen::Matrix<T,3,3> C_BiW = C_WBi.transpose();
    const Eigen::Matrix<T,3,3> C_BiBj = C_BiW * C_WBj;
    const Eigen::Matrix<T,3,1> r_BiBj = C_BiW * (r_WBj - r_WBi);

    // project to SE2 in Bi
    const T dx_pred = r_BiBj.x();
    const T dy_pred = r_BiBj.y();
    const T dyaw_pred = ::ceres::atan2(C_BiBj(1,0), C_BiBj(0,0));

    const T dx_meas = T(meas_(0));
    const T dy_meas = T(meas_(1));
    const T dyaw_meas = T(meas_(2));

    // yaw error wrapped to (-pi, pi]
    const T dyaw_err = ::ceres::atan2(::ceres::sin(dyaw_meas - dyaw_pred),
                                      ::ceres::cos(dyaw_meas - dyaw_pred));

    Eigen::Matrix<T,3,1> err;
    err << (dx_meas - dx_pred),
           (dy_meas - dy_pred),
           dyaw_err;

    const Eigen::Matrix<T,3,3> sqrt_info = sqrt_info_.cast<T>();
    Eigen::Map<Eigen::Matrix<T,3,1>> res(residuals);
    res = sqrt_info * err;
    return true;
  }

  static ::ceres::CostFunction* Create(const Eigen::Vector3d& meas_dxyyaw,
                                       const Eigen::Matrix3d& information,
                                       const Eigen::Vector3d& r_SB,
                                       const Eigen::Quaterniond& q_SB) {
    return new ::ceres::AutoDiffCostFunction<WheelSe2ErrorFunctor, 3, 7, 7>(
        new WheelSe2ErrorFunctor(meas_dxyyaw, information, r_SB, q_SB));
  }

 private:
  Eigen::Vector3d meas_;
  Eigen::Matrix3d sqrt_info_;
  Eigen::Vector3d r_SB_;
  Eigen::Quaterniond q_SB_;
};

}  // namespace ceres
}  // namespace okvis



