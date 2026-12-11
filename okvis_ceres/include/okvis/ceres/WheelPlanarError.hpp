// hyunho, 2026-07-16: planar wheel baselines (planar_se2 / flat_se3)

/**
 * OKVIS2-X - Open Keyframe-based Visual-Inertial SLAM Configurable with Dense
 * Depth or LiDAR, and GNSS
 *
 * SPDX-License-Identifier: BSD-3-Clause, see LICENESE file for details
 */
/**
 * @file WheelPlanarError.hpp
 * @brief Planar wheel-odometry baseline factors and the shared SE(2)
 *        increment-composition kernel.
 *
 * Two baseline models are provided for the planar-vs-normal-lift comparison:
 *
 * - planar_se2: 3D residual on (dx, dy, dyaw) only. z/roll/pitch are not
 *   constrained by the wheel factor (see WheelSe2Error.hpp for the functor).
 * - flat_se3: 6D residual with a flat-ground prediction
 *   dp = [dx, dy, 0], dR = Rz(dyaw). It additionally constrains the z, roll,
 *   and pitch increments to zero within configured model floors.
 *
 * Both factors consume the same wheel increments
 * (WheelManifoldPreintBsplineFunctor::Inc) as the normal-lift factor. The
 * composition kernel here is the single source of truth for turning stored
 * increments into a relative SE(2) measurement + covariance, both at factor
 * creation and at marginalization-time link merging.
 */

#pragma once

#include <cmath>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <ceres/autodiff_cost_function.h>

#include <okvis/ceres/GroundNormalError.hpp>

namespace okvis {
namespace ceres {
namespace wheel_planar {

// -------------------------
// SE(2) Lie utilities (same math as the ThreadedSlam integration kernel).
// -------------------------
inline Eigen::Matrix2d so2R(double theta) {
  const double c = std::cos(theta);
  const double s = std::sin(theta);
  Eigen::Matrix2d R;
  R << c, -s,
       s,  c;
  return R;
}

inline Eigen::Matrix2d so2J() {
  Eigen::Matrix2d J;
  J << 0.0, -1.0,
       1.0,  0.0;
  return J;
}

// V(theta) such that Exp([rho, theta]) translation t = V(theta) * rho
inline Eigen::Matrix2d se2V(double theta) {
  const double eps = 1e-9;
  const Eigen::Matrix2d I = Eigen::Matrix2d::Identity();
  const Eigen::Matrix2d J = so2J();
  if(std::abs(theta) < eps) {
    return I + 0.5*theta*J + (theta*theta/6.0)*(J*J);
  }
  const double A = std::sin(theta)/theta;
  const double B = (1.0-std::cos(theta))/theta;
  return A*I + B*J;
}

inline Eigen::Matrix3d se2Adjoint(const Eigen::Vector2d& t, double theta) {
  const Eigen::Matrix2d R = so2R(theta);
  const Eigen::Vector2d Jt = so2J() * t;
  Eigen::Matrix3d Ad = Eigen::Matrix3d::Identity();
  Ad.block<2,2>(0,0) = R;
  Ad.block<2,1>(0,2) = Jt;
  return Ad;
}

inline Eigen::Matrix3d se2AdjointInv(const Eigen::Vector2d& t, double theta) {
  const Eigen::Matrix2d R = so2R(theta);
  const Eigen::Vector2d t_inv = -R.transpose() * t;
  return se2Adjoint(t_inv, -theta);
}

inline Eigen::Matrix3d se2_ad(const Eigen::Vector3d& xi) {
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

inline Eigen::Matrix3d se2RightJacobianSeries(const Eigen::Vector3d& xi) {
  const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d ad = se2_ad(xi);
  const Eigen::Matrix3d ad2 = ad * ad;
  const Eigen::Matrix3d ad4 = ad2 * ad2;
  return I + 0.5*ad + (1.0/12.0)*ad2 - (1.0/720.0)*ad4;
}

/// \brief Compose stored wheel increments into one relative SE(2) measurement
///        (dx, dy, dyaw) in the start body frame plus its right-perturbation
///        covariance. Mirrors integrateWheelSe2MinsStyle()'s per-segment
///        composition so that a factor rebuilt from merged increment lists is
///        consistent with the two factors it replaces.
inline bool composeWheelPlanarSe2FromIncs(
    const std::vector<WheelManifoldPreintBsplineFunctor::Inc>& incs,
    Eigen::Vector3d& meas_dxyyaw_out,
    Eigen::Matrix3d& cov_out) {
  if(incs.empty()) {
    return false;
  }
  double x = 0.0, y = 0.0, yaw = 0.0;
  Eigen::Matrix3d P = Eigen::Matrix3d::Zero();
  for(const auto& inc : incs) {
    if(!std::isfinite(inc.ds) || !std::isfinite(inc.dyaw)) {
      return false;
    }
    const Eigen::Vector2d rho(inc.ds, 0.0);
    const Eigen::Vector2d t_body = se2V(inc.dyaw) * rho;
    const Eigen::Vector2d t_world = so2R(yaw) * t_body;
    x += t_world.x();
    y += t_world.y();
    yaw += inc.dyaw;

    Eigen::Matrix3d Sigma_xi = Eigen::Matrix3d::Zero();
    Sigma_xi(0,0) = std::max(inc.var_ds, 1e-12);
    Sigma_xi(2,2) = std::max(inc.var_dyaw, 1e-12);
    Sigma_xi(0,2) = inc.cov_ds_dyaw;
    Sigma_xi(2,0) = inc.cov_ds_dyaw;

    const Eigen::Vector3d xi(inc.ds, 0.0, inc.dyaw);
    const Eigen::Matrix3d Jr = se2RightJacobianSeries(xi);
    const Eigen::Matrix3d Jr_inv = Jr.inverse();
    const Eigen::Matrix3d Sigma_u = Jr_inv * Sigma_xi * Jr_inv.transpose();

    const Eigen::Matrix3d Ad_inv = se2AdjointInv(t_body, inc.dyaw);
    P = Ad_inv * P * Ad_inv.transpose() + Sigma_u;
  }
  while(yaw > M_PI) yaw -= 2.0*M_PI;
  while(yaw <= -M_PI) yaw += 2.0*M_PI;
  meas_dxyyaw_out = Eigen::Vector3d(x, y, yaw);
  cov_out = P;
  return true;
}

}  // namespace wheel_planar

/// \brief Flat-ground SE(3) wheel between-factor on IMU poses.
///
/// Prediction from the planar wheel measurement (dx, dy, dyaw) in {B_i}:
///   dp_flat = [dx, dy, 0], dR_flat = Rz(dyaw).
/// Residual (6D, ordered [tx, ty, tz, rot_x(roll), rot_y(pitch), rot_z(yaw)]):
///   r = sqrt_info * [ R_Bi^T(p_Bj - p_Bi) - dp_flat ;
///                     2*vec(q_flat^{-1} * q_BiBj) ]
/// This is the strict "flat road is sufficient" baseline: it constrains the
/// z/roll/pitch increments to zero within the given information.
struct WheelFlatSe3ErrorFunctor {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  WheelFlatSe3ErrorFunctor(const Eigen::Vector3d& meas_dxyyaw,
                           const Eigen::Matrix<double,6,6>& information,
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

    // compose T_WB = T_WS * T_SB (quaternion-only, AutoDiff friendly)
    const Eigen::Quaternion<T> q_WBi = q_WSi * q_SB;
    const Eigen::Quaternion<T> q_WBj = q_WSj * q_SB;
    const Eigen::Matrix<T,3,1> r_WBi = r_WSi + q_WSi * r_SB;
    const Eigen::Matrix<T,3,1> r_WBj = r_WSj + q_WSj * r_SB;

    // relative in body i
    const Eigen::Quaternion<T> q_BiBj = q_WBi.conjugate() * q_WBj;
    const Eigen::Matrix<T,3,1> r_BiBj = q_WBi.conjugate() * (r_WBj - r_WBi);

    // flat prediction from the measurement
    const T half_dyaw = T(0.5 * meas_(2));
    const Eigen::Quaternion<T> q_flat(
        cos(half_dyaw), T(0.0), T(0.0), sin(half_dyaw));
    Eigen::Matrix<T,3,1> dp_flat;
    dp_flat << T(meas_(0)), T(meas_(1)), T(0.0);

    // translation error
    const Eigen::Matrix<T,3,1> t_err = r_BiBj - dp_flat;

    // rotation error: 2*vec(q_flat^{-1} * q_BiBj), hemisphere-normalized to be
    // invariant to the antipodal quaternion representation (OKVIS finite-angle
    // minus convention).
    Eigen::Quaternion<T> q_err = q_flat.conjugate() * q_BiBj;
    const T sign = q_err.w() < T(0.0) ? T(-1.0) : T(1.0);
    Eigen::Matrix<T,3,1> rot_err;
    rot_err << T(2.0) * sign * q_err.x(),
               T(2.0) * sign * q_err.y(),
               T(2.0) * sign * q_err.z();

    Eigen::Matrix<T,6,1> err;
    err.template head<3>() = t_err;
    err.template tail<3>() = rot_err;

    const Eigen::Matrix<T,6,6> sqrt_info = sqrt_info_.cast<T>();
    Eigen::Map<Eigen::Matrix<T,6,1>> res(residuals);
    res = sqrt_info * err;
    return true;
  }

  static ::ceres::CostFunction* Create(const Eigen::Vector3d& meas_dxyyaw,
                                       const Eigen::Matrix<double,6,6>& information,
                                       const Eigen::Vector3d& r_SB,
                                       const Eigen::Quaterniond& q_SB) {
    return new ::ceres::AutoDiffCostFunction<WheelFlatSe3ErrorFunctor, 6, 7, 7>(
        new WheelFlatSe3ErrorFunctor(meas_dxyyaw, information, r_SB, q_SB));
  }

 private:
  Eigen::Vector3d meas_;
  Eigen::Matrix<double,6,6> sqrt_info_;
  Eigen::Vector3d r_SB_;
  Eigen::Quaterniond q_SB_;
};

}  // namespace ceres
}  // namespace okvis
