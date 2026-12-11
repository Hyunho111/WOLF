// hyunho, 2026-07-17: ROSE wheel preintegration port (Potokar et al., RA-L 2024)

/**
 * OKVIS2-X - Open Keyframe-based Visual-Inertial SLAM Configurable with Dense
 * Depth or LiDAR, and GNSS
 *
 * SPDX-License-Identifier: BSD-3-Clause AND MIT
 * Existing OKVIS2-X/adaptation terms: see LICENSE.
 * ROSE-derived portions: Copyright (c) 2024 Robot Perception Lab, MIT.
 * See licenses/ROSE_LICENSE and THIRD_PARTY.md for the full upstream notice
 * and verified source reference. Both notices are retained.
 */
/**
 * @file WheelRoseError.hpp
 * @brief ROSE wheel preintegration factors, ported from
 *        github.com/rpl-cmu/rose (GTSAM) to OKVIS2/ceres.
 *
 * Faithful port of PreintegratedWheelRose::integrateMeasurements():
 *   theta <- theta + Jr(theta)^-1 * E * T * [wl, wr] * dt   (SE(3) log space)
 *   Sigma <- A Sigma A' + B (Sigma_c / dt) B',  B = Jr^-1 dt,
 *   A = I + d/dtheta [Jr(theta)^-1 E T wlwr dt]  (numerical, central, h=1e-5)
 * with GTSAM twist convention [omega; v] and GTSAM Pose3::ExpmapDerivative
 * (right Jacobian, Q evaluated at negated arguments — verified to machine
 * precision against gtsam 4.2).
 *
 * Residuals (GTSAM localCoordinates convention, right):
 *   rose_minus: r6 = sqrtInfo * Log( Exp(theta_N)^-1 * (T_WBi^-1 T_WBj) )
 * The mean-zero roll/pitch-rate and lateral/vertical-velocity priors live in
 * the process covariance Sigma_c (the "probabilistic planarity" of ROSE).
 */

#pragma once

#include <cmath>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <ceres/autodiff_cost_function.h>

namespace okvis {
namespace ceres {
namespace rose {

// ------------------------- templated SO(3)/SE(3) utilities -----------------

template <typename T>
inline Eigen::Matrix<T,3,3> skew3(const Eigen::Matrix<T,3,1>& v) {
  Eigen::Matrix<T,3,3> S;
  S << T(0), -v.z(), v.y(),
       v.z(), T(0), -v.x(),
      -v.y(), v.x(), T(0);
  return S;
}

/// SE(3) Expmap, GTSAM twist convention xi = [omega; v].
template <typename T>
inline void se3Expmap(const Eigen::Matrix<T,6,1>& xi,
                      Eigen::Matrix<T,3,3>& R, Eigen::Matrix<T,3,1>& t) {
  const Eigen::Matrix<T,3,1> w = xi.template head<3>();
  const Eigen::Matrix<T,3,1> v = xi.template tail<3>();
  const T th2 = w.squaredNorm();
  const Eigen::Matrix<T,3,3> W = skew3(w);
  const Eigen::Matrix<T,3,3> W2 = W * W;
  if (th2 < T(1e-14)) {
    R = Eigen::Matrix<T,3,3>::Identity() + W + W2 * T(0.5);
    const Eigen::Matrix<T,3,3> V =
        Eigen::Matrix<T,3,3>::Identity() + W * T(0.5) + W2 * T(1.0/6.0);
    t = V * v;
    return;
  }
  const T th = sqrt(th2);
  const T s = sin(th), c = cos(th);
  R = Eigen::Matrix<T,3,3>::Identity() + W * (s/th) + W2 * ((T(1)-c)/th2);
  const Eigen::Matrix<T,3,3> V =
      Eigen::Matrix<T,3,3>::Identity() + W * ((T(1)-c)/th2)
      + W2 * ((th - s)/(th2*th));
  t = V * v;
}

/// SO(3) Logmap (rotation matrix -> rotation vector), Jet-safe.
template <typename T>
inline Eigen::Matrix<T,3,1> so3Logmap(const Eigen::Matrix<T,3,3>& R) {
  const T tr = R(0,0) + R(1,1) + R(2,2);
  Eigen::Matrix<T,3,1> a;
  a << R(2,1) - R(1,2), R(0,2) - R(2,0), R(1,0) - R(0,1);
  const T cos_th = (tr - T(1)) * T(0.5);
  // clamp for safety (branch on value is fine for AutoDiff)
  const T cth = cos_th > T(1) ? T(1) : (cos_th < T(-1) ? T(-1) : cos_th);
  const T sin_th_x2 = a.norm();  // = 2 sin(theta)
  if (sin_th_x2 < T(1e-10)) {
    // theta ~ 0 (we never operate near theta = pi in these residuals)
    return a * T(0.5);
  }
  const T th = atan2(sin_th_x2 * T(0.5), cth);
  return a * (th / sin_th_x2);
}

/// SE(3) Logmap, GTSAM convention: xi = [omega; v] with t = V(omega) v.
template <typename T>
inline Eigen::Matrix<T,6,1> se3Logmap(const Eigen::Matrix<T,3,3>& R,
                                      const Eigen::Matrix<T,3,1>& t) {
  const Eigen::Matrix<T,3,1> w = so3Logmap(R);
  const T th2 = w.squaredNorm();
  const Eigen::Matrix<T,3,3> W = skew3(w);
  const Eigen::Matrix<T,3,3> W2 = W * W;
  Eigen::Matrix<T,3,3> Vinv;
  if (th2 < T(1e-14)) {
    Vinv = Eigen::Matrix<T,3,3>::Identity() - W * T(0.5) + W2 * T(1.0/12.0);
  } else {
    const T th = sqrt(th2);
    const T half = th * T(0.5);
    // 1/th^2 - cot(th/2)/(2 th)  (standard V^-1 coefficient)
    const T coef = (T(1) - (half * cos(half) / sin(half))) / th2;
    Vinv = Eigen::Matrix<T,3,3>::Identity() - W * T(0.5) + W2 * coef;
  }
  Eigen::Matrix<T,6,1> xi;
  xi.template head<3>() = w;
  xi.template tail<3>() = Vinv * t;
  return xi;
}

// ------------------------- double-precision Jacobians ----------------------

// Cancellation-safe trigonometric coefficient helpers (series below 1e-4;
// series truncation error ~theta^4 <= 1e-16 at the crossover).
inline double coefOneMinusCosOverTh2(double th) {  // (1-cos)/th^2
  if (th < 1e-4) { const double t2 = th*th; return 0.5 - t2/24.0 + t2*t2/720.0; }
  return (1.0 - std::cos(th)) / (th*th);
}
inline double coefThMinusSinOverTh3(double th) {  // (th-sin)/th^3
  if (th < 1e-4) { const double t2 = th*th; return 1.0/6.0 - t2/120.0 + t2*t2/5040.0; }
  return (th - std::sin(th)) / (th*th*th);
}
inline double coefC2(double th) {  // (1 - th^2/2 - cos)/th^4
  if (th < 1e-4) { const double t2 = th*th; return -1.0/24.0 + t2/720.0 - t2*t2/40320.0; }
  const double t2 = th*th;
  return (1.0 - t2/2.0 - std::cos(th)) / (t2*t2);
}
inline double coefC3Sub(double th) {  // (th - sin - th^3/6)/th^5
  if (th < 1e-4) { const double t2 = th*th; return -1.0/120.0 + t2/5040.0; }
  const double t2 = th*th;
  return (th - std::sin(th) - t2*th/6.0) / (t2*t2*th);
}

inline Eigen::Matrix3d so3RightJacobian(const Eigen::Vector3d& w) {
  const double th = w.norm();
  const Eigen::Matrix3d W = skew3<double>(w);
  const Eigen::Matrix3d W2 = W * W;
  return Eigen::Matrix3d::Identity()
      - W * coefOneMinusCosOverTh2(th)
      + W2 * coefThMinusSinOverTh3(th);
}

/// Barfoot Q matrix (as used inside GTSAM's Pose3::ExpmapDerivative when
/// evaluated at negated arguments — verified vs gtsam 4.2 to 1e-16).
inline Eigen::Matrix3d barfootQ(const Eigen::Vector3d& w,
                                const Eigen::Vector3d& v) {
  const Eigen::Matrix3d W = skew3<double>(w);
  const Eigen::Matrix3d V = skew3<double>(v);
  const double th = w.norm();
  const double c1 = coefThMinusSinOverTh3(th);
  const double c2 = coefC2(th);
  const double c3 = c2 - 3.0*coefC3Sub(th);
  return 0.5*V
      + c1*(W*V + V*W + W*V*W)
      - c2*(W*W*V + V*W*W - 3.0*W*V*W)
      - 0.5*c3*(W*V*W*W + W*W*V*W);
}

/// GTSAM Pose3::ExpmapDerivative — SE(3) right Jacobian of Expmap.
inline Eigen::Matrix<double,6,6> se3ExpmapDerivative(
    const Eigen::Matrix<double,6,1>& xi) {
  const Eigen::Vector3d w = xi.head<3>();
  const Eigen::Vector3d v = xi.tail<3>();
  const Eigen::Matrix3d Jr = so3RightJacobian(w);
  const Eigen::Matrix3d Q = barfootQ(-w, -v);
  Eigen::Matrix<double,6,6> J = Eigen::Matrix<double,6,6>::Zero();
  J.block<3,3>(0,0) = Jr;
  J.block<3,3>(3,3) = Jr;
  J.block<3,3>(3,0) = Q;
  return J;
}

// ------------------------- ROSE preintegrator (double) ---------------------

struct RoseParams {
  double b = 1.52439;   ///< wheel baseline [m]
  double rl = 0.31;     ///< left wheel radius [m]
  double rr = 0.31;     ///< right wheel radius [m]
  double sigma_rad_s = 0.2;  ///< per-wheel encoder rate noise [rad/s]
  double sigma_wx = 0.02;    ///< roll-rate mean-zero prior [rad/s]
  double sigma_wy = 0.02;    ///< pitch-rate mean-zero prior [rad/s]
  double sigma_vy = 0.18;    ///< lateral-velocity mean-zero prior [m/s]
  double sigma_vz = 0.05;    ///< vertical-velocity mean-zero prior [m/s]

  Eigen::Matrix2d wheel2body() const {
    Eigen::Matrix2d T;
    T << -rl/b, rr/b,
          rl/2.0, rr/2.0;
    return T;
  }
  /// continuous-time twist PSD diag(w_x, w_y, [w_z v_x] block, v_y, v_z)
  Eigen::Matrix<double,6,6> make3DCov() const {
    const Eigen::Matrix2d T = wheel2body();
    Eigen::Matrix2d wlwrCov = Eigen::Matrix2d::Zero();
    wlwrCov(0,0) = sigma_rad_s*sigma_rad_s;
    wlwrCov(1,1) = sigma_rad_s*sigma_rad_s;
    const Eigen::Matrix2d omegaVelCov = T * wlwrCov * T.transpose();
    Eigen::Matrix<double,6,6> cov = Eigen::Matrix<double,6,6>::Zero();
    cov(0,0) = sigma_wx*sigma_wx;
    cov(1,1) = sigma_wy*sigma_wy;
    cov.block<2,2>(2,2) = omegaVelCov;
    cov(4,4) = sigma_vy*sigma_vy;
    cov(5,5) = sigma_vz*sigma_vz;
    return cov;
  }
};

/// Line-by-line port of PreintegratedWheelRose::integrateMeasurements.
class RosePreintegrator {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  explicit RosePreintegrator(const RoseParams& p) : p_(p) { reset(); }

  void reset() {
    theta_.setZero();
    cov_.setZero();
    deltaT_ = 0.0;
  }

  void integrateTick(double wl, double wr, double dt) {
    if (dt <= 0.0) return;
    const Eigen::Matrix2d T = p_.wheel2body();
    Eigen::Vector2d wlwr(wl, wr);

    Eigen::Matrix<double,6,2> E = Eigen::Matrix<double,6,2>::Zero();
    E.block<2,2>(2,0).setIdentity();

    const Eigen::Matrix<double,6,6> Htinv =
        se3ExpmapDerivative(theta_).inverse();

    // A = I + numerical d/dtheta [ Jr(theta)^-1 E T wlwr dt ]
    // (gtsam::numericalDerivative11: central difference, step 1e-5)
    const auto f = [&](const Eigen::Matrix<double,6,1>& x)
        -> Eigen::Matrix<double,6,1> {
      return se3ExpmapDerivative(x).inverse() * (E * (T * wlwr)) * dt;
    };
    Eigen::Matrix<double,6,6> A = Eigen::Matrix<double,6,6>::Identity();
    const double h = 1e-5;
    for (int j = 0; j < 6; ++j) {
      Eigen::Matrix<double,6,1> xp = theta_, xm = theta_;
      xp[j] += h;
      xm[j] -= h;
      A.col(j) += (f(xp) - f(xm)) / (2.0*h);
    }

    theta_ = theta_ + Htinv * (E * (T * wlwr)) * dt;
    cov_ = A * cov_ * A.transpose()
         + (Htinv*dt) * (p_.make3DCov()/dt) * (Htinv*dt).transpose();
    deltaT_ += dt;
  }

  const Eigen::Matrix<double,6,1>& theta() const { return theta_; }
  const Eigen::Matrix<double,6,6>& cov() const { return cov_; }
  double deltaT() const { return deltaT_; }
  const RoseParams& params() const { return p_; }

 private:
  RoseParams p_;
  Eigen::Matrix<double,6,1> theta_;
  Eigen::Matrix<double,6,6> cov_;
  double deltaT_ = 0.0;
};

// ------------------------- residual functors --------------------------------

namespace detail {
/// relative body pose T_Bi^-1 T_Bj from two OKVIS pose blocks and fixed T_SB.
template <typename T>
inline void relativeBodyPose(const T* const pose_i, const T* const pose_j,
                             const Eigen::Vector3d& r_SB_d,
                             const Eigen::Quaterniond& q_SB_d,
                             Eigen::Matrix<T,3,3>& R_rel,
                             Eigen::Matrix<T,3,1>& t_rel) {
  Eigen::Matrix<T,3,1> r_WSi(pose_i[0], pose_i[1], pose_i[2]);
  Eigen::Quaternion<T> q_WSi(pose_i[6], pose_i[3], pose_i[4], pose_i[5]);
  q_WSi.normalize();
  Eigen::Matrix<T,3,1> r_WSj(pose_j[0], pose_j[1], pose_j[2]);
  Eigen::Quaternion<T> q_WSj(pose_j[6], pose_j[3], pose_j[4], pose_j[5]);
  q_WSj.normalize();
  const Eigen::Matrix<T,3,1> r_SB = r_SB_d.cast<T>();
  const Eigen::Quaternion<T> q_SB(T(q_SB_d.w()), T(q_SB_d.x()),
                                  T(q_SB_d.y()), T(q_SB_d.z()));
  const Eigen::Quaternion<T> q_WBi = q_WSi * q_SB;
  const Eigen::Quaternion<T> q_WBj = q_WSj * q_SB;
  const Eigen::Matrix<T,3,1> r_WBi = r_WSi + q_WSi * r_SB;
  const Eigen::Matrix<T,3,1> r_WBj = r_WSj + q_WSj * r_SB;
  const Eigen::Quaternion<T> q_rel = q_WBi.conjugate() * q_WBj;
  R_rel = q_rel.toRotationMatrix();
  t_rel = q_WBi.conjugate() * (r_WBj - r_WBi);
}
}  // namespace detail

/// rose_minus: 6D between residual, GTSAM localCoordinates convention.
struct WheelRoseMinusErrorFunctor {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  WheelRoseMinusErrorFunctor(const Eigen::Matrix<double,6,1>& theta,
                             const Eigen::Matrix<double,6,6>& information,
                             const Eigen::Vector3d& r_SB,
                             const Eigen::Quaterniond& q_SB)
      : theta_(theta),
        sqrt_info_(information.llt().matrixL().transpose()),
        r_SB_(r_SB), q_SB_(q_SB.normalized()) {
    Eigen::Matrix3d R;
    se3Expmap<double>(theta_, R, tPred_);
    RPred_ = R;
  }

  template <typename T>
  bool operator()(const T* const pose_i, const T* const pose_j,
                  T* residuals) const {
    Eigen::Matrix<T,3,3> R_rel;
    Eigen::Matrix<T,3,1> t_rel;
    detail::relativeBodyPose(pose_i, pose_j, r_SB_, q_SB_, R_rel, t_rel);
    // r = Log( Exp(theta)^-1 * rel )
    const Eigen::Matrix<T,3,3> RpInv = RPred_.cast<T>().transpose();
    const Eigen::Matrix<T,3,3> R_err = RpInv * R_rel;
    const Eigen::Matrix<T,3,1> t_err = RpInv * (t_rel - tPred_.cast<T>());
    const Eigen::Matrix<T,6,1> err = se3Logmap(R_err, t_err);
    Eigen::Map<Eigen::Matrix<T,6,1>> r(residuals);
    r = sqrt_info_.cast<T>() * err;
    return true;
  }

  static ::ceres::CostFunction* Create(
      const Eigen::Matrix<double,6,1>& theta,
      const Eigen::Matrix<double,6,6>& information,
      const Eigen::Vector3d& r_SB, const Eigen::Quaterniond& q_SB) {
    return new ::ceres::AutoDiffCostFunction<WheelRoseMinusErrorFunctor, 6, 7, 7>(
        new WheelRoseMinusErrorFunctor(theta, information, r_SB, q_SB));
  }

 private:
  Eigen::Matrix<double,6,1> theta_;
  Eigen::Matrix<double,6,6> sqrt_info_;
  Eigen::Vector3d r_SB_;
  Eigen::Quaterniond q_SB_;
  Eigen::Matrix3d RPred_;
  Eigen::Vector3d tPred_;
};

}  // namespace rose
}  // namespace ceres
}  // namespace okvis
