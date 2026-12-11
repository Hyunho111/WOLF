/**
 * OKVIS2-wheel - Ground normal B-spline error terms.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */
/**
 * @file GroundNormalError.hpp
 * @brief Error terms for arc-length B-spline ground-normal profile and wheel-manifold constraints.
 *
 * Following the spirit of GaRLILEO (continuous spline + unit norm + smoothness),
 * we represent the ground-normal profile n_W(s) using a uniform cubic B-spline over arc-length s.
 * The control points are 3D vectors in R^3 (optionally unit-regularized).
 *
 * This header provides:
 * - B-spline normal evaluation
 * - Look-ahead normal measurement factor: (pose_i, ctrl0..ctrl3)
 * - Wheel-manifold factor: couples wheel SE2 measurement with pose roll/pitch via spline normals
 * - Unit-norm and smoothness priors on control points
 */

#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/Cholesky>

#include <ceres/autodiff_cost_function.h>
#include <ceres/dynamic_autodiff_cost_function.h>
#include <ceres/jet.h>
#include <algorithm>
#include <array>
#include <unordered_map>
#include <cmath>
#include <okvis/WolfRuntimeConstants.hpp>
#include <mutex>
#include <vector>
#include <okvis/ceres/PoseLocalParameterization.hpp>

namespace okvis {
namespace ceres {

struct Metric3dPlaneOffsetCalibration {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  Eigen::Vector3d planePointRawC = Eigen::Vector3d::Zero();
  Eigen::Vector3d planePointCalibratedC = Eigen::Vector3d::Zero();
  double dRawC = 0.0;
  double dCalibratedC = 0.0;
  double varianceRawM2 = 0.0;
  double varianceCalibratedM2 = 0.0;
};

// A positive fixed offset optionally replaces only the normal component,
// leaving the measured plane point's tangential component unchanged.
inline bool calibrateMetric3dPlaneOffset(
    const Eigen::Vector3d& normalC,
    const Eigen::Vector3d& planePointRawC,
    double varianceRawM2,
    Metric3dPlaneOffsetCalibration& result) {
  const double normalNorm = normalC.norm();
  if(!normalC.allFinite() || !planePointRawC.allFinite() ||
     !std::isfinite(normalNorm) || normalNorm <= 1.0e-12 ||
     !std::isfinite(varianceRawM2) || varianceRawM2 < 0.0) {
    return false;
  }

  const Eigen::Vector3d n = normalC / normalNorm;
  result.planePointRawC = planePointRawC;
  result.dRawC = -n.dot(planePointRawC);
  result.varianceRawM2 = varianceRawM2;
  result.planePointCalibratedC = planePointRawC;
  result.dCalibratedC = result.dRawC;
  result.varianceCalibratedM2 = varianceRawM2;

  return result.planePointCalibratedC.allFinite() &&
      std::isfinite(result.dRawC) &&
      std::isfinite(result.dCalibratedC) &&
      std::isfinite(result.varianceCalibratedM2);
}

// Uniform cubic B-spline basis on u in [0,1].
template <typename T>
inline void bsplineBasisCubic(const T& u, T* b0, T* b1, T* b2, T* b3) {
  const T u2 = u * u;
  const T u3 = u2 * u;
  *b0 = (T(1.0) - T(3.0)*u + T(3.0)*u2 - u3) / T(6.0);
  *b1 = (T(4.0) - T(6.0)*u2 + T(3.0)*u3) / T(6.0);
  *b2 = (T(1.0) + T(3.0)*u + T(3.0)*u2 - T(3.0)*u3) / T(6.0);
  *b3 = u3 / T(6.0);
}

template <typename T>
inline void bsplineBasisCubicDeriv(const T& u, T* db0, T* db1, T* db2, T* db3) {
  const T u2 = u * u;
  *db0 = (T(-3.0) + T(6.0)*u - T(3.0)*u2) / T(6.0);
  *db1 = (T(-12.0)*u + T(9.0)*u2) / T(6.0);
  *db2 = (T(3.0) + T(6.0)*u - T(9.0)*u2) / T(6.0);
  *db3 = (T(3.0)*u2) / T(6.0);
}

template <typename T>
inline void bsplineBasisCubicSecondDeriv(const T& u, T* ddb0, T* ddb1, T* ddb2, T* ddb3) {
  *ddb0 = T(1.0) - u;
  *ddb1 = T(-2.0) + T(3.0) * u;
  *ddb2 = T(1.0) - T(3.0) * u;
  *ddb3 = u;
}

template <typename T>
inline void projectUnitNormalFieldDerivatives(
    Eigen::Matrix<T,3,1>& g,
    Eigen::Matrix<T,3,1>& g_s,
    Eigen::Matrix<T,3,1>& g_ss) {
  const T eps = T(1e-12);
  const Eigen::Matrix<T,3,1> g_raw = g;
  const Eigen::Matrix<T,3,1> g_s_raw = g_s;
  const Eigen::Matrix<T,3,1> g_ss_raw = g_ss;
  const T rho = g_raw.norm() + eps;
  const Eigen::Matrix<T,3,1> n = g_raw / rho;
  const Eigen::Matrix<T,3,3> P =
      Eigen::Matrix<T,3,3>::Identity() - n * n.transpose();
  const Eigen::Matrix<T,3,1> n_s = (P * g_s_raw) / rho;
  const T alpha = n.dot(g_s_raw) / rho;
  const Eigen::Matrix<T,3,1> n_ss =
      (P * g_ss_raw) / rho
      - T(2.0) * alpha * n_s
      - n * (n_s.dot(g_s_raw) / rho);
  g = n;
  g_s = n_s;
  g_ss = n_ss;
}

// Path-frame slope representation.  The existing 3D control-point parameter
// block is reused for compatibility with graph bookkeeping and marginalization,
// but only c[0]=grade and c[1]=camber affect the residuals/integration.
template <typename T>
inline Eigen::Matrix<T,2,1> evalSlopeBsplineRaw(const T& u,
                                                const T* const c0,
                                                const T* const c1,
                                                const T* const c2,
                                                const T* const c3) {
  T b0, b1, b2, b3;
  bsplineBasisCubic(u, &b0, &b1, &b2, &b3);
  Eigen::Matrix<T,2,1> p0(c0[0], c0[1]);
  Eigen::Matrix<T,2,1> p1(c1[0], c1[1]);
  Eigen::Matrix<T,2,1> p2(c2[0], c2[1]);
  Eigen::Matrix<T,2,1> p3(c3[0], c3[1]);
  return b0*p0 + b1*p1 + b2*p2 + b3*p3;
}

template <typename T>
inline Eigen::Matrix<T,2,1> evalSlopeBsplineDerivDs(const T& u,
                                                    const T* const c0,
                                                    const T* const c1,
                                                    const T* const c2,
                                                    const T* const c3,
                                                    double knot_ds_m) {
  T db0, db1, db2, db3;
  bsplineBasisCubicDeriv(u, &db0, &db1, &db2, &db3);
  Eigen::Matrix<T,2,1> p0(c0[0], c0[1]);
  Eigen::Matrix<T,2,1> p1(c1[0], c1[1]);
  Eigen::Matrix<T,2,1> p2(c2[0], c2[1]);
  Eigen::Matrix<T,2,1> p3(c3[0], c3[1]);
  return (db0*p0 + db1*p1 + db2*p2 + db3*p3) / T(knot_ds_m);
}

template <typename T>
inline Eigen::Matrix<T,2,1> evalSlopeBsplineSecondDerivDs2(
    const T& u,
    const T* const c0,
    const T* const c1,
    const T* const c2,
    const T* const c3,
    double knot_ds_m) {
  T ddb0, ddb1, ddb2, ddb3;
  bsplineBasisCubicSecondDeriv(u, &ddb0, &ddb1, &ddb2, &ddb3);
  Eigen::Matrix<T,2,1> p0(c0[0], c0[1]);
  Eigen::Matrix<T,2,1> p1(c1[0], c1[1]);
  Eigen::Matrix<T,2,1> p2(c2[0], c2[1]);
  Eigen::Matrix<T,2,1> p3(c3[0], c3[1]);
  return (ddb0*p0 + ddb1*p1 + ddb2*p2 + ddb3*p3)
      / T(knot_ds_m * knot_ds_m);
}

template <typename T>
inline Eigen::Matrix<T,3,3> yawFrameToWorld(const T& yaw) {
  const T c = ::ceres::cos(yaw);
  const T s = ::ceres::sin(yaw);
  Eigen::Matrix<T,3,3> R;
  R << c, -s, T(0.0),
       s,  c, T(0.0),
       T(0.0), T(0.0), T(1.0);
  return R;
}

template <typename T>
inline Eigen::Matrix<T,3,1> slopeNormalFrame(const Eigen::Matrix<T,2,1>& ab) {
  Eigen::Matrix<T,3,1> h;
  h << -ab.x(), -ab.y(), T(1.0);
  return h / (h.norm() + T(1e-12));
}

template <typename T>
inline Eigen::Matrix<T,3,2> slopeNormalJacobianFrame(const Eigen::Matrix<T,2,1>& ab) {
  const Eigen::Matrix<T,3,1> nF = slopeNormalFrame(ab);
  Eigen::Matrix<T,3,2> H;
  H << T(-1.0), T(0.0),
       T(0.0),  T(-1.0),
       T(0.0),  T(0.0);
  Eigen::Matrix<T,3,1> h;
  h << -ab.x(), -ab.y(), T(1.0);
  const T rho = h.norm() + T(1e-12);
  const Eigen::Matrix<T,3,3> P =
      Eigen::Matrix<T,3,3>::Identity() - nF * nF.transpose();
  return (P * H) / rho;
}

template <typename T>
inline void evalPathSlopeNormalAndDerivDs(
    const T& u,
    const T* const c0,
    const T* const c1,
    const T* const c2,
    const T* const c3,
    double knot_ds_m,
    double path_yaw_rad,
    double path_kappa_1pm,
    Eigen::Matrix<T,3,1>& n_W,
    Eigen::Matrix<T,3,1>& dn_W_ds,
    Eigen::Matrix<T,3,1>* d2n_W_ds2 = nullptr) {
  const Eigen::Matrix<T,2,1> ab =
      evalSlopeBsplineRaw(u, c0, c1, c2, c3);
  const Eigen::Matrix<T,2,1> ab_s =
      evalSlopeBsplineDerivDs(u, c0, c1, c2, c3, knot_ds_m);
  const Eigen::Matrix<T,2,1> ab_ss =
      evalSlopeBsplineSecondDerivDs2(u, c0, c1, c2, c3, knot_ds_m);

  Eigen::Matrix<T,3,1> nF(-ab.x(), -ab.y(), T(1.0));
  Eigen::Matrix<T,3,1> nF_s(-ab_s.x(), -ab_s.y(), T(0.0));
  Eigen::Matrix<T,3,1> nF_ss(-ab_ss.x(), -ab_ss.y(), T(0.0));
  projectUnitNormalFieldDerivatives(nF, nF_s, nF_ss);

  auto ezCross = [](const Eigen::Matrix<T,3,1>& v) {
    Eigen::Matrix<T,3,1> out;
    out << -v.y(), v.x(), T(0.0);
    return out;
  };

  const T kappa = T(path_kappa_1pm);
  const Eigen::Matrix<T,3,3> R_WF = yawFrameToWorld(T(path_yaw_rad));
  n_W = R_WF * nF;
  dn_W_ds = R_WF * (nF_s + kappa * ezCross(nF));
  if(d2n_W_ds2) {
    // Local constant-curvature model. A curvature-rate term would require a
    // globally differentiable path-yaw field, which is not part of this factor.
    *d2n_W_ds2 = R_WF * (
        nF_ss + T(2.0) * kappa * ezCross(nF_s)
        + kappa * kappa * ezCross(ezCross(nF)));
  }
}

// Shared path-slope field evaluator for every wheel-normal integration path.
template <typename T>
inline void evalWheelNormalSplineFieldsAtSegment(
    const T& u,
    const T* const c0,
    const T* const c1,
    const T* const c2,
    const T* const c3,
    double knot_ds_m,
    double path_yaw_rad,
    double path_kappa_1pm,
    Eigen::Matrix<T,3,1>& g,
    Eigen::Matrix<T,3,1>& g_s,
    Eigen::Matrix<T,3,1>* g_ss = nullptr) {
  evalPathSlopeNormalAndDerivDs(
      u, c0, c1, c2, c3, knot_ds_m,
      path_yaw_rad, path_kappa_1pm, g, g_s, g_ss);
}

template <typename T>
inline Eigen::Matrix<T,3,1> wheelNormalIncrementDeltaTheta(
    const T& ds,
    const T& dyaw,
    const Eigen::Matrix<T,3,3>& C_BkW,
    const Eigen::Matrix<T,3,1>& g,
    const Eigen::Matrix<T,3,1>& g_s) {
  const T rho = g.norm() + T(1e-9);
  const Eigen::Matrix<T,3,1> derivative_B = C_BkW * g_s;
  Eigen::Matrix<T,3,1> dtheta;
  dtheta << -(ds / rho) * derivative_B.y(),
             (ds / rho) * derivative_B.x(),
             dyaw;
  return dtheta;
}

template <typename T>
inline double scalarPart(const T& v) {
  return static_cast<double>(v);
}

template <typename T, int N>
inline double scalarPart(const ::ceres::Jet<T, N>& v) {
  return static_cast<double>(v.a);
}

template <typename Derived>
inline Eigen::Matrix<typename Derived::Scalar,3,3> skew3(
    const Eigen::MatrixBase<Derived>& v) {
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(Derived, 3);
  using T = typename Derived::Scalar;
  Eigen::Matrix<T,3,3> S;
  S << T(0.0), -v(2),   v(1),
       v(2),   T(0.0), -v(0),
      -v(1),   v(0),   T(0.0);
  return S;
}

template <typename Derived>
inline Eigen::Matrix<typename Derived::Scalar,3,3> expSO3(
    const Eigen::MatrixBase<Derived>& w) {
  EIGEN_STATIC_ASSERT_VECTOR_SPECIFIC_SIZE(Derived, 3);
  using T = typename Derived::Scalar;
  const Eigen::Matrix<T,3,3> W = skew3(w);
  const Eigen::Matrix<T,3,3> I = Eigen::Matrix<T,3,3>::Identity();
  const double theta2_scalar = scalarPart(w.squaredNorm());
  if(theta2_scalar < 1e-16) {
    // Small-angle stable form: avoids Jet NaNs at ||w|| ~= 0.
    return I + W + T(0.5) * (W * W);
  }
  const T eps = T(1e-12);
  const T theta = w.norm();
  const T A = ::ceres::sin(theta) / (theta + eps);
  const T B = (T(1.0) - ::ceres::cos(theta)) / ((theta + eps) * (theta + eps));
  return I + A * W + B * (W * W);
}

template <typename T>
inline Eigen::Matrix<T,3,1> logSO3Quaternion(Eigen::Quaternion<T> q) {
  if(q.w() < T(0.0)) {
    q.coeffs() *= T(-1.0);
  }
  q.normalize();
  const Eigen::Matrix<T,3,1> v = q.vec();
  const T nv = v.norm();
  if(scalarPart(nv) < 1e-12) {
    return T(2.0) * v;
  }
  const T theta = T(2.0) * ::ceres::atan2(nv, q.w());
  return (theta / (nv + T(1e-12))) * v;
}

// PoseManifold applies a world-frame left increment, q_y = Exp(delta) q_x,
// and defines Minus(y, x) with the left-ordered quaternion q_y q_x^{-1}.
// Its finite-angle local coordinate is 2*vec(q_y q_x^{-1}), not the exact
// SO(3) logarithm. These FEJ priors use the same local coordinate and ordering,
// with the existing hemisphere normalization retained for quaternion-sign
// invariance. In the valid local chart (dq.w() > 0), this is identical to
// PoseManifold::Minus and keeps the stored tangent Jacobians consistent.
template <typename T>
inline Eigen::Matrix<T,3,1> poseManifoldLeftRotationMinus(
    Eigen::Quaternion<T> q_y,
    const Eigen::Quaterniond& q_x) {
  q_y.normalize();
  Eigen::Quaternion<T> q_x_t(
      T(q_x.w()), T(q_x.x()), T(q_x.y()), T(q_x.z()));
  q_x_t.normalize();
  Eigen::Quaternion<T> dq = q_y * q_x_t.conjugate();
  if(dq.w() < T(0)) {
    dq.coeffs() = -dq.coeffs();
  }
  return T(2.0) * dq.vec();
}

inline Eigen::Matrix3d rightJacobianSO3(const Eigen::Vector3d& w) {
  const double theta = w.norm();
  const Eigen::Matrix3d W = skew3(w);
  const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
  if(theta < 1e-6) {
    return I - 0.5 * W + (1.0 / 6.0) * (W * W);
  }
  const double th2 = theta * theta;
  const double A = (1.0 - std::cos(theta)) / th2;
  const double B = (theta - std::sin(theta)) / (th2 * theta);
  return I - A * W + B * (W * W);
}

inline Eigen::Matrix<double,6,6> dampedInverseSymmetric6(const Eigen::Matrix<double,6,6>& M) {
  const Eigen::Matrix<double,6,6> I = Eigen::Matrix<double,6,6>::Identity();
  Eigen::Matrix<double,6,6> A = 0.5 * (M + M.transpose());
  double lambda = 1e-12;
  for(int k = 0; k < 8; ++k) {
    const Eigen::Matrix<double,6,6> Ad = A + lambda * I;
    Eigen::LDLT<Eigen::Matrix<double,6,6>> ldlt(Ad);
    if(ldlt.info() == Eigen::Success && ldlt.isPositive()) {
      return ldlt.solve(I);
    }
    lambda *= 10.0;
  }
  return (A + 1e-6 * I).inverse();
}

inline Eigen::Matrix<double,6,6> sqrtInfoFromCovariance6(
    const Eigen::Matrix<double,6,6>& cov,
    const Eigen::Matrix<double,6,6>& fallback_sqrt_info) {
  const Eigen::Matrix<double,6,6> info = dampedInverseSymmetric6(cov);
  Eigen::LLT<Eigen::Matrix<double,6,6>> llt(info);
  if(llt.info() == Eigen::Success) {
    return llt.matrixL().transpose();
  }
  return fallback_sqrt_info;
}

struct GroundNormalPathSlopeLookAheadMeasFunctor {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  GroundNormalPathSlopeLookAheadMeasFunctor(const Eigen::Vector3d& n_hat_C,
                                            const Eigen::Matrix2d& information,
                                            const Eigen::Matrix3d& C_SC,
                                            double u,
                                            double path_yaw_rad)
      : n_hat_C_(n_hat_C),
        B_k_(buildTangentBasisAtUnit(n_hat_C)),
        sqrt_info_(sqrtInfoFromInformation2(information)),
        C_SC_(C_SC),
        u_(u),
        path_yaw_rad_(path_yaw_rad) {}

  template <typename T>
  bool operator()(const T* const pose_i,
                  const T* const c0, const T* const c1, const T* const c2, const T* const c3,
                  T* residuals) const {
    Eigen::Quaternion<T> q_WSi(pose_i[6], pose_i[3], pose_i[4], pose_i[5]);
    q_WSi.normalize();
    const Eigen::Matrix<T,3,3> C_WSi = q_WSi.toRotationMatrix();

    const Eigen::Matrix<T,3,3> C_SC = C_SC_.cast<T>();
    const Eigen::Matrix<T,3,1> n_hat_C = n_hat_C_.cast<T>();
    const Eigen::Matrix<T,3,2> B_k = B_k_.cast<T>();

    Eigen::Matrix<T,3,1> nW, dnWds;
    evalPathSlopeNormalAndDerivDs(T(u_), c0, c1, c2, c3,
                                  1.0, path_yaw_rad_, 0.0, nW, dnWds);
    const Eigen::Matrix<T,3,3> C_CW = C_SC.transpose() * C_WSi.transpose();
    const Eigen::Matrix<T,3,1> n_pred_C = C_CW * nW;
    Eigen::Matrix<T,2,1> r_raw;
    r_raw = B_k.transpose() * (n_pred_C - n_hat_C);
    const Eigen::Matrix<T,2,2> sqrt_info = sqrt_info_.cast<T>();
    Eigen::Map<Eigen::Matrix<T,2,1>> res(residuals);
    res = sqrt_info * r_raw;
    return true;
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

  static Eigen::Matrix2d sqrtInfoFromInformation2(const Eigen::Matrix2d& information) {
    Eigen::Matrix2d I = Eigen::Matrix2d::Identity();
    Eigen::Matrix2d A = 0.5 * (information + information.transpose());
    double lambda = 1e-12;
    for(int k = 0; k < 8; ++k) {
      Eigen::LLT<Eigen::Matrix2d> llt(A + lambda * I);
      if(llt.info() == Eigen::Success) {
        return llt.matrixL().transpose();
      }
      lambda *= 10.0;
    }
    return I;
  }

  static ::ceres::CostFunction* Create(const Eigen::Vector3d& n_hat_C,
                                       const Eigen::Matrix2d& information,
                                       const Eigen::Matrix3d& C_SC,
                                       double u,
                                       double path_yaw_rad) {
    return new ::ceres::AutoDiffCostFunction<GroundNormalPathSlopeLookAheadMeasFunctor, 2, 7, 3, 3, 3, 3>(
        new GroundNormalPathSlopeLookAheadMeasFunctor(n_hat_C, information, C_SC, u, path_yaw_rad));
  }

 private:
  Eigen::Vector3d n_hat_C_;
  Eigen::Matrix<double,3,2> B_k_;
  Eigen::Matrix2d sqrt_info_;
  Eigen::Matrix3d C_SC_;
  double u_ = 0.0;
  double path_yaw_rad_ = 0.0;
};

// Cross-time source-camera-plane / future-body-contact factor. The observed
// plane stays in the source camera frame, so both source and target poses are
// variables. This avoids freezing source-pose error into a world-frame plane.
// hyunho, 2026-08-21 (LAT transplant, plan leverB_lateral_slip_plan_2026-08-21.md):
// Nonholonomic lateral-slip constraint per wheel link. Mirrors the rose_minus
// velocity-model lateral channel at displacement level: the body-frame lateral
// component of the estimated relative translation must match the encoder
// planar-integrated lateral displacement y_enc (state-independent constant),
// up to slip (Tukey-robustified). Provides course-coupled heading observability
// (r ~ L*sin(theta_err)) that the relative-pose wheel factor family lacks
// (SG forensics, ledger 2026-08-21d).

struct GroundNormalBinaryPlaneContactFunctor {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  GroundNormalBinaryPlaneContactFunctor(const Eigen::Vector3d& n_C,
                                        double d_C,
                                        const Eigen::Vector3d& q_B,
                                        const Eigen::Matrix3d& C_SC,
                                        const Eigen::Vector3d& r_SC,
                                        const Eigen::Matrix3d& C_SB,
                                        const Eigen::Vector3d& r_SB,
                                        double sqrt_info)
      : n_C_(n_C.normalized()),
        d_C_(d_C),
        q_B_(q_B),
        C_SC_(C_SC),
        r_SC_(r_SC),
        C_SB_(C_SB),
        r_SB_(r_SB),
        sqrt_info_(sqrt_info) {}

  template <typename T>
  bool operator()(const T* const pose_source,
                  const T* const pose_target,
                  T* residuals) const {
    // Pose parameter layout: [rx, ry, rz, qx, qy, qz, qw].
    const Eigen::Matrix<T,3,1> r_WS_source(
        pose_source[0], pose_source[1], pose_source[2]);
    Eigen::Quaternion<T> q_WS_source(
        pose_source[6], pose_source[3], pose_source[4], pose_source[5]);
    q_WS_source.normalize();
    const Eigen::Matrix<T,3,3> C_WS_source =
        q_WS_source.toRotationMatrix();

    const Eigen::Matrix<T,3,1> r_WS_target(
        pose_target[0], pose_target[1], pose_target[2]);
    Eigen::Quaternion<T> q_WS_target(
        pose_target[6], pose_target[3], pose_target[4], pose_target[5]);
    q_WS_target.normalize();
    const Eigen::Matrix<T,3,3> C_WS_target =
        q_WS_target.toRotationMatrix();

    const Eigen::Matrix<T,3,3> C_WC_source =
        C_WS_source * C_SC_.cast<T>();
    const Eigen::Matrix<T,3,1> r_WC_source =
        r_WS_source + C_WS_source * r_SC_.cast<T>();
    const Eigen::Matrix<T,3,3> C_WB_target =
        C_WS_target * C_SB_.cast<T>();
    const Eigen::Matrix<T,3,1> r_WB_target =
        r_WS_target + C_WS_target * r_SB_.cast<T>();
    const Eigen::Matrix<T,3,1> p_contact_W =
        r_WB_target + C_WB_target * q_B_.cast<T>();
    const Eigen::Matrix<T,3,1> p_contact_C_source =
        C_WC_source.transpose() * (p_contact_W - r_WC_source);

    residuals[0] = T(sqrt_info_) *
        (n_C_.cast<T>().dot(p_contact_C_source) + T(d_C_));
    return true;
  }

  static ::ceres::CostFunction* Create(const Eigen::Vector3d& n_C,
                                       double d_C,
                                       const Eigen::Vector3d& q_B,
                                       const Eigen::Matrix3d& C_SC,
                                       const Eigen::Vector3d& r_SC,
                                       const Eigen::Matrix3d& C_SB,
                                       const Eigen::Vector3d& r_SB,
                                       double sqrt_info) {
    return new ::ceres::AutoDiffCostFunction<
        GroundNormalBinaryPlaneContactFunctor, 1, 7, 7>(
        new GroundNormalBinaryPlaneContactFunctor(
            n_C, d_C, q_B, C_SC, r_SC, C_SB, r_SB, sqrt_info));
  }

 private:
  Eigen::Vector3d n_C_;
  double d_C_ = 0.0;
  Eigen::Vector3d q_B_;
  Eigen::Matrix3d C_SC_;
  Eigen::Vector3d r_SC_;
  Eigen::Matrix3d C_SB_;
  Eigen::Vector3d r_SB_;
  double sqrt_info_ = 1.0;
};

// Linearized FEJ two-pose prior:
// r = sqrt(H) * ( [dx_i; dx_j] - dx_star )
// where dx_i, dx_j are pose perturbations around fixed anchor poses.
struct GroundNormalLinearizedTwoPosePriorFunctor {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  GroundNormalLinearizedTwoPosePriorFunctor(const Eigen::Vector3d& r0_ref,
                                            const Eigen::Quaterniond& q0_ref,
                                            const Eigen::Vector3d& r1_ref,
                                            const Eigen::Quaterniond& q1_ref,
                                            const Eigen::Matrix<double,12,12>& sqrt_info,
                                            const Eigen::Matrix<double,12,1>& dx_star)
      : r0_ref_(r0_ref), q0_ref_(q0_ref),
        r1_ref_(r1_ref), q1_ref_(q1_ref),
        sqrt_info_(sqrt_info), dx_star_(dx_star) {}

  template <typename T>
  static inline Eigen::Matrix<T,6,1> boxMinusPose(const T* const pose,
                                                  const Eigen::Vector3d& r_ref,
                                                  const Eigen::Quaterniond& q_ref) {
    Eigen::Matrix<T,6,1> dx;
    Eigen::Map<const Eigen::Matrix<T,3,1>> r(pose);
    Eigen::Quaternion<T> q(pose[6], pose[3], pose[4], pose[5]);
    q.normalize();

    dx.template head<3>() = r - r_ref.cast<T>();

    dx.template tail<3>() = poseManifoldLeftRotationMinus(q, q_ref);
    return dx;
  }

  template <typename T>
  bool operator()(const T* const pose_i,
                  const T* const pose_j,
                  T* residuals) const {
    Eigen::Matrix<T,12,1> dx;
    dx.template segment<6>(0) = boxMinusPose(pose_i, r0_ref_, q0_ref_);
    dx.template segment<6>(6) = boxMinusPose(pose_j, r1_ref_, q1_ref_);
    const Eigen::Matrix<T,12,12> sqrt_info = sqrt_info_.cast<T>();
    const Eigen::Matrix<T,12,1> dx_star = dx_star_.cast<T>();
    Eigen::Map<Eigen::Matrix<T,12,1>> res(residuals);
    res = sqrt_info * (dx - dx_star);
    return true;
  }

  static ::ceres::CostFunction* Create(const Eigen::Vector3d& r0_ref,
                                       const Eigen::Quaterniond& q0_ref,
                                       const Eigen::Vector3d& r1_ref,
                                       const Eigen::Quaterniond& q1_ref,
                                       const Eigen::Matrix<double,12,12>& sqrt_info,
                                       const Eigen::Matrix<double,12,1>& dx_star) {
    return new ::ceres::AutoDiffCostFunction<GroundNormalLinearizedTwoPosePriorFunctor, 12, 7, 7>(
        new GroundNormalLinearizedTwoPosePriorFunctor(r0_ref, q0_ref, r1_ref, q1_ref, sqrt_info, dx_star));
  }

 private:
  Eigen::Vector3d r0_ref_;
  Eigen::Quaterniond q0_ref_;
  Eigen::Vector3d r1_ref_;
  Eigen::Quaterniond q1_ref_;
  Eigen::Matrix<double,12,12> sqrt_info_;
  Eigen::Matrix<double,12,1> dx_star_;
};

// General FEJ linearized prior for mixed keep variables:
// - pose blocks (7D ambient, 6D local box-minus)
// - spline control-point blocks (3D Euclidean)
//
// Residual: r = R * dx - d, where H = R^T R and d = R^{-T} * b.
// where dx is concatenated in the provided block order:
//   [pose_0(6), ..., ctrl_0(3), ...]
struct GroundNormalLinearizedMarginalPriorFunctor {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  static constexpr int kPoseBlock = 0;
  static constexpr int kCtrlBlock = 1;
  static constexpr int kPathSlopeCtrlBlock = 3;

  GroundNormalLinearizedMarginalPriorFunctor(
      std::vector<int> block_types,
      std::vector<Eigen::Vector3d> pose_r_refs,
      std::vector<Eigen::Quaterniond> pose_q_refs,
      std::vector<Eigen::Vector3d> ctrl_refs,
      Eigen::MatrixXd R,
      Eigen::VectorXd d)
      : block_types_(std::move(block_types)),
        pose_r_refs_(std::move(pose_r_refs)),
        pose_q_refs_(std::move(pose_q_refs)),
        ctrl_refs_(std::move(ctrl_refs)),
        R_(std::move(R)),
        d_(std::move(d)) {
    for(auto& q : pose_q_refs_) {
      q.normalize();
    }
  }

  template <typename T>
  static inline Eigen::Matrix<T,6,1> boxMinusPose(
      const T* const pose,
      const Eigen::Vector3d& r_ref,
      const Eigen::Quaterniond& q_ref) {
    Eigen::Matrix<T,6,1> dx;
    Eigen::Map<const Eigen::Matrix<T,3,1>> r(pose);
    Eigen::Quaternion<T> q(pose[6], pose[3], pose[4], pose[5]);
    q.normalize();

    dx.template head<3>() = r - r_ref.cast<T>();

    dx.template tail<3>() = poseManifoldLeftRotationMinus(q, q_ref);
    return dx;
  }

  template <typename T>
  bool operator()(const T* const* params, T* residuals) const {
    const int dim = int(d_.size());
    Eigen::Matrix<T,Eigen::Dynamic,1> dx(dim);
    dx.setZero();

    int cursor = 0;
    int poseIdx = 0;
    int ctrlIdx = 0;
    for(size_t i = 0; i < block_types_.size(); ++i) {
      if(block_types_[i] == kPoseBlock) {
        if(cursor + 6 > dim || poseIdx >= int(pose_r_refs_.size())
           || poseIdx >= int(pose_q_refs_.size())) {
          return false;
        }
        dx.template segment<6>(cursor) =
            boxMinusPose(params[i], pose_r_refs_[size_t(poseIdx)], pose_q_refs_[size_t(poseIdx)]);
        cursor += 6;
        ++poseIdx;
      } else if(block_types_[i] == kCtrlBlock) {
        if(cursor + 3 > dim || ctrlIdx >= int(ctrl_refs_.size())) {
          return false;
        }
        const T* const c = params[i];
        dx.template segment<3>(cursor) =
            Eigen::Matrix<T,3,1>(c[0], c[1], c[2]) - ctrl_refs_[size_t(ctrlIdx)].cast<T>();
        cursor += 3;
        ++ctrlIdx;
      } else if(block_types_[i] == kPathSlopeCtrlBlock) {
        if(cursor + 2 > dim || ctrlIdx >= int(ctrl_refs_.size())) {
          return false;
        }
        const T* const c = params[i];
        dx.template segment<2>(cursor) =
            Eigen::Matrix<T,2,1>(c[0], c[1]) - ctrl_refs_[size_t(ctrlIdx)].head<2>().cast<T>();
        cursor += 2;
        ++ctrlIdx;
      } else {
        return false;
      }
    }
    if(cursor != dim) {
      return false;
    }

    Eigen::Map<Eigen::Matrix<T,Eigen::Dynamic,1>> res(residuals, dim);
    res = R_.cast<T>() * dx - d_.cast<T>();
    return true;
  }

  static ::ceres::CostFunction* Create(
      const std::vector<int>& block_sizes,
      const std::vector<int>& block_types,
      const std::vector<Eigen::Vector3d>& pose_r_refs,
      const std::vector<Eigen::Quaterniond>& pose_q_refs,
      const std::vector<Eigen::Vector3d>& ctrl_refs,
      const Eigen::MatrixXd& R,
      const Eigen::VectorXd& d) {
    if(block_sizes.size() != block_types.size()) {
      return nullptr;
    }
    if(R.rows() != R.cols()) {
      return nullptr;
    }
    if(R.rows() != d.size()) {
      return nullptr;
    }
    auto* fun = new GroundNormalLinearizedMarginalPriorFunctor(
        block_types, pose_r_refs, pose_q_refs, ctrl_refs, R, d);
    auto* cost = new ::ceres::DynamicAutoDiffCostFunction<GroundNormalLinearizedMarginalPriorFunctor>(fun);
    cost->SetNumResiduals(int(d.size()));
    for(const int bs : block_sizes) {
      cost->AddParameterBlock(bs);
    }
    return cost;
  }

 private:
  std::vector<int> block_types_;
  std::vector<Eigen::Vector3d> pose_r_refs_;
  std::vector<Eigen::Quaterniond> pose_q_refs_;
  std::vector<Eigen::Vector3d> ctrl_refs_;
  Eigen::MatrixXd R_;
  Eigen::VectorXd d_;
};

// Spline absolute anchor at a single CP — 2D residual on (n_W[0], n_W[1]).
// Zero when n_W is exactly world +z. Penalizes horizontal tilt of the CP,
// thereby preventing the spline from drifting globally away from world up.
// Weight w = 1/sigma where sigma is in radians (≈ degrees for small angles).

struct GroundNormalPathSlopeCZeroFunctor {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  explicit GroundNormalPathSlopeCZeroFunctor(double weight) : w_(weight) {}

  template <typename T>
  bool operator()(const T* const c, T* residuals) const {
    residuals[0] = T(w_) * c[2];
    return true;
  }

  static ::ceres::CostFunction* Create(double weight) {
    return new ::ceres::AutoDiffCostFunction<GroundNormalPathSlopeCZeroFunctor, 1, 3>(
        new GroundNormalPathSlopeCZeroFunctor(weight));
  }

 private:
  double w_ = 1.0;
};

struct GroundNormalPathSlopeMagnitudeFunctor {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  explicit GroundNormalPathSlopeMagnitudeFunctor(double weight) : w_(weight) {}

  template <typename T>
  bool operator()(const T* const c, T* residuals) const {
    residuals[0] = T(w_) * c[0];
    residuals[1] = T(w_) * c[1];
    return true;
  }

  static ::ceres::CostFunction* Create(double weight) {
    return new ::ceres::AutoDiffCostFunction<GroundNormalPathSlopeMagnitudeFunctor, 2, 3>(
        new GroundNormalPathSlopeMagnitudeFunctor(weight));
  }

 private:
  double w_ = 1.0;
};

struct GroundNormalPathSlopeSmoothnessFunctor {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  explicit GroundNormalPathSlopeSmoothnessFunctor(double weight) : w_(weight) {}

  template <typename T>
  bool operator()(const T* const c0, const T* const c1, const T* const c2, T* residuals) const {
    residuals[0] = T(w_) * (c0[0] - T(2.0) * c1[0] + c2[0]);
    residuals[1] = T(w_) * (c0[1] - T(2.0) * c1[1] + c2[1]);
    return true;
  }

  static ::ceres::CostFunction* Create(double weight) {
    return new ::ceres::AutoDiffCostFunction<GroundNormalPathSlopeSmoothnessFunctor, 2, 3, 3, 3>(
        new GroundNormalPathSlopeSmoothnessFunctor(weight));
  }

 private:
  double w_ = 1.0;
};

// -------------------------
// Wheel 6D preintegration on manifold (re-integrate each linearization)
// -------------------------
struct WheelManifoldPreintBsplineFunctor {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  struct Inc {
    double ds = 0.0;        ///< arc-length increment [m]
    double dyaw = 0.0;      ///< yaw increment [rad]
    double s_mid_rel = 0.0; ///< mid arc-length relative to start [m]
    double s_end_rel = 0.0; ///< end arc-length relative to start [m]
    uint64_t stamp0_ns = 0; ///< increment start timestamp [ns], used by GT-yaw oracle.
    uint64_t stamp1_ns = 0; ///< increment end timestamp [ns], used by GT-yaw oracle.
    // per-increment wheel noise covariance on [ds, dyaw]
    double var_ds = 1e-6;
    double var_dyaw = 1e-6;
    double cov_ds_dyaw = 0.0;
    // Fixed path-frame field sampled from the shared arc-length provider.
    // Keeping this metadata on the increment also preserves the same field
    // when adjacent wheel factors are merged after keyframe elimination.
    bool path_frame_valid = false;
    double path_yaw_mid_rad = 0.0;
    double path_kappa_mid_1pm = 0.0;
  };

  // Diagnostic record populated by evaluateForLogging(). Captures what the
  // wheel-preint factor *would* contribute given the current spline state and
  // body-i orientation — used by Step 3 logging to expose how spline bias
  // converts to body-i frame z translation, and how the propagated covariance
  // compares with the static information floor.
  struct LogRecord {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    int n_incs = 0;
    int n_ctrl = 0;
    double s0_abs = 0.0;
    double s_total = 0.0;         ///< sum of incs.ds (arc-length)
    double yaw_total_rad = 0.0;   ///< sum of incs.dyaw
    Eigen::Vector3d p_int = Eigen::Vector3d::Zero();    ///< body_i frame translation
    Eigen::Quaterniond q_int = Eigen::Quaterniond::Identity();
    double droll_total_rad = 0.0; ///< ZYX intrinsic Euler of q_int
    double dpitch_total_rad = 0.0;
    double dyaw_total_rad = 0.0;
    // Ground-normal coupling stats over the integration steps.
    double mean_g_norm = 1.0;     ///< average ||g(s_mid)|| across steps
    double mean_omega_xy_rad = 0.0; ///< average ||dtheta_Bk_xy|| per step (roll+pitch component)
    double max_omega_xy_rad = 0.0;
    double sum_dpitch_step_rad = 0.0; ///< signed accumulation of pitch component per step
    double sum_droll_step_rad = 0.0;
    // Covariance / information.
    Eigen::Matrix<double, 6, 6> cov_pose = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 6> cov_floor = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 6> cov_total = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 6> sqrt_info = Eigen::Matrix<double, 6, 6>::Zero();
  };

  struct CacheData {
    bool valid = false;
    std::vector<Eigen::Vector3d> ctrl_hat;
    Eigen::Matrix3d C_BiW_hat = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_hat = Eigen::Vector3d::Zero();
    Eigen::Quaterniond q_hat = Eigen::Quaterniond::Identity();
    Eigen::Matrix<double,3,3> J_p_theta_i = Eigen::Matrix3d::Zero();
    Eigen::Matrix<double,3,3> J_r_theta_i = Eigen::Matrix3d::Zero();
    Eigen::MatrixXd J_p_G;   // 3 x nG
    Eigen::MatrixXd J_r_G;   // 3 x nG
    Eigen::Matrix<double,6,6> cov_pose = Eigen::Matrix<double,6,6>::Zero();
    Eigen::Matrix<double,6,6> sqrt_info = Eigen::Matrix<double,6,6>::Identity();
  };

  WheelManifoldPreintBsplineFunctor(std::vector<int> ctrl_indices,
                                    std::vector<Inc> incs,
                                    double s0_abs,
                                    double knot_ds_m,
                                    const Eigen::Matrix<double,6,6>& information,
                                    double ctrl_point_std,
                                    bool use_cache_correction,
                                    double cache_refresh_dg_norm,
                                    const Eigen::Vector3d& r_SB,
                                    const Eigen::Quaterniond& q_SB,
                                    double path_yaw0_rad = 0.0)
      : ctrl_indices_(std::move(ctrl_indices)),
        incs_(std::move(incs)),
        s0_abs_(s0_abs),
        knot_ds_m_(knot_ds_m),
        sqrt_info_const_((information + 1e-12 * Eigen::Matrix<double,6,6>::Identity()).llt().matrixL().transpose()),
        cov_floor_((information + 1e-12 * Eigen::Matrix<double,6,6>::Identity()).inverse()),
        ctrl_point_std_(std::max(0.0, ctrl_point_std)),
        use_cache_correction_(use_cache_correction),
        cache_refresh_dg_norm_(std::max(1e-9, cache_refresh_dg_norm)),
        r_SB_(r_SB),
        q_SB_(q_SB.normalized()),
        path_yaw0_rad_(path_yaw0_rad) {
    // build map
    for(size_t i = 0; i < ctrl_indices_.size(); ++i) {
      ctrl_to_local_[ctrl_indices_[i]] = int(i);
    }
  }

  void pathFrameAtIncrementMid(const Inc& inc,
                               double path_yaw_rel,
                               double& path_yaw_mid,
                               double& path_kappa_mid) const {
    if(inc.path_frame_valid
       && std::isfinite(inc.path_yaw_mid_rad)
       && std::isfinite(inc.path_kappa_mid_1pm)) {
      path_yaw_mid = inc.path_yaw_mid_rad;
      path_kappa_mid = inc.path_kappa_mid_1pm;
      return;
    }
    path_yaw_mid = path_yaw0_rad_ + path_yaw_rel + 0.5 * inc.dyaw;
    path_kappa_mid = (std::abs(inc.ds) > 1e-9)
        ? (inc.dyaw / inc.ds) : 0.0;
  }

  bool evaluateSplineFieldsAtS(const std::vector<Eigen::Vector3d>& ctrl_vals,
                               double s_abs,
                               Eigen::Vector3d& g_raw,
                               Eigen::Vector3d& gprime,
                               Eigen::Vector3d& g2prime,
                               int& c0, int& c1, int& c2, int& c3,
                               double& u_scalar,
                               double path_yaw_rad = 0.0,
                               double path_kappa_1pm = 0.0) const {
    const double t = s_abs / knot_ds_m_;
    const int k = int(std::floor(t));
    const double u = t - double(k);
    c0 = std::max(0, k - 1);
    c1 = std::max(0, k);
    c2 = std::max(0, k + 1);
    c3 = std::max(0, k + 2);
    u_scalar = u;

    auto cp = [&](int gidx) -> const double* {
      auto it = ctrl_to_local_.find(gidx);
      if(it == ctrl_to_local_.end()) return nullptr;
      const int local = it->second;
      if(local < 0 || local >= int(ctrl_vals.size())) return nullptr;
      return ctrl_vals[size_t(local)].data();
    };
    const double* p0 = cp(c0);
    const double* p1 = cp(c1);
    const double* p2 = cp(c2);
    const double* p3 = cp(c3);
    if(!(p0 && p1 && p2 && p3)) {
      return false;
    }

    evalWheelNormalSplineFieldsAtSegment(
        u, p0, p1, p2, p3, knot_ds_m_,
        path_yaw_rad, path_kappa_1pm,
        g_raw, gprime, &g2prime);
    return true;
  }

  Eigen::MatrixXd numericalIncrementCtrlJacobian(
      const std::vector<Eigen::Vector3d>& ctrl_vals,
      const Eigen::Matrix3d& C_BkW,
      double ds,
      double s_abs,
      double path_yaw_rad,
      double path_kappa_1pm) const {
    const int nG = int(3 * ctrl_indices_.size());
    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(3, nG);
    if(nG == 0) {
      return J;
    }

    Eigen::Vector3d g0 = Eigen::Vector3d::Zero();
    Eigen::Vector3d gp0 = Eigen::Vector3d::Zero();
    Eigen::Vector3d gpp0 = Eigen::Vector3d::Zero();
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    double u = 0.0;
    if(!evaluateSplineFieldsAtS(
           ctrl_vals, s_abs, g0, gp0, gpp0, c0, c1, c2, c3, u,
           path_yaw_rad, path_kappa_1pm)) {
      return J;
    }

    const std::array<int,4> active{{c0, c1, c2, c3}};
    for(size_t ai = 0; ai < active.size(); ++ai) {
      bool duplicate = false;
      for(size_t aj = 0; aj < ai; ++aj) {
        duplicate = duplicate || active[aj] == active[ai];
      }
      if(duplicate) {
        continue;
      }
      const auto it = ctrl_to_local_.find(active[ai]);
      if(it == ctrl_to_local_.end()) {
        continue;
      }
      const int local = it->second;
      const int localDim = 2;
      for(int d = 0; d < localDim; ++d) {
        const double step =
            1e-6 * std::max(1.0, std::abs(ctrl_vals[size_t(local)](d)));
        std::vector<Eigen::Vector3d> plus = ctrl_vals;
        std::vector<Eigen::Vector3d> minus = ctrl_vals;
        plus[size_t(local)](d) += step;
        minus[size_t(local)](d) -= step;

        auto increment = [&](const std::vector<Eigen::Vector3d>& values,
                             Eigen::Vector3d& dtheta) {
          Eigen::Vector3d g = Eigen::Vector3d::Zero();
          Eigen::Vector3d gp = Eigen::Vector3d::Zero();
          Eigen::Vector3d gpp = Eigen::Vector3d::Zero();
          int i0 = 0, i1 = 0, i2 = 0, i3 = 0;
          double uLocal = 0.0;
          if(!evaluateSplineFieldsAtS(
                 values, s_abs, g, gp, gpp, i0, i1, i2, i3, uLocal,
                 path_yaw_rad, path_kappa_1pm)) {
            return false;
          }
          dtheta = wheelNormalIncrementDeltaTheta(
              ds, 0.0, C_BkW, g, gp);
          return dtheta.allFinite();
        };

        Eigen::Vector3d dthetaPlus = Eigen::Vector3d::Zero();
        Eigen::Vector3d dthetaMinus = Eigen::Vector3d::Zero();
        if(increment(plus, dthetaPlus) && increment(minus, dthetaMinus)) {
          J.col(3 * local + d) =
              (dthetaPlus - dthetaMinus) / (2.0 * step);
        }
      }
    }
    return J;
  }

  bool integrateAtControlPoints(const std::vector<Eigen::Vector3d>& ctrl_vals,
                                const Eigen::Matrix3d& C_BiW_ref,
                                Eigen::Vector3d& p_int,
                                Eigen::Quaterniond& q_BiBj_int,
                                Eigen::MatrixXd& J_xG,
                                Eigen::Matrix<double,6,3>& J_xTheta_i,
                                Eigen::Matrix<double,6,6>& cov_pose) const {
    const int nG = int(3 * ctrl_indices_.size());
    constexpr int kArcErrorIndex = 6;
    constexpr int kPathYawErrorIndex = 7;
    constexpr int kCtrlErrorOffset = 8;
    const int nX = kCtrlErrorOffset + nG;
    const double eps = 1e-9;

    p_int.setZero();
    q_BiBj_int = Eigen::Quaterniond::Identity();
    J_xG = Eigen::MatrixXd::Zero(6, nG);
    J_xTheta_i.setZero();

    Eigen::MatrixXd P = Eigen::MatrixXd::Zero(nX, nX);
    if(ctrl_point_std_ > 0.0 && nG > 0) {
      const double variance = ctrl_point_std_ * ctrl_point_std_;
      for(size_t i = 0; i < ctrl_indices_.size(); ++i) {
        P(kCtrlErrorOffset + 3 * int(i),
          kCtrlErrorOffset + 3 * int(i)) = variance;
        P(kCtrlErrorOffset + 3 * int(i) + 1,
          kCtrlErrorOffset + 3 * int(i) + 1) = variance;
        
      }
    }
    Eigen::Quaterniond q_cov = Eigen::Quaterniond::Identity();
    double path_yaw_rel = 0.0;

    for(const auto& inc : incs_) {
      const double ds = inc.ds;
      const double dpsi = inc.dyaw;
      const double s_mid_abs = s0_abs_ + inc.s_mid_rel;

      Eigen::Vector3d g_mid_W = Eigen::Vector3d::Zero();
      Eigen::Vector3d gp_mid_W = Eigen::Vector3d::Zero();
      Eigen::Vector3d gpp_mid_W = Eigen::Vector3d::Zero();
      int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
      double u_mid_scalar = 0.0;
      double path_yaw_mid = 0.0;
      double path_kappa_mid = 0.0;
      pathFrameAtIncrementMid(
          inc, path_yaw_rel, path_yaw_mid, path_kappa_mid);
      if(!evaluateSplineFieldsAtS(ctrl_vals, s_mid_abs, g_mid_W, gp_mid_W, gpp_mid_W,
                                  c0, c1, c2, c3, u_mid_scalar,
                                  path_yaw_mid, path_kappa_mid)) {
        path_yaw_rel += inc.dyaw;
        continue;
      }

      const Eigen::Matrix3d C_BiBk = q_BiBj_int.toRotationMatrix();
      const Eigen::Matrix3d C_BkW = C_BiBk.transpose() * C_BiW_ref;
      const Eigen::Vector3d a = C_BkW * gp_mid_W;
      const double gnorm = std::max(eps, g_mid_W.norm());

      const Eigen::Vector3d dtheta_Bk = wheelNormalIncrementDeltaTheta(
          ds, dpsi, C_BkW, g_mid_W, gp_mid_W);

      const Eigen::Matrix3d dR_half = expSO3(0.5 * dtheta_Bk);
      Eigen::Quaterniond q_mid = (q_BiBj_int * Eigen::Quaterniond(dR_half)).normalized();
      p_int += ds * q_mid.toRotationMatrix().col(0);

      q_BiBj_int = (q_BiBj_int * Eigen::Quaterniond(expSO3(dtheta_Bk))).normalized();

      // Covariance/Jacobian propagation (same model as exact reintegration path).
      const Eigen::Vector3d a_d = a;
      const Eigen::Vector3d g_d = g_mid_W;
      const Eigen::Vector3d gp_d = gp_mid_W;
      const Eigen::Vector3d gpp_d = gpp_mid_W;
      const double ds_d = ds;
      const double gnorm_d = gnorm;
      Eigen::Vector3d ddtheta_dds;
      ddtheta_dds << -(1.0 / gnorm_d) * a_d.y(),
                      (1.0 / gnorm_d) * a_d.x(),
                      0.0;

      Eigen::Vector3d dtheta_d;
      dtheta_d << ddtheta_dds.x() * ds_d,
                  ddtheta_dds.y() * ds_d,
                  dpsi;

      const Eigen::Vector3d e1(1.0, 0.0, 0.0);
      const Eigen::Vector3d e3(0.0, 0.0, 1.0);
      const Eigen::Matrix3d C_cov = q_cov.toRotationMatrix();
      const Eigen::Matrix3d R_half_cov = expSO3(0.5 * dtheta_d);
      const Eigen::Matrix3d C_mid_cov = C_cov * R_half_cov;
      const Eigen::Vector3d step_translation = e1 * ds_d;
      // The current orientation error acts before the midpoint rotation,
      // while an increment perturbation acts through Exp(theta/2).
      const Eigen::Matrix3d A_p_state_theta =
          -C_cov * skew3(R_half_cov * step_translation);
      const Eigen::Matrix3d J_mid =
          0.5 * rightJacobianSO3(0.5 * dtheta_d);
      const Eigen::Matrix3d A_p_dtheta =
          -C_mid_cov * skew3(step_translation) * J_mid;

      Eigen::Matrix<double,2,3> E;
      E << 0.0, -1.0, 0.0,
           1.0,  0.0, 0.0;

      Eigen::Matrix3d J_theta = Eigen::Matrix3d::Zero();
      // Internal preintegration error is right-multiplicative:
      // DeltaR <- DeltaR Exp(eta). Therefore a = R_pred^T g' obeys
      // da = [a]_x eta and d(dtheta_xy)/deta = (ds/||g||) E [a]_x.
      J_theta.block<2,3>(0,0) = (ds_d / gnorm_d) * E * skew3(a_d);
      const Eigen::Matrix3d Jr = rightJacobianSO3(dtheta_d);

      const Eigen::Vector2d Ea = E * a_d;
      const double gdotgp = g_d.dot(gp_d);
      const Eigen::Vector2d ERgpp = E * (C_BkW * gpp_d);
      const Eigen::Vector2d dtheta_ds_xy =
          ds_d * (-(gdotgp / (gnorm_d * gnorm_d * gnorm_d)) * Ea + (1.0 / gnorm_d) * ERgpp);
      Eigen::Vector3d A_s_theta = Eigen::Vector3d::Zero();
      A_s_theta.head<2>() = dtheta_ds_xy;

      // In path-slope mode n_s^W depends directly on both the shared
      // path-frame yaw and curvature:
      //   d n_s / d psi = e_z x n_s, d n_s / d kappa = e_z x n.
      Eigen::Vector3d J_theta_path_yaw = Eigen::Vector3d::Zero();
      Eigen::Vector3d J_theta_path_kappa = Eigen::Vector3d::Zero();
      {
        J_theta_path_yaw.head<2>() =
            (ds_d / gnorm_d) * E * C_BkW * e3.cross(gp_d);
        J_theta_path_kappa.head<2>() =
            (ds_d / gnorm_d) * E * C_BkW * e3.cross(g_d);
      }

      Eigen::Matrix<double,6,6> A_xx = Eigen::Matrix<double,6,6>::Identity();
      A_xx.block<3,3>(0,3) =
          A_p_state_theta + A_p_dtheta * J_theta;
      A_xx.block<3,3>(3,3) = expSO3(-dtheta_d) + Jr * J_theta;

      Eigen::Matrix<double,6,1> A_xs = Eigen::Matrix<double,6,1>::Zero();
      A_xs.block<3,1>(3,0) = Jr * A_s_theta;
      A_xs.block<3,1>(0,0) = A_p_dtheta * A_s_theta;

      Eigen::Matrix<double,6,2> B_x = Eigen::Matrix<double,6,2>::Zero();
      // Noise convention: true increment = measured increment - noise.
      // Midpoint translation includes both direct distance noise and the
      // induced angular-increment change through Exp(theta/2).
      Eigen::Vector3d dtheta_noise_ds = -ddtheta_dds;
      Eigen::Vector3d dtheta_noise_dyaw = -e3;
      if(std::abs(ds_d) > 1e-9) {
        // The midpoint query moves by -0.5*n_ds. Curvature
        // kappa=dyaw/ds contributes +kappa/ds*n_ds-dyaw_noise/ds,
        // and midpoint path yaw contributes -0.5*n_dyaw.
        dtheta_noise_ds +=
            -0.5 * A_s_theta
            + (path_kappa_mid / ds_d) * J_theta_path_kappa;
        dtheta_noise_dyaw +=
            -0.5 * J_theta_path_yaw
            - (1.0 / ds_d) * J_theta_path_kappa;
      }
      B_x.block<3,1>(0,0) =
          -C_mid_cov * e1 + A_p_dtheta * dtheta_noise_ds;
      B_x.block<3,1>(3,0) = Jr * dtheta_noise_ds;
      B_x.block<3,1>(0,1) = A_p_dtheta * dtheta_noise_dyaw;
      B_x.block<3,1>(3,1) = Jr * dtheta_noise_dyaw;

      Eigen::MatrixXd A_xG = Eigen::MatrixXd::Zero(6, nG);
      if(nG > 0) {
        const Eigen::MatrixXd J_theta_G = numericalIncrementCtrlJacobian(
            ctrl_vals, C_BkW, ds_d, s_mid_abs, path_yaw_mid, path_kappa_mid);
        const Eigen::MatrixXd F_theta_G = Jr * J_theta_G;
        A_xG.bottomRows(3) = F_theta_G;
        A_xG.topRows(3) = A_p_dtheta * J_theta_G;
      }

      // Direct dependence on the factor start orientation. PoseManifold uses
      // a left perturbation C_WBi <- Exp(delta_theta_i) C_WBi, hence
      // C_BiW <- C_BiW Exp(-delta_theta_i).
      Eigen::Matrix3d J_theta_start = Eigen::Matrix3d::Zero();
      J_theta_start.block<2,3>(0,0) =
          (ds_d / gnorm_d) * E * C_BkW * skew3(gp_d);
      const Eigen::Matrix3d F_theta_start = Jr * J_theta_start;
      Eigen::Matrix<double,6,3> A_xThetaStart = Eigen::Matrix<double,6,3>::Zero();
      A_xThetaStart.block<3,3>(3,0) = F_theta_start;
      A_xThetaStart.block<3,3>(0,0) =
          A_p_dtheta * J_theta_start;

      Eigen::Matrix<double,6,1> A_xPathYaw =
          Eigen::Matrix<double,6,1>::Zero();
      A_xPathYaw.block<3,1>(3,0) = Jr * J_theta_path_yaw;
      A_xPathYaw.block<3,1>(0,0) =
          A_p_dtheta * J_theta_path_yaw;

      double var_ds = std::max(1e-12, inc.var_ds);
      double var_dyaw = std::max(1e-12, inc.var_dyaw);
      double cov_ds_dyaw = inc.cov_ds_dyaw;
      const double lim = 0.999 * std::sqrt(var_ds * var_dyaw);
      if(cov_ds_dyaw > lim) cov_ds_dyaw = lim;
      if(cov_ds_dyaw < -lim) cov_ds_dyaw = -lim;

      Eigen::Matrix2d Q = Eigen::Matrix2d::Zero();
      Q(0,0) = var_ds;
      Q(1,1) = var_dyaw;
      Q(0,1) = cov_ds_dyaw;
      Q(1,0) = cov_ds_dyaw;
      if(Q.determinant() <= 1e-18) {
        Q.setZero();
        Q(0,0) = var_ds;
        Q(1,1) = var_dyaw;
      }

      Eigen::MatrixXd F = Eigen::MatrixXd::Identity(nX, nX);
      F.block<6,6>(0,0) = A_xx;
      F.block(0, kArcErrorIndex, 6, 1) = A_xs;
      F.block(0, kPathYawErrorIndex, 6, 1) = A_xPathYaw;
      if(nG > 0) {
        F.block(0, kCtrlErrorOffset, 6, nG) = A_xG;
      }

      Eigen::MatrixXd G = Eigen::MatrixXd::Zero(nX, 2);
      G.block<6,2>(0,0) = B_x;
      G(kArcErrorIndex,0) = -1.0;
      G(kPathYawErrorIndex,1) = -1.0;


      P = F * P * F.transpose() + G * Q * G.transpose();
      J_xG = A_xx * J_xG + A_xG;
      J_xTheta_i = A_xx * J_xTheta_i + A_xThetaStart;
      q_cov = (q_cov * Eigen::Quaterniond(expSO3(dtheta_d))).normalized();
      path_yaw_rel += inc.dyaw;
    }

    cov_pose = P.topLeftCorner<6,6>();
    return true;
  }

  // Step 3 diagnostic: re-integrate at the given ctrl/pose state, gather
  // per-step ground-normal coupling magnitudes and the propagated covariance.
  // Does NOT touch the cached state; safe to call independently.
  bool evaluateForLogging(const std::vector<Eigen::Vector3d>& ctrl_vals,
                          const Eigen::Matrix3d& C_BiW_ref,
                          LogRecord& out) const {
    Eigen::Vector3d p_int = Eigen::Vector3d::Zero();
    Eigen::Quaterniond q_int = Eigen::Quaterniond::Identity();
    Eigen::MatrixXd J_xG;
    Eigen::Matrix<double,6,3> J_xTheta_i;
    Eigen::Matrix<double, 6, 6> cov_pose_local = Eigen::Matrix<double, 6, 6>::Zero();
    if(!integrateAtControlPoints(ctrl_vals, C_BiW_ref, p_int, q_int, J_xG, J_xTheta_i, cov_pose_local)) {
      return false;
    }

    out.n_incs = int(incs_.size());
    out.n_ctrl = int(ctrl_indices_.size());
    out.s0_abs = s0_abs_;

    double s_total = 0.0, yaw_total = 0.0;
    for(const auto& inc : incs_) {
      s_total += inc.ds;
      yaw_total += inc.dyaw;
    }
    out.s_total = s_total;
    out.yaw_total_rad = yaw_total;
    out.p_int = p_int;
    out.q_int = q_int;

    const Eigen::Matrix3d R = q_int.toRotationMatrix();
    const double sy = std::sqrt(R(0, 0) * R(0, 0) + R(1, 0) * R(1, 0));
    if(sy > 1e-9) {
      out.droll_total_rad = std::atan2(R(2, 1), R(2, 2));
      out.dpitch_total_rad = std::atan2(-R(2, 0), sy);
      out.dyaw_total_rad = std::atan2(R(1, 0), R(0, 0));
    } else {
      out.droll_total_rad = std::atan2(-R(1, 2), R(1, 1));
      out.dpitch_total_rad = std::atan2(-R(2, 0), sy);
      out.dyaw_total_rad = 0.0;
    }

    // Per-step spline coupling: re-walk integration with same model.
    double sum_g = 0.0, sum_omega = 0.0, max_omega = 0.0;
    double sum_dpitch = 0.0, sum_droll = 0.0;
    int n_eval = 0;
    Eigen::Quaterniond q_curr = Eigen::Quaterniond::Identity();
    double path_yaw_rel_log = 0.0;
    for(const auto& inc : incs_) {
      Eigen::Vector3d g, gp, gpp;
      int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
      double u_scalar = 0.0;
      double path_yaw_mid = 0.0;
      double path_kappa_mid = 0.0;
      pathFrameAtIncrementMid(
          inc, path_yaw_rel_log, path_yaw_mid, path_kappa_mid);
      if(!evaluateSplineFieldsAtS(ctrl_vals, s0_abs_ + inc.s_mid_rel, g, gp, gpp,
                                  c0, c1, c2, c3, u_scalar,
                                  path_yaw_mid, path_kappa_mid)) {
        path_yaw_rel_log += inc.dyaw;
        continue;
      }
      const double gnorm = std::max(1e-9, g.norm());
      const Eigen::Matrix3d C_BiBk = q_curr.toRotationMatrix();
      const Eigen::Matrix3d C_BkW = C_BiBk.transpose() * C_BiW_ref;
      const Eigen::Vector3d a = C_BkW * gp;
      Eigen::Vector3d dtheta_Bk;
      dtheta_Bk << -(inc.ds / gnorm) * a.y(),
                    (inc.ds / gnorm) * a.x(),
                    inc.dyaw;
      sum_g += gnorm;
      const double omega_xy = std::sqrt(dtheta_Bk(0) * dtheta_Bk(0)
                                        + dtheta_Bk(1) * dtheta_Bk(1));
      sum_omega += omega_xy;
      max_omega = std::max(max_omega, omega_xy);
      // Signed accumulation follows the body angular increment [roll,pitch,yaw].
      // (Use the body-frame components directly so the sign reflects the spline drive.)
      sum_droll += dtheta_Bk(0);
      sum_dpitch += dtheta_Bk(1);
      ++n_eval;
      q_curr = (q_curr * Eigen::Quaterniond(expSO3(dtheta_Bk))).normalized();
      path_yaw_rel_log += inc.dyaw;
    }
    if(n_eval > 0) {
      out.mean_g_norm = sum_g / double(n_eval);
      out.mean_omega_xy_rad = sum_omega / double(n_eval);
    }
    out.max_omega_xy_rad = max_omega;
    out.sum_dpitch_step_rad = sum_dpitch;
    out.sum_droll_step_rad = sum_droll;

    out.cov_pose = cov_pose_local;
    out.cov_floor = cov_floor_;
    Eigen::Matrix<double, 6, 6> cov_total = cov_pose_local + cov_floor_;
    cov_total = 0.5 * (cov_total + cov_total.transpose());
    cov_total.diagonal().array() += 1e-12;
    out.cov_total = cov_total;
    out.sqrt_info = sqrtInfoFromCovariance6(cov_total, sqrt_info_const_);
    return true;
  }

  bool getCacheData(const std::vector<Eigen::Vector3d>& ctrl_vals,
                    const Eigen::Matrix3d& C_BiW_ref,
                    CacheData& out) const {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    bool need_refresh = !cache_.valid || cache_.ctrl_hat.size() != ctrl_vals.size();
    if(!need_refresh) {
      double max_dg = 0.0;
      for(size_t i = 0; i < ctrl_vals.size(); ++i) {
        max_dg = std::max(max_dg, (ctrl_vals[i] - cache_.ctrl_hat[i]).norm());
      }
      const Eigen::Matrix3d dR = cache_.C_BiW_hat.transpose() * C_BiW_ref;
      const double tr = std::max(-1.0, std::min(3.0, dR.trace()));
      const double c = std::max(-1.0, std::min(1.0, 0.5 * (tr - 1.0)));
      const double dtheta = std::acos(c);
      need_refresh = (max_dg > cache_refresh_dg_norm_) || (dtheta > 0.03);
    }

    if(need_refresh) {
      Eigen::Vector3d p_hat = Eigen::Vector3d::Zero();
      Eigen::Quaterniond q_hat = Eigen::Quaterniond::Identity();
      Eigen::MatrixXd J_xG;
      Eigen::Matrix<double,6,6> cov_pose = Eigen::Matrix<double,6,6>::Zero();
      Eigen::Matrix<double,6,3> J_xTheta_i;
      if(!integrateAtControlPoints(ctrl_vals, C_BiW_ref, p_hat, q_hat, J_xG, J_xTheta_i, cov_pose)) {
        cache_.valid = false;
        return false;
      }
      cache_.ctrl_hat = ctrl_vals;
      cache_.C_BiW_hat = C_BiW_ref;
      cache_.p_hat = p_hat;
      cache_.q_hat = q_hat.normalized();
      cache_.J_p_G = J_xG.topRows(3);
      cache_.J_p_theta_i = J_xTheta_i.topRows(3);
      cache_.J_r_theta_i = J_xTheta_i.bottomRows(3);
      cache_.J_r_G = J_xG.bottomRows(3);
      cache_.cov_pose = cov_pose;

      Eigen::Matrix<double,6,6> cov_total = cache_.cov_pose + cov_floor_;
      cov_total = 0.5 * (cov_total + cov_total.transpose());
      cov_total.diagonal().array() += 1e-12;
      cache_.sqrt_info = sqrtInfoFromCovariance6(cov_total, sqrt_info_const_);
      cache_.valid = true;
    }

    out = cache_;
    return cache_.valid;
  }

  template <typename T>
  bool operator()(T const* const* parameters, T* residuals) const {
    // parameter blocks:
    // 0: pose_i (7), 1: pose_j (7), 2..: control points (3) in ctrl_indices_ order.
    const T* const pose_i = parameters[0];
    const T* const pose_j = parameters[1];

    // Pose layout: [rx, ry, rz, qx, qy, qz, qw]
    Eigen::Matrix<T,3,1> r_WSi(pose_i[0], pose_i[1], pose_i[2]);
    Eigen::Quaternion<T> q_WSi(pose_i[6], pose_i[3], pose_i[4], pose_i[5]);
    q_WSi.normalize();

    Eigen::Matrix<T,3,1> r_WSj(pose_j[0], pose_j[1], pose_j[2]);
    Eigen::Quaternion<T> q_WSj(pose_j[6], pose_j[3], pose_j[4], pose_j[5]);
    q_WSj.normalize();

    const Eigen::Matrix<T,3,1> r_SB = r_SB_.cast<T>();
    const Eigen::Quaternion<T> q_SB(T(q_SB_.w()), T(q_SB_.x()), T(q_SB_.y()), T(q_SB_.z()));
    const Eigen::Matrix<T,3,3> C_WSi = q_WSi.toRotationMatrix();
    const Eigen::Matrix<T,3,3> C_WSj = q_WSj.toRotationMatrix();
    const Eigen::Matrix<T,3,3> C_SB  = q_SB.toRotationMatrix();

    // Compose T_WB = T_WS * T_SB
    const Eigen::Matrix<T,3,1> r_WBi = r_WSi + C_WSi * r_SB;
    const Eigen::Matrix<T,3,1> r_WBj = r_WSj + C_WSj * r_SB;
    const Eigen::Matrix<T,3,3> C_WBi = C_WSi * C_SB;
    const Eigen::Matrix<T,3,3> C_WBj = C_WSj * C_SB;

    // Predicted relative in body i: T_BiBj = T_WBi^{-1} * T_WBj
    const Eigen::Matrix<T,3,3> C_BiW  = C_WBi.transpose();
    const Eigen::Matrix<T,3,3> C_BiBj_pred = C_BiW * C_WBj;
    const Eigen::Matrix<T,3,1> r_BiBj_pred = C_BiW * (r_WBj - r_WBi);
    const Eigen::Quaternion<T> q_BiBj_pred(C_BiBj_pred);

    // Optional cache + first-order correction mode (IMU bias-correction style):
    //   DeltaR(theta_i,G) ~= DeltaR_hat * Exp(J_R,theta*delta_theta_i + J_R,G*deltaG)
    //   Deltap(theta_i,G) ~= Deltap_hat + J_p,theta*delta_theta_i + J_p,G*deltaG
    // delta_theta_i follows PoseManifold's left world-frame perturbation.
    if(use_cache_correction_) {
      std::vector<Eigen::Vector3d> ctrl_vals;
      ctrl_vals.reserve(ctrl_indices_.size());
      for(size_t i = 0; i < ctrl_indices_.size(); ++i) {
        const T* const c = parameters[2 + i];
        ctrl_vals.emplace_back(scalarPart(c[0]), scalarPart(c[1]), scalarPart(c[2]));
      }
      Eigen::Matrix3d C_BiW_ref = Eigen::Matrix3d::Zero();
      for(int rr = 0; rr < 3; ++rr) {
        for(int cc = 0; cc < 3; ++cc) {
          C_BiW_ref(rr, cc) = scalarPart(C_BiW(rr, cc));
        }
      }

      CacheData cache_local;
      if(getCacheData(ctrl_vals, C_BiW_ref, cache_local)) {
        const int nG = int(3 * ctrl_indices_.size());
        Eigen::Matrix<T,Eigen::Dynamic,1> deltaG(nG);
        for(size_t i = 0; i < ctrl_indices_.size(); ++i) {
          const T* const c = parameters[2 + i];
          deltaG(3 * int(i) + 0) = c[0] - T(cache_local.ctrl_hat[i].x());
          deltaG(3 * int(i) + 1) = c[1] - T(cache_local.ctrl_hat[i].y());
          deltaG(3 * int(i) + 2) = c[2] - T(cache_local.ctrl_hat[i].z());
        }

        Eigen::Matrix<T,3,1> p_int = cache_local.p_hat.cast<T>();
        Eigen::Quaternion<T> q_int(T(cache_local.q_hat.w()),
                                   T(cache_local.q_hat.x()),
                                   T(cache_local.q_hat.y()),
                                   T(cache_local.q_hat.z()));
        // C_BiW^T * C_BiW_hat = R_WBi * R_WBi_hat^T, i.e. the
        // world-frame left delta required by PoseManifold's retraction.
        const Eigen::Matrix<T,3,3> C_start_delta =
            C_BiW.transpose() * cache_local.C_BiW_hat.cast<T>();
        Eigen::Quaternion<T> q_start_delta(C_start_delta);
        const Eigen::Matrix<T,3,1> deltaThetaI = logSO3Quaternion(q_start_delta);
        p_int += cache_local.J_p_theta_i.cast<T>() * deltaThetaI;
        Eigen::Matrix<T,3,1> dphi =
            cache_local.J_r_theta_i.cast<T>() * deltaThetaI;

        if(nG > 0) {
          p_int += cache_local.J_p_G.cast<T>() * deltaG;
          dphi += cache_local.J_r_G.cast<T>() * deltaG;
        }
        q_int = q_int * Eigen::Quaternion<T>(expSO3(dphi));
        q_int.normalize();

        const T eps = T(1e-9);
        // Same split residual convention as exact path (Bi-frame translation delta + LogSO3 rotation).
        const Eigen::Matrix<T,3,1> t_err = r_BiBj_pred - p_int;
        Eigen::Quaternion<T> q_err = q_int.conjugate() * q_BiBj_pred;
        q_err.normalize();
        auto logSO3 = [&](Eigen::Quaternion<T> q) -> Eigen::Matrix<T,3,1> {
          if(q.w() < T(0.0)) {
            q.coeffs() *= T(-1.0);
          }
          q.normalize();
          const Eigen::Matrix<T,3,1> v = q.vec();
          const T w = q.w();
          const T nv = v.norm();
          if(scalarPart(nv) < 1e-12) {
            // Small-angle Log map: log(q) ~= 2*v.
            return T(2.0) * v;
          }
          const T theta = T(2.0) * ::ceres::atan2(nv, w);
          return (theta / (nv + eps)) * v;
        };
        const Eigen::Matrix<T,3,1> r_err = logSO3(q_err);
        Eigen::Matrix<T,6,1> e;
        e.template head<3>() = t_err;
        e.template tail<3>() = r_err;

        const Eigen::Matrix<T,6,6> sqrt_info = cache_local.sqrt_info.cast<T>();
        Eigen::Map<Eigen::Matrix<T,6,1>> res(residuals);
        res = sqrt_info * e;
        return true;
      }
    }

    // Helper: get control point pointer (T[3]) by global idx.
    auto cp = [&](int gidx) -> const T* {
      auto it = ctrl_to_local_.find(gidx);
      if(it == ctrl_to_local_.end()) return nullptr;
      const int local = it->second;
      return parameters[2 + local];
    };

    auto eval_g_and_gprime = [&](const T& s_abs,
                                 Eigen::Matrix<T,3,1>& g_raw,
                                 Eigen::Matrix<T,3,1>& gprime,
                                 Eigen::Matrix<T,3,1>& g2prime,
                                 int& c0, int& c1, int& c2, int& c3,
                                 double& u_scalar,
                                 double path_yaw_rad = 0.0,
                                 double path_kappa_1pm = 0.0) -> bool {
      // compute k,u in a way that works for both double and Jet:
      // The knot index only needs the scalar part; treat it as constant wrt differentiation.
      const T t = s_abs / T(knot_ds_m_);
      const double t_scalar = scalarPart(t);
      const int k = int(std::floor(t_scalar));
      const T u = t - T(double(k));
      c0 = std::max(0, k - 1);
      c1 = std::max(0, k);
      c2 = std::max(0, k + 1);
      c3 = std::max(0, k + 2);
      u_scalar = scalarPart(u);
      const T* const p0 = cp(c0);
      const T* const p1 = cp(c1);
      const T* const p2 = cp(c2);
      const T* const p3 = cp(c3);
      if(!(p0 && p1 && p2 && p3)) {
        return false;
      }
      evalWheelNormalSplineFieldsAtSegment(
          u, p0, p1, p2, p3, knot_ds_m_,
          path_yaw_rad, path_kappa_1pm,
          g_raw, gprime, &g2prime);
      return true;
    };

    // Integrate in B_i frame using the derived model:
    //   omega_12 = (ds/||g||) * e12^T [e3]_x R^T g'(s),  omega_3 = dpsi
    // where g(s), g'(s) are the (possibly non-unit) spline field and its arc-length derivative.
    const T eps = T(1e-9);
    Eigen::Matrix<T,3,1> p_int = Eigen::Matrix<T,3,1>::Zero();
    Eigen::Quaternion<T> q_BiBk(T(1.0), T(0.0), T(0.0), T(0.0)); // C_BiBk

    // Error-state covariance with explicit F_{theta,G} and optional distance state delta-s:
    // chi = [dp(3), dtheta(3), ds(1), dG(3N)].
    const int nG = int(3 * ctrl_indices_.size());
    constexpr int kArcErrorIndex = 6;
    constexpr int kPathYawErrorIndex = 7;
    constexpr int kCtrlErrorOffset = 8;
    const int nX = kCtrlErrorOffset + nG;
    Eigen::MatrixXd P = Eigen::MatrixXd::Zero(nX, nX);
    if(ctrl_point_std_ > 0.0 && nG > 0) {
      const double variance = ctrl_point_std_ * ctrl_point_std_;
      for(size_t i = 0; i < ctrl_indices_.size(); ++i) {
        P(kCtrlErrorOffset + 3 * int(i),
          kCtrlErrorOffset + 3 * int(i)) = variance;
        P(kCtrlErrorOffset + 3 * int(i) + 1,
          kCtrlErrorOffset + 3 * int(i) + 1) = variance;
        
      }
    }
    std::vector<Eigen::Vector3d> ctrl_vals_cov;
    ctrl_vals_cov.reserve(ctrl_indices_.size());
    for(size_t i = 0; i < ctrl_indices_.size(); ++i) {
      const T* const c = parameters[2 + i];
      ctrl_vals_cov.emplace_back(
          scalarPart(c[0]), scalarPart(c[1]), scalarPart(c[2]));
    }
    Eigen::Quaterniond q_cov = Eigen::Quaterniond::Identity();
    double path_yaw_rel = 0.0;

    for(const auto& inc : incs_) {
      const T ds = T(inc.ds);
      const T dpsi = T(inc.dyaw);
      const T s_mid_abs = T(s0_abs_ + inc.s_mid_rel);
      Eigen::Matrix<T,3,1> g_mid_W = Eigen::Matrix<T,3,1>::Zero();
      Eigen::Matrix<T,3,1> gprime_mid_W = Eigen::Matrix<T,3,1>::Zero();
      Eigen::Matrix<T,3,1> g2prime_mid_W = Eigen::Matrix<T,3,1>::Zero();
      int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
      double u_mid_scalar = 0.0;
      double path_yaw_mid = 0.0;
      double path_kappa_mid = 0.0;
      pathFrameAtIncrementMid(
          inc, path_yaw_rel, path_yaw_mid, path_kappa_mid);
      if(!eval_g_and_gprime(s_mid_abs, g_mid_W, gprime_mid_W, g2prime_mid_W,
                            c0, c1, c2, c3, u_mid_scalar,
                            path_yaw_mid, path_kappa_mid)) {
        path_yaw_rel += inc.dyaw;
        continue;
      }

      const Eigen::Matrix<T,3,3> C_BiBk = q_BiBk.toRotationMatrix();
      const Eigen::Matrix<T,3,3> C_BkW = C_BiBk.transpose() * C_BiW;
      const Eigen::Matrix<T,3,1> a = C_BkW * gprime_mid_W; // a = R^T g'(s)
      const T gnorm = g_mid_W.norm() + eps;

      const Eigen::Matrix<T,3,1> dtheta_Bk =
          wheelNormalIncrementDeltaTheta(
              ds, dpsi, C_BkW, g_mid_W, gprime_mid_W);

      // Mid-point translation: p += C_mid * [ds,0,0]
      const Eigen::Matrix<T,3,3> dR_half = expSO3(T(0.5) * dtheta_Bk);
      Eigen::Quaternion<T> dq_half(dR_half);
      Eigen::Quaternion<T> q_BiBk_mid = q_BiBk * dq_half;
      q_BiBk_mid.normalize();
      p_int += ds * q_BiBk_mid.toRotationMatrix().col(0);

      // Orientation update: C_{k+1} = C_k * Exp(dtheta_Bk)
      const Eigen::Matrix<T,3,3> dR = expSO3(dtheta_Bk);
      Eigen::Quaternion<T> dq(dR);
      q_BiBk = q_BiBk * dq;
      q_BiBk.normalize();

      // -------------------------------------------------------------
      // Discrete error-state covariance propagation:
      // chi = [dp, dtheta, ds, dG], noise n = [n_ds, n_dyaw].
      // -------------------------------------------------------------
      const double ds_d = inc.ds;
      const double gnorm_d = std::max(1e-9, scalarPart(gnorm));
      const Eigen::Vector3d a_d(scalarPart(a.x()), scalarPart(a.y()), scalarPart(a.z()));
      const Eigen::Vector3d g_d(scalarPart(g_mid_W.x()), scalarPart(g_mid_W.y()), scalarPart(g_mid_W.z()));
      const Eigen::Vector3d gp_d(scalarPart(gprime_mid_W.x()), scalarPart(gprime_mid_W.y()), scalarPart(gprime_mid_W.z()));
      const Eigen::Vector3d gpp_d(scalarPart(g2prime_mid_W.x()), scalarPart(g2prime_mid_W.y()), scalarPart(g2prime_mid_W.z()));

      Eigen::Vector3d ddtheta_dds;
      ddtheta_dds << -(1.0 / gnorm_d) * a_d.y(),
                      (1.0 / gnorm_d) * a_d.x(),
                      0.0;
      Eigen::Vector3d dtheta_d;
      dtheta_d << ddtheta_dds.x() * ds_d,
                  ddtheta_dds.y() * ds_d,
                  inc.dyaw;

      const Eigen::Vector3d e1(1.0, 0.0, 0.0);
      const Eigen::Vector3d e3(0.0, 0.0, 1.0);
      const Eigen::Matrix3d C_cov = q_cov.toRotationMatrix();
      const Eigen::Matrix3d R_half_cov = expSO3(0.5 * dtheta_d);
      const Eigen::Matrix3d C_mid_cov = C_cov * R_half_cov;
      const Eigen::Vector3d step_translation = e1 * ds_d;
      // The current orientation error acts before the midpoint rotation,
      // while an increment perturbation acts through Exp(theta/2).
      const Eigen::Matrix3d A_p_state_theta =
          -C_cov * skew3(R_half_cov * step_translation);
      const Eigen::Matrix3d J_mid =
          0.5 * rightJacobianSO3(0.5 * dtheta_d);
      const Eigen::Matrix3d A_p_dtheta =
          -C_mid_cov * skew3(step_translation) * J_mid;

      Eigen::Matrix<double,2,3> E;
      E << 0.0, -1.0, 0.0,
           1.0,  0.0, 0.0;
      Eigen::Matrix3d C_BkW_d = Eigen::Matrix3d::Zero();
      for(int rr = 0; rr < 3; ++rr) {
        for(int cc = 0; cc < 3; ++cc) {
          C_BkW_d(rr,cc) = scalarPart(C_BkW(rr,cc));
        }
      }

      // A_{phi,k} block (feedback term from normal-model omega).
      Eigen::Matrix3d J_theta = Eigen::Matrix3d::Zero();
      // Right perturbation consistency (same as cached integration path).
      J_theta.block<2,3>(0,0) = (ds_d / gnorm_d) * E * skew3(a_d);
      const Eigen::Matrix3d Jr = rightJacobianSO3(dtheta_d);

      // A_s block: d(dtheta)/d(delta-s), from the chain on g(s), g'(s), g''(s).
      const Eigen::Vector2d Ea = E * a_d;
      const double gdotgp = g_d.dot(gp_d);
      const Eigen::Vector2d ERgpp = E * (C_BkW_d * gpp_d);
      const Eigen::Vector2d dtheta_ds_xy =
          ds_d * (-(gdotgp / (gnorm_d * gnorm_d * gnorm_d)) * Ea + (1.0 / gnorm_d) * ERgpp);
      Eigen::Vector3d A_s_theta = Eigen::Vector3d::Zero();
      A_s_theta.head<2>() = dtheta_ds_xy;

      Eigen::Vector3d J_theta_path_yaw = Eigen::Vector3d::Zero();
      Eigen::Vector3d J_theta_path_kappa = Eigen::Vector3d::Zero();
      {
        J_theta_path_yaw.head<2>() =
            (ds_d / gnorm_d) * E * C_BkW_d * e3.cross(gp_d);
        J_theta_path_kappa.head<2>() =
            (ds_d / gnorm_d) * E * C_BkW_d * e3.cross(g_d);
      }

      Eigen::Matrix<double,6,6> A_xx = Eigen::Matrix<double,6,6>::Identity();
      A_xx.block<3,3>(0,3) =
          A_p_state_theta + A_p_dtheta * J_theta;
      A_xx.block<3,3>(3,3) = expSO3(-dtheta_d) + Jr * J_theta;

      Eigen::Matrix<double,6,1> A_xs = Eigen::Matrix<double,6,1>::Zero();
      A_xs.block<3,1>(3,0) = Jr * A_s_theta;
      A_xs.block<3,1>(0,0) = A_p_dtheta * A_s_theta;

      Eigen::Matrix<double,6,2> B_x = Eigen::Matrix<double,6,2>::Zero();
      // Noise convention: true increment = measured increment - noise.
      Eigen::Vector3d dtheta_noise_ds = -ddtheta_dds;
      Eigen::Vector3d dtheta_noise_dyaw = -e3;
      if(std::abs(ds_d) > 1e-9) {
        // The midpoint query moves by -0.5*n_ds. Curvature
        // kappa=dyaw/ds contributes +kappa/ds*n_ds-dyaw_noise/ds,
        // and midpoint path yaw contributes -0.5*n_dyaw.
        dtheta_noise_ds +=
            -0.5 * A_s_theta
            + (path_kappa_mid / ds_d) * J_theta_path_kappa;
        dtheta_noise_dyaw +=
            -0.5 * J_theta_path_yaw
            - (1.0 / ds_d) * J_theta_path_kappa;
      }
      B_x.block<3,1>(0,0) =
          -C_mid_cov * e1 + A_p_dtheta * dtheta_noise_ds;
      B_x.block<3,1>(3,0) = Jr * dtheta_noise_ds;
      B_x.block<3,1>(0,1) = A_p_dtheta * dtheta_noise_dyaw;
      B_x.block<3,1>(3,1) = Jr * dtheta_noise_dyaw;

      // Explicit F_{theta,G} contribution (active 4 control points per cubic segment).
      Eigen::MatrixXd A_xG = Eigen::MatrixXd::Zero(6, nG);
      if(nG > 0) {
        const Eigen::MatrixXd J_theta_G = numericalIncrementCtrlJacobian(
            ctrl_vals_cov, C_BkW_d, ds_d, s0_abs_ + inc.s_mid_rel,
            path_yaw_mid, path_kappa_mid);
        const Eigen::MatrixXd F_theta_G = Jr * J_theta_G;
        A_xG.bottomRows(3) = F_theta_G;
        A_xG.topRows(3) = A_p_dtheta * J_theta_G;
      }

      Eigen::Matrix<double,6,1> A_xPathYaw =
          Eigen::Matrix<double,6,1>::Zero();
      A_xPathYaw.block<3,1>(3,0) = Jr * J_theta_path_yaw;
      A_xPathYaw.block<3,1>(0,0) =
          A_p_dtheta * J_theta_path_yaw;

      double var_ds = std::max(1e-12, inc.var_ds);
      double var_dyaw = std::max(1e-12, inc.var_dyaw);
      double cov_ds_dyaw = inc.cov_ds_dyaw;
      const double lim = 0.999 * std::sqrt(var_ds * var_dyaw);
      if(cov_ds_dyaw > lim) cov_ds_dyaw = lim;
      if(cov_ds_dyaw < -lim) cov_ds_dyaw = -lim;

      Eigen::Matrix2d Q = Eigen::Matrix2d::Zero();
      Q(0,0) = var_ds;
      Q(1,1) = var_dyaw;
      Q(0,1) = cov_ds_dyaw;
      Q(1,0) = cov_ds_dyaw;
      if(Q.determinant() <= 1e-18) {
        Q.setZero();
        Q(0,0) = var_ds;
        Q(1,1) = var_dyaw;
      }

      Eigen::MatrixXd F = Eigen::MatrixXd::Identity(nX, nX);
      F.block<6,6>(0,0) = A_xx;
      F.block(0, kArcErrorIndex, 6, 1) = A_xs;
      F.block(0, kPathYawErrorIndex, 6, 1) = A_xPathYaw;
      if(nG > 0) {
        F.block(0, kCtrlErrorOffset, 6, nG) = A_xG;
      }

      Eigen::MatrixXd G = Eigen::MatrixXd::Zero(nX, 2);
      G.block<6,2>(0,0) = B_x;
      G(kArcErrorIndex,0) = -1.0; // delta-s_{k+1} = delta-s_k - n_ds
      G(kPathYawErrorIndex,1) = -1.0; // delta-psi_F accumulates yaw noise


      P = F * P * F.transpose() + G * Q * G.transpose();

      q_cov = q_cov * Eigen::Quaterniond(expSO3(dtheta_d));
      q_cov.normalize();
      path_yaw_rel += inc.dyaw;
    }

    const Eigen::Matrix<T,3,3> C_BiBj_int = q_BiBk.toRotationMatrix();
    const Eigen::Quaternion<T> q_BiBj_int(C_BiBj_int);

    // Residual convention (Forster-style split residual, not full SE(3) log):
    // - translation: Bi-frame delta difference  (r_pred - p_int)
    // - rotation:    LogSO3(R_int^T * R_pred)
    const Eigen::Matrix<T,3,1> t_err = r_BiBj_pred - p_int;
    Eigen::Quaternion<T> q_err = q_BiBj_int.conjugate() * q_BiBj_pred;
    q_err.normalize();
    // rotation residual: LogSO3(q_err)
    auto logSO3 = [&](Eigen::Quaternion<T> q) -> Eigen::Matrix<T,3,1> {
      // ensure shortest arc
      if(q.w() < T(0.0)) {
        q.coeffs() *= T(-1.0);
      }
      q.normalize();
      const Eigen::Matrix<T,3,1> v = q.vec();
      const T w = q.w();
      const T nv = v.norm();
      if(scalarPart(nv) < 1e-12) {
        // Small-angle Log map: log(q) ~= 2*v.
        return T(2.0) * v;
      }
      const T theta = T(2.0) * ::ceres::atan2(nv, w);
      return (theta / (nv + eps)) * v;
    };
    const Eigen::Matrix<T,3,1> r_err = logSO3(q_err);

    Eigen::Matrix<T,6,1> e;
    e.template head<3>() = t_err;
    e.template tail<3>() = r_err;

    // Use propagated covariance + floor covariance from external information.
    Eigen::Matrix<double,6,6> cov_total = P.topLeftCorner<6,6>() + cov_floor_;
    cov_total = 0.5 * (cov_total + cov_total.transpose());
    cov_total.diagonal().array() += 1e-12;
    const Eigen::Matrix<double,6,6> sqrt_info_d =
        sqrtInfoFromCovariance6(cov_total, sqrt_info_const_);

    const Eigen::Matrix<T,6,6> sqrt_info = sqrt_info_d.cast<T>();
    Eigen::Map<Eigen::Matrix<T,6,1>> res(residuals);
    res = sqrt_info * e;
    return true;
  }

  static ::ceres::CostFunction* Create(const std::vector<int>& ctrl_indices,
                                       const std::vector<Inc>& incs,
                                       double s0_abs,
                                       double knot_ds_m,
                                       const Eigen::Matrix<double,6,6>& information,
                                       double ctrl_point_std,
                                       bool use_cache_correction,
                                       double cache_refresh_dg_norm,
                                       const Eigen::Vector3d& r_SB,
                                       const Eigen::Quaterniond& q_SB,
                                       double path_yaw0_rad = 0.0) {
    auto* fun = new WheelManifoldPreintBsplineFunctor(
        ctrl_indices, incs, s0_abs, knot_ds_m, information, ctrl_point_std,
        use_cache_correction, cache_refresh_dg_norm, r_SB, q_SB, path_yaw0_rad);
    auto* cost = new ::ceres::DynamicAutoDiffCostFunction<WheelManifoldPreintBsplineFunctor>(fun);
    cost->SetNumResiduals(6);
    cost->AddParameterBlock(7); // pose_i
    cost->AddParameterBlock(7); // pose_j

    for(size_t i = 0; i < ctrl_indices.size(); ++i) {
      cost->AddParameterBlock(3);
    }

    return cost;
  }

  std::vector<int> ctrl_indices_;
  std::vector<Inc> incs_;
  double s0_abs_ = 0.0;
  double knot_ds_m_ = 0.5;
  Eigen::Matrix<double,6,6> sqrt_info_const_;
  Eigen::Matrix<double,6,6> cov_floor_;
  double ctrl_point_std_ = 0.0;
  bool use_cache_correction_ = false;
  double cache_refresh_dg_norm_ = 0.05;
  Eigen::Vector3d r_SB_;
  Eigen::Quaterniond q_SB_;
  double path_yaw0_rad_ = 0.0;
  std::unordered_map<int,int> ctrl_to_local_;

  mutable CacheData cache_;
  mutable std::mutex cache_mutex_;
};

// ---------------------------------------------------------------------------
// Analytic-Jacobian wheel-normal preintegration factor (J1, 2026-08-18).
// One double-typed reintegration per Evaluate (reusing the functor's
// integrateAtControlPoints J_xG / J_xTheta_i / covariance machinery) replaces
// the DynamicAutoDiff stripe loop (~K/4 templated reintegrations).
// Pose blocks follow the owner-audited closed forms:
//   dt/dth_i = C_WBi^T [r_WBj - r_i]_x   (combined, sign-corrected)
// sqrt_info is treated as constant w.r.t. differentiation (identical to the
// autodiff path, which builds it from scalar parts).
// Validation: env OKVIS_JAC_CHECK=1 compares block-wise vs autodiff at add
// time (nonzero residuals, live states, per-block Frobenius reporting).
// ---------------------------------------------------------------------------
class WheelPreintAnalyticCost : public ::ceres::CostFunction {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  WheelPreintAnalyticCost(std::shared_ptr<WheelManifoldPreintBsplineFunctor> fun,
                          size_t nCtrl)
      : fun_(std::move(fun)) {
    set_num_residuals(6);
    mutable_parameter_block_sizes()->push_back(7);
    mutable_parameter_block_sizes()->push_back(7);
    for(size_t i = 0; i < nCtrl; ++i) {
      mutable_parameter_block_sizes()->push_back(3);
    }

  }

  static Eigen::Matrix3d jrInv(const Eigen::Vector3d& phi) {
    const double th = phi.norm();
    const Eigen::Matrix3d W = skew3(phi);
    if(th < 1e-7) {
      return Eigen::Matrix3d::Identity() + 0.5 * W + (1.0 / 12.0) * W * W;
    }
    return Eigen::Matrix3d::Identity() + 0.5 * W +
        (1.0 / (th * th) - (1.0 + std::cos(th)) / (2.0 * th * std::sin(th))) * W * W;
  }



  // ------------------------------------------------------------------
  // J5 cached serving (2026-08-19): between analytic refreshes, serve
  // first-order-corrected residuals (2vec(hemi) chart, F1) and constant
  // cached Jacobians (F5). Multi-axis refresh trigger (dG, dtheta) with
  // measured-curvature bounds (F4: c2_G=0.252, c2_TH=1e-5 whitened).
  // Pose-i block = prediction (J1, sign-corrected) + correction (F2) SUM.
  // ------------------------------------------------------------------
  struct J5Cache {
    bool valid = false;
    std::vector<Eigen::Vector3d> G_ref;
    Eigen::Quaterniond q_i_ref;       // q_WBi at linearization
    Eigen::Matrix3d C_WBi_ref;
    Eigen::Vector3d p_hat;
    Eigen::Quaterniond q_hat;
    Eigen::Matrix<double,6,3> J_th;   // [p; phi] x dtheta_i
    Eigen::MatrixXd J_G;              // 6 x 3N
    Eigen::Matrix<double,6,6> sqrt_info;
  };
  mutable J5Cache c5_;
  mutable std::mutex c5_mutex_;

 public:


  bool Evaluate(double const* const* parameters, double* residuals,
                double** jacobians) const override {
    const size_t nCtrl = fun_->ctrl_indices_.size();
    const Eigen::Vector3d r_i(parameters[0][0], parameters[0][1], parameters[0][2]);
    Eigen::Quaterniond q_i(parameters[0][6], parameters[0][3], parameters[0][4], parameters[0][5]);
    q_i.normalize();
    const Eigen::Vector3d r_j(parameters[1][0], parameters[1][1], parameters[1][2]);
    Eigen::Quaterniond q_j(parameters[1][6], parameters[1][3], parameters[1][4], parameters[1][5]);
    q_j.normalize();
    const Eigen::Matrix3d C_SB = fun_->q_SB_.toRotationMatrix();
    const Eigen::Matrix3d C_WBi = q_i.toRotationMatrix() * C_SB;
    const Eigen::Matrix3d C_WBj = q_j.toRotationMatrix() * C_SB;
    const Eigen::Vector3d r_WBi = r_i + q_i.toRotationMatrix() * fun_->r_SB_;
    const Eigen::Vector3d r_WBj = r_j + q_j.toRotationMatrix() * fun_->r_SB_;
    const Eigen::Quaterniond q_WBi(C_WBi);

    std::lock_guard<std::mutex> lock(c5_mutex_);
    // --- refresh decision (multi-axis, F4-derived) ---
    bool refresh = !c5_.valid;
    Eigen::VectorXd dG(3 * nCtrl);
    Eigen::Vector3d dth = Eigen::Vector3d::Zero();
    if(!refresh) {
      for(size_t m = 0; m < nCtrl; ++m) {
        dG.segment<3>(3 * int(m)) =
            Eigen::Vector3d(parameters[2 + m][0], parameters[2 + m][1],
                            parameters[2 + m][2]) - c5_.G_ref[m];
      }
      Eigen::Quaterniond E = (q_WBi * c5_.q_i_ref.conjugate()).normalized();
      if(E.w() < 0) E.coeffs() *= -1;
      dth = 2.0 * E.vec();
      refresh = (dG.norm() / okvis::wolf_runtime::kWheelCacheControlPointThreshold > 1.0) || (dth.norm() / okvis::wolf_runtime::kWheelCacheRotationThreshold > 1.0);
    }
    if(refresh) {
      std::vector<Eigen::Vector3d> cv; cv.reserve(nCtrl);
      for(size_t m = 0; m < nCtrl; ++m)
        cv.emplace_back(parameters[2 + m][0], parameters[2 + m][1], parameters[2 + m][2]);
      Eigen::Vector3d p0; Eigen::Quaterniond q0;
      Eigen::MatrixXd JG; Eigen::Matrix<double,6,3> Jth;
      Eigen::Matrix<double,6,6> cov0;
      if(!fun_->integrateAtControlPoints(cv, C_WBi.transpose(), p0, q0, JG, Jth, cov0)) {
        return false;
      }
      Eigen::Matrix<double,6,6> ct = cov0 + fun_->cov_floor_;
      ct = 0.5 * (ct + ct.transpose()); ct.diagonal().array() += 1e-12;
      c5_.sqrt_info = sqrtInfoFromCovariance6(ct, fun_->sqrt_info_const_);
      c5_.G_ref = cv; c5_.q_i_ref = q_WBi; c5_.C_WBi_ref = C_WBi;
      c5_.p_hat = p0; c5_.q_hat = q0; c5_.J_th = Jth; c5_.J_G = JG;
      c5_.valid = true;
      dG.setZero(); dth.setZero();
    }
    // --- corrected values (F1 chart + first-order correction) ---
    const Eigen::Vector3d p_int =
        c5_.p_hat + c5_.J_th.topRows<3>() * dth + c5_.J_G.topRows(3) * dG;
    const Eigen::Vector3d dphi =
        c5_.J_th.bottomRows<3>() * dth + c5_.J_G.bottomRows(3) * dG;
    const Eigen::Quaterniond q_int =
        (c5_.q_hat * Eigen::Quaterniond(expSO3(dphi))).normalized();
    // --- residual ---
    const Eigen::Vector3d dr = r_WBj - r_WBi;
    const Eigen::Vector3d r_pred = C_WBi.transpose() * dr;
    const Eigen::Quaterniond q_pred =
        (q_WBi.conjugate() * Eigen::Quaterniond(C_WBj)).normalized();
    Eigen::Quaterniond q_err = (q_int.conjugate() * q_pred).normalized();
    if(q_err.w() < 0.0) q_err.coeffs() *= -1.0;
    const Eigen::Vector3d r_err = logSO3Quaternion(q_err);
    const Eigen::Vector3d t_err = r_pred - p_int;
    Eigen::Matrix<double,6,1> e; e << t_err, r_err;

    Eigen::Map<Eigen::Matrix<double,6,1>> res(residuals);
    res = c5_.sqrt_info * e;
    if(jacobians == nullptr) return true;
    const Eigen::Matrix3d JrInvE = jrInv(r_err);
    const Eigen::Matrix3d JlInvE = jrInv(-r_err);
    const Eigen::Matrix3d C_pred = q_pred.toRotationMatrix();
    // F1 chart derivative at current offset: w_E I - [vec_E]x
    Eigen::Quaterniond Ei = (q_WBi * c5_.q_i_ref.conjugate()).normalized();
    if(Ei.w() < 0) Ei.coeffs() *= -1;
    const Eigen::Matrix3d Dchart = Ei.w() * Eigen::Matrix3d::Identity() - skew3(Ei.vec());
    if(jacobians[0] != nullptr) {  // pose i: prediction + correction SUM
      Eigen::Matrix<double,6,6> Jm; Jm.setZero();
      Jm.block<3,3>(0,0) = -C_WBi.transpose();
      Jm.block<3,3>(0,3) = C_WBi.transpose() * skew3(r_WBj - r_i)     // J1 prediction (sign-corrected)
                           - c5_.J_th.topRows<3>() * Dchart;          // F2 correction
      Jm.block<3,3>(3,3) = -JrInvE * C_pred.transpose() * C_WBi.transpose()
                           - JlInvE * c5_.J_th.bottomRows<3>() * Dchart;
      Jm = (c5_.sqrt_info * Jm).eval();
      Eigen::Matrix<double,6,7,Eigen::RowMajor> J_lift;
      PoseManifold::minusJacobian(parameters[0], J_lift.data());
      Eigen::Map<Eigen::Matrix<double,6,7,Eigen::RowMajor>> J0(jacobians[0]);
      J0 = Jm * J_lift;
    }
    if(jacobians[1] != nullptr) {  // pose j: prediction only (J1)
      Eigen::Matrix<double,6,6> Jm; Jm.setZero();
      Jm.block<3,3>(0,0) = C_WBi.transpose();
      Jm.block<3,3>(0,3) = -C_WBi.transpose() * skew3(q_j.toRotationMatrix() * fun_->r_SB_);
      Jm.block<3,3>(3,3) = JrInvE * C_WBj.transpose();
      Jm = (c5_.sqrt_info * Jm).eval();
      Eigen::Matrix<double,6,7,Eigen::RowMajor> J_lift;
      PoseManifold::minusJacobian(parameters[1], J_lift.data());
      Eigen::Map<Eigen::Matrix<double,6,7,Eigen::RowMajor>> J1(jacobians[1]);
      J1 = Jm * J_lift;
    }
    for(size_t m = 0; m < nCtrl; ++m) {  // knots: cached constant J (F5)
      if(jacobians[2 + m] == nullptr) continue;
      Eigen::Matrix<double,6,3> Jm;
      Jm.topRows<3>()    = -c5_.J_G.block(0, 3 * int(m), 3, 3);
      Jm.bottomRows<3>() = -JlInvE * c5_.J_G.block(3, 3 * int(m), 3, 3);
      Eigen::Map<Eigen::Matrix<double,6,3,Eigen::RowMajor>> Jc(jacobians[2 + m]);
      Jc = c5_.sqrt_info * Jm;
    }

    return true;
  }

 private:
  std::shared_ptr<WheelManifoldPreintBsplineFunctor> fun_;
};


}  // namespace ceres
}  // namespace okvis
