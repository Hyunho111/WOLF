/**
 * OKVIS2-wheel - Ground normal parameter block.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */
/**
 * @file NormalVectorParameterBlock.hpp
 * @brief Simple 3D vector parameter block for a (unit) normal in R^3.
 *
 * We keep the parameterization in R^3 and optionally add a unit-norm factor.
 * This avoids implementing a custom S^2 manifold right now while remaining stable in practice.
 */

#pragma once

#include <string>
#include <Eigen/Core>
#include <okvis/ceres/ParameterBlockSized.hpp>

namespace okvis {
namespace ceres {

class NormalVectorParameterBlock : public ParameterBlockSized<3, 3, Eigen::Vector3d> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  using estimate_t = Eigen::Vector3d;
  using base_t = ParameterBlockSized<3, 3, estimate_t>;

  NormalVectorParameterBlock() {
    estimate_.setZero();
    id_ = 0;
    fixed_ = false;
    localParameterizationPtr_ = nullptr;
  }

  NormalVectorParameterBlock(const Eigen::Vector3d& n_W, uint64_t id)
  {
    estimate_ = n_W;
    id_ = id;
    fixed_ = false;
    localParameterizationPtr_ = nullptr;
  }

  ~NormalVectorParameterBlock() override = default;

  void setParameters(const double* parameters) override final {
    estimate_ = Eigen::Map<const Eigen::Vector3d>(parameters);
  }

  double* parameters() override final { return estimate_.data(); }
  const double* parameters() const override final { return estimate_.data(); }

  void plus(const double* x0, const double* delta, double* x0_plus_delta) const override final {
    Eigen::Map<const Eigen::Vector3d> x(x0);
    Eigen::Map<const Eigen::Vector3d> d(delta);
    Eigen::Map<Eigen::Vector3d> xp(x0_plus_delta);
    xp = x + d;
  }

  void plusJacobian(const double* /*x0*/, double* jacobian) const override final {
    Eigen::Map<Eigen::Matrix<double,3,3,Eigen::RowMajor>> J(jacobian);
    J.setIdentity();
  }

  void minus(const double* x0, const double* x0_plus_delta, double* delta) const override final {
    Eigen::Map<const Eigen::Vector3d> x(x0);
    Eigen::Map<const Eigen::Vector3d> xp(x0_plus_delta);
    Eigen::Map<Eigen::Vector3d> d(delta);
    d = xp - x;
  }

  void liftJacobian(const double* /*x0*/, double* jacobian) const override final {
    Eigen::Map<Eigen::Matrix<double,3,3,Eigen::RowMajor>> J(jacobian);
    J.setIdentity();
  }

  std::string typeInfo() const override final { return "NormalVectorParameterBlock"; }
};

}  // namespace ceres
}  // namespace okvis

