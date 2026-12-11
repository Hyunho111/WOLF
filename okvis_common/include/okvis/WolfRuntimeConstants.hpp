#pragma once

// Fixed WOLF runtime values. These are implementation constants, not YAML options.
// Hardware calibration, model selection and comparison-method settings remain in Parameters.hpp.
namespace okvis { namespace wolf_runtime {
// Plane-fit acceptance and missing-band uncertainty for the published WOLF path.
inline constexpr int kDepthFitMinPixels = 200;
inline constexpr double kDepthFitRayMinM = 2.0;
inline constexpr double kDepthFitRayMaxM = 12.0;
inline constexpr double kDepthFitResidGateM = 0.3;
inline constexpr double kDepthFitSigmaFallbackDeg = 1.5;
// Published grade/camber uncertainty floors; missing bands still use the fallback above.
inline constexpr double kDepthFitSigmaFloorGradeDeg = 1.0;
inline constexpr double kDepthFitSigmaFloorCamberDeg = 0.25;
// Separate changes in spline control points and starting body rotation refresh the cache.
inline constexpr double kWheelCacheControlPointThreshold = 0.05;
inline constexpr double kWheelCacheRotationThreshold = 0.025;
inline constexpr double kEstimatorInitRotationPriorInformation = 1000.0;
inline constexpr int kFrontendRansacSeed = 0;
inline constexpr double kGroundNormalAlignPitchStdDeg = 3.0;
inline constexpr double kGroundNormalAlignRollStdDeg = 3.0;
inline constexpr double kGroundNormalCtrlPointForwardKeepCapM = 20.0;
inline constexpr double kGroundNormalCtrlPointStd = 1.0;
inline constexpr int kGroundNormalCtrlPointWindowMarginKnots = 2;
inline constexpr double kGroundNormalLookaheadDeltaSMaxM = 120.0;
inline constexpr double kGroundNormalLookaheadDeltaSMinM = 0.1;
inline constexpr double kGroundNormalLookaheadPlaneOffsetMaxInitialResidualM = 1.50;
inline constexpr double kGroundNormalLookaheadPlaneOffsetMaxOvershootM = 2.0;
inline constexpr double kGroundNormalLookaheadPlaneOffsetMaxStdM = 1.50;
inline constexpr double kGroundNormalLookaheadPlaneOffsetMinSourceTargetM = 1.0;
inline constexpr double kGroundNormalLookaheadPlaneOffsetStdFloorM = 0.20;
inline constexpr double kGroundNormalLookaheadResidualSigmaMin = 0.01;
inline constexpr double kGroundNormalMeasAngStdDeg = 1.5;
inline constexpr double kGroundNormalMetric3DConfThresh = 5.0;
inline constexpr double kGroundNormalMetric3DDepthMaxM = 120.0;
inline constexpr double kGroundNormalMetric3DDepthMinM = 0.1;
inline constexpr double kGroundNormalMetric3DDepthRelSigma = 0.05;
inline constexpr double kGroundNormalMetric3DDepthSigmaMax = 5.0;
inline constexpr double kGroundNormalMetric3DDepthSigmaMin = 0.02;
inline constexpr double kGroundNormalMetric3DDepthSigmaScale = 1.0;
inline constexpr int kGroundNormalMetric3DMaxOutstandingRequests = 1;
inline constexpr double kGroundNormalMetric3DMaxResultLatencyMs = 2000.0;
inline constexpr int kGroundNormalMetric3DMaxSamples = 10000;
inline constexpr double kGroundNormalMetric3DNormalSigmaMax = 0.35;
inline constexpr double kGroundNormalMetric3DNormalSigmaMin = 0.01;
inline constexpr double kGroundNormalMetric3DNormalSigmaScale = 1.0;
inline constexpr double kGroundNormalMetric3DNyAbsMin = 0.75;
inline constexpr double kGroundNormalMetric3DPatchDeltaSLambda = 1.0;
inline constexpr double kGroundNormalMetric3DPatchDeltaSSigmaFloorM = 0.05;
inline constexpr double kGroundNormalMetric3DPatchNormalLambda = 1.0;
inline constexpr double kGroundNormalMetric3DPatchNormalSigmaFloor = 0.01;
inline constexpr double kGroundNormalMetric3DPatchPlaneOffsetMadGateSigma = 3.0;
inline constexpr double kGroundNormalMetric3DPatchPlaneOffsetMinGateM = 0.10;
inline constexpr double kGroundNormalMetric3DPatchPlaneOffsetSigmaFloorM = 0.05;
inline constexpr double kGroundNormalMetric3DPatchPlaneOffsetSpreadLambda = 1.0;
inline constexpr int kGroundNormalMetric3DSampleSeed = 0;
inline constexpr double kGroundNormalMetric3DWeightEps = 1e-6;
inline constexpr double kGroundNormalMetric3DWorkerReadyTimeoutSec = 60.0;
inline constexpr double kGroundNormalRoiX0Ratio = 0.4;
inline constexpr double kGroundNormalRoiX1Ratio = 0.6;
inline constexpr double kGroundNormalRoiY0Ratio = 0.65;
inline constexpr double kGroundNormalRoiY1Ratio = 0.95;
inline constexpr double kGroundNormalWheelPreintCacheRefreshDgNorm = 0.05;
inline constexpr double kGroundNormalWheelXyStdM = 0.05;
inline constexpr double kGroundNormalWheelYawStdRad = 0.002;
inline constexpr double kGroundNormalWheelZStdM = 0.005;
inline constexpr double kWheelMaxDt = 1.0;
inline constexpr double kWheelOutlierMaxSpeedMps = 50.0;
inline constexpr double kWheelOutlierMaxWheelTravelM = 0.2;
inline constexpr double kWheelOutlierMaxYawRateRadps = 1.5;
inline constexpr double kWheelOutlierMinWheelTravelM = 0.002;
inline constexpr double kWheelWheelBaseUncertainty = 0.01;
inline constexpr double kWheelWheelDiameterUncertainty = 0.01;
} } // namespace okvis::wolf_runtime
