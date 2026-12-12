# Third-party notices

WOLF additions are © 2026 Hyunho Song, [BSD-3-Clause](LICENSE).
Upstream files retain their own licenses and copyright notices.

## Bundled code

| Component | License and notice |
| --- | --- |
| [OKVIS2 / OKVIS2-X](LICENSE), including `okvis_time/` and `okvis_timing/` | BSD-3-Clause. See individual file headers for attribution and exceptions. |
| [BRISK](external/brisk/LICENSE), [Ceres](external/ceres-solver/LICENSE), [OpenGV](external/opengv/License.txt), [GoogleTest](external/googletest/LICENSE) | BSD-3-Clause. Ceres lists [additional component terms](external/ceres-solver/docs/source/license.rst). |
| [DBoW2](external/DBoW2/LICENSE.txt) and derived code in `okvis_*` | Custom four-condition BSD-style license. **Notify the original author when redistributing source or binaries**, including Docker images containing DBoW2. |
| [ROSE wheel preintegration](okvis_ceres/include/okvis/ceres/WheelRoseError.hpp) | [MIT](licenses/ROSE_LICENSE), © 2024 Robot Perception Lab ([upstream source](https://github.com/rpl-cmu/rose/tree/556005669cb9f76b94669d0ad36361ef8978f4a6)). The surrounding OKVIS2 adaptation retains BSD-3-Clause. |
| [supereight2](supereight2/LICENSES) | Per-file SPDX terms include BSD-3-Clause, MIT, CC BY 3.0, CC BY 4.0 and CC0 1.0. |
| supereight2’s [GoogleTest](supereight2/third_party/googletest/LICENSE) and [srl_projection](supereight2/third_party/srl_projection/include/srl/typedefs.hpp) | BSD-3-Clause. The [Google Mock generator](supereight2/third_party/googletest/googlemock/scripts/generator/LICENSE) uses Apache-2.0. |
| OpenGV’s [pybind11](external/opengv/python/pybind11/LICENSE) | BSD-3-Clause. Its [Clang tooling](external/opengv/python/pybind11/tools/clang/LICENSE.TXT) includes University of Illinois/NCSA and other component terms. |

## External models

| Component | License and notice |
| --- | --- |
| Metric3D source and [WOLF patch](patches/metric3d-local-tracked.patch) | [BSD-2-Clause](patches/METRIC3D_LICENSE). Patched backbones retain the Meta, [DINO](licenses/DINO_LICENSE), [DINOv2](https://github.com/facebookresearch/dinov2/blob/main/LICENSE) and [timm](licenses/TIMM_LICENSE) notices under Apache-2.0. |
| [Metric3D weights](https://huggingface.co/JUGGHM/Metric3D) and derived engines | Redistribution terms remain unconfirmed. |
| Depth Anything 3 | Apache-2.0 for the [source](licenses/DA3_LICENSE) and the selected [DA3METRIC-LARGE checkpoint](https://huggingface.co/depth-anything/DA3METRIC-LARGE). |

See [model assets](MODEL_ASSETS.md) for source revisions, weights and engine preparation.

## Media credits

- **urban38 clip and GIF** — [Complex Urban](https://sites.google.com/view/complex-urban-dataset/home) imagery © KAIST and Naver Labs (Jinyong Jeong, Younggun Cho, Young-Sik Shin, Hyunchul Roh and Ayoung Kim, 2019), with WOLF plots added. [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- **RURAL_B0 clip and GIF** — Footage by Minseong Choi et al., KAIST MSC Lab. The [MSC-RAD4R dataset notice](https://mscrad4r.github.io/notice/) gives no explicit redistribution terms.
- **Figure 1 (SVG)** — Hyunho Song, Hanjun Kim, Minwoo Jung and Ayoung Kim, [WOLF](https://arxiv.org/abs/2612.14306). [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
