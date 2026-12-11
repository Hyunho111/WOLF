# Third-party notices and external assets

This index records notice files included in this repository. It does not
replace their terms or establish that every external artifact is ready for
redistribution. The existing upstream copyright and license text is preserved.
WOLF additions and modifications are BSD-3-Clause, Copyright (c) 2026 Hyunho
Song; their terms and the retained OKVIS2-X notice are in [LICENSE](LICENSE).

## Included source and notices

| Location / component | License and retained notice |
| --- | --- |
| OKVIS2 / OKVIS2-X, most `okvis_*` files | BSD-3-Clause: [LICENSE](LICENSE), individual headers and [original README](README_UPSTREAM.md). File-specific exceptions below remain in force |
| `external/brisk/` | BSD-3-Clause: [LICENSE](external/brisk/LICENSE) |
| `external/DBoW2/` | **Custom BSD-style, four conditions**, including redistribution notification: [LICENSE.txt](external/DBoW2/LICENSE.txt) |
| `external/ceres-solver/` | BSD-3-Clause: [LICENSE](external/ceres-solver/LICENSE); embedded components retain [additional terms](external/ceres-solver/docs/source/license.rst) |
| `external/opengv/` | BSD-3-Clause: [License.txt](external/opengv/License.txt) and source headers |
| `external/googletest/` | BSD-3-Clause: [LICENSE](external/googletest/LICENSE) |
| `supereight2/` | Per-file SPDX terms: [README](supereight2/README.md), [LICENSES](supereight2/LICENSES) |
| `supereight2/third_party/googletest/` | BSD-3-Clause: [LICENSE](supereight2/third_party/googletest/LICENSE); its [googlemock generator](supereight2/third_party/googletest/googlemock/scripts/generator/LICENSE) is Apache-2.0 |
| `supereight2/third_party/srl_projection/` | BSD-3-Clause: [README](supereight2/third_party/srl_projection/README.md) and full notices in [source headers](supereight2/third_party/srl_projection/include/srl/typedefs.hpp). The pin has no standalone LICENSE file |
| `external/opengv/python/pybind11/` | BSD-3-Clause: [LICENSE](external/opengv/python/pybind11/LICENSE); bundled Clang tooling has [University of Illinois/NCSA and included-component terms](external/opengv/python/pybind11/tools/clang/LICENSE.TXT) |
| ROSE-derived portions in `okvis_ceres/` | MIT: [ROSE notice](licenses/ROSE_LICENSE); surrounding adaptation retains BSD-3-Clause: [WheelRoseError.hpp](okvis_ceres/include/okvis/ceres/WheelRoseError.hpp) |

supereight2 includes BSD-3-Clause, MIT, CC-BY-3.0, CC-BY-4.0 and CC0-1.0 texts
under `LICENSES/`. Their presence does not assign one license to every file;
retain the individual SPDX identifiers and attribution.

The DBoW2 pin `3924753db6145f12618e7de09b7e6b258db93c6e` is **not** the
unmodified three-clause BSD license. Its third condition requires notifying
the original author of redistribution in source or binary form. Preserve all
four conditions and complete that notification before redistributing the
included source or a built image. No notification is claimed by this document.
The DBoW2 license is also referenced by
[FBrisk.hpp](okvis_frontend/include/DBoW2/FBrisk.hpp),
[FBrisk.cpp](okvis_frontend/src/FBrisk.cpp) and
[dbow2_test.cpp](okvis_apps/src/dbow2_test.cpp); their location in `okvis_*`
does not make them exclusively WOLF-licensed.

`okvis_time/` retains the Willow Garage/ETH notices, and `okvis_timing/`
retains the Paul Furgale and contributors notices. Their three-clause BSD
headers are preserved. No existing source header or dependency pin is changed
by this license index.

### ROSE source reference

The wheel preintegration port adapts ROSE by Potokar et al. (RA-L 2024),
from [rpl-cmu/rose](https://github.com/rpl-cmu/rose). The source reference
is commit
[`556005669cb9f76b94669d0ad36361ef8978f4a6`](https://github.com/rpl-cmu/rose/tree/556005669cb9f76b94669d0ad36361ef8978f4a6).
At that commit, [LICENSE](https://github.com/rpl-cmu/rose/blob/556005669cb9f76b94669d0ad36361ef8978f4a6/LICENSE)
is MIT, Copyright (c) 2024 Robot Perception Lab. Its full text is reproduced
unchanged in [licenses/ROSE_LICENSE](licenses/ROSE_LICENSE).

The reference implementation is `rose/src/WheelRose.cpp`,
`rose/include/rose/WheelRose.h`, `rose/src/WheelFactorBase.cpp` and
`rose/include/rose/WheelFactorBase.h`. The local
`RosePreintegrator::integrateTick`, wheel parameter/covariance calculations
and ROSE residuals adapt those computations to OKVIS2/Ceres.
ROSE-derived portions retain the MIT
terms; existing BSD-3-Clause terms for the surrounding adaptation are retained.
The port header identifies both, and this index does not relicense upstream code.

### Dependency restoration

The retained OKVIS2-X source, vocabulary and resource files keep their existing
notices. This index is not a completed per-file audit of all resources or
transitive dependencies. The six top-level dependency entries are recorded in
[.gitmodules](.gitmodules); initialize their nested dependencies with
`git submodule update --init --recursive`. The dependency pins and build patches
are listed in
[environment/sources.json](environment/sources.json).
Retain each dependency's license and notice files when redistributing it.

## External models and datasets

| Source / selected model | Applicable terms and scope |
| --- | --- |
| [Metric3D source at eb5b6fa](https://github.com/YvanYin/Metric3D/blob/eb5b6fac0dc155e4e52f576e304fbf11655ff339/LICENSE) | Project-level BSD-2-Clause, Copyright (c) 2024 Wei Yin and Mu Hu; exact text in [patches/METRIC3D_LICENSE](patches/METRIC3D_LICENSE). Individual third-party portions retain their original notices, including those described below |
| [Depth Anything 3 source at 2c21ea8](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/2c21ea849ceec7b469a3e62ea0c0e270afc3281a/LICENSE) | Apache-2.0; exact text retained in [licenses/DA3_LICENSE](licenses/DA3_LICENSE) |
| [DA3METRIC-LARGE model card](https://huggingface.co/depth-anything/DA3METRIC-LARGE) | Apache-2.0 for this selected model. Other DA3 variants have different terms; do not generalize this to the entire family |

Metric3D's patched `mono/model/backbones/ViT_DINO.py`, `ViT_DINO_reg.py`
and the training copy of `ViT_DINO_reg.py` retain Meta Platforms copyright
headers and reference DINO and timm; they also identify DINOv2 layer origins.
The original [DINO](https://github.com/facebookresearch/dino/blob/main/LICENSE),
[DINOv2](https://github.com/facebookresearch/dinov2/blob/main/LICENSE) and
[timm](https://github.com/huggingface/pytorch-image-models/blob/main/LICENSE)
projects use Apache-2.0. The [DINO license](licenses/DINO_LICENSE) and
[timm license, including Ross Wightman's notice](licenses/TIMM_LICENSE) are
retained here. Keep the original Meta/DINO/timm notices when applying or
redistributing the supplied patch; Metric3D's project-level BSD-2-Clause
notice does not relicense those portions. The precise original import commits
of these backbones are not established by the Metric3D pin alone.

Model-source licenses do not by themselves establish redistribution terms for
every checkpoint or derived engine. The inspected
[Metric3D weight repository](https://huggingface.co/JUGGHM/Metric3D) has no model
card; separate weight/engine redistribution terms remain unconfirmed here.
The current WOLF presets do not use DSINE, MASt3R or upstream LibTorch models.

Metric3D and Depth Anything 3 source trees, checkpoints and TensorRT engines
are not bundled here. An exact patch of the inspected Metric3D tracked changes
is included, with the upstream [source license](patches/METRIC3D_LICENSE);
[MODEL_ASSETS.md](MODEL_ASSETS.md) explains its scope and source
restoration. Neither are the Complex Urban or MSC-RAD4R datasets.
Their source, weight, engine and data terms must be checked for the specific
artifacts delivered; the estimator's LICENSE does not describe those artifacts.
No download mirror or redistribution permission is asserted by this index.

[ENVIRONMENT.md](ENVIRONMENT.md) records the inspected model-source commits,
existing engine filenames and build environment. The inspected Metric3D tree
has local changes; a commit ID alone does not reconstruct it. The supplied
patch restores those tracked changes; engine build provenance, external asset
delivery and clean export validation remain pending.
[DATA_PREPARATION.md](DATA_PREPARATION.md) describes expected dataset inputs
without distributing the data.

The demonstration media in `assets/demo/` are a separate, limited exception:
they reproduce two user-supplied presentation videos, including dataset images
and rendered results. They are not newly collected execution evidence or raw
sequence distributions. [Complex Urban](https://sites.google.com/view/complex-urban-dataset/home)
attributes its data to KAIST and Naver Labs under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The urban38 media retain those terms for the incorporated/adapted data.
The inspected [MSC-RAD4R site](https://mscrad4r.github.io/home/) and
[notice page](https://mscrad4r.github.io/notice/) identify KAIST MSC Lab but do
not establish a redistribution license for the RURAL_B0 camera footage.
Confirm that media permission before public distribution. See
[media provenance](assets/demo/README.md) for the exact files and transformations.

The figure in `assets/figures/` reproduces Figure 1 of the WOLF paper, whose
arXiv version specifies CC BY-NC-ND 4.0. Its diagram content is unchanged;
only the display format is converted. See [figure credits](assets/figures/README.md).
The software BSD-3-Clause notice does not relicense this figure.

## Docker and installed packages

The [Docker recipe](docker/Dockerfile) retains this source and its notices;
the image is not licensed as a single BSD-only work. CUDA and TensorRT retain
NVIDIA's terms. Ubuntu packages (including OpenCV, Eigen, Boost, SuiteSparse,
PCL, TBB and GeographicLib) and Python packages (including PyTorch, torchvision,
NumPy and OpenCV) retain their package-specific licenses and dependencies.
Consult `/usr/share/doc/<package>/copyright` and Python distribution metadata
inside the built image. This source index is not an exhaustive transitive
binary-license audit or permission to redistribute model assets.

The WOLF profile disables the upstream LibTorch networks. Their large CNN
assets are excluded, while the upstream code and documentation remain. Their
availability should not be inferred from the retained upstream README.
