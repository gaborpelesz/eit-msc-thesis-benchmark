# Third-party software and data

The MIT license in `LICENSE` covers the harness code in this repository. It
does not cover the method implementations under `methods/` or the evaluator
under `eth3d/multi-view-evaluation/`. Those are git submodules that point at
forks of other people's work, and each keeps its upstream license. This
repository holds only a pointer (a commit SHA) to each one.

## Method implementations (`methods/`)

| Submodule | Upstream | Authors / holder | License |
|---|---|---|---|
| `ACMH` | https://github.com/GhiXu/ACMH | Qingshan Xu | MIT |
| `ACMM` | https://github.com/GhiXu/ACMM | Qingshan Xu | MIT |
| `ACMP` | https://github.com/GhiXu/ACMP | Qingshan Xu | MIT |
| `ACMMP` | https://github.com/GhiXu/ACMMP | Qingshan Xu | MIT |
| `APD-MVS` | https://github.com/whoiszzj/APD-MVS | Zhaojie Zeng | MIT |
| `DPE-MVS` | https://github.com/M3phist0/DPE-MVS | ckh0715 | MIT |
| `HPM-MVS` | https://github.com/CLinvx/HPM-MVS | upstream authors | none stated |
| `HPM-MVS_plusplus` | https://github.com/CLinvx/HPM-MVS_plusplus | upstream authors | none stated |
| `MP-MVS` | https://github.com/RongxuanTan/MP-MVS | upstream authors | none stated |
| `cuda-multi-view-stereo` (CUMVS) | https://github.com/fixstars/cuda-multi-view-stereo | Fixstars Corporation | Apache-2.0 (stated in its README) |
| `cumvs-apd` | https://github.com/gaborpelesz/cumvs-apd | APD-MVS (MIT) re-engineered inside CUMVS (Apache-2.0) | Apache-2.0, see its `LICENSE` |

The upstream repositories of HPM-MVS, HPM-MVS++ and MP-MVS carry no license,
so their authors reserve all rights. They are referenced here for academic
benchmarking and reproducibility only, and no license to their code is
granted by this repository. MP-MVS also ships a prebuilt sky-segmentation
library and model weights, derived (per its README) from
xiongzhu666/Sky-Segmentation-and-Post-processing, which also has no license.
The harness builds MP-MVS without them (`USE_NCNN=OFF`).

APDe-MVS, DVP-MVS and TSAR-MVS were never measured, and their submodules
were removed on 2026-11-30. Their forks stay public: `gaborpelesz/APDe-MVS`
at `c6b3472490b0335dae6fe09d1d10093cd81044b0` (upstream
https://github.com/whoiszzj/APDe-MVS, MIT, Zhaojie Zeng),
`gaborpelesz/DVP-MVS` at `5b2b31c02941cfa28808b4e37f06a87e8dc0f2d9` (upstream
https://github.com/ZhenlongYuan/DVP-MVS, MIT) and `gaborpelesz/TSAR-MVS` at
`1e0a6d611b3b4a7099dc2aab1f570f458d7a3db3` (upstream
https://github.com/ZhenlongYuan/TSAR-MVS, GPL-3.0). Statements about their
code in the thesis refer to those commits.

## Evaluator (`eth3d/multi-view-evaluation/`)

This is a fork of https://github.com/ETH3D/multi-view-evaluation, Copyright
2017 Thomas Schöps and Johannes L. Schönberger, under the BSD license (see its
`LICENSE.txt`). `eth3d/multi-view-evaluation-compat.patch` is a derivative of
that code under the same license.

## Code adapted from other projects

- `src/eval/colmap2mvsnet_acm.py` is a copy of ACMM's `colmap2mvsnet_acm.py`
  (Qingshan Xu, MIT). That file in turn derives from MVSNet's preprocessing
  script (Copyright 2019 Jingyang Zhang and Yao Yao, HKUST, MIT) and COLMAP's
  model reader (BSD-3-Clause). It belongs to the retired v0 harness.
- `eth3d/src/eth3d/colmapio.py` follows COLMAP's text model format and its
  reader and writer (`src/base/reconstruction.cc`, COLMAP, Copyright ETH
  Zurich and UNC Chapel Hill, BSD-3-Clause).
- `eth3d/src/eth3d/downloader.py` contains a short snippet from Stack Overflow
  (CC BY-SA 4.0), attributed by link in the source.

## Docker image

The `Dockerfile` builds the image locally. It pulls
`nvidia/cuda:12.8.1-devel-ubuntu24.04` (NVIDIA Deep Learning Container
License), Eigen 3.4.0 (MPL-2.0), OpenCV and opencv_contrib 4.12.0
(Apache-2.0), Ubuntu packages including PCL, VTK and Qt (their own licenses),
and `uv` (Apache-2.0 / MIT). No built image is distributed from this
repository. If you redistribute one, the licenses above apply to it,
including the GPL for any GPL component you add.

## Data

No dataset is included. The ETH3D high-resolution multi-view benchmark
(https://www.eth3d.net) is downloaded by the user with `eth3d/`. ETH3D data
is licensed CC BY-NC-SA 4.0 by its providers, so results derived from it
fall under those terms.
