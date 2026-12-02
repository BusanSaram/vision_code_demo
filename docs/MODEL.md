# IMX500 model files

The pose network runs **on the Sony IMX500 sensor** (Raspberry Pi AI Camera). The Pi receives only the network's
output tensors. `imx_pose_tracking.py` loads `model/pack/network.rpk` by default (`--model`) through
`picamera2.devices.IMX500`.

## Files

| File | Size | SHA-256 | Role |
|---|---|---|---|
| `model/pack/network.rpk` | 3,139,276 B | `5c6518e459e3e6b3b3714ed89c6e6d799a07845f99b8b984bb8c737867625c99` | Firmware-loadable network package used at runtime |
| `model/packerOut.zip` | 2,085,567 B | `17333be7f73dda70e13e4e72f52e61ed77e3b1b29535c118b1eecd5d3197e3c2` | Packer output that `network.rpk` was built from |
| `model/dnnParams.xml` | 2,708 B | `e8fd05ef45eaca36d1e15e88e0908d60e17b68e8a9e84fb9b266a2c45d2fcb28` | Network tensor description, extracted next to the zip |

The same `network.rpk` and `packerOut.zip` (identical SHA-256 prefixes) also exist in the Windows mirror
`Documents\imx500_smoketest_20261017\model\`.

## Origin and packaging

### Verified from the files themselves

- `packerOut.zip` → `manifest.json`: `"Description": "Created by Packer"`, `"Release Version": "3.17.1"`,
  `"Target": "IMX500"`, `"Network Name": "model_imx"`, `"Date Info": "Sat Oct 17 18:01:43 EDT 2026"`. The zip contains
  `sdpsA.bin`, `sdpsC.bin`, `cfgA.bin`, `cfgC.bin`, `dnnParams.xml`, `dnnParams.xsd`, `l2staticData.bin`,
  `verTable.txt` and `manifest.json`.
- `dnnParams.xml`: one network, `model_imx`. Its input tensor is 3×640×640, unsigned 8-bit, scale 0.00390625.
- `network.rpk` was produced **on the Pi** from `model/packerOut.zip` with `imx500-package` (from Debian package
  `imx500-tools 0~20241022+2-1+trixie`). The original project's `package.log` records this run (input
  `/home/pi/imx500_smoketest_20261017/model/packerOut.zip`, output `pack/`). The exact command line was not logged.
  It was presumably of the form `imx500-package -i model/packerOut.zip -o model/pack` (unverified).

### Stated in the code but not verified from artifacts

- The network is a **YOLOv8n-Pose** (17 COCO keypoints) model. This comes from the docstrings in
  `imx_pose_tracking.py` and `imx_pose_smoketest.py` and from the output parsing (boxes, scores, labels, keypoints).
  `imx_pose_smoketest.py` calls it a "preliminary" network.

### Unknown (not recorded anywhere I could find)

- Which weights file was converted (pretrained `yolov8n-pose.pt` or a custom-trained model).
- The conversion route to the IMX500 format, for example Ultralytics `export(format="imx")` or Sony's Model
  Compression Toolkit / converter, along with its versions.
- Which machine ran the Packer on 2026-10-17 18:01 EDT.

## Runtime dependencies

- Sony IMX500 AI Camera on the Pi's CSI port. The IMX500 firmware and tools come from Debian packages
  (`imx500-all 1.14.0-1`, `imx500-tools 0~20241022+2-1+trixie`).
- `python3-picamera2 0.3.37-1` and `python3-libcamera 0.7.2+rpt20261009-1` (apt; the venv uses
  `--system-site-packages`).
- After the IMX500, the Pi-side tracker uses Ultralytics BoT-SORT (`ultralytics==8.4.140`, see `requirements-pi.txt`).
  The PyTorch YOLO model is **not** run on the Pi.

## Licensing and redistribution: NOT verified

These files are tracked in a **private** repository by the owner's decision. Redistribution rights have **not** been
verified. Before the repository is shared beyond the project team or made public, check the following:

- **YOLOv8 / Ultralytics:** Ultralytics distributes YOLOv8 code and weights under AGPL-3.0, with an Enterprise license
  as the alternative. Derived converted models may be subject to these terms. Which license applies to *this* model
  depends on its unknown origin (see above).
- **Training data:** pretrained YOLOv8-Pose weights are trained on COCO keypoints. Check the dataset terms if
  the model is redistributed.
- **Sony IMX500 toolchain:** `packerOut.zip` and `network.rpk` are outputs of Sony's converter, Packer and packaging
  tools. Their terms of use for distributing outputs were not reviewed.

If redistribution is not allowed, remove these three files from the repository, keep the SHA-256 values above, and
document where an authorised copy can be obtained.
