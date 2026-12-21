# Face models (used only on computers, when «تحسين الوشوش» is ticked)

- `retinaface-mnet025.onnx`: RetinaFace (MobileNet 0.25) face detector with 5 landmarks, exported to ONNX from
  `detection_mobilenet0.25_Final.pth` in the facexlib v0.1.0 release (xinntao/facexlib, MIT).
- `gfpgan-v1.4-fp16.onnx.part1` + `.part2`: GFPGAN v1.4 (TencentARC/GFPGAN, Apache-2.0), exported to ONNX from the
  official `GFPGANv1.4.pth` release. Weights are stored as float16 and cast to float32 inside the graph. The file is
  split in two because GitHub refuses files over 100 MB; the face worker downloads both parts and joins them.
