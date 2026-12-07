"""Export the three new V5 models (detector file changed 7 Dec 2026) to ONNX for the Android V5 app (6 Dec 2026), the same way as
tools/export_onnx_mobile.py exported V1/V2 (detector: dynamic size; char-YOLO readers: square 320).

  D:/498R/_dataset_build/venv/Scripts/python.exe V5/tools/export_onnx_v5.py

Writes BanglaLPR_System/android/onnx/<name>.onnx and checks each ONNX output against PyTorch on random input."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SYS = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(SYS, 'tools'))
sys.path.insert(0, SYS)
import export_onnx_mobile as E  # noqa: E402

E.W = os.path.join(SYS, 'V5', 'models', 'weights')
print('V5 detector (dynamic size)')
E.yolo('v5_det60_v8n_576_s1.pt', 576, True)   # 7 Dec 2026: the 60-epoch re-run (6 Dec: v5_det_v8n_576_s2.pt, 27 epochs)
print('V5 char-YOLO readers (square)')
E.yolo('v5_chars_v8n_s1.pt', 320, False)
E.yolo('v5_chars_v8n_s2.pt', 320, False)
print('done ->', E.OUT)
