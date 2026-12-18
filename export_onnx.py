import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import load_model, load_data, N_FEATURES

model = load_model()
dummy = torch.zeros(1, N_FEATURES)

torch.onnx.export(
    model, (dummy,), "model.onnx",
    input_names=["features"], output_names=["score"],
    dynamic_shapes=({0: torch.export.Dim("batch")},),
    external_data=False,
)
onnx.checker.check_model(onnx.load("model.onnx"))

# check that ONNX gives the same scores as PyTorch
X, _ = load_data()
X = X[:1000]
with torch.no_grad():
    a = model(torch.from_numpy(X)).numpy()
sess = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
b = sess.run(None, {"features": X})[0]
rel = np.max(np.abs(a - b) / (np.abs(a) + 1e-8))
print("max relative difference:", rel)
assert rel < 1e-3
print("saved model.onnx")
