# Speeding up inference
Status: cleaned   Source: sbert.net (SentenceTransformers documentation, Speeding up Inference section), via NotebookLM

## TL;DR
- The backend parameter of SentenceTransformer selects the runtime: torch (default), onnx, openvino or neuron.
- PyTorch gets faster with half precision (float16 or bfloat16) and torch.compile. ONNX and OpenVINO export the model once and run it on a dedicated engine.
- INT8 quantization shrinks the model (about 75% smaller for ONNX) and speeds up CPU inference, at the cost of a small accuracy loss.
- Rule of thumb: GPU means float16 (plus Flash Attention if supported). CPU means OpenVINO INT8 if some accuracy loss is fine, otherwise OpenVINO on Intel and ONNX elsewhere.

## Key terms
- Backend: the runtime that executes the model, set with backend="..." when loading.
- ONNX (Open Neural Network Exchange): a static, framework-independent model format. ONNX Runtime executes it on CPU or GPU.
- OpenVINO: Intel's inference engine. It runs models converted to its Intermediate Representation (IR) format on Intel CPUs, GPUs and NPUs.
- AWS Neuron (Trainium, Inferentia): AWS accelerator chips on EC2 Trn1 and Inf2 instances. Models are compiled to Neuron executables through Hugging Face Optimum Neuron.
- FP16 / BF16: 16-bit floating point formats. They cut memory use and speed up GPU inference.
- torch.compile: PyTorch graph optimisation.
- Flash Attention: a faster, more memory-efficient attention implementation. Only some models support it.
- Quantization: storing weights as 8-bit integers (INT8) instead of 32-bit floats.
- Dynamic quantization: weights are converted to INT8 (used for ONNX).
- Static quantization: weights and activations are calibrated and fixed as INT8 (used for OpenVINO). Uses VNNI (vector neural network instructions) on supporting Intel CPUs.

## Explanation
### Backends
- PyTorch (backend="torch"): the default. Runs the model graph directly on CUDA GPUs or CPUs with no export step. Supports FP16 or BF16 loading and torch.compile.
- AWS Trainium (backend="neuron"): runs compiled sub-graphs on AWS Neuron hardware. Use it for deployment on EC2 Trn1 or Inf2 instances to optimise cost and throughput.
- ONNX (backend="onnx"): exports the PyTorch graph to a static ONNX file through Hugging Face Optimum and runs it with ONNX Runtime. Use it for cross-platform CPU or GPU deployment.
- OpenVINO (backend="openvino"): converts the model to OpenVINO IR and runs it with the OpenVINO Runtime. Use it on Intel CPUs, GPUs or NPUs for the largest speedup.

### Optimising and quantizing
- ONNX: export_optimized_onnx_model fuses graph operations such as LayerNorm. export_dynamic_quantized_onnx_model converts the weights to INT8, which cuts file size by about 75% and speeds up CPU throughput.
- OpenVINO: export_static_quantized_openvino_model applies static INT8 quantization to the IR model, which accelerates Intel CPU inference through VNNI.
- Both helpers live in sentence_transformers.backend and take a loaded model that uses the matching backend.

### Benchmarks and recommendations
The docs benchmark embedding speed (embeddings per second, latency per batch) across backends, model families and batch sizes, with an interactive table. Use it when you must choose a backend for a specific hardware target and batch size. The recommendation tree:

```text
What is your hardware?
- GPU
  - Model supports Flash Attention: float16 + Flash Attention
  - Otherwise: float16
- CPU
  - Small accuracy loss acceptable: openvino-qint8
  - Otherwise
    - Intel CPU: openvino
    - Not Intel: onnx
```

### Backend comparison

| Backend | Select with | What it does | Pick it when |
|---|---|---|---|
| PyTorch | backend="torch" (default) | Native execution, optional FP16/BF16 and torch.compile | Standard GPU or CPU deployment with no export step |
| AWS Trainium | backend="neuron" | Runs compiled models on AWS Neuron hardware | Deploying on EC2 Trn1 or Inf2 for cost and throughput |
| ONNX | backend="onnx" | ONNX Runtime execution, optional dynamic INT8 | Cross-platform deployment, or smaller model files with INT8 |
| OpenVINO | backend="openvino" | OpenVINO runtime, optional static INT8 | Fast inference on Intel CPUs, GPUs or NPUs |

## Code
```python
from sentence_transformers import SentenceTransformer
import torch

# PyTorch in half precision
model = SentenceTransformer(
    "all-MiniLM-L6-v2", model_kwargs={"torch_dtype": torch.float16}
)

# ONNX Runtime
model = SentenceTransformer("all-MiniLM-L6-v2", backend="onnx")

# OpenVINO
model = SentenceTransformer("all-MiniLM-L6-v2", backend="openvino")

# AWS Neuron
model = SentenceTransformer("all-MiniLM-L6-v2", backend="neuron")
```
- The first load passes model_kwargs with torch.float16, so the weights are held in half precision. This reduces memory use and speeds up GPU inference.
- backend="onnx" converts the PyTorch model to ONNX automatically and starts ONNX Runtime.
- backend="openvino" converts the model to OpenVINO IR and runs it with the OpenVINO Runtime.
- backend="neuron" loads the model for execution on AWS Neuron hardware.

## Common mistakes
- Treating INT8 quantization as free. It trades a small accuracy loss for speed and size, so the decision tree sends you to OpenVINO INT8 only when that loss is acceptable.
- Choosing OpenVINO on non-Intel hardware. It targets Intel CPUs, GPUs and NPUs. On a non-Intel CPU the tree points to ONNX.

## Self-test
1. Which argument selects ONNX, OpenVINO or Neuron when loading a model?
   Answer: the backend argument of SentenceTransformer, for example backend="onnx".
2. You have a non-Intel CPU and cannot accept any accuracy loss. Which backend do you use?
   Answer: ONNX, following the decision tree.
3. How does dynamic quantization (ONNX) differ from static quantization (OpenVINO)?
   Answer: dynamic quantization converts float weights to INT8. Static quantization calibrates both weights and activations and fixes them as INT8, which suits VNNI hardware.