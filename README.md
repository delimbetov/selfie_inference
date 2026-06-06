# Selfie Inference

A standalone YuNet face-detection lab for investigating browser inference with ONNX Runtime Web and WebGPU. It includes a live selfie-camera demo, GPU preprocessing/postprocessing, backend benchmarks, reference-parity checks, and stage-isolated capability tests.

## Run

```bash
npm install
npm run dev
```

Open `http://127.0.0.1:4174`. Use **Start Selfie Live** for the camera pipeline or **Run Backend Benchmark** to compare available browser inference backends.

To access the demo from another device on the same network:

```bash
npm run dev -- --host 0.0.0.0
```

## Test

```bash
npm run build
npm test
```

Pinned model assets can be downloaded with:

```bash
npm run fetch:assets
```
