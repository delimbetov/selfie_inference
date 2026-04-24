import fs from 'node:fs/promises';
import path from 'node:path';
import { createHash } from 'node:crypto';

import * as ort from 'onnxruntime-web';
import jpeg from 'jpeg-js';
import { PNG } from 'pngjs';

const ROOT = path.resolve(new URL('..', import.meta.url).pathname);
const LOCK_PATH = path.join(ROOT, 'public', 'assets', 'opencv-zoo-lock.json');
const MODEL_PATH = path.join(ROOT, 'public', 'assets', 'models', 'face_detection_yunet_2023mar.onnx');
const FIXTURE_DIR = path.join(ROOT, 'public', 'assets', 'fixtures');
const OUTPUT_PATH = path.join(ROOT, 'public', 'assets', 'reference', 'reference-detections.json');

const SCORE_THRESHOLD = 0.6;
const NMS_THRESHOLD = 0.3;
const TOP_K = 5000;
const MODEL_INPUT_WIDTH = 640;
const MODEL_INPUT_HEIGHT = 640;

function clamp01(value) {
  return Math.max(0, Math.min(1, value));
}

function decodeScore(cls, obj) {
  return Math.sqrt(clamp01(cls) * clamp01(obj));
}

function padToDivisor(value, divisor = 32) {
  return Math.ceil(Math.max(1, value) / divisor) * divisor;
}

function preprocessToNchw({ data, width, height }) {
  const paddedWidth = padToDivisor(MODEL_INPUT_WIDTH);
  const paddedHeight = padToDivisor(MODEL_INPUT_HEIGHT);
  const out = new Float32Array(3 * paddedWidth * paddedHeight);
  const plane = paddedWidth * paddedHeight;

  for (let y = 0; y < paddedHeight; y += 1) {
    const srcY = Math.min(height - 1, Math.floor(((y + 0.5) / paddedHeight) * height));
    for (let x = 0; x < paddedWidth; x += 1) {
      const srcX = Math.min(width - 1, Math.floor(((x + 0.5) / paddedWidth) * width));
      const src = (srcY * width + srcX) * 4;
      const dst = y * paddedWidth + x;
      out[dst] = data[src + 2];
      out[plane + dst] = data[src + 1];
      out[plane * 2 + dst] = data[src + 0];
    }
  }

  return {
    input: out,
    paddedWidth,
    paddedHeight
  };
}

function decodeHead(rows, cols, stride, cls, obj, bbox, kps, threshold) {
  const detections = [];
  const cellCount = rows * cols;

  for (let index = 0; index < cellCount; index += 1) {
    const row = Math.floor(index / cols);
    const col = index % cols;
    const score = decodeScore(cls[index], obj[index]);
    if (score < threshold) {
      continue;
    }

    const b = index * 4;
    const k = index * 10;
    const cx = (col + bbox[b]) * stride;
    const cy = (row + bbox[b + 1]) * stride;
    const w = Math.exp(bbox[b + 2]) * stride;
    const h = Math.exp(bbox[b + 3]) * stride;

    detections.push([
      cx - w * 0.5,
      cy - h * 0.5,
      w,
      h,
      (kps[k] + col) * stride,
      (kps[k + 1] + row) * stride,
      (kps[k + 2] + col) * stride,
      (kps[k + 3] + row) * stride,
      (kps[k + 4] + col) * stride,
      (kps[k + 5] + row) * stride,
      (kps[k + 6] + col) * stride,
      (kps[k + 7] + row) * stride,
      (kps[k + 8] + col) * stride,
      (kps[k + 9] + row) * stride,
      score
    ]);
  }

  return detections;
}

function iou(a, b) {
  const ax1 = a[0];
  const ay1 = a[1];
  const ax2 = a[0] + a[2];
  const ay2 = a[1] + a[3];

  const bx1 = b[0];
  const by1 = b[1];
  const bx2 = b[0] + b[2];
  const by2 = b[1] + b[3];

  const interX1 = Math.max(ax1, bx1);
  const interY1 = Math.max(ay1, by1);
  const interX2 = Math.min(ax2, bx2);
  const interY2 = Math.min(ay2, by2);

  const interW = Math.max(0, interX2 - interX1);
  const interH = Math.max(0, interY2 - interY1);
  const interArea = interW * interH;

  const areaA = Math.max(0, ax2 - ax1) * Math.max(0, ay2 - ay1);
  const areaB = Math.max(0, bx2 - bx1) * Math.max(0, by2 - by1);
  const denom = areaA + areaB - interArea;
  return denom <= 0 ? 0 : interArea / denom;
}

function nms(rows, iouThreshold, topK) {
  const sorted = [...rows].sort((a, b) => b[14] - a[14]);
  const kept = [];

  for (const candidate of sorted) {
    let suppressed = false;
    for (const keep of kept) {
      if (iou(candidate, keep) > iouThreshold) {
        suppressed = true;
        break;
      }
    }

    if (!suppressed) {
      kept.push(candidate);
    }

    if (kept.length >= topK) {
      break;
    }
  }

  return kept;
}

async function decodeImage(filePath) {
  const bytes = await fs.readFile(filePath);
  const lower = filePath.toLowerCase();
  if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) {
    const decoded = jpeg.decode(bytes, { useTArray: true, formatAsRGBA: true });
    return {
      data: decoded.data,
      width: decoded.width,
      height: decoded.height
    };
  }
  if (lower.endsWith('.png')) {
    const decoded = PNG.sync.read(bytes);
    return {
      data: decoded.data,
      width: decoded.width,
      height: decoded.height
    };
  }
  throw new Error(`Unsupported image extension for ${filePath}`);
}

function tensorToFloat32(tensor) {
  return tensor.data instanceof Float32Array ? tensor.data : new Float32Array(tensor.data);
}

async function main() {
  const lockRaw = await fs.readFile(LOCK_PATH, 'utf8');
  const lock = JSON.parse(lockRaw);

  const modelBytes = await fs.readFile(MODEL_PATH);
  const modelSha256 = createHash('sha256').update(modelBytes).digest('hex');

  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;

  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ['wasm']
  });

  const fixtureOutputs = {};

  for (const fixture of lock.fixtures) {
    const fixturePath = path.join(FIXTURE_DIR, fixture.filename);
    const image = await decodeImage(fixturePath);
    const prep = preprocessToNchw(image);

    const feeds = {
      [session.inputNames[0]]: new ort.Tensor('float32', prep.input, [1, 3, prep.paddedHeight, prep.paddedWidth])
    };

    const outputs = await session.run(feeds);

    const raw = {
      cls_8: tensorToFloat32(outputs.cls_8),
      cls_16: tensorToFloat32(outputs.cls_16),
      cls_32: tensorToFloat32(outputs.cls_32),
      obj_8: tensorToFloat32(outputs.obj_8),
      obj_16: tensorToFloat32(outputs.obj_16),
      obj_32: tensorToFloat32(outputs.obj_32),
      bbox_8: tensorToFloat32(outputs.bbox_8),
      bbox_16: tensorToFloat32(outputs.bbox_16),
      bbox_32: tensorToFloat32(outputs.bbox_32),
      kps_8: tensorToFloat32(outputs.kps_8),
      kps_16: tensorToFloat32(outputs.kps_16),
      kps_32: tensorToFloat32(outputs.kps_32)
    };

    const rows8 = Math.ceil(prep.paddedHeight / 8);
    const cols8 = Math.ceil(prep.paddedWidth / 8);
    const rows16 = Math.ceil(prep.paddedHeight / 16);
    const cols16 = Math.ceil(prep.paddedWidth / 16);
    const rows32 = Math.ceil(prep.paddedHeight / 32);
    const cols32 = Math.ceil(prep.paddedWidth / 32);

    const decoded = [
      ...decodeHead(rows8, cols8, 8, raw.cls_8, raw.obj_8, raw.bbox_8, raw.kps_8, SCORE_THRESHOLD),
      ...decodeHead(rows16, cols16, 16, raw.cls_16, raw.obj_16, raw.bbox_16, raw.kps_16, SCORE_THRESHOLD),
      ...decodeHead(rows32, cols32, 32, raw.cls_32, raw.obj_32, raw.bbox_32, raw.kps_32, SCORE_THRESHOLD)
    ];

    const finalRows = nms(decoded, NMS_THRESHOLD, TOP_K);

    fixtureOutputs[fixture.filename] = {
      width: image.width,
      height: image.height,
      paddedWidth: prep.paddedWidth,
      paddedHeight: prep.paddedHeight,
      detections: finalRows
    };
  }

  const payload = {
    generatedAt: new Date().toISOString(),
    source: {
      opencvZooRepo: lock.opencvZoo.repo,
      opencvZooCommit: lock.opencvZoo.commit,
      modelFile: lock.yunetModel.filename,
      modelSha256
    },
    config: {
      scoreThreshold: SCORE_THRESHOLD,
      nmsThreshold: NMS_THRESHOLD,
      topK: TOP_K
    },
    fixtures: fixtureOutputs
  };

  await fs.mkdir(path.dirname(OUTPUT_PATH), { recursive: true });
  await fs.writeFile(OUTPUT_PATH, `${JSON.stringify(payload, null, 2)}\n`);

  console.log(JSON.stringify({ outputPath: OUTPUT_PATH, fixtureCount: Object.keys(fixtureOutputs).length }, null, 2));
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
