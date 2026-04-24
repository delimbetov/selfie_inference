import scoreDecodeShader from '../shaders/score-decode.wgsl?raw';
import decodeBboxKpsShader from '../shaders/decode-bbox-kps.wgsl?raw';
import type { DecodeCandidateMeta, DetectionRow, YuNetConfig, YuNetRawHeads } from './types';

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

export function decodeScoreCpu(cls: number, obj: number): number {
  return Math.sqrt(clamp01(cls) * clamp01(obj));
}

export async function decodeScoresGpu(
  device: GPUDevice,
  clsValues: Float32Array,
  objValues: Float32Array
): Promise<Float32Array> {
  if (clsValues.length !== objValues.length) {
    throw new Error('Score decode expects cls/object arrays with identical lengths.');
  }

  const count = clsValues.length;
  const byteLength = count * 4;

  const clsBuffer = device.createBuffer({
    label: 'score-decode-cls',
    size: byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
  });
  const objBuffer = device.createBuffer({
    label: 'score-decode-obj',
    size: byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
  });
  const outBuffer = device.createBuffer({
    label: 'score-decode-out',
    size: byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
  });
  const paramsBuffer = device.createBuffer({
    label: 'score-decode-params',
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
  });

  const clsUpload = new Float32Array(clsValues);
  const objUpload = new Float32Array(objValues);
  device.queue.writeBuffer(clsBuffer, 0, clsUpload);
  device.queue.writeBuffer(objBuffer, 0, objUpload);
  device.queue.writeBuffer(paramsBuffer, 0, new Uint32Array([count, 0, 0, 0]));

  const pipeline = device.createComputePipeline({
    label: 'score-decode-pipeline',
    layout: 'auto',
    compute: {
      module: device.createShaderModule({ code: scoreDecodeShader }),
      entryPoint: 'main'
    }
  });

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: clsBuffer } },
      { binding: 1, resource: { buffer: objBuffer } },
      { binding: 2, resource: { buffer: outBuffer } },
      { binding: 3, resource: { buffer: paramsBuffer } }
    ]
  });

  const encoder = device.createCommandEncoder({ label: 'score-decode-encoder' });
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(Math.ceil(count / 128), 1, 1);
  pass.end();

  const readBuffer = device.createBuffer({
    size: byteLength,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
  });
  encoder.copyBufferToBuffer(outBuffer, 0, readBuffer, 0, byteLength);
  device.queue.submit([encoder.finish()]);

  await readBuffer.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(readBuffer.getMappedRange().slice(0));
  readBuffer.unmap();

  clsBuffer.destroy();
  objBuffer.destroy();
  outBuffer.destroy();
  paramsBuffer.destroy();
  readBuffer.destroy();

  return out;
}

export type DecodedGeometry = {
  x: number;
  y: number;
  w: number;
  h: number;
  landmarks: [number, number, number, number, number, number, number, number, number, number];
};

export function decodeBboxAndLandmarksCpu(
  bbox: Float32Array,
  kps: Float32Array,
  metas: DecodeCandidateMeta[]
): DecodedGeometry[] {
  const out: DecodedGeometry[] = [];
  for (let i = 0; i < metas.length; i += 1) {
    const m = metas[i];
    const b = i * 4;
    const k = i * 10;

    const cx = (m.col + bbox[b]) * m.stride;
    const cy = (m.row + bbox[b + 1]) * m.stride;
    const w = Math.exp(bbox[b + 2]) * m.stride;
    const h = Math.exp(bbox[b + 3]) * m.stride;
    const x = cx - w * 0.5;
    const y = cy - h * 0.5;

    const landmarks = [
      (kps[k] + m.col) * m.stride,
      (kps[k + 1] + m.row) * m.stride,
      (kps[k + 2] + m.col) * m.stride,
      (kps[k + 3] + m.row) * m.stride,
      (kps[k + 4] + m.col) * m.stride,
      (kps[k + 5] + m.row) * m.stride,
      (kps[k + 6] + m.col) * m.stride,
      (kps[k + 7] + m.row) * m.stride,
      (kps[k + 8] + m.col) * m.stride,
      (kps[k + 9] + m.row) * m.stride
    ] as DecodedGeometry['landmarks'];

    out.push({ x, y, w, h, landmarks });
  }
  return out;
}

export async function decodeBboxAndLandmarksGpu(
  device: GPUDevice,
  bbox: Float32Array,
  kps: Float32Array,
  metas: DecodeCandidateMeta[]
): Promise<Float32Array> {
  const count = metas.length;
  const bboxBytes = bbox.byteLength;
  const kpsBytes = kps.byteLength;
  const metaArray = new Float32Array(count * 3);
  for (let i = 0; i < count; i += 1) {
    const base = i * 3;
    metaArray[base] = metas[i].col;
    metaArray[base + 1] = metas[i].row;
    metaArray[base + 2] = metas[i].stride;
  }

  const outBytes = count * 14 * 4;

  const bboxBuffer = device.createBuffer({ size: bboxBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const kpsBuffer = device.createBuffer({ size: kpsBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const metaBuffer = device.createBuffer({ size: metaArray.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const outBuffer = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const paramsBuffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

  const bboxUpload = new Float32Array(bbox);
  const kpsUpload = new Float32Array(kps);
  device.queue.writeBuffer(bboxBuffer, 0, bboxUpload);
  device.queue.writeBuffer(kpsBuffer, 0, kpsUpload);
  device.queue.writeBuffer(metaBuffer, 0, metaArray);
  device.queue.writeBuffer(paramsBuffer, 0, new Uint32Array([count, 0, 0, 0]));

  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: {
      module: device.createShaderModule({ code: decodeBboxKpsShader }),
      entryPoint: 'main'
    }
  });

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: bboxBuffer } },
      { binding: 1, resource: { buffer: kpsBuffer } },
      { binding: 2, resource: { buffer: metaBuffer } },
      { binding: 3, resource: { buffer: outBuffer } },
      { binding: 4, resource: { buffer: paramsBuffer } }
    ]
  });

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(Math.ceil(count / 128), 1, 1);
  pass.end();

  const readBuffer = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  encoder.copyBufferToBuffer(outBuffer, 0, readBuffer, 0, outBytes);
  device.queue.submit([encoder.finish()]);

  await readBuffer.mapAsync(GPUMapMode.READ);
  const decoded = new Float32Array(readBuffer.getMappedRange().slice(0));
  readBuffer.unmap();

  bboxBuffer.destroy();
  kpsBuffer.destroy();
  metaBuffer.destroy();
  outBuffer.destroy();
  paramsBuffer.destroy();
  readBuffer.destroy();

  return decoded;
}

function decodeHead(
  rows: number,
  cols: number,
  stride: number,
  cls: Float32Array,
  obj: Float32Array,
  bbox: Float32Array,
  kps: Float32Array,
  threshold: number
): DetectionRow[] {
  const detections: DetectionRow[] = [];
  const cellCount = rows * cols;

  for (let index = 0; index < cellCount; index += 1) {
    const row = Math.floor(index / cols);
    const col = index % cols;
    const score = decodeScoreCpu(cls[index], obj[index]);
    if (score < threshold) {
      continue;
    }

    const b = index * 4;
    const k = index * 10;
    const cx = (col + bbox[b]) * stride;
    const cy = (row + bbox[b + 1]) * stride;
    const w = Math.exp(bbox[b + 2]) * stride;
    const h = Math.exp(bbox[b + 3]) * stride;

    const detection: DetectionRow = [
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
    ];

    detections.push(detection);
  }

  return detections;
}

export function decodeAllHeadsCpu(raw: YuNetRawHeads, config: YuNetConfig): DetectionRow[] {
  const rows8 = Math.ceil(config.inputHeight / 8);
  const cols8 = Math.ceil(config.inputWidth / 8);
  const rows16 = Math.ceil(config.inputHeight / 16);
  const cols16 = Math.ceil(config.inputWidth / 16);
  const rows32 = Math.ceil(config.inputHeight / 32);
  const cols32 = Math.ceil(config.inputWidth / 32);

  return [
    ...decodeHead(rows8, cols8, 8, raw.cls_8, raw.obj_8, raw.bbox_8, raw.kps_8, config.scoreThreshold),
    ...decodeHead(rows16, cols16, 16, raw.cls_16, raw.obj_16, raw.bbox_16, raw.kps_16, config.scoreThreshold),
    ...decodeHead(rows32, cols32, 32, raw.cls_32, raw.obj_32, raw.bbox_32, raw.kps_32, config.scoreThreshold)
  ];
}
