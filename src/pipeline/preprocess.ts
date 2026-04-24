import preprocessShader from '../shaders/preprocess-rgba-to-nchw.wgsl?raw';
import { createStageReport } from './stage';
import type { PipelineStageReport, PreprocessResult } from './types';
import { GpuGuard } from './gpu-guard';

const DIVISOR = 32;

function padToDivisor(value: number, divisor = DIVISOR): number {
  return Math.ceil(Math.max(1, value) / divisor) * divisor;
}

export function computePaddedShape(width: number, height: number): { paddedWidth: number; paddedHeight: number } {
  return {
    paddedWidth: padToDivisor(width),
    paddedHeight: padToDivisor(height)
  };
}

export async function readbackFloatBuffer(
  buffer: GPUBuffer,
  elementCount: number,
  guard: GpuGuard
): Promise<Float32Array> {
  guard.markBufferMapRead();
  await buffer.mapAsync(GPUMapMode.READ);
  const mapped = new Float32Array(buffer.getMappedRange().slice(0));
  const tight = new Float32Array(elementCount);
  tight.set(mapped.subarray(0, elementCount));
  buffer.unmap();
  return tight;
}

export async function runGpuPreprocess(
  device: GPUDevice,
  sourceTexture: GPUTexture,
  sourceWidth: number,
  sourceHeight: number,
  guard: GpuGuard,
  includeReadbackSample: boolean,
  targetWidth: number,
  targetHeight: number
): Promise<PreprocessResult> {
  const { paddedWidth, paddedHeight } = computePaddedShape(targetWidth, targetHeight);
  const elementCount = 3 * paddedWidth * paddedHeight;
  const sourceBytesPerRow = sourceWidth * 4;
  const alignedSourceBytesPerRow = Math.ceil(sourceBytesPerRow / 256) * 256;
  const sourceStrideWords = alignedSourceBytesPerRow / 4;

  const outputBuffer = device.createBuffer({
    label: 'yunet-preprocess-output',
    size: elementCount * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  });

  const rgbaBuffer = device.createBuffer({
    label: 'yunet-preprocess-rgba-staging',
    size: alignedSourceBytesPerRow * sourceHeight,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE
  });

  const paramsBuffer = device.createBuffer({
    label: 'yunet-preprocess-params',
    size: 32,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
  });

  device.queue.writeBuffer(
    paramsBuffer,
    0,
    new Uint32Array([sourceWidth, sourceHeight, sourceStrideWords, paddedWidth, paddedHeight, 0, 0, 0])
  );

  const shaderModule = device.createShaderModule({
    label: 'yunet-preprocess-shader',
    code: preprocessShader
  });

  const pipeline = device.createComputePipeline({
    label: 'yunet-preprocess-pipeline',
    layout: 'auto',
    compute: {
      module: shaderModule,
      entryPoint: 'main'
    }
  });

  const bindGroup = device.createBindGroup({
    label: 'yunet-preprocess-bindgroup',
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: rgbaBuffer } },
      { binding: 1, resource: { buffer: outputBuffer } },
      { binding: 2, resource: { buffer: paramsBuffer } }
    ]
  });

  const encoder = device.createCommandEncoder({ label: 'yunet-preprocess-encoder' });
  encoder.copyTextureToBuffer(
    { texture: sourceTexture },
    { buffer: rgbaBuffer, bytesPerRow: alignedSourceBytesPerRow, rowsPerImage: sourceHeight },
    { width: sourceWidth, height: sourceHeight, depthOrArrayLayers: 1 }
  );
  const pass = encoder.beginComputePass({ label: 'yunet-preprocess-pass' });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(Math.ceil(paddedWidth / 8), Math.ceil(paddedHeight / 8), 1);
  pass.end();
  device.queue.submit([encoder.finish()]);

  let readbackSample: Float32Array | undefined;
  if (includeReadbackSample) {
    const readbackBuffer = device.createBuffer({
      size: elementCount * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    });

    const copy = device.createCommandEncoder({ label: 'yunet-preprocess-readback-copy' });
    copy.copyBufferToBuffer(outputBuffer, 0, readbackBuffer, 0, elementCount * 4);
    device.queue.submit([copy.finish()]);
    readbackSample = await readbackFloatBuffer(readbackBuffer, elementCount, guard);
    readbackBuffer.destroy();
  }

  paramsBuffer.destroy();
  rgbaBuffer.destroy();

  return {
    sourceWidth,
    sourceHeight,
    paddedWidth,
    paddedHeight,
    nchwElementCount: elementCount,
    outputBuffer,
    readbackSample
  };
}

export function createPreprocessReport(result: PreprocessResult, includeReadbackSample: boolean): PipelineStageReport {
  return createStageReport({
    stageId: includeReadbackSample ? '05_preprocess_tensor_layout' : '04_preprocess_pad32',
    pass: result.nchwElementCount > 0 && result.paddedWidth % 32 === 0 && result.paddedHeight % 32 === 0,
    gpuCapable: true,
    usedCpu: includeReadbackSample,
    metrics: {
      sourceWidth: result.sourceWidth,
      sourceHeight: result.sourceHeight,
      paddedWidth: result.paddedWidth,
      paddedHeight: result.paddedHeight,
      nchwElementCount: result.nchwElementCount
    }
  });
}
