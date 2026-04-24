import type { PipelineStageReport } from './types';
import { createStageReport } from './stage';

export type IngestResult = {
  texture: GPUTexture;
  width: number;
  height: number;
};

export async function loadFixtureImageBitmap(filename: string): Promise<ImageBitmap> {
  const response = await fetch(`/assets/fixtures/${filename}`, { cache: 'no-store' });
  if (!response.ok) {
    throw new Error(`Fixture image is unavailable: ${filename}`);
  }

  const blob = await response.blob();
  return createImageBitmap(blob);
}

export function createTextureFromImageBitmap(device: GPUDevice, bitmap: ImageBitmap): IngestResult {
  const width = Math.max(1, Math.floor(bitmap.width));
  const height = Math.max(1, Math.floor(bitmap.height));

  const texture = device.createTexture({
    label: `fixture-texture-${width}x${height}`,
    size: { width, height, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage:
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.COPY_SRC |
      GPUTextureUsage.RENDER_ATTACHMENT
  });

  device.queue.copyExternalImageToTexture(
    { source: bitmap },
    { texture },
    { width, height }
  );

  return { texture, width, height };
}

export function createIngestReport(result: IngestResult): PipelineStageReport {
  return createStageReport({
    stageId: '03_ingest_gpu_texture',
    pass: result.width > 0 && result.height > 0,
    gpuCapable: true,
    usedCpu: false,
    metrics: {
      width: result.width,
      height: result.height
    }
  });
}
