import { YUNET_OUTPUT_NAMES } from './constants';
import type { YuNetRawHeadContract, YuNetRawHeads } from './types';

export type OrtHandle = {
  ort: any;
  session: any;
  executionProvider: string;
};

export type YuNetRawHeadGpu = Record<(typeof YUNET_OUTPUT_NAMES)[number], any>;

export async function createYuNetSessionWebGpu(modelUrl: string, device?: GPUDevice): Promise<OrtHandle> {
  const ort = await import('onnxruntime-web/webgpu');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = '/node_modules/onnxruntime-web/dist/';

  const executionProviders = device ? [{ name: 'webgpu', device }] : ['webgpu'];

  const session = await ort.InferenceSession.create(modelUrl, {
    executionProviders,
    graphOptimizationLevel: 'all'
  });

  return {
    ort,
    session,
    executionProvider: 'webgpu'
  };
}

function toFloat32(output: any, name: string): Float32Array {
  if (!output || output.type !== 'float32' || !output.data) {
    throw new Error(`Unexpected output tensor for ${name}.`);
  }
  return output.data instanceof Float32Array ? output.data : new Float32Array(output.data);
}

export function readRawHeadContract(outputs: Record<string, any>): YuNetRawHeadContract {
  const names = Object.keys(outputs);
  const shapes: Record<string, number[]> = {};
  const dtypes: Record<string, string> = {};

  for (const name of names) {
    const tensor = outputs[name];
    shapes[name] = Array.isArray(tensor?.dims) ? [...tensor.dims] : [];
    dtypes[name] = String(tensor?.type ?? 'unknown');
  }

  return {
    names,
    shapes,
    dtypes
  };
}

export function isExpectedRawHeadContract(contract: YuNetRawHeadContract): boolean {
  return YUNET_OUTPUT_NAMES.every((name) => contract.names.includes(name));
}

export async function runYuNetRawInference(
  handle: OrtHandle,
  inputData: Float32Array,
  dims: [number, number, number, number]
): Promise<{ raw: YuNetRawHeads; contract: YuNetRawHeadContract }> {
  const inputName = handle.session.inputNames?.[0];
  if (!inputName) {
    throw new Error('YuNet session is missing input names.');
  }

  const inputTensor = new handle.ort.Tensor('float32', inputData, dims);
  const outputs = (await handle.session.run({ [inputName]: inputTensor })) as Record<string, any>;

  const contract = readRawHeadContract(outputs);

  const raw: YuNetRawHeads = {
    cls_8: toFloat32(outputs.cls_8, 'cls_8'),
    cls_16: toFloat32(outputs.cls_16, 'cls_16'),
    cls_32: toFloat32(outputs.cls_32, 'cls_32'),
    obj_8: toFloat32(outputs.obj_8, 'obj_8'),
    obj_16: toFloat32(outputs.obj_16, 'obj_16'),
    obj_32: toFloat32(outputs.obj_32, 'obj_32'),
    bbox_8: toFloat32(outputs.bbox_8, 'bbox_8'),
    bbox_16: toFloat32(outputs.bbox_16, 'bbox_16'),
    bbox_32: toFloat32(outputs.bbox_32, 'bbox_32'),
    kps_8: toFloat32(outputs.kps_8, 'kps_8'),
    kps_16: toFloat32(outputs.kps_16, 'kps_16'),
    kps_32: toFloat32(outputs.kps_32, 'kps_32')
  };

  return { raw, contract };
}

export async function runYuNetRawInferenceGpu(
  handle: OrtHandle,
  inputBuffer: GPUBuffer,
  dims: [number, number, number, number],
  device: GPUDevice
): Promise<{ raw: YuNetRawHeadGpu; contract: YuNetRawHeadContract; allGpu: boolean; locations: Record<string, string> }> {
  const inputName = handle.session.inputNames?.[0];
  if (!inputName) {
    throw new Error('YuNet session is missing input names.');
  }

  const inputTensor = handle.ort.Tensor.fromGpuBuffer(inputBuffer, {
    dataType: 'float32',
    dims
  });

  try {
    const inputHeight = dims[2];
    const inputWidth = dims[3];
    const cells8 = Math.ceil(inputHeight / 8) * Math.ceil(inputWidth / 8);
    const cells16 = Math.ceil(inputHeight / 16) * Math.ceil(inputWidth / 16);
    const cells32 = Math.ceil(inputHeight / 32) * Math.ceil(inputWidth / 32);

    const createOutputTensor = (shape: readonly number[]) => {
      const elementCount = shape.reduce((acc, value) => acc * value, 1);
      const buffer = device.createBuffer({
        size: Math.max(4, elementCount * 4),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      });

      return handle.ort.Tensor.fromGpuBuffer(buffer, {
        dataType: 'float32',
        dims: [...shape],
        dispose: () => {
          buffer.destroy();
        }
      });
    };

    const fetches: Record<string, any> = {
      cls_8: createOutputTensor([1, cells8, 1]),
      cls_16: createOutputTensor([1, cells16, 1]),
      cls_32: createOutputTensor([1, cells32, 1]),
      obj_8: createOutputTensor([1, cells8, 1]),
      obj_16: createOutputTensor([1, cells16, 1]),
      obj_32: createOutputTensor([1, cells32, 1]),
      bbox_8: createOutputTensor([1, cells8, 4]),
      bbox_16: createOutputTensor([1, cells16, 4]),
      bbox_32: createOutputTensor([1, cells32, 4]),
      kps_8: createOutputTensor([1, cells8, 10]),
      kps_16: createOutputTensor([1, cells16, 10]),
      kps_32: createOutputTensor([1, cells32, 10])
    };

    const outputs = (await handle.session.run({ [inputName]: inputTensor }, fetches)) as Record<string, any>;

    const contract = readRawHeadContract(outputs);
    const locations: Record<string, string> = {};
    let allGpu = true;

    for (const name of YUNET_OUTPUT_NAMES) {
      const location = String(outputs[name]?.location ?? 'unknown');
      locations[name] = location;
      if (location !== 'gpu-buffer') {
        allGpu = false;
      }
    }

    return {
      raw: outputs as YuNetRawHeadGpu,
      contract,
      allGpu,
      locations
    };
  } finally {
    if (typeof inputTensor.dispose === 'function') {
      inputTensor.dispose();
    }
  }
}

export function disposeTensorMap(tensors: Record<string, any> | null | undefined): void {
  if (!tensors) {
    return;
  }

  for (const value of Object.values(tensors)) {
    if (value && typeof value.dispose === 'function') {
      value.dispose();
    }
  }
}
