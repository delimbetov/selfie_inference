import type { YuNetConfig } from './types';

export const DEFAULT_YUNET_CONFIG: YuNetConfig = {
  inputWidth: 640,
  inputHeight: 640,
  scoreThreshold: 0.6,
  nmsThreshold: 0.3,
  topK: 5000,
  strides: [8, 16, 32]
};

export const YUNET_OUTPUT_NAMES = [
  'cls_8',
  'cls_16',
  'cls_32',
  'obj_8',
  'obj_16',
  'obj_32',
  'bbox_8',
  'bbox_16',
  'bbox_32',
  'kps_8',
  'kps_16',
  'kps_32'
] as const;

export const LOCKFILE_PUBLIC_PATH = '/assets/opencv-zoo-lock.json';
export const MODEL_PUBLIC_PATH = '/assets/models/face_detection_yunet_2023mar.onnx';
export const REFERENCE_DETECTIONS_PUBLIC_PATH = '/assets/reference/reference-detections.json';

export const WORKGROUP_SIZE = 8;
