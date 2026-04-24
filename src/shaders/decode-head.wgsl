struct Params {
  cell_count: u32,
  cols: u32,
  stride: u32,
  output_offset: u32,
  score_threshold: f32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

const ROW_STRIDE: u32 = 15u;

@group(0) @binding(0) var<storage, read> cls_values: array<f32>;
@group(0) @binding(1) var<storage, read> obj_values: array<f32>;
@group(0) @binding(2) var<storage, read> bbox_values: array<f32>;
@group(0) @binding(3) var<storage, read> kps_values: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_rows: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

fn clamp01(value: f32) -> f32 {
  return clamp(value, 0.0, 1.0);
}

fn row_base(index: u32) -> u32 {
  return (params.output_offset + index) * ROW_STRIDE;
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= params.cell_count) {
    return;
  }

  let row = index / params.cols;
  let col = index % params.cols;
  let score = sqrt(clamp01(cls_values[index]) * clamp01(obj_values[index]));
  let out_base = row_base(index);

  if (score < params.score_threshold) {
    for (var i: u32 = 0u; i < ROW_STRIDE; i = i + 1u) {
      out_rows[out_base + i] = 0.0;
    }
    return;
  }

  let bbox_base = index * 4u;
  let kps_base = index * 10u;

  let stridef = f32(params.stride);
  let cx = (f32(col) + bbox_values[bbox_base + 0u]) * stridef;
  let cy = (f32(row) + bbox_values[bbox_base + 1u]) * stridef;
  let w = exp(bbox_values[bbox_base + 2u]) * stridef;
  let h = exp(bbox_values[bbox_base + 3u]) * stridef;

  out_rows[out_base + 0u] = cx - w * 0.5;
  out_rows[out_base + 1u] = cy - h * 0.5;
  out_rows[out_base + 2u] = w;
  out_rows[out_base + 3u] = h;

  out_rows[out_base + 4u] = (kps_values[kps_base + 0u] + f32(col)) * stridef;
  out_rows[out_base + 5u] = (kps_values[kps_base + 1u] + f32(row)) * stridef;
  out_rows[out_base + 6u] = (kps_values[kps_base + 2u] + f32(col)) * stridef;
  out_rows[out_base + 7u] = (kps_values[kps_base + 3u] + f32(row)) * stridef;
  out_rows[out_base + 8u] = (kps_values[kps_base + 4u] + f32(col)) * stridef;
  out_rows[out_base + 9u] = (kps_values[kps_base + 5u] + f32(row)) * stridef;
  out_rows[out_base + 10u] = (kps_values[kps_base + 6u] + f32(col)) * stridef;
  out_rows[out_base + 11u] = (kps_values[kps_base + 7u] + f32(row)) * stridef;
  out_rows[out_base + 12u] = (kps_values[kps_base + 8u] + f32(col)) * stridef;
  out_rows[out_base + 13u] = (kps_values[kps_base + 9u] + f32(row)) * stridef;
  out_rows[out_base + 14u] = score;
}
