struct Params {
  count: u32,
}

@group(0) @binding(0) var<storage, read> bbox_values: array<f32>;
@group(0) @binding(1) var<storage, read> kps_values: array<f32>;
@group(0) @binding(2) var<storage, read> meta_values: array<f32>; // [col,row,stride] triplets
@group(0) @binding(3) var<storage, read_write> out_values: array<f32>; // 14 values per candidate
@group(0) @binding(4) var<uniform> params: Params;

fn out_index(candidate: u32, field: u32) -> u32 {
  return candidate * 14u + field;
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let candidate = gid.x;
  if (candidate >= params.count) {
    return;
  }

  let meta_base = candidate * 3u;
  let col = meta_values[meta_base + 0u];
  let row = meta_values[meta_base + 1u];
  let stride = meta_values[meta_base + 2u];

  let bbox_base = candidate * 4u;
  let cx = (col + bbox_values[bbox_base + 0u]) * stride;
  let cy = (row + bbox_values[bbox_base + 1u]) * stride;
  let w = exp(bbox_values[bbox_base + 2u]) * stride;
  let h = exp(bbox_values[bbox_base + 3u]) * stride;
  let x1 = cx - w * 0.5;
  let y1 = cy - h * 0.5;

  out_values[out_index(candidate, 0u)] = x1;
  out_values[out_index(candidate, 1u)] = y1;
  out_values[out_index(candidate, 2u)] = w;
  out_values[out_index(candidate, 3u)] = h;

  let kps_base = candidate * 10u;
  for (var n: u32 = 0u; n < 5u; n = n + 1u) {
    let x = (kps_values[kps_base + 2u * n] + col) * stride;
    let y = (kps_values[kps_base + 2u * n + 1u] + row) * stride;
    out_values[out_index(candidate, 4u + 2u * n)] = x;
    out_values[out_index(candidate, 4u + 2u * n + 1u)] = y;
  }
}
