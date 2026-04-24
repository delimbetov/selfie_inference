struct Params {
  count: u32,
}

@group(0) @binding(0) var<storage, read> cls_values: array<f32>;
@group(0) @binding(1) var<storage, read> obj_values: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_scores: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

fn clamp01(value: f32) -> f32 {
  return clamp(value, 0.0, 1.0);
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= params.count) {
    return;
  }

  let cls = clamp01(cls_values[index]);
  let obj = clamp01(obj_values[index]);
  out_scores[index] = sqrt(cls * obj);
}
