struct Params {
  row_stride: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

@group(0) @binding(0) var<storage, read> rows: array<f32>;
@group(0) @binding(1) var<storage, read> selected_indices: array<u32>;
@group(0) @binding(2) var<storage, read> selected_count: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_rows: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

fn row_base(index: u32) -> u32 {
  return index * params.row_stride;
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let out_index = gid.x;
  let total = selected_count[0];

  if (out_index >= total) {
    return;
  }

  let src_index = selected_indices[out_index];
  let src_base = row_base(src_index);
  let dst_base = row_base(out_index);

  for (var i: u32 = 0u; i < params.row_stride; i = i + 1u) {
    out_rows[dst_base + i] = rows[src_base + i];
  }
}
