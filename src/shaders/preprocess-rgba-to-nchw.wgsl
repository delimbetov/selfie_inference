struct Params {
  src_width: u32,
  src_height: u32,
  src_stride_words: u32,
  dst_width: u32,
  dst_height: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

@group(0) @binding(0) var<storage, read> src_rgba: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_tensor: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

fn nchw_index(channel: u32, x: u32, y: u32) -> u32 {
  let plane = params.dst_width * params.dst_height;
  return channel * plane + y * params.dst_width + x;
}

fn unpack_channel(packed: u32, shift_bits: u32) -> f32 {
  return f32((packed >> shift_bits) & 0xffu);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.dst_width || gid.y >= params.dst_height) {
    return;
  }

  let src_x_norm = (f32(gid.x) + 0.5) / f32(params.dst_width);
  let src_y_norm = (f32(gid.y) + 0.5) / f32(params.dst_height);
  let src_x = clamp(u32(src_x_norm * f32(params.src_width)), 0u, params.src_width - 1u);
  let src_y = clamp(u32(src_y_norm * f32(params.src_height)), 0u, params.src_height - 1u);

  let packed = src_rgba[src_y * params.src_stride_words + src_x];
  let r = unpack_channel(packed, 0u);
  let g = unpack_channel(packed, 8u);
  let b = unpack_channel(packed, 16u);

  out_tensor[nchw_index(0u, gid.x, gid.y)] = b;
  out_tensor[nchw_index(1u, gid.x, gid.y)] = g;
  out_tensor[nchw_index(2u, gid.x, gid.y)] = r;
}
