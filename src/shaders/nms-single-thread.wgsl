struct Params {
  total_candidates: u32,
  top_k: u32,
  row_stride: u32,
  _pad0: u32,
  iou_threshold: f32,
  _pad1: u32,
  _pad2: u32,
  _pad3: u32,
}

@group(0) @binding(0) var<storage, read> rows: array<f32>;
@group(0) @binding(1) var<storage, read_write> suppressed: array<u32>;
@group(0) @binding(2) var<storage, read_write> selected_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> selected_count: array<u32>;
@group(0) @binding(4) var<uniform> params: Params;

fn row_base(index: u32) -> u32 {
  return index * params.row_stride;
}

fn row_score(index: u32) -> f32 {
  return rows[row_base(index) + 14u];
}

fn iou(a_index: u32, b_index: u32) -> f32 {
  let a_base = row_base(a_index);
  let b_base = row_base(b_index);

  let ax1 = rows[a_base + 0u];
  let ay1 = rows[a_base + 1u];
  let ax2 = ax1 + rows[a_base + 2u];
  let ay2 = ay1 + rows[a_base + 3u];

  let bx1 = rows[b_base + 0u];
  let by1 = rows[b_base + 1u];
  let bx2 = bx1 + rows[b_base + 2u];
  let by2 = by1 + rows[b_base + 3u];

  let inter_x1 = max(ax1, bx1);
  let inter_y1 = max(ay1, by1);
  let inter_x2 = min(ax2, bx2);
  let inter_y2 = min(ay2, by2);

  let inter_w = max(0.0, inter_x2 - inter_x1);
  let inter_h = max(0.0, inter_y2 - inter_y1);
  let inter_area = inter_w * inter_h;

  let area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1);
  let area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1);
  let denom = area_a + area_b - inter_area;

  if (denom <= 0.0) {
    return 0.0;
  }

  return inter_area / denom;
}

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x != 0u || gid.y != 0u || gid.z != 0u) {
    return;
  }

  for (var i: u32 = 0u; i < params.total_candidates; i = i + 1u) {
    suppressed[i] = 0u;
  }

  var kept: u32 = 0u;
  loop {
    if (kept >= params.top_k) {
      break;
    }

    var best_index: u32 = 0xffffffffu;
    var best_score: f32 = 0.0;

    for (var i: u32 = 0u; i < params.total_candidates; i = i + 1u) {
      if (suppressed[i] == 1u) {
        continue;
      }

      let score = row_score(i);
      if (score > best_score) {
        best_score = score;
        best_index = i;
      }
    }

    if (best_index == 0xffffffffu || best_score <= 0.0) {
      break;
    }

    selected_indices[kept] = best_index;
    kept = kept + 1u;
    suppressed[best_index] = 1u;

    for (var j: u32 = 0u; j < params.total_candidates; j = j + 1u) {
      if (suppressed[j] == 1u) {
        continue;
      }

      let score = row_score(j);
      if (score <= 0.0) {
        suppressed[j] = 1u;
        continue;
      }

      let overlap = iou(best_index, j);
      if (overlap > params.iou_threshold) {
        suppressed[j] = 1u;
      }
    }
  }

  selected_count[0] = kept;
}
