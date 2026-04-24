import { describe, expect, it } from 'vitest';

import { DEFAULT_YUNET_CONFIG } from '../../src/pipeline/constants';

describe('yuNet config defaults', () => {
  it('keeps expected stride and threshold defaults', () => {
    expect(DEFAULT_YUNET_CONFIG.strides).toEqual([8, 16, 32]);
    expect(DEFAULT_YUNET_CONFIG.scoreThreshold).toBeGreaterThan(0);
  });
});
