import type { GuardCounters, RuntimeMode } from './types';

export class GpuGuard {
  private mode: RuntimeMode = 'diagnostic';

  public readonly counters: GuardCounters = {
    textureReadbacks: 0,
    bufferMapReads: 0,
    cpuTensorMaterializations: 0
  };

  public setMode(mode: RuntimeMode): void {
    this.mode = mode;
  }

  public getMode(): RuntimeMode {
    return this.mode;
  }

  public markTextureReadback(): void {
    this.counters.textureReadbacks += 1;
    if (this.mode === 'production') {
      throw new Error('GPU guard violation: texture readback is disallowed in production mode.');
    }
  }

  public markBufferMapRead(): void {
    this.counters.bufferMapReads += 1;
    if (this.mode === 'production') {
      throw new Error('GPU guard violation: buffer map read is disallowed in production mode.');
    }
  }

  public markCpuTensorMaterialization(): void {
    this.counters.cpuTensorMaterializations += 1;
    if (this.mode === 'production') {
      throw new Error('GPU guard violation: CPU tensor materialization is disallowed in production mode.');
    }
  }

  public cloneCounters(): GuardCounters {
    return {
      textureReadbacks: this.counters.textureReadbacks,
      bufferMapReads: this.counters.bufferMapReads,
      cpuTensorMaterializations: this.counters.cpuTensorMaterializations
    };
  }

  public resetCounters(): void {
    this.counters.textureReadbacks = 0;
    this.counters.bufferMapReads = 0;
    this.counters.cpuTensorMaterializations = 0;
  }
}
