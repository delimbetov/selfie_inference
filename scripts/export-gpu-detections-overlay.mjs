import fs from 'node:fs/promises';
import path from 'node:path';
import { spawn } from 'node:child_process';

import { chromium } from '@playwright/test';
import jpeg from 'jpeg-js';
import { PNG } from 'pngjs';

const ROOT = path.resolve(new URL('..', import.meta.url).pathname);
const BASE_URL = 'http://127.0.0.1:4174/';
const FIXTURE_NAME = process.argv[2] ?? 'largest_selfie.jpg';

const OUTPUT_DIR = path.join(ROOT, 'tests', 'reports', 'detections');
const OUTPUT_IMAGE_PATH = path.join(OUTPUT_DIR, `${FIXTURE_NAME.replace(/\.[^.]+$/, '')}.gpu-overlay.png`);
const OUTPUT_JSON_PATH = path.join(OUTPUT_DIR, `${FIXTURE_NAME.replace(/\.[^.]+$/, '')}.gpu-detections.json`);

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitForServer(url, timeoutMs = 45_000) {
  const startedAt = Date.now();
  for (;;) {
    try {
      const response = await fetch(url, { cache: 'no-store' });
      if (response.ok) {
        return;
      }
    } catch {
      // wait and retry
    }

    if (Date.now() - startedAt > timeoutMs) {
      throw new Error(`Timed out waiting for dev server at ${url}`);
    }
    await sleep(400);
  }
}

function setPixel(rgba, width, height, x, y, r, g, b, a = 255) {
  if (x < 0 || y < 0 || x >= width || y >= height) {
    return;
  }
  const idx = (y * width + x) * 4;
  rgba[idx + 0] = r;
  rgba[idx + 1] = g;
  rgba[idx + 2] = b;
  rgba[idx + 3] = a;
}

function drawRect(rgba, width, height, x, y, w, h, color, thickness = 2) {
  const x0 = Math.max(0, Math.floor(x));
  const y0 = Math.max(0, Math.floor(y));
  const x1 = Math.min(width - 1, Math.floor(x + w));
  const y1 = Math.min(height - 1, Math.floor(y + h));

  if (x1 <= x0 || y1 <= y0) {
    return;
  }

  for (let t = 0; t < thickness; t += 1) {
    const yt = y0 + t;
    const yb = y1 - t;
    const xl = x0 + t;
    const xr = x1 - t;

    for (let xx = xl; xx <= xr; xx += 1) {
      setPixel(rgba, width, height, xx, yt, color[0], color[1], color[2], 255);
      setPixel(rgba, width, height, xx, yb, color[0], color[1], color[2], 255);
    }

    for (let yy = yt; yy <= yb; yy += 1) {
      setPixel(rgba, width, height, xl, yy, color[0], color[1], color[2], 255);
      setPixel(rgba, width, height, xr, yy, color[0], color[1], color[2], 255);
    }
  }
}

function drawLandmarkCross(rgba, width, height, x, y, color) {
  const cx = Math.floor(x);
  const cy = Math.floor(y);
  for (let d = -2; d <= 2; d += 1) {
    setPixel(rgba, width, height, cx + d, cy, color[0], color[1], color[2], 255);
    setPixel(rgba, width, height, cx, cy + d, color[0], color[1], color[2], 255);
  }
}

async function decodeFixtureImage() {
  const fixturePath = path.join(ROOT, 'public', 'assets', 'fixtures', FIXTURE_NAME);
  const bytes = await fs.readFile(fixturePath);
  const lower = FIXTURE_NAME.toLowerCase();

  if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) {
    const decoded = jpeg.decode(bytes, { useTArray: true, formatAsRGBA: true });
    return { rgba: decoded.data, width: decoded.width, height: decoded.height };
  }

  if (lower.endsWith('.png')) {
    const decoded = PNG.sync.read(bytes);
    return { rgba: decoded.data, width: decoded.width, height: decoded.height };
  }

  throw new Error(`Unsupported fixture extension: ${FIXTURE_NAME}`);
}

async function main() {
  const devServer = spawn('npm', ['run', 'dev'], {
    cwd: ROOT,
    stdio: ['ignore', 'pipe', 'pipe']
  });

  let devLogs = '';
  devServer.stdout.on('data', (chunk) => {
    devLogs += String(chunk);
  });
  devServer.stderr.on('data', (chunk) => {
    devLogs += String(chunk);
  });

  try {
    await waitForServer(BASE_URL);

    const browser = await chromium.launch({
      headless: true,
      args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist']
    });

    try {
      const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
      await page.goto(BASE_URL, { waitUntil: 'domcontentloaded' });
      await page.waitForFunction(() => Boolean((window).__yunetDiagnostics), null, { timeout: 60_000 });

      const payload = await page.evaluate(async (fixtureName) => {
        const host = window.__yunetDiagnostics;
        if (!host) {
          throw new Error('Diagnostics host not available.');
        }
        host.clearStageReports();
        const parityReport = await host.runStage12ReferenceParity(fixtureName);
        const detections = host.getLatestDetections();
        return { parityReport, detections };
      }, FIXTURE_NAME);

      const { rgba, width, height } = await decodeFixtureImage();
      const image = new Uint8Array(rgba);

      for (const row of payload.detections) {
        drawRect(image, width, height, row[0], row[1], row[2], row[3], [255, 48, 48], 2);
        for (let i = 0; i < 5; i += 1) {
          const lx = row[4 + i * 2];
          const ly = row[5 + i * 2];
          drawLandmarkCross(image, width, height, lx, ly, [64, 196, 255]);
        }
      }

      await fs.mkdir(OUTPUT_DIR, { recursive: true });

      const png = new PNG({ width, height });
      png.data = Buffer.from(image.buffer, image.byteOffset, image.byteLength);
      const encoded = PNG.sync.write(png);
      await fs.writeFile(OUTPUT_IMAGE_PATH, encoded);

      await fs.writeFile(
        OUTPUT_JSON_PATH,
        `${JSON.stringify(
          {
            fixture: FIXTURE_NAME,
            generatedAt: new Date().toISOString(),
            parityReport: payload.parityReport,
            detections: payload.detections
          },
          null,
          2
        )}\n`
      );

      console.log(
        JSON.stringify(
          {
            imagePath: OUTPUT_IMAGE_PATH,
            jsonPath: OUTPUT_JSON_PATH,
            detectionCount: payload.detections.length,
            parityPass: Boolean(payload.parityReport?.pass)
          },
          null,
          2
        )
      );
    } finally {
      await browser.close();
    }
  } finally {
    if (!devServer.killed) {
      devServer.kill('SIGTERM');
    }
    await sleep(150);
    if (devServer.exitCode == null && !devServer.killed) {
      devServer.kill('SIGKILL');
    }
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
