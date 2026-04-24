import fs from 'node:fs/promises';
import path from 'node:path';
import { createHash } from 'node:crypto';

const ROOT = path.resolve(new URL('..', import.meta.url).pathname);
const LOCK_PATH = path.join(ROOT, 'public', 'assets', 'opencv-zoo-lock.json');
const MODEL_DIR = path.join(ROOT, 'public', 'assets', 'models');
const FIXTURE_DIR = path.join(ROOT, 'public', 'assets', 'fixtures');

async function sha256ForBuffer(buffer) {
  return createHash('sha256').update(buffer).digest('hex');
}

async function downloadToBuffer(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Download failed (${response.status}) for ${url}`);
  }
  const arrayBuffer = await response.arrayBuffer();
  return Buffer.from(arrayBuffer);
}

async function ensureDir(dirPath) {
  await fs.mkdir(dirPath, { recursive: true });
}

async function main() {
  const lockRaw = await fs.readFile(LOCK_PATH, 'utf8');
  const lock = JSON.parse(lockRaw);

  await ensureDir(MODEL_DIR);
  await ensureDir(FIXTURE_DIR);

  const modelBuffer = await downloadToBuffer(lock.yunetModel.sourceUrl);
  const modelHash = await sha256ForBuffer(modelBuffer);
  const modelPath = path.join(MODEL_DIR, lock.yunetModel.filename);
  await fs.writeFile(modelPath, modelBuffer);

  const fixtureResults = [];
  for (const fixture of lock.fixtures) {
    try {
      const fixtureBuffer = await downloadToBuffer(fixture.sourceUrl);
      const fixtureHash = await sha256ForBuffer(fixtureBuffer);
      const fixturePath = path.join(FIXTURE_DIR, fixture.filename);
      await fs.writeFile(fixturePath, fixtureBuffer);
      fixture.sha256 = fixtureHash;
      fixtureResults.push({ filename: fixture.filename, ok: true, sha256: fixtureHash });
    } catch (error) {
      fixtureResults.push({ filename: fixture.filename, ok: false, error: String(error) });
    }
  }

  lock.yunetModel.downloadedSha256 = modelHash;
  lock.lastFetchedAt = new Date().toISOString();

  await fs.writeFile(LOCK_PATH, `${JSON.stringify(lock, null, 2)}\n`);

  const summary = {
    model: {
      filename: lock.yunetModel.filename,
      expectedSha256: lock.yunetModel.sha256,
      downloadedSha256: modelHash,
      hashMatch: modelHash === lock.yunetModel.sha256,
      path: modelPath
    },
    fixtures: fixtureResults
  };

  console.log(JSON.stringify(summary, null, 2));

  const fixtureFailures = fixtureResults.filter((entry) => !entry.ok);
  if (fixtureFailures.length > 0) {
    process.exitCode = 1;
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
