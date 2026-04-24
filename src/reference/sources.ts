export type LockedSourceManifest = {
  opencvZoo: {
    repo: string;
    commit: string;
  };
  opencvFaceDetectorImplementation: {
    source: string;
    url: string;
  };
  yunetModel: {
    filename: string;
    sha256: string;
    sourceUrl: string;
  };
  fixtures: Array<{
    filename: string;
    sha256: string | null;
    sourceUrl: string;
  }>;
};

export async function loadLockedSourceManifest(path = '/assets/opencv-zoo-lock.json'): Promise<LockedSourceManifest> {
  const response = await fetch(path, { cache: 'no-store' });
  if (!response.ok) {
    throw new Error(`Unable to load source lock manifest (${response.status}).`);
  }

  const manifest = (await response.json()) as LockedSourceManifest;
  if (!manifest?.opencvZoo?.commit || !manifest?.yunetModel?.filename) {
    throw new Error('Source lock manifest is malformed.');
  }
  return manifest;
}
