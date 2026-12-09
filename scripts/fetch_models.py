"""
Builds the custom "chakam" insightface pack in ~/.insightface/models/chakam:
  - det_10g.onnx   from buffalo_l  (strong SCRFD detector)
  - w600k_mbf.onnx from buffalo_s  (light MobileFaceNet recognizer)

Run once locally, and at Docker build time (see Dockerfile).
"""
import io
import os
import urllib.request
import zipfile

DEST = os.path.expanduser("~/.insightface/models/chakam")
WANT = {
    "buffalo_l": ["det_10g.onnx"],
    "buffalo_s": ["w600k_mbf.onnx"],
}
BASE = "https://github.com/deepinsight/insightface/releases/download/v0.7/"

os.makedirs(DEST, exist_ok=True)
for pack, files in WANT.items():
    if all(os.path.exists(os.path.join(DEST, f)) for f in files):
        continue
    print(f"Downloading {pack}...")
    data = urllib.request.urlopen(f"{BASE}{pack}.zip").read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            base = os.path.basename(name)
            if base in files:
                with open(os.path.join(DEST, base), "wb") as f:
                    f.write(z.read(name))

missing = [f for fs in WANT.values() for f in fs
           if not os.path.exists(os.path.join(DEST, f))]
assert not missing, f"Missing models: {missing}"
print("Models ready in", DEST)
