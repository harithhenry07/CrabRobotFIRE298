# Installing the downloaded models

These are external pretrained artifacts. They are **not stored in Git**, replaced, or retrained by this project. Obtain the original Marine Detect Fish Inventory, Marine Detect MegaFauna, and Fishial Classification Model v0.10.2 downloads from the project owner or the same original providers. Download URLs and redistribution/license terms were not included with the supplied files; ask the project owner for their original links or an authorized shared archive. Do not substitute similarly named weights without reviewing labels and preprocessing.

Place the files exactly as follows (spaces are supported):

```text
models/
├── Marine Detect Fish Inventory.pt
├── Marine Detect MegaFauna.pt
└── Fishial Classification Model v0.10.2/
    ├── model.pt
    ├── inference.py
    ├── info.json
    └── requirements.txt
```

Fishial's `model.pt` and `info.json` are required at runtime. Preserve the vendor `inference.py` and `requirements.txt` alongside them as versioned reference material. Our adapter follows the inspected script's standard preprocessing and scoring directly, rather than importing the vendor's full inference engine. Install the repository-root `requirements.txt`, not the bundle's requirements. TorchScript already contains the architecture: timm, FAISS, joblib, SciPy, and training utilities are not needed for this adapter. The `logging` dependency in the vendor list is Python's standard library; do not install a separate package for it. Albumentations' standard resize/normalization is reproduced with OpenCV/NumPy, avoiding a second headless OpenCV installation that could interfere with preview.

From the repository root, verify all original artifacts against the committed manifest:

```sh
python - <<'PY'
from pathlib import Path
import hashlib, json
root = Path('models')
for item in json.loads((root / 'manifest.json').read_text())['files']:
    path = root / item['path']
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    assert path.stat().st_size == item['bytes'], f'Size mismatch: {path}'
    assert digest.hexdigest() == item['sha256'], f'Checksum mismatch: {path}'
    print('OK', path)
PY
```

Each Marine Detect file is approximately 84 MiB; Fishial's weights are approximately 361 MiB. All `.pt` files were already globally ignored; the entire downloaded bundles are now ignored too, except this guide and `manifest.json`. This prevents accidental weight commits and vendor-code redistribution. For sharing, use approved external artifact storage; if the team later chooses Git LFS, configure it deliberately rather than force-adding binaries.

## What was inspected

- **Fish Inventory:** Ultralytics detection model, 15 actual classes: `bolbometopon_muricatum`, `chaetodontidae`, `cheilinus_undulatus`, `cromileptes_altivelis`, `fish`, `haemulidae`, `lutjanidae`, `muraenidae`, `scaridae`, `serranidae`, `urchin`, `giant_clam`, `sea_cucumber`, `crown_of_thorns`, `lobster`.
- **MegaFauna:** Ultralytics detection model, 3 actual classes: `ray`, `shark`, `turtle`.
- **Fishial:** `info.json` identifies DINOv2-224 + three-head ViT pooling + ArcFace + KNN, version 10.2, input height 154 × width 434, and 866 classes. The actual TorchScript bundle embeds 866 scientific-label/UUID mappings, 2,598 natural reference embeddings of dimension 768, and ArcFace centroids. Its forward returns `(embedding, logits)` of shapes `(B,768)` and `(B,866)`.

The JSON's `accuracy_arcface: 0.9223` is provider metadata, not accuracy verified on this project's footage. Its database/sample counts are zero even though the actual bundle contains reference embeddings; runtime uses the bundle contents.

## Fishial inference contract

The downloaded script accepts RGB NumPy images. We convert OpenCV BGR crops to RGB, resize bilinearly to 434×154, normalize using ImageNet mean `(0.485,0.456,0.406)` and standard deviation `(0.229,0.224,0.225)`, and produce a float32 NCHW tensor. The script's no-polygon path simply uses the rectangular crop; we follow that path because the current detectors return boxes, not polygons. Polygon rotation, TTA, and segmentation are not enabled.

Default `natural_centroid` scoring L2-normalizes the output embedding, computes dot products against the embedded natural centroids, and takes the maximum score per species, exactly as the supplied script does. This is cosine similarity, **not a probability**. Optional `arcface_logits` applies softmax to the bundle's logits. Both use the embedded scientific names and IDs. A configured threshold rejects weak scores; missing/unusable mappings return unknown. Species outside the model's closed set cannot be reliably rejected solely by a confidence threshold, so validate on representative footage before trusting names.
