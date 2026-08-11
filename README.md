# AAI-511 Final Project: Composer Classification

Classifying classical composers from MIDI files using two deep learning
architectures (LSTM and CNN), then comparing their performance.

## Results

Both models were evaluated on the same 162 held-out test files (file-level predictions,
aggregated from windows by averaging probabilities).

| Model | Input representation | File accuracy | Macro F1 |
|-------|----------------------|---------------|----------|
| **CNN (Final E7)** | Piano-roll images | **85.2%** | 0.745 |
| LSTM (Final) | Note-event sequences | 77.2% | 0.534 |

Majority-class baseline (always predict Bach): 63.0%. The CNN was the stronger model.
The largest performance gap appeared on the underrepresented composers: the LSTM
failed to distinguish Beethoven (often predicting Mozart), while the CNN separated
the classes more reliably.

## Final Deliverables

- **Notebook:** `notebooks/final_project.ipynb` (full project: preprocessing, both models, evaluation, comparison)
- **Report:** `reports/` (APA 7 PDF)

## Scope

Per the assignment, we predict four composers: Bach, Beethoven, Chopin, and Mozart.

## Dataset

Kaggle: `blanderbuss/midi-classic-music`

```python
import kagglehub, os
path = kagglehub.dataset_download("blanderbuss/midi-classic-music")
DATA_ROOT = os.path.join(path, "midiclassics")   # data is HERE, not at the root
```

File counts and class balance: see the inventory in `data_notes/`.

### Read this before you write a loader

Two things in this dataset will silently give you wrong results:

**1. Use recursive glob.** Bach's files are spread across many subfolders. A flat
glob finds only a fraction of them and fails silently.

```python
glob.glob(f"{DATA_ROOT}/Bach/**/*.mid", recursive=True)   # correct
```

**2. Use `midiclassics/` only.** The archive root has loose files from other
composers and a nested `midiclassics.zip`. Ignore both.

## Key methodology notes

- **Heavily imbalanced dataset** (Bach dominates), so we report precision, recall,
  and per-composer results, not just accuracy, and compare against the 63% baseline.
- **No train/dev/test split ships with the data. We created one** (`data_notes/split_manifest.csv`),
  split by musical work so movements of the same piece never cross splits (no leakage).
- Both models use the **same split, same composer labels** (Bach=0, Beethoven=1, Chopin=2, Mozart=3),
  and the **same file-level aggregation**, so the comparison is fair.
- Results reflect one committed training run. GPU operations are not fully deterministic,
  so a rerun can produce slightly different numbers; saved models preserve the reported results.

## Team

| Member   | Role |
|----------|------|
| Paola    | Repo/integration, preprocessing pipeline, shared split verification, technical accuracy check |
| Gisselle | Project coordination, LSTM model, report integration |
| Jamie    | Dataset inspection, CNN model, figures |

## Repo structure

```
/data_notes    dataset inventory, split manifest
/notebooks     final_project.ipynb + per-model notebooks
/models        saved trained models
/figures       plots, confusion matrices, comparison
/reports       report and result CSVs
```

## AI tool disclosure

AI tools were used to assist with planning, code, and writing. All work was
reviewed, modified, and verified by the team. See the report's AI Tool Disclosure
section for details.
