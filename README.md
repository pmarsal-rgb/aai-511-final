# AAI-511 Final Project: Composer Classification

Classifying classical composers from MIDI files using two deep learning
architectures (LSTM and CNN), then comparing their performance.

## Scope

Per the assignment, we predict only these four composers:

1. Bach
2. Beethoven
3. Chopin
4. Mozart

## Dataset

Kaggle: `blanderbuss/midi-classic-music`

```python
import kagglehub, os
path = kagglehub.dataset_download("blanderbuss/midi-classic-music")
DATA_ROOT = os.path.join(path, "midiclassics")   # data is HERE, not at the root
```

File counts and class balance: see the inventory table in `/data_notes` (Jamie).

## Read this before you write a loader

Two things in this dataset will silently give you wrong results with no error message.

**1. Use recursive glob. Files are in nested subfolders.**
Bach's files are spread across many subfolders. A flat glob finds only a fraction
of them and fails silently.

```python
# WRONG: misses most of Bach
glob.glob(f"{DATA_ROOT}/Bach/*.mid")

# RIGHT
glob.glob(f"{DATA_ROOT}/Bach/**/*.mid", recursive=True)
```

**2. Use `midiclassics/` only.**
The archive root also contains loose MIDI files from other composers and a nested
`midiclassics.zip`. Ignore both.

## Constraints

**The dataset is heavily imbalanced.** Bach dominates. Overall accuracy alone
will be misleading, so we report precision, recall, and a confusion matrix per
composer, and compare every model against the majority-class baseline.

**There is no train/dev/test split. We create it.** Split by piece, stratified by
composer. Never let windowed segments of the same piece land in both train and
test, or accuracy will be inflated and meaningless. Applies to both models.

**A small number of files fail to parse.** Skip them on load rather than letting
them crash the pipeline.

**Watch for near-duplicate files.** Some subfolders appear to hold second copies
of the same compositions in different encodings. If the same piece lands on both
sides of the split, results leak.

## Approach

- **LSTM**: reads each piece as a sequence of note events (pitch, duration, velocity, timing)
- **CNN**: reads each piece as a piano-roll image

Both trained on the same preprocessed data, then compared on accuracy, precision,
recall, and confusion matrix.

## Team

| Member   | Role |
|----------|------|
| Paola    | Repo and integration, preprocessing pipeline, shared training setup |
| Gisselle | Project coordination, LSTM model, report integration |
| Jamie    | Dataset inspection and inventory, CNN model, figures |

## Deliverables

- **Status Update Form**: due Monday, July 20
- **Project Report** (PDF, APA 7): `Project_Report-Team2.pdf`
- **Project Notebook** (.ipynb, exported to PDF or HTML)
- **Final due Tuesday, August 11, 2:59am.** No extensions. 3 attempts allowed.

## AI tool disclosure is required

The assignment requires us to disclose, cite, and explain any use of AI tools in
both the code and the report. Track your usage as you go so we are not
reconstructing it in Week 7. Turnitin is enabled.

## Repo structure

```
/data_notes    dataset inventory and preprocessing decisions
/notebooks     working notebooks
/src           shared helper functions
/figures       saved plots and visualizations
/reports       report drafts and exports
```
