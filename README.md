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

**Do not commit the data.** It is in `.gitignore`. Everyone downloads it locally.

### Read this before you write a loader

Two things in this dataset will silently give you wrong results:

**1. Use recursive glob. The files are in nested subfolders.**
Bach's files are spread across 18 subfolders. A flat glob finds 131 files.
A recursive glob finds 1,024. You will lose 87% of Bach and get no error.

```python
# WRONG: returns 131 Bach files
glob.glob(f"{DATA_ROOT}/Bach/*.mid")

# RIGHT: returns 1,024 Bach files
glob.glob(f"{DATA_ROOT}/Bach/**/*.mid", recursive=True)
```

**2. Use `midiclassics/` only.**
The archive root also has loose MIDI files (Tchaikovsky, Wagner, and others)
and a nested `midiclassics.zip`. Ignore both.

### File counts (verified)

| Composer  | Files | Share |
|-----------|-------|-------|
| Bach      | 1,024 | 62.8% |
| Mozart    | 257   | 15.8% |
| Beethoven | 213   | 13.1% |
| Chopin    | 136   | 8.3%  |
| **Total** | **1,630** | |

**The dataset is heavily imbalanced. Bach outnumbers Chopin 7.5 to 1.**

## Known data issues

**Majority-class baseline is 63%.**
Always guessing "Bach" scores 62.8% accuracy. Any model we build must be
compared against this number. Report precision and recall per composer, not
just overall accuracy, or our results will be misleading.

**Bach is over-represented by chorales.**
519 of Bach's 1,024 files come from one folder (Bwv001-400 Chorales). These are
short, formulaic, four-part pieces. The model may learn "chorale texture"
rather than "Bach." Worth addressing in preprocessing and discussing in the report.

**There is no train/dev/test split. We create it.**
Split by piece, stratified by composer. Never let windowed segments of the same
piece land in both train and test, or accuracy will be inflated and meaningless.

**Possible near-duplicate files.**
`Nueva carpeta` subfolders inside Bach/Orchestral Suites and Mozart/Piano Sonatas
appear to hold second copies of the same compositions in different encodings.
Only 20 files are byte-identical, so hashing alone will not catch these.
Leakage risk if the same piece ends up on both sides of the split.

**Corrupt files: 2 of 1,630** (one Beethoven, one Mozart). Skip them on load.

## Approach

- **LSTM**: reads each piece as a sequence of note events (pitch, duration, velocity, timing)
- **CNN**: reads each piece as a piano-roll image
- Both trained on the same preprocessed data, then compared on accuracy, precision, recall, and confusion matrix

## Team

| Member   | Role |
|----------|------|
| Paola    | Repo and integration, preprocessing pipeline, shared training setup |
| Gisselle | Project coordination, LSTM model, report integration |
| Jamie    | Dataset inspection, CNN model, figures and visualizations |

## Deliverables

- **Team Project Status Update Form**: due Monday, July 20
- **Project Report** (PDF, APA 7): `Project_Report-TeamN.pdf`
- **Project Notebook** (.ipynb, exported to PDF or HTML)
- **Final due: Tuesday, August 11 at 2:59am.** No extensions. 3 submission attempts allowed.

## Reminder: AI tool disclosure is required

The assignment requires us to explicitly disclose, cite, and explain any use of
AI tools (ChatGPT, Gemini, Copilot, and so on) in both the code and the report.
Track your AI usage as you go so we are not reconstructing it in Week 7.
Turnitin is enabled on this submission.

## Repo structure

```
/data_notes    dataset inventory and preprocessing decisions
/notebooks     working notebooks
/src           shared helper functions
/figures       saved plots and visualizations
/reports       report drafts and exports
```
