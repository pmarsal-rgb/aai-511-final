# AAI-511 Final Project: Composer Classification

Classifying 9 classical composers from MIDI files using two deep learning
architectures (LSTM and CNN), then comparing their performance.

## Dataset
- 9 composers: bach, bartok, byrd, chopin, handel, hummel, mendelssohn, mozart, schumann
- Provided separately, pre-split into train / dev / test folders
- ~369 training files, ~35 dev, ~35 test (small but nearly balanced across composers)
- Do NOT commit the data. Download locally and keep the split as-is (never merge and re-shuffle).

## Approach
- LSTM: reads each piece as a sequence of note events
- CNN: reads each piece as a piano-roll image
- Both trained on the same preprocessed data, then compared on accuracy, precision, recall

## Team
- Paola: role TBD
- Gisselle: role TBD
- Jamie: role TBD

## Methodology
- Data Collection: Data is collected and provided to you.
- Data Pre-processing: Convert the musical scores into a format suitable for deep learning models. This involves converting the musical scores into MIDI files and applying data augmentation techniques.
- Feature Extraction: Extract features from the MIDI files, such as notes, chords, and tempo, using music analysis tools.
- Model Building: Develop a deep learning model using LSTM and CNN architectures to classify the musical scores according to the composer.
- Model Training: Train the deep learning model using the pre-processed and feature-extracted data.
- Model Evaluation: Evaluate the performance of the deep learning model using accuracy, precision, and recall metrics.
- Model Optimization: Optimize the deep learning model by fine-tuning hyperparameters.

## Deliverables (due end of Week 7, no extensions)
- Project Report (PDF, APA 7): Project_Report-TeamN.pdf
- Project Notebook (.ipynb, exported to PDF or HTML)

## Status
Setup in progress. Roles to be confirmed after first team meeting.
