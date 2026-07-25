# Predicting Song Titles from Humming and Whistling

Given a 10-second recording of someone humming or whistling, predict which of eight songs it is.
A multi-class audio classification study on the
[MLEnd Hums and Whistles II](https://github.com/thekmannn/MLEndHW_Sample) dataset.

Seven pipelines are compared over hand-crafted `librosa` features — logistic regression, k-NN, naive
Bayes, random forest, an MLP, and hard and soft voting ensembles — followed by an unsupervised look
at whether the feature space clusters by song at all.

**The headline result is modest, and the write-up says so.** The best model reaches 31.9% against a
12.5% chance baseline, and the gaps between the top five models fall within noise on a 160-sample
test set. Most of the interest in this project is in what the numbers do *not* support.

## The data

800 recordings, 8 songs, exactly 100 recordings each — a perfectly balanced problem.

![Class distribution](figures/fig_class_distribution.png)

Split 60/20/20 into train (480), validation (160) and test (160), stratified, with a fixed random
seed.

## Features

Each 10-second clip is reduced to a fixed-length vector of hand-crafted acoustic descriptors:
MFCCs and their statistics, spectral centroid, bandwidth, rolloff, zero-crossing rate, RMS energy,
tempo and chroma features. Everything is standardised before training.

This is the pipeline's main weakness, and section 7.3 of the notebook says so directly: summarising
a melody into aggregate statistics discards the time axis, which is precisely where the identity of
a tune lives.

## Results

| Model | Validation | Test | Correct | 95% CI on test |
| :--- | ---: | ---: | ---: | :--- |
| Random Forest | 27.50% | **31.87%** | 51/160 | (25.2%, 39.4%) |
| Voting (hard) | 24.37% | 25.00% | 40/160 | (18.9%, 32.2%) |
| Voting (soft) | 20.62% | 24.37% | 39/160 | (18.4%, 31.6%) |
| Naive Bayes | 18.12% | 23.12% | 37/160 | (17.3%, 30.2%) |
| Logistic Regression | **28.75%** | 22.50% | 36/160 | (16.7%, 29.6%) |
| k-Nearest Neighbours | 19.38% | 13.12% | 21/160 | (8.7%, 19.2%) |
| Neural Network | 10.00% | 13.12% | 21/160 | (8.7%, 19.2%) |

![Model comparison](figures/fig_model_comparison.png)

**What holds up.** Random Forest at 31.87% is about 2.5× chance and its interval clears the 12.5%
baseline comfortably. Logistic regression, naive Bayes and both voting ensembles also beat chance.
The hand-crafted features do carry real signal.

**What does not.** Random Forest against the next model down gives a chi-square p of 0.215; against
logistic regression, 0.079. Neither is significant, and every interval in the top five overlaps
every other. On 160 test samples one extra correct prediction shifts accuracy by 0.6 points. The
experiment can say that several models beat chance — it cannot rank them.

**Model selection.** On validation, logistic regression leads at 28.75%, not random forest. Picking
the winner by test accuracy is selection on the test set, and doing so flattered the headline number
by about nine percentage points. Both figures are left visible in the notebook rather than quietly
re-run, because the gap is the point.

![Confusion matrix](figures/fig_confusion_matrix.png)

Random forest also hits **100% training accuracy** against 27.50% validation — it is memorising the
480 training samples, not generalising from them.

## Unsupervised exploration

k-Means, DBSCAN and hierarchical clustering on a PCA projection of the features. None recovers the
song labels, which is consistent with the supervised results: whatever structure exists is driven by
recording characteristics rather than melody.

![k-Means clusters](figures/fig_kmeans.png)

![DBSCAN](figures/fig_dbscan.png)

## Running it

The dataset is 2.19 GB and is not committed. Download and unpack it first:

```bash
curl -L -O https://github.com/thekmannn/MLEndHW_Sample/raw/main/MLEndHWII_Sample_800.zip
unzip MLEndHWII_Sample_800.zip
```

Then point the notebook at it — either leave the unpacked folder beside the notebook, or set
`MLEND_HW2_PATH` to wherever it lives:

```bash
pip install -r requirements.txt
export MLEND_HW2_PATH=/path/to/MLEndHWII_Sample_800
jupyter notebook humming_song_classification.ipynb
```

Feature extraction over 800 clips takes several minutes. The saved outputs in the notebook are from
the original run.

## Repository contents

```
humming_song_classification.ipynb   The full study, with outputs and figures saved
figures/                            Figures exported from the notebook for this README
requirements.txt                    Python dependencies
```

## Note

This is university coursework, published as a portfolio piece. All personal and institutional
identifiers have been removed. If you are taking a similar module, read it for the approach — do not
submit it as your own.
