# Research Work Log

**Project:** Physics-Informed Yield Prediction

# December 18, 2026 — Task 1: SECOM Dataset Exploration

**Notebook:** 1_ExplorationSECOM.ipynb

# Work Completed

I loaded and explored the SECOM dataset using Python and pandas. I checked missing values, constant columns, class distribution, and timestamps. I also calculated the majority class baseline accuracy.

# Results

| Description----------| Result |

| Total observations--- | 1,567 |
| Sensor features------- | 590 |
| Missing values -------| 41,951 |
| Constant columns -----| 116 |
| Passing runs ---------| 1,463 |
| Failing runs--------- | 104 |
| Baseline accuracy---- | 93.36% |

# Challenges and Observations

The dataset has many missing values and is highly imbalanced. Although the baseline accuracy is 93.36%, it cannot detect any failures.

# Next Step

Train a regularized logistic regression model using a chronological 70/30 split.

## December 19, 2026 — Task 2: Logistic Regression Modeling

**Notebook:** `2_SecomModeling.ipynb`

## Work Completed

I sorted the dataset by timestamp and divided it into 70% training and 30% testing data. I trained a logistic regression model using median imputation, standard scaling, L2 regularization, and balanced class weights.

I evaluated the model using BER, ROC AUC, and failure detection at a 5% false-alarm limit. I also compared it with a majority-class baseline.

## Results

Model ----------------| BER ---| ROC AUC ----| Failures Caught at ≤5% FAR |

Baseline -------------| 0.5000 | 0.5000 -------| 0/26 |
Logistic Regression --| 0.5079 | 0.5531 -------|0/26 |

The 5% false-alarm result was calculated retrospectively using the test ROC curve.

A separate threshold selected from training data detected 0 out of 26 failures and produced 4 false alarms (0.90% FAR) on the test set.

## Challenges and Observations

The logistic regression model achieved a slightly higher ROC AUC than the baseline but did not improve BER or failure detection. The small number of failed runs makes failure prediction challenging.

## Next Step

Compare at least three machine learning models and explore different approaches to handling missing values and class imbalance in Task 3.
