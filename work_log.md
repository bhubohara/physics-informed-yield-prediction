# Research Work Log

**Project:** Physics-Informed Yield Prediction

---

## December 18, 2026 — Task 1: SECOM Dataset Exploration

**Notebook:** 1_ExplorationSECOM.ipynb

### Work Completed

I loaded and explored the SECOM dataset using Python and pandas. I checked missing values, constant columns, class distribution, and timestamps. I also calculated the majority class baseline accuracy.

### Results

| Description | Result |
| --- | --- |
| Total observations | 1,567 |
| Sensor features | 590 |
| Missing values | 41,951 |
| Constant columns | 116 |
| Passing runs | 1,463 |
| Failing runs | 104 |
| Baseline accuracy | 93.36% |

### Challenges and Observations

The dataset has many missing values and is highly imbalanced. Although the baseline accuracy is 93.36%, it cannot detect any failures.

### Next Step

Train a regularized logistic regression model using a chronological 70/30 split.

---

## December 19, 2026 — Task 2: Logistic Regression Modeling

**Notebook:** 2_SecomModeling.ipynb

### Work Completed

I sorted the dataset by timestamp and divided it into 70% training and 30% testing data. I trained a logistic regression model using median imputation, standard scaling, L2 regularization, and balanced class weights.

I evaluated the model using BER, ROC AUC, and failure detection at a 5% false-alarm limit. I also compared it with a majority-class baseline.

### Results

| Model | BER | ROC AUC | Failures Caught at ≤5% FAR |
| --- | --- | --- | --- |
| Baseline | 0.5000 | 0.5000 | 0/26 |
| Logistic Regression | 0.5079 | 0.5531 | 0/26 |

The 5% false-alarm result was calculated retrospectively using the test ROC curve.

A separate threshold selected from training data detected 0 out of 26 failures and produced 4 false alarms (0.90% FAR) on the test set.

### Challenges and Observations

The logistic regression model achieved a slightly higher ROC AUC than the baseline but did not improve BER or failure detection. The small number of failed runs makes failure prediction challenging.

### Next Step

Compare at least three machine learning models and explore different approaches to handling missing values and class imbalance in Task 3.

---

## December 20, 2026 — Task 3: Model Comparison

**Notebook:** 2_SecomModeling.ipynb

### Work Completed

I trained and compared three machine learning models: Logistic Regression, Random Forest, and Histogram Gradient Boosting. I used the same chronological 70/30 train-test split and handled missing values and class imbalance.

I evaluated all three models using BER, ROC AUC, and failures detected at a 5% false-alarm limit.

### Results

| Model | BER | ROC AUC | Failures Caught at ≤5% FAR |
| --- | --- | --- | --- |
| Majority Baseline | 0.5000 | 0.5000 | 0/26 |
| Logistic Regression | 0.5079 | 0.5531 | 0/26 |
| Random Forest | 0.5000 | 0.4841 | 0/26 |
| Gradient Boosting | 0.5000 | 0.4898 | 2/26 |

The failure-detection results were calculated retrospectively using the test ROC curves. Gradient Boosting detected 2 failures with 19 false alarms (4.27% FAR).

### Challenges and Observations

None of the three models improved BER over the majority baseline. Logistic Regression achieved the highest ROC AUC, but failure detection remained poor.

I compared the unsuccessful results and documented the limitation of selecting operating points using test labels.

### Next Step

Investigate feature selection using approximately 40 sensor features, applying it only to training data to avoid leakage. Then continue with Task 4 to compare chronological and random splits and evaluate the effects of data leakage.

---

## December 21, 2026 — Task 4: Data Leakage and Sensor Stability

**Notebook:** 3_SecomLeakage.ipynb

### Work Completed

I compared chronological and random splits using Logistic Regression. I also compared correct and leaky preprocessing using 40 selected features. I repeated the experiments using five seeds and checked the stability of the top 10 sensors using 20 bootstrap samples.

### Results

| Experiment | BER Mean | BER Std | ROC AUC Mean | AUC Std |
| --- | --- | --- | --- | --- |
| Chronological | 0.5079 | 0.0000 | 0.5531 | 0.0000 |
| Random | 0.4160 | 0.0260 | 0.6551 | 0.0424 |
| Correct 40 Features | 0.4619 | 0.0000 | 0.5445 | 0.0000 |
| Leaky 40 Features | 0.3469 | 0.0000 | 0.7209 | 0.0000 |

### Challenges and Observations

Selecting 40 features improved BER but slightly reduced ROC AUC. I compared training-only preprocessing with preprocessing performed before splitting. Data leakage reduced BER by 0.1150 and increased ROC AUC by 0.1764, making the model appear better.

Only the random split produced different results across seeds. I also found that most selected sensors were unstable. Sensor 59 was the most consistent, appearing in 19 out of 20 samples (95%).

### Next Step

Implement the Scheil simulator, generate 500 simulated crystals, and compare straight-line interpolation with Scheil curve fitting.

---

## December 21, 2026 — Task 5: Scheil Simulation and Physics Fit

**Notebook:** 4_ScheilSimulation.ipynb

### Work Completed

I simulated 500 crystals using the Scheil equation and calculated their true yield. I sampled four fixed positions from each crystal and added log-normal measurement noise.

I used linear interpolation and Scheil curve fitting to estimate yield. I then randomly shifted the actual measurement positions by up to ±0.1 and repeated both experiments using the same noise factors.

### Results

| Method | MAE | RMSE | Bias |
| --- | --- | --- | --- |
| Linear Interpolation | 0.1859 | 0.2508 | -0.1534 |
| Scheil Fitting | 0.0771 | 0.1414 | 0.0352 |
| Shifted Linear Interpolation | 0.1203 | 0.1858 | -0.0370 |
| Shifted Scheil Fitting | 0.0969 | 0.1710 | 0.0790 |

### Challenges and Observations

Linear interpolation had issues modeling the nonlinear impurity profiles. I used signed-log Scheil curve fitting for positive and negative impurities. All 500 Scheil fittings successfully completed in both experiments. Scheil fitting had smaller MAE and RMSE, but became less accurate in case of changing positions of measurements. Linear interpolation became more accurate when positions of measurements were shifted.

### Next Step

Generation of 80 realistic crystals and comparison of conventional machine learning methods, pretrained neural networks and physics-informed approaches against median model.

---

## December 22, 2026 — Task 6: Physics-Informed Machine Learning

**Notebook:** 5_PhysicsInformedML.ipynb

### Work Completed

I generated 500 simulated and 80 realistic simulated crystals. I used 60 realistic crystals for training and 20 for testing. I replaced 80% of the net melt impurity values with the training median.

I compared a median baseline, Random Forest, a pretrained and fine-tuned neural network, and a hybrid model using approximate Scheil predictions.

### Results

| Model | MAE | RMSE | Bias |
| --- | --- | --- | --- |
| Median Baseline | 0.2115 | 0.3757 | 0.1421 |
| Random Forest | 0.2329 | 0.3460 | 0.0494 |
| Fine-tuned Neural Network | 0.2664 | 0.3485 | -0.0227 |
| Hybrid Model | 0.2298 | 0.3427 | 0.0429 |

### Challenges and Observations

During the first attempt, fine-tuning stopped after one iteration. I checked the weight changes and increased the stopping patience. The second attempt completed 40 iterations, reducing the training loss from 0.029831 to 0.028974.

The hybrid model reduced RMSE by 8.80% compared with the median baseline. However, none of the trained models improved MAE. Replacing 80% of the input values with the median made it difficult to distinguish crystals with different yields.

## Next Step

Repeat the experiments with different random seeds and compare the results with and without default input values. Then prepare the final research write-up and 10-minute presentation for Task 7.

---

## December 22, 2026 — Task 7: Final Checks, Write-up and Presentation

### Work Completed

I prepared the two-page write-up and slides for a 10-minute talk. I compared the original results with 100 simulations because the first test set had only 20 crystals.

### Results

- Scheil fitting reduced MAE from 0.1859 to 0.0771 compared with straight lines.
- The Scheil lookup beat the median guess in 89 of 100 simulations.
- The hybrid model achieved the lowest average RMSE of 0.239.

### Challenges and Observations

Resetting the neural network's stopping rule allowed 500 training rounds, but test RMSE barely changed from 0.3485 to 0.3481.

With 80% default inputs, average MAE ranged from 0.160 to 0.186. With complete inputs, it decreased to 0.071–0.075.

### Next Step

I would ask growers to flag default values and record each impurity separately. I would then compare those measurements with net impurity alone using the same crystals.
