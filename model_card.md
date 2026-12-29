# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

This model was developed by Steve Carbone in December 2026 as part of Udacity's "Deploying a Scalable ML Pipeline with FastAPI" project. It is version 1 of a binary classifier built with scikit-learn's GradientBoostingClassifier, trained with its default hyperparameters and random_state=42 so that results are reproducible. The model takes demographic and employment attributes as input and predicts whether a person's annual income is above or below $50,000. Eight categorical features (workclass, education, marital-status, occupation, relationship, race, sex, and native-country) are one-hot encoded with unseen categories ignored at inference time. The six numeric features (age, fnlgt, education-num, capital-gain, capital-loss, and hours-per-week) are passed through unscaled, which is acceptable for a tree-based model. The label is binarized with a LabelBinarizer. The trained model and the fitted encoder are saved as pickle files in the model directory.

## Intended Use

The model is intended for educational purposes, to demonstrate how to build, evaluate, and deploy a machine learning pipeline behind a FastAPI service. The primary users are students and instructors working on this project. The model is not intended to inform real decisions about people, such as hiring, lending, housing, or insurance. It should not be applied to populations or time periods other than those represented in the training data.

## Training Data

The model was trained on the Census Income dataset provided in data/census.csv. Each row describes one person with attributes such as age, workclass, education, marital status, occupation, race, sex, hours worked per week, and native country. The target is the salary column, which is either "<=50K" or ">50K". The dataset has 32,561 rows and 15 columns. It was split 80/20 with a stratified split on the salary label and random_state=42, which left 26,048 rows for training. The categorical features were processed with a OneHotEncoder, and the label with a LabelBinarizer, both fitted on the training data only.

## Evaluation Data

The remaining 20 percent of the data, 6,513 rows, was held out as the test set. It was stratified on the salary label so that it has the same proportion of high and low earners as the training set. The test data was processed with the encoder and label binarizer that were fitted on the training data.

## Metrics

The model is evaluated with precision, recall, and the F1 score (F-beta with beta equal to 1). Precision is the share of people predicted to earn more than $50K who actually do. Recall is the share of people who actually earn more than $50K that the model finds. F1 is the harmonic mean of the two. These metrics were chosen over accuracy because the classes are imbalanced, and accuracy would look good even for a model that rarely predicts the high-income class. The model uses the default 0.5 decision threshold.

On the test set, the model scores a precision of 0.7881, a recall of 0.6237, and an F1 of 0.6963. Performance was also computed on slices, with one set of results for every unique value of every categorical feature; these are saved in slice_output.txt. A few slices are shown below.

| Slice | Count | Precision | Recall | F1 |
|---|---|---|---|---|
| sex: Female | 2,158 | 0.8503 | 0.5796 | 0.6893 |
| sex: Male | 4,355 | 0.7784 | 0.6319 | 0.6975 |
| race: White | 5,533 | 0.7906 | 0.6291 | 0.7006 |
| race: Black | 662 | 0.8644 | 0.5484 | 0.6711 |
| race: Asian-Pac-Islander | 200 | 0.6471 | 0.6346 | 0.6408 |
| race: Amer-Indian-Eskimo | 73 | 0.6000 | 0.3333 | 0.4286 |
| race: Other | 45 | 1.0000 | 1.0000