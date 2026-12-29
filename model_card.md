# Model Card

For additional information see the Model Card paper: [https://arxiv.org/pdf/1810.03993.pdf](https://arxiv.org/pdf/1810.03993.pdf)

Project repository: [Deploying-a-Scalable-ML-Pipeline-with-FastAPI](https://github.com/scarbo7/Deploying-a-Scalable-ML-Pipeline-with-FastAPI)

## Model Details

- **Developer:** Steve Carbone, as part of Udacity's "Deploying a Scalable ML Pipeline with FastAPI" project.
- **Model date:** December 2026.
- **Model version:** Version 1.
- **Model type:** Binary classifier using scikit-learn's GradientBoostingClassifier with default hyperparameters and random_state=42, so results are reproducible.
- **Task:** Predict whether a person's annual income is above or below $50,000 from demographic and employment attributes.
- **Features:** Eight categorical features (workclass, education, marital-status, occupation, relationship, race, sex, native-country) are one-hot encoded, with unseen categories ignored at inference time. Six numeric features (age, fnlgt, education-num, capital-gain, capital-loss, hours-per-week) are passed through unscaled, which is acceptable for a tree-based model.
- **Label:** Binarized with a LabelBinarizer.
- **Fairness constraints:** None were applied. The model was trained with no group-level adjustments.
- **Artifacts:** The trained model and the fitted encoder are saved as pickle files in the model directory.
- **More information:** See the project repository linked above.

## Intended Use

- **Primary intended use:** Education. The model demonstrates how to build, evaluate, and deploy a machine learning pipeline behind a FastAPI service.
- **Primary intended users:** Students and instructors working on this project.
- **Out-of-scope uses:** The model must not inform real decisions about people, such as hiring, lending, housing, insurance, or benefits eligibility. It should not be applied to populations, regions, or time periods other than those in the training data, and it should not be used to infer an individual's income.

## Training Data

The model was trained on the Census Income dataset in `data/census.csv`. It has 32,561 rows and 15 columns. Each row describes one person, with attributes such as age, workclass, education, marital status, occupation, race, sex, hours worked per week, and native country. The target is the `salary` column, either "<=50K" or ">50K".

The data was split 80/20 with a stratified split on the salary label and random_state=42, leaving 26,048 rows for training. The OneHotEncoder and LabelBinarizer were fitted on the training data only.

The classes are imbalanced: 75.9% of rows are "<=50K" and 24.1% are ">50K". The data is also not demographically balanced. Because the split was stratified on salary only, the test set approximately mirrors the full data's demographic mix: about 67% male and about 85% White (see the slice counts under Metrics). The model therefore saw far fewer examples of smaller groups during training. The data is a historical census extract, and this card does not document how sex and race were recorded.

## Evaluation Data

The remaining 20 percent of the data, 6,513 rows, was held out as the test set. It was stratified on the salary label so it has the same proportion of high and low earners as the training set. The test data was processed with the encoder and label binarizer fitted on the training data.

The test set was chosen because it is a clean hold-out from the same source as the training data. This means results describe performance on similar data only. They do not show how the model would perform on a different population or year.

## Metrics

### Measures and threshold

The model is evaluated with precision, recall, and the F1 score (F-beta with beta equal to 1). Precision is the share of people predicted to earn more than $50K who actually do. Recall is the share of people who actually earn more than $50K that the model finds. F1 is the harmonic mean of the two.

These metrics were chosen over accuracy because the classes are imbalanced, and accuracy would look good even for a model that rarely predicts the high-income class. False positive and false negative rates were not computed. Precision and recall cover the two error types that matter most here: wrongly predicting high income and missing true high earners.

The model uses the default 0.5 decision threshold, and it was not tuned. A lower threshold would typically raise recall and lower precision.

### Uncertainty

Each metric comes from a single train/test split with a fixed random seed. No cross-validation or confidence intervals were computed, so the figures carry unquantified uncertainty. This matters most for small slices.

### Overall results

| Metric | Test set |
|---|---|
| Precision | 0.7881 |
| Recall | 0.6237 |
| F1 | 0.6963 |

### Evaluation factors

Performance was computed for every unique value of every categorical feature, and all results are saved in `slice_output.txt`. Sex and race are highlighted below because they are protected characteristics, and differences across them are the most relevant for fairness. Other features, such as education and occupation, may also affect performance but are not discussed here.

### Results by sex and race

| Slice | Count | Precision | Recall | F1 |
|---|---|---|---|---|
| sex: Female | 2,158 | 0.8503 | 0.5796 | 0.6893 |
| sex: Male | 4,355 | 0.7784 | 0.6319 | 0.6975 |
| race: White | 5,533 | 0.7906 | 0.6291 | 0.7006 |
| race: Black | 662 | 0.8644 | 0.5484 | 0.6711 |
| race: Asian-Pac-Islander | 200 | 0.6471 | 0.6346 | 0.6408 |
| race: Amer-Indian-Eskimo | 73 | 0.6000 | 0.3333 | 0.4286 |
| race: Other | 45 | 1.0000 | 1.0000 | 1.0000 |

Observations:

- F1 is similar for women (0.6893) and men (0.6975), but the error types differ. The model has higher precision and lower recall for women, so it misses more women who earn more than $50K.
- The same pattern is stronger for Black individuals: precision is 0.8644 but recall is only 0.5484.
- Amer-Indian-Eskimo has the lowest recall and F1 of the race slices, at 0.3333 and 0.4286.
- Differences between groups may partly reflect different base rates of high income, which were not analyzed.
- The `Other` slice has only 45 rows, so its perfect scores are not reliable evidence of good performance.
- Intersectional results, such as sex by race, were not computed.

## Ethical Considerations

- **Sensitive data:** The model uses protected characteristics as input, including race, sex, and native country, and also marital status and relationship. These can act as proxies for each other.
- **Human life:** The model is not meant to inform decisions about health or safety. Income predictions could still affect people's access to credit, jobs, or housing if misused, which is why those uses are out of scope.
- **Mitigations:** Metrics were computed on slices of every categorical feature so that disparities are visible. No other bias mitigation, such as reweighting, threshold adjustment per group, or removal of sensitive features, was applied.
- **Risks and harms:** The main risk is that people in groups with lower recall, such as women, Black individuals, and Amer-Indian-Eskimo, are more likely to be incorrectly labeled as low earners. The likelihood and size of real-world harm are unknown because the model is not deployed for real decisions.
- **Fraught use cases:** Any automated decision about an individual's finances, employment, or eligibility.

## Caveats and Recommendations

- The data is a historical census extract, so predictions reflect past income patterns and past inequities, not current conditions.
- Slice results for small groups, especially Amer-Indian-Eskimo (73 rows) and Other (45 rows), are based on very few examples and could change with a different split.
- Only one model, one split, and one threshold were evaluated. Cross-validation, confidence intervals, and intersectional slices are recommended before drawing conclusions about fairness.
- Recommended further work: threshold tuning per use case, fairness-aware training or post-processing, and a newer or more balanced evaluation dataset that includes enough examples of every group.
- The model is for learning and demonstration only.