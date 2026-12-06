# Campus Placement Prediction

Can academic records and prior work experience help distinguish placed from not-placed students in one campus cohort? This project compares five classifiers on 986 records. A shared validation check finds that random forest, logistic regression, linear SVM and KNN finish within about 1.2 percentage points of one another. That is more useful evidence than naming a winner from five different test sets.

**D Gokul Kanna** · [Original report](Report/Placement%20Prediction%20Report%20ML.pdf)

## Data and design

The report describes primary data from 986 students at one university in Bengaluru in 2019–2020. In the repository's CSV there are 494 placed and 492 not-placed records. The models use current degree, 10th-, 12th- and undergraduate marks, backlog status and work experience. The original notebooks drop the stream field; the validation check does too so it compares the same set of predictors.

The shared check uses five stratified folds. It keeps matching combinations of predictor values in the same fold: the 986 rows contain 949 distinct profiles, but the available fields cannot establish whether matching profiles belong to the same person. Scaling and category encoding are fitted inside each training fold. All models use the same held-out rows, with no tuning on those rows. The comparison includes a majority-class baseline.

## Shared validation results

Each record was predicted once by a model that did not train on its fold. Results below use all held-out predictions. Accuracy is the share predicted correctly; balanced accuracy averages the two classes' recalls; macro F1 weights the two classes equally.

| Model | Accuracy | Balanced accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Random forest | 0.897 | 0.897 | 0.897 |
| Logistic regression | 0.891 | 0.891 | 0.891 |
| KNN (65 neighbours) | 0.891 | 0.892 | 0.891 |
| Linear SVM | 0.885 | 0.885 | 0.885 |
| Gaussian naive Bayes | 0.812 | 0.812 | 0.809 |
| Majority-class baseline | 0.474 | 0.473 | 0.468 |

The forest led on accuracy in this run; the small gaps are not evidence of a reliably better model. No new student records or individual predictions are published by this check.

## Original notebooks

| Notebook | Accuracy saved in the notebook |
| --- | ---: |
| [Logistic regression](Placement%20Project%20logistic%20regression.ipynb) | 89.90% |
| [Linear SVM](SVM%20placement%20project.ipynb) | 89.90% |
| [Random forest](Random%20forest%20placement.ipynb) | 86.87% |
| [Gaussian naive Bayes](NB%20classifier.ipynb) | 83.84% |
| [KNN](Placement%20Project%20KNN.ipynb) | 73.74% |

These are historical single-split results, not the shared-fold results. The notebooks draw separate unseeded 80/20 splits; KNN also compares neighbour settings against its test set. Some saved notebook values differ from the report, including linear SVM (89.90% versus 90.40%) and naive Bayes (83.84% versus 81.81%). The original files are preserved as they are; the shared check does not try to reconcile those historical runs.

## Reproduce the comparison

From the repository root in an activated Python 3.12 virtual environment:

```bash
python -m pip install -r requirements.txt
python evaluate.py
```

The script reads the existing CSV and prints aggregate scores. Use `--data PATH` to point to a compatible file you are authorised to use. To explore the original notebooks, open them in Jupyter using the same environment and run their cells from the repository root. They execute with the listed analysis dependencies, but their unseeded splits mean the saved scores will not necessarily repeat.

## Limits

This is retrospective validation on one university cohort, not a forward-year or external test. Transportability, calibration and fairness were not evaluated. Associations between recorded characteristics and placement do not show what would happen if an intervention changed those characteristics. These results should not be used to screen, rank or make decisions about individual students.
