# Data

Install with `python3 scripts/install_starter_kit.py <mp2_fall26_student.zip>` (or copy the CSVs here; they are git-ignored):

```
data/train.csv              1,800 labeled rows: the ONLY training data
data/validation.csv           300 labeled rows: evaluation / selection only
data/test.csv                 600 unlabeled rows: Kaggle predictions only
data/sample_submission.csv    format reference
```

`p2.data` checks the sizes (1800/300/600), balanced difficulties, integer answers and
unique ids, and the leakage guard refuses any training dataset containing a validation
or test id or expression.
