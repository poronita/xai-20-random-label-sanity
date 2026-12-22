# Explanations of a model that learned nothing

**Question:** Do importance charts look convincing even when the labels are random?

## Result

![result](figure.png)

| labels | test_accuracy | top5_share_builtin | largest_permutation_drop |
|---|---|---|---|
| real labels | 0.979 | 0.5751 | 0.0252 |
| shuffled labels | 0.5105 | 0.2078 | 0.0084 |

With shuffled labels accuracy is at chance, yet the built-in chart still has bars. A chart alone is not evidence of learning.

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

One dataset. The point is the sanity check, not the exact numbers.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.
