# Chest X-ray Classification: Comparing Three CNNs

The first model labeled every X-ray as pneumonia. It caught all 390 pneumonia-labeled images, but also flagged all 234 normal images. ResNet50, which had the best validation F1, missed 7 pneumonia-labeled images and flagged 82 normal images. I put the error counts next to the scores so it is easier to see where each model struggled.

![Confusion matrices for the three CNNs](figures/confusion.png)

| Model | Validation F1 | Test F1 | Normal images flagged | Pneumonia labels missed |
|---|---:|---:|---:|---:|
| Simple CNN | 0.842 | 0.769 | 234 of 234 | 0 of 390 |
| Regularized CNN | 0.970 | 0.870 | 98 of 234 | 14 of 390 |
| ResNet50 | 0.973 | 0.896 | 82 of 234 | 7 of 390 |

The three models used the same 0.5 threshold. The training code removes exact image matches and matching filename groups across the training and test folders, then keeps groups together when it splits off validation data. Filename groups are only a proxy for patient identity. The original test folder still contained six duplicate rows, so these are image-level results from one dataset. This is a study project; it is not a diagnostic tool.

## Run the comparison on your computer

Use Python 3.12. From this folder, run:

```sh
python -m pip install -r requirements.txt
python audit.py
```

[audit.py](audit.py) reads the [original summary counts](results/recorded_comparison.json), recalculates the fixed-threshold scores, and saves the chart and a JSON report to `outputs/chest_xray/`. The archived ROC AUC is included for reference. It cannot be recalculated from one confusion matrix. You can also follow the arithmetic in the [notebook](walkthrough.ipynb).

## Train from scratch

Use a separate Python 3.12 environment and install `requirements-training.txt`. Set `IMAGE_FOLDER` at the top of [train.py](train.py) to the dataset folder. It needs `train/NORMAL`, `train/PNEUMONIA`, `test/NORMAL`, and `test/PNEUMONIA`. Then run `python train.py`. ResNet50 downloads ImageNet weights on its first run.

The original training ran on a Colab T4. The quick comparison above uses its aggregate results. Images, individual predictions, and weights are not included. The project began as a Dataquest CNN capstone; the scripts and walkthrough are AI-assisted adaptations of the original study.

Image source: Daniel Kermany, Kang Zhang, and Michael Goldbaum, [Labeled OCT and Chest X-Ray Images for Classification, version 2](https://data.mendeley.com/datasets/rscbjbr9sj/2). Use the chest X-ray class folders for this project.

## Version 2

[v2/](v2/) re-analyses the 624 saved test probabilities without retraining. The original files above are unchanged. It adds bootstrap 95% intervals, and it chooses thresholds on one half of the images and scores them on the other half. With a threshold that keeps at least 95% sensitivity, ResNet50 flagged 48 normal images instead of 82, but missed 21 pneumonia images instead of 7. Version 2 was written with help from an AI assistant. See the [version 2 README](v2/README.md) for the full trade-off and its limits.
