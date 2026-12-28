# CI Project · Choosing a model from the dataset

![CSV files use a multilayer perceptron. Image directories use a convolutional network with one class per subfolder.](docs/overview.png)

This project chooses the model based on the dataset type:

- `ANN` for tabular data in a `CSV` file
- `CNN` for image datasets organized in class folders

<!-- BW-VA1 -->
## Workflow map

The path selects the model family. A missing path or unsupported dataset stops training.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/visual-architecture/workflow-dark.png">
  <img src="docs/visual-architecture/workflow-light.png" alt="Adaptive Neural Classifier · CSV   Class labels · CSV   Numeric target · Images   Class folders" width="100%">
</picture>

[Light SVG](docs/visual-architecture/workflow-light.svg) · [Dark SVG](docs/visual-architecture/workflow-dark.svg) · [Source references](docs/visual-architecture/SOURCES.md) · [Editable data](docs/visual-architecture/diagram.json)

<!-- /BW-VA1 -->

## Dataset formats

### Tabular data

Example CSV:

```csv
feature1,feature2,feature3,target
10,20,A,1
15,25,B,0
```

If `--target` is not provided, the script uses the last column as the target.

### Image data

Organize images like this:

```text
dataset/
  cats/
    cat1.jpg
    cat2.jpg
  dogs/
    dog1.jpg
    dog2.jpg
```

Each folder name is treated as a class label.

## Install

```bash
pip install -r requirements.txt
```

## Run

### Train ANN on CSV

```bash
python train_ci.py --data your_data.csv --target target
```

### Train CNN on images

```bash
python train_ci.py --data dataset_folder --epochs 10 --img-size 128 --batch-size 32
```

## Included example

This project already contains a ready tabular dataset:

`datasets/breast_cancer.csv`

Run it with:

```bash
python train_ci.py --data datasets/breast_cancer.csv --target diagnosis
```

The [saved example](results_breast_cancer.txt) records a tabular classification run with 569 rows and 30 features. It reports 0.9561 accuracy on that split. The number applies only to that run. The image path needs a separate labeled dataset and TensorFlow.

## Recommendation

- Use `ANN` for tables with numeric or categorical columns.
- Use `CNN` for image classification tasks.

For a fast and reliable CI course demo, the included `breast_cancer.csv` dataset is a good choice.
