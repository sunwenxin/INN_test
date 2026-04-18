# INN Outlier Benchmark

This project provides a unified benchmark for training and testing several invertible neural network (INN) architectures on structured outlier-detection datasets.

## 1. Environment

Recommended Python version:
- Python 3.10 or newer

Install dependencies with:

```bash
pip install -r requirements.txt
```

Main third-party libraries:
- `torch`
- `numpy`
- `scipy`
- `matplotlib`
- `scikit-learn`

## 2. Main scripts

### `train_outlier_structured.py`
Used for training INN models on the benchmark datasets and saving the trained checkpoints and training summaries.

Main functions:
- train one or multiple models on one or multiple datasets;
- save checkpoints during training;
- export the final trained model to the corresponding result folder;
- record training information to `result/summary_train.csv`.

Typical outputs under `result/<model>/<dataset>/` include:
- `trained_model.pt`: final exported model file;
- `train_info.mat`: training statistics;
- `loss_history.mat`: saved loss history;
- `checkpoints/`: intermediate checkpoints.

### `test_outlier_structured.py`
Used for evaluating saved models on inlier/outlier test sets and generating quantitative results and 2D visualizations.

Main functions:
- load trained models from the `result` folder;
- evaluate false positive rate, false negative rate, accuracy, and related statistics;
- save testing results to `result/summary_test.csv`;
- for 2D datasets, generate:
  - `density_estimation.pdf`
  - `outlier_detection.pdf`

## 3. Supported models

The benchmark currently supports the following models:
- `nice`
- `realnvp`
- `revnet`
- `ac`
- `glow`
- `iaf`
- `iresnet`

You can also use `all` to run all supported models.

## 4. Supported datasets

The benchmark includes six datasets:
- `moons_2d`
- `circles_2d`
- `8gaussians_2d`
- `gaussian_mixture_hd`
- `correlated_curve_hd`
- `nonlinear_manifold_hd`

You can also use `all` to run all supported datasets.

## 5. Training example

The following command trains the `iresnet` model on the `circles_2d` dataset:

```bash
python train_outlier_structured.py --models iresnet --datasets circles_2d --terms 20000 --batch-size 1024 --lr 0.01 --train-size 50000 --verbose
```

After training finishes, the model files and training outputs will be saved in:

```text
result/iresnet/circles_2d/
```

Typical files in that folder include:
- `trained_model.pt`
- `train_info.mat`
- `loss_history.mat`
- `checkpoints/`

All training parameter summaries are recorded in:

```text
result/summary_train.csv
```

## 6. Testing example

To evaluate all models on all datasets, run:

```bash
python test_outlier_structured.py --models all --datasets all --outlier-outer-factor 3.5 --outlier-margin 0.2 --threshold-percentile 0.5
```

The test summary will be written to:

```text
result/summary_test.csv
```

For 2D datasets, the testing script also saves visualization files such as:
- `density_estimation.pdf`
- `outlier_detection.pdf`

under the corresponding result folder, for example:

```text
result/iresnet/circles_2d/
```

## 7. Notes

- If `--device auto` is used (default behavior in the code), the script will automatically try to use CUDA when available, and otherwise fall back to CPU.
- Training and testing results are organized by model name and dataset name under the `result/` directory.
- If you rerun the same model–dataset pair, the summary CSV files will be updated automatically.

## 8. Minimal workflow

A typical workflow is:

1. Install dependencies.
2. Train one model or multiple models with `train_outlier_structured.py`.
3. Check `result/summary_train.csv` for training records.
4. Run `test_outlier_structured.py` for evaluation.
5. Check `result/summary_test.csv` and generated PDF figures.
