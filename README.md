# Pro-SF · Prospect-Guided Strategic Framework

**[Beyond Rational Illusion: Behaviorally Realistic Strategic Classification](https://proceedings.mlr.press/v306/lv26f.html)**

ICML 2026 · [arXiv](https://arxiv.org/abs/2605.19674)

Pro-SF models how reference points, loss aversion, and probability weighting affect which features people choose to change in response to a classifier. This repository reimplements the six tabular experiments comparing Pro-SF with a rational baseline.

## Quick start

Use Python 3.12. The experiments run on CPU or CUDA. From the repository root, install the dependencies.

```bash
python -m pip install -r requirements.txt
```

Download [German Credit from UCI](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) and extract `german.data` to `data/German/`. Run the first fold on CPU.

```bash
python main.py german --data data/German/german.data --folds 0 --device cpu
```

For all ten folds, point `--data` at the directory containing the dataset folders. The runner uses CUDA when available.

```bash
python main.py german --data data
python main.py credit --data data --repeats 3 --seed 42
```

## Datasets

Supply the raw files separately. The table shows the layout for `--data data`. A direct file path also works. Keep the Adult archive intact.

| Argument | Dataset | File under `data/` |
| --- | --- | --- |
| `adult` | [Adult](https://archive.ics.uci.edu/dataset/2/adult) | `Adult/adult.zip` |
| `credit` | [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | `Credit/default of credit card clients.xls` |
| `diabetes` | [CDC Diabetes Health Indicators](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators) | `Diabetes/diabetes_binary_health_indicators_BRFSS2015.csv` |
| `german` | [German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) | `German/german.data` |
| `spam` | [Spambase](https://archive.ics.uci.edu/dataset/94/spambase) | `Spam/spambase.data` |
| `synthetic` | [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) | `Synthetic/PS_*_log.csv` |

## Evaluation

The default run uses stratified ten-fold cross-validation, one repeat, and seed 42. For German Credit, each training fold retains every original row and resamples negative examples until the two classes have equal counts. The test fold keeps its original class distribution.

The runner evaluates both classifiers on the same population under fully rational, behavioral, and mixed responses. In `mix10`, `mix20`, and `mix40`, the number denotes the percentage of agents who respond rationally. The remaining agents follow the behavioral model. The `mix20` setting also covers sensitivity tests and, for Credit and PaySim, component ablations.

[main.py](main.py) prints metrics to standard output. It averages repeats within each fold, then reports the mean and sample standard deviation across folds.

| Metric | Interpretation |
| --- | --- |
| `accuracy` | Percentage of correct decisions after agents respond |
| `gain` | Accuracy difference from the rational baseline in the same environment, in percentage points |
| `ode` | Over-defense error. Positive cases accepted under rational responses but rejected after the simulated response, as a percentage of all test cases |
| `ude` | Under-defense error. Negative cases rejected under rational responses but accepted after the simulated response, as a percentage of all test cases |

### Reproducibility

The default run trains from raw inputs using the [dataset settings](experiments/config.py). The optional `--config` argument accepts a directory of fold-specific training and feedback parameters (`fold0.json` through `fold9.json`). Those calibration files are separate from this release. The default run can therefore differ from the paper’s reported values.

## Code

- [prosf/model.py](prosf/model.py) defines the action space, response utilities, and model variants.
- [prosf/train.py](prosf/train.py) fits the classifiers and updates them after simulated responses.
- [experiments/data.py](experiments/data.py) loads raw data, encodes features, and resamples German Credit.
- [experiments/config.py](experiments/config.py) defines dataset parameters, folds, and repeat seeds.
- [experiments/feedback.py](experiments/feedback.py) simulates agents’ responses to the information they receive.

## Citation

```bibtex
@inproceedings{pmlr-v306-lv26f,
  title     = {Beyond Rational Illusion: Behaviorally Realistic Strategic Classification},
  author    = {Lv, Xinpeng and Mao, Yunxin and Xu, Renzhe and Zheng, Chunyuan and
               Chen, Yikai and Li, Haoxuan and Shi, Yang and Yang, Jinxuan and
               Chen, Yuanlong and Zhang, Yuanxing and Yang, Shaowu and Yang, Wenjing and
               Lin, Zhouchen and Wang, Haotian},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {83574--83602},
  year      = {2026},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/lv26f.html}
}
```
