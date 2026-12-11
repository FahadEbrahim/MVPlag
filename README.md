# MVPlag: A Multi-View Source Code Plagiarism Detection Framework

Train classifiers on the [included MVPlag feature inputs](dataset/README.md).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --dataset IR-Plag --seconds 1
```

The runner searches histogram gradient boosting and XGBoost with FLAML. It selects the cutoff and class weighting on inner validation data and scores the selected model on each of the five outer test folds. Omit `--dataset` to run all four variants. Omit `--seconds` for a 60-second search per fold and weighting profile. The setup targets Linux x86-64 and uses the CPU build of XGBoost.

The included data starts at the classifier stage with precomputed similarity features for each pair.

## JPlag and Dolos baselines

Use the pinned source CSVs, Java 21 with JPlag 6.2.0, and Node 20 with Dolos 2.7.1. The runner recomputes the stratified folds from the input labels and applies the saved tool settings. Omit `--dataset` and `--fold` to evaluate all four datasets and five folds. [Source CSVs](https://github.com/FahadEbrahim/SCPC/tree/135afa02e7784da53f57dfdaf17e71ae0b4de28f/dataset) · [JPlag release](https://github.com/jplag/JPlag/releases/tag/v6.2.0) · [Dolos release](https://github.com/dodona-edu/dolos/releases/tag/v2.7.1)

```sh
python -m tools.run_baselines --dataset irplag --fold 1 \
  --dataset-root /path/to/SCPC/dataset --jplag-jar /path/to/jplag.jar \
  --dolos /path/to/dolos --out results/baseline-irplag-fold1
```
