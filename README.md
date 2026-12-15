# Urban sound classification · DataHack 2025

Can a short summary of a recording distinguish ten urban sound classes? The [experiment notebook](urban-sound-classification.ipynb) compares dense neural networks on a common set of audio features and writes one predicted scene label per successfully processed test clip.

## From recording to prediction

1. Librosa reads up to the first 2.5 seconds at 22,050 Hz. Shorter files are not explicitly padded to that duration.
2. `extract_features` computes 40 mel-frequency cepstral coefficients (MFCCs) and averages each over time. Every clip becomes a 40-value vector. That keeps the network input small but discards the order of sounds.
3. TensorFlow/Keras trains a baseline with hidden widths 256, 128 and 64, then explores wider networks, batch normalization, dropout and learning-rate scheduling. Each network predicts a probability distribution over ten classes.
4. The last experiment averages three networks' probabilities on the **validation** split and computes macro F1, giving each class equal weight.

**The CSV uses only the last network.** The final cell calls `model_ensemble.predict(test_features)` after the loop. The averaged validation score therefore describes a different predictor from the submission.

## Run in Kaggle

Import the notebook into a Python session with NumPy, pandas, librosa, scikit-learn and TensorFlow. The repository does not pin package versions or include the DataHack audio. Attach the original dataset with this layout, or adjust the paths in both the directory inspection and feature extraction cells.

```text
/kaggle/input/urban-sound-classification/
  train/<class-name>/<audio-file>
  test/<audio-file>
```

Run the cells in order from a fresh kernel. The training directory must contain ten class folders. Class IDs follow directory enumeration order, so preserve the printed class list with the run. The final cell creates `submission.csv` in the working directory with columns `filename` and `scene_label`.

## Check a run

There is no automated test suite. Inspect the sample feature shape for `(40,)`, then verify that the training matrix has 40 columns and one row per label. Extraction errors skip files. Run these checks in a new cell after export to catch missing test predictions or invalid labels.

```python
result = pd.read_csv("submission.csv")
assert list(result.columns) == ["filename", "scene_label"]
assert result.filename.is_unique
assert sorted(result.filename) == sorted(os.listdir(test_path))
assert result.scene_label.isin(classes).all()
```

## Interpreting validation

The notebook repeatedly uses an 80/20 random split with `random_state=42`. It does not group by recording source. Related clips could land on both sides, and the same validation examples guide model choices. An independent estimate would require an untouched holdout, preferably grouped by source if metadata permits. A useful follow-up would compare single-network and averaged predictions on that holdout and export the same predictor that was evaluated.
