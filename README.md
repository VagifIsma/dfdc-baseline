# DFDC · Source-grouped baseline

An experimental classifier prototype from the [DFDC preprocessing project](https://github.com/VagifIsma/dfdc-frame-extractor). Can simple image statistics separate original videos from edited versions when the source video is held out?

No trained weights or video data are included. The evaluation below is near chance.

## Reproduce

Use Python 3.12 and a local folder containing MP4 files and metadata.json. Each FAKE record needs an original field matching a REAL filename. Supply at least five complete pairs. No clips, extracted features or fitted weights are distributed.

~~~sh
python -m pip install -r requirements-model.txt
python baseline.py collect clips paired.npz
python baseline.py fit paired.npz model.json
python baseline.py score model.json clips/example.mp4
~~~

For each original, collect selects the first linked variant in filename order. It reads frames 0, 10 and 20, downsamples to 256 × 144 and measures brightness, contrast, edges, residual noise and chroma variation. Across-frame means and standard deviations yield 16 features per clip.

The fit step uses five-fold GroupKFold. Each original and its variant stay together. The scaler and logistic regression are fitted inside each training fold. After evaluation, a separate fit on all pairs exports weights to JSON for local scoring.

## Local results

The input directory contained 3,033 videos. Of 1,334 labelled clips, 86 were originals and 1,248 were modified. The previous 3,000-file cap missed 16 labelled clips. After recovery the combined archive contained 24,700 PNGs covering all 1,334 videos. Earlier exports had 30 samples for 568 clips. The other 766 had 10 each.

On 86 balanced pairs (172 clips), the pooled held-out predictions yielded **48.26% balanced accuracy** and **0.481 ROC AUC**. Reproduced using OpenCV 4.14 and scikit-learn 1.10.

| Actual label | Predicted REAL | Predicted FAKE |
| --- | ---: | ---: |
| REAL | 35 | 51 |
| FAKE | 38 | 48 |

The result is near chance. Global image statistics did not reliably separate the two classes on this sample. Grouping by original does not guarantee independent identities. Scores are experimental and unsuitable for authenticity decisions.

## License

See [LICENSE](LICENSE) for original code. Dataset rights remain with their owners.
