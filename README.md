# Real-Time Anomaly Detection in HEP Telemetry (PyTorch + ONNX Runtime)

Autoencoder trained only on background events. Anomaly score = reconstruction MSE.

## Run
    pip install -r requirements.txt
    python train.py          # trains, saves model.pt and results.png
    python export_onnx.py    # saves model.onnx and checks it against PyTorch
    python benchmark.py      # 10,000 single-event inferences, p50 / p99

Run these from the project folder. No GPU needed.

## Full dataset
`data/` holds a 7,500-event sample from the LightGBM repo (HIGGS layout), only for testing the code.
For real results download HIGGS from https://archive.ics.uci.edu/dataset/280/higgs
(large, 11M events), unzip once to get HIGGS.csv.gz, then:

    python train.py --data HIGGS.csv.gz --rows 1000000 --batch 1024 --epochs 50

The full-dataset run has NOT been tested. export_onnx.py and benchmark.py use the sample
events as input, with whatever model.pt you trained last.

## Method
- 28 -> 20 -> 12 -> 6 -> 12 -> 20 -> 28, ReLU, Adam, early stopping on background validation loss
- Split of background: 70% train, 10% validation, 20% test. Test signal = all signal events
- Feature scaling is inside the model, so model.onnx takes raw features
- ROC-AUC uses all test signal; PR-AUC has signal weighted down to 1%
- Baseline: mean squared standardized features (no network)

## Results on the sample
| Model | ROC-AUC | PR-AUC at 1% signal |
|---|---|---|
| Autoencoder | 0.480 | 0.011 |
| Baseline | 0.450 | 0.011 |
| Random | 0.500 | 0.010 |

Changing the bottleneck size (2, 4, 10, 16) gave ROC-AUC 0.47-0.48.
A supervised gradient boosting model (trained on 7,000, tested on 500) reached 0.83, so the
features do separate signal from background, but reconstruction error does not pick it up.

| Runtime (1 thread, 2-core cloud CPU) | p50 (us) | p99 (us) |
|---|---|---|
| PyTorch | 50.5 | 135.3 |
| ONNX Runtime | 8.2 | 31.9 |

Latency depends on the machine; rerun on yours. The timing includes the Python call overhead.
