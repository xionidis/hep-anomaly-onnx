# shared stuff used by train.py, export_onnx.py and benchmark.py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

N_FEATURES = 28
SEED = 42


def load_data(path=None, rows=None):
    # HIGGS format: first column = label (1 signal, 0 background), then 28 features
    if path is None:
        # small sample from the LightGBM repo (7500 events), only for testing the code
        a = pd.read_csv("data/binary.train", sep="\t", header=None)
        b = pd.read_csv("data/binary.test", sep="\t", header=None)
        df = pd.concat([a, b])
    else:
        df = pd.read_csv(path, header=None, nrows=rows)  # .csv or .csv.gz
    data = df.values.astype(np.float32)
    return data[:, 1:], data[:, 0].astype(int)


def split_data(X, y):
    # train/val: background only. test: background + signal
    rng = np.random.default_rng(SEED)
    bkg = rng.permutation(np.where(y == 0)[0])
    sig = rng.permutation(np.where(y == 1)[0])

    n_train = int(0.7 * len(bkg))
    n_val = int(0.1 * len(bkg))
    train_idx = bkg[:n_train]
    val_idx = bkg[n_train:n_train + n_val]
    test_bkg = bkg[n_train + n_val:]

    # keep all signal here, train.py makes it rare when it computes PR-AUC
    test_idx = np.concatenate([test_bkg, sig])
    return X[train_idx], X[val_idx], X[test_idx], y[test_idx]


class AutoEncoder(nn.Module):
    def __init__(self, mean, std, latent=6):
        super().__init__()
        # scaling is inside the model so the ONNX file takes raw features
        self.register_buffer("mean", torch.tensor(mean))
        self.register_buffer("std", torch.tensor(std))
        self.encoder = nn.Sequential(
            nn.Linear(N_FEATURES, 20), nn.ReLU(),
            nn.Linear(20, 12), nn.ReLU(),
            nn.Linear(12, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, 12), nn.ReLU(),
            nn.Linear(12, 20), nn.ReLU(),
            nn.Linear(20, N_FEATURES),
        )

    def forward(self, x):
        # returns the anomaly score (reconstruction MSE) of each event
        z = (x - self.mean) / self.std
        out = self.decoder(self.encoder(z))
        return ((out - z) ** 2).mean(dim=1)


def load_model(path="model.pt"):
    ckpt = torch.load(path, weights_only=True)
    zeros = np.zeros(N_FEATURES, dtype=np.float32)
    model = AutoEncoder(zeros, zeros + 1, ckpt["latent"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model
