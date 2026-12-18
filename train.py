import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve

from common import AutoEncoder, load_data, split_data, SEED

p = argparse.ArgumentParser()
p.add_argument("--data", default=None, help="HIGGS.csv.gz (default: small sample)")
p.add_argument("--rows", type=int, default=1000000)
p.add_argument("--epochs", type=int, default=300)
p.add_argument("--batch", type=int, default=256)
p.add_argument("--latent", type=int, default=6)
args = p.parse_args()

torch.manual_seed(SEED)

X, y = load_data(args.data, args.rows)
X_train, X_val, X_test, y_test = split_data(X, y)
print("train", len(X_train), "val", len(X_val), "test", len(X_test), "signal in test", y_test.sum())

mean = X_train.mean(axis=0)
std = X_train.std(axis=0) + 1e-8

model = AutoEncoder(mean, std, args.latent)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
X_train_t = torch.from_numpy(X_train)
X_val_t = torch.from_numpy(X_val)

best_val = float("inf")
patience = 10
wait = 0
history = []

for epoch in range(args.epochs):
    model.train()
    perm = torch.randperm(len(X_train_t))
    total = 0
    for i in range(0, len(perm), args.batch):
        batch = X_train_t[perm[i:i + args.batch]]
        loss = model(batch).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(batch)

    model.eval()
    with torch.no_grad():
        val_loss = model(X_val_t).mean().item()
    history.append((total / len(X_train_t), val_loss))
    print(f"epoch {epoch+1:3d}  train {history[-1][0]:.4f}  val {val_loss:.4f}")

    # early stopping
    if val_loss < best_val - 1e-4:
        best_val = val_loss
        wait = 0
        torch.save({"state": model.state_dict(), "latent": args.latent}, "model.pt")
    else:
        wait += 1
        if wait >= patience:
            print("early stop")
            break

# evaluate the best model
model.load_state_dict(torch.load("model.pt", weights_only=True)["state"])
model.eval()
with torch.no_grad():
    scores = model(torch.from_numpy(X_test)).numpy()



def evaluate(scores):
    # ROC-AUC does not depend on how rare the signal is.
    # PR-AUC does, so signal events are weighted down until they are 1% of the total
    roc = roc_auc_score(y_test, scores)
    pr = average_precision_score(y_test, scores, sample_weight=weights)
    return roc, pr


w_sig = 0.01 / 0.99 * (y_test == 0).sum() / (y_test == 1).sum()
weights = np.where(y_test == 1, w_sig, 1.0)

# baseline without any network: how far is the event from the background mean
baseline = (((X_test - mean) / std) ** 2).mean(axis=1)

print(f"\n{'':12s}{'ROC-AUC':>8s}{'PR-AUC (1% signal)':>22s}")
for name, s in [("autoencoder", scores), ("baseline", baseline)]:
    roc, pr = evaluate(s)
    print(f"{name:12s}{roc:8.4f}{pr:13.4f}")
print("random      0.5000       0.0100")
roc, pr = evaluate(scores)

fig, ax = plt.subplots(2, 2, figsize=(10, 8))
ax[0, 0].plot([h[0] for h in history], label="train")
ax[0, 0].plot([h[1] for h in history], label="val")
ax[0, 0].set_title("Loss (MSE)")
ax[0, 0].legend()

bins = np.linspace(0, np.percentile(scores, 99), 50)
ax[0, 1].hist(scores[y_test == 0], bins, density=True, alpha=0.6, label="background")
ax[0, 1].hist(scores[y_test == 1], bins, density=True, alpha=0.6, label="signal")
ax[0, 1].set_title("Anomaly score")
ax[0, 1].legend()

fpr, tpr, _ = roc_curve(y_test, scores)
ax[1, 0].plot(fpr, tpr)
ax[1, 0].plot([0, 1], [0, 1], "--")
ax[1, 0].set_title(f"ROC (AUC={roc:.3f})")
ax[1, 0].set_xlabel("FPR")
ax[1, 0].set_ylabel("TPR")

prec, rec, _ = precision_recall_curve(y_test, scores, sample_weight=weights)
ax[1, 1].plot(rec, prec)
ax[1, 1].axhline(0.01, ls="--")
ax[1, 1].set_ylim(0, 0.1)
ax[1, 1].set_title(f"Precision-Recall at 1% signal (AP={pr:.3f})")
ax[1, 1].set_xlabel("Recall")

plt.tight_layout()
plt.savefig("results.png", dpi=120)
