"""Recreate the separate UCI-digits MLP experiment data and shared initial weights."""
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

root = Path(__file__).resolve().parent
out = root / "data"
out.mkdir(exist_ok=True)
d = load_digits()
X = d.data.astype(np.float32) / 16.0
y = d.target.astype(int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
np.savetxt(out / "digits_train.csv", np.c_[ytr, Xtr], delimiter=",", fmt="%.8g")
np.savetxt(out / "digits_test.csv", np.c_[yte, Xte], delimiter=",", fmt="%.8g")
rng = np.random.RandomState(123)
W1 = rng.normal(0, np.sqrt(2/64), (64, 64)).astype(np.float32)
b1 = np.zeros(64, np.float32)
W2 = rng.normal(0, np.sqrt(2/64), (10, 64)).astype(np.float32)
b2 = np.zeros(10, np.float32)
for name, array in [("W1", W1), ("b1", b1), ("W2", W2), ("b2", b2)]:
    array.tofile(out / f"digits_{name}.bin")
print("digits train/test", Xtr.shape, Xte.shape)
