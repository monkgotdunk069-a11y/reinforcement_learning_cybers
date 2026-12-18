"""Loader for NSL-KDD (KDDTrain+.txt / KDDTest+.txt) -> the same 5 classes as the simulator.

You must download the dataset yourself (e.g. from the University of New Brunswick CIC
page) and pass the two file paths; nothing is downloaded automatically.
Expected format: comma-separated, 41 features + attack label (+ optional difficulty column).

Leakage hygiene implemented here: categorical vocabularies, the log1p rule and the
z-score statistics are all fitted on the TRAIN file only and merely applied to the test file.

NOTE: this loader has been checked against a hand-made file in the same format
(tests/test_nslkdd.py), not against the official files in this environment.
Verify row counts / class counts on your copy before trusting any number.
"""
from __future__ import annotations

import csv

import numpy as np

from .traffic import CLASSES, Scaler

CATEGORICAL = (1, 2, 3)  # protocol_type, service, flag
LABEL_IDX = 41

_FAMILIES = {
    "dos": ("back land neptune pod smurf teardrop apache2 udpstorm processtable mailbomb worm").split(),
    "probe": ("satan ipsweep nmap portsweep mscan saint").split(),
    "r2l": ("guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock xsnoop "
            "snmpguess snmpgetattack httptunnel sendmail named").split(),
    "u2r": ("buffer_overflow loadmodule rootkit perl sqlattack xterm ps").split(),
}
ATTACK_TO_CLASS = {a: CLASSES.index(fam) for fam, names in _FAMILIES.items() for a in names}
ATTACK_TO_CLASS["normal"] = 0


def _read(path: str):
    rows = []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            if len(row) < 42:
                raise ValueError(f"{path}: expected >= 42 columns, got {len(row)}")
            rows.append(row)
    return rows


def _labels(rows) -> np.ndarray:
    out = []
    for r in rows:
        name = r[LABEL_IDX].strip().lower().rstrip(".")
        if name not in ATTACK_TO_CLASS:
            raise KeyError(f"unknown attack label {name!r}; extend ATTACK_TO_CLASS deliberately")
        out.append(ATTACK_TO_CLASS[name])
    return np.array(out, dtype=np.int64)


def load_nslkdd(train_path: str, test_path: str):
    tr, te = _read(train_path), _read(test_path)
    y_tr, y_te = _labels(tr), _labels(te)
    num_idx = [i for i in range(LABEL_IDX) if i not in CATEGORICAL]
    vocab = {c: sorted({r[c] for r in tr}) for c in CATEGORICAL}

    def numeric(rows):
        return np.array([[float(r[i]) for i in num_idx] for r in rows], dtype=np.float64)

    def onehot(rows):
        cols = []
        for c in CATEGORICAL:
            index = {v: k for k, v in enumerate(vocab[c])}
            m = np.zeros((len(rows), len(index)), dtype=np.float32)
            for n, r in enumerate(rows):
                k = index.get(r[c])
                if k is not None:          # unseen category in test -> all zeros
                    m[n, k] = 1.0
            cols.append(m)
        return np.hstack(cols)

    N_tr, N_te = numeric(tr), numeric(te)
    log_cols = N_tr.max(0) > 1.0           # data-driven, train-only: heavy-tailed counts/bytes
    N_tr[:, log_cols] = np.log1p(N_tr[:, log_cols])
    N_te[:, log_cols] = np.log1p(np.maximum(N_te[:, log_cols], 0))
    X_tr = np.hstack([N_tr, onehot(tr)]).astype(np.float32)
    X_te = np.hstack([N_te, onehot(te)]).astype(np.float32)
    scaler = Scaler().fit(X_tr)
    return scaler.transform(X_tr), y_tr, scaler.transform(X_te), y_te, scaler
