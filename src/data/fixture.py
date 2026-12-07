"""TEST FIXTURE ONLY - never used for any reported result.

Generates a small CSV in the PaySim column format so that unit tests and the
end-to-end smoke test can exercise the pipeline without the real datasets.

To avoid a trivially separable fixture (Section 12.5 of the protocol), the label is a
noisy, multi-factor function: fraud probability rises with transfer type, amount,
account velocity and a "mule" receiver, and random label noise is added. Numbers from
this fixture show only that the code runs; they say nothing about fraud detection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_paysim_like_csv(path: str, n: int = 20000, n_accounts: int = 3000, n_steps: int = 240,
                         seed: int = 123) -> str:
    rng = np.random.default_rng(seed)
    step = np.sort(rng.integers(1, n_steps + 1, size=n))
    types = rng.choice(["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"], size=n,
                       p=[0.34, 0.08, 0.35, 0.22, 0.01])
    amount = np.round(rng.lognormal(mean=9.0, sigma=1.2, size=n), 2)
    orig = np.array([f"C{v}" for v in rng.integers(0, n_accounts, size=n)])
    mule_ids = [f"C9{v:05d}" for v in range(40)]
    dest = np.where(rng.random(n) < 0.03, rng.choice(mule_ids, size=n),
                    np.array([f"{'M' if r < 0.3 else 'C'}{v}" for r, v in
                              zip(rng.random(n), rng.integers(0, n_accounts, size=n))]))
    is_transfer = np.isin(types, ["TRANSFER", "CASH_OUT"]).astype(float)
    is_mule = np.isin(dest, mule_ids).astype(float)
    z = (-6.0 + 1.6 * is_transfer + 0.6 * (np.log(amount) - 9.0) + 1.8 * is_mule
         + rng.normal(0, 1.0, size=n))
    p = 1 / (1 + np.exp(-z))
    label = (rng.random(n) < p).astype(int)
    flip = rng.random(n) < 0.002                       # label noise
    label = np.where(flip, 1 - label, label)
    df = pd.DataFrame({
        "step": step, "type": types, "amount": amount, "nameOrig": orig,
        "oldbalanceOrg": 0.0, "newbalanceOrig": 0.0, "nameDest": dest,
        "oldbalanceDest": 0.0, "newbalanceDest": 0.0, "isFraud": label, "isFlaggedFraud": 0,
    })
    df.to_csv(path, index=False)
    return path


def make_ieee_like_csvs(dir_path: str, n: int = 6000, seed: int = 11) -> tuple[str, str]:
    """TEST FIXTURE ONLY: two CSVs shaped like IEEE-CIS train_transaction / train_identity."""
    from pathlib import Path

    rng = np.random.default_rng(seed)
    d = Path(dir_path); d.mkdir(parents=True, exist_ok=True)
    tx = pd.DataFrame({"TransactionID": np.arange(n) + 2987000, "TransactionDT": np.sort(rng.integers(86400, 86400 * 60, n)),
                       "TransactionAmt": np.round(rng.lognormal(4, 1, n), 2),
                       "ProductCD": rng.choice(list("WHCSR"), n),
                       "card1": rng.integers(1000, 1300, n), "card2": rng.integers(100, 600, n).astype(float),
                       "card3": 150.0, "card4": rng.choice(["visa", "mastercard"], n), "card5": 226.0,
                       "card6": rng.choice(["debit", "credit"], n), "addr1": rng.integers(100, 140, n).astype(float),
                       "addr2": 87.0, "dist1": rng.random(n) * 100, "dist2": np.nan,
                       "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], n),
                       "R_emaildomain": rng.choice(["gmail.com", "hotmail.com", None], n)})
    for i in range(1, 15):
        tx[f"C{i}"] = rng.poisson(1, n).astype(float)
    for i in range(1, 16):
        tx[f"D{i}"] = np.where(rng.random(n) < 0.3, np.nan, rng.random(n) * 100)
    for i in range(1, 10):
        tx[f"M{i}"] = rng.choice(["T", "F", None], n)
    for i in range(1, 21):
        tx[f"V{i}"] = np.where(rng.random(n) < i / 25, np.nan, rng.random(n))
    z = -4 + 0.8 * (np.log(tx["TransactionAmt"]) - 4) + 1.2 * (tx["ProductCD"] == "C") + rng.normal(0, 1, n)
    tx["isFraud"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    idn = pd.DataFrame({"TransactionID": tx["TransactionID"].sample(frac=0.3, random_state=seed).sort_values()})
    for i in range(1, 12):
        idn[f"id_{i:02d}"] = rng.random(len(idn))
    idn["DeviceType"] = rng.choice(["mobile", "desktop"], len(idn))
    for i in (12, 15, 16, 28, 29, 31, 35, 36, 37, 38):
        idn[f"id_{i}"] = rng.choice(["Found", "NotFound", "New"], len(idn))
    tp, ip = str(d / "train_transaction.csv"), str(d / "train_identity.csv")
    tx.to_csv(tp, index=False); idn.to_csv(ip, index=False)
    return tp, ip
