"""Fast checks that run on CPU with synthetic data: `pytest -q`."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from nmm.config import set_seed
from nmm.sae import Normalizer, TopKSAE, encode_dataset, train_sae
from nmm.scoring import auroc_matrix


def test_topk_sparsity():
    m = TopKSAE(d_in=32, n_units=128, k=8)
    z = m.encode(torch.randn(10, 32))
    assert ((z > 0).sum(1) <= 8).all()
    assert torch.allclose(m.decoder.weight.norm(dim=0), torch.ones(128), atol=1e-5)


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    codes = np.maximum(rng.normal(size=(500, 6)), 0)  # many exact zeros = ties
    labels = rng.integers(0, 2, size=(500, 3))
    ours = auroc_matrix(codes, labels)
    ref = np.array([[roc_auc_score(labels[:, c], codes[:, u]) for c in range(3)] for u in range(6)])
    assert np.allclose(ours, ref, atol=1e-6)


def test_sae_learns_and_is_seeded():
    def run():
        set_seed(0)
        rng = np.random.default_rng(0)
        dict_ = rng.normal(size=(64, 32)).astype(np.float32)
        codes = (rng.random((3000, 64)) < 0.05) * rng.random((3000, 64))
        x = (codes @ dict_).astype(np.float32)
        norm = Normalizer.fit(x)
        cfg = {"seed": 0, "sae": {"n_units": 128, "k": 8, "lr": 1e-3, "batch_size": 256, "epochs": 15,
                                  "patience": 20, "aux_coef": 1 / 32}}
        model, hist = train_sae(norm(x[:2500]), norm(x[2500:]), cfg, "cpu", log=lambda *_: None)
        return hist
    h1, h2 = run(), run()
    assert h1[-1]["val_fvu"] < 0.7 * h1[0]["val_fvu"]  # reconstruction improves
    assert abs(h1[-1]["val_fvu"] - h2[-1]["val_fvu"]) < 1e-6


def test_concept_filter_and_dedupe():
    import pandas as pd
    from nmm.scoring import label_and_confirm

    rng = np.random.default_rng(0)
    n = 400
    a = rng.integers(0, 2, n)
    conc = pd.DataFrame({
        "a": a, "a_copy": a,                       # exact duplicate -> dropped
        "rare": (np.arange(n) < 5).astype(int),    # 5 positives -> dropped
        "common": (np.arange(n) >= 5).astype(int), # 5 negatives -> dropped
        "b": rng.integers(0, 2, n),
    })
    codes = rng.random((n, 10))
    table, summary = label_and_confirm(codes, codes, conc, conc)
    assert set(table["concept"]) == {"a", "b"}
    assert table.set_index("concept").loc["a", "aliases"] == "a_copy"
    assert summary["n_concepts_dropped_too_rare_or_common"] == 2
    assert summary["n_concepts_dropped_duplicate"] == 1


def test_f1_finds_a_precise_sparse_unit():
    import pandas as pd
    from nmm.scoring import f1_label_and_confirm, label_and_confirm

    rng = np.random.default_rng(1)
    n = 2000
    concept = (rng.random(n) < 0.3).astype(int)            # common concept, 30% of spectra
    codes = np.zeros((n, 50))
    codes[:, 1:] = (rng.random((n, 49)) < 0.01) * rng.random((n, 49))
    pos = np.where(concept == 1)[0]
    on = pos[rng.random(len(pos)) < 0.7]                    # unit 0 fires on 70% of positives only
    codes[on, 0] = 1.0
    conc = pd.DataFrame({"c": concept, "other": rng.integers(0, 2, n)})
    t, s = f1_label_and_confirm(codes, codes, conc, conc)
    row = t.set_index("concept").loc["c"]
    assert row["best_unit"] == 0 and row["precision_test"] == 1.0 and row["f1_test"] > 0.8
    assert row["mcc_test"] > 0.7
    au, _ = label_and_confirm(codes, codes, conc, conc)
    assert au.set_index("concept").loc["c", "auroc_test"] < 0.9   # AUROC misses it


def test_mcc_ignores_always_on_unit():
    import pandas as pd
    from nmm.scoring import f1_label_and_confirm

    rng = np.random.default_rng(2)
    n = 1000
    concept = (rng.random(n) < 0.5).astype(int)
    codes = np.ones((n, 3))                                  # every unit always on
    t, s = f1_label_and_confirm(codes, codes, pd.DataFrame({"c": concept}), pd.DataFrame({"c": concept}))
    row = t.iloc[0]
    assert row["f1_test"] > 0.6                              # F1 looks decent...
    assert abs(row["mcc_test"]) < 1e-9                       # ...but MCC says chance
    assert s["pairs_mcc_gt_thr_val_and_test"] == 0
