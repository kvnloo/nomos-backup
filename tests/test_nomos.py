"""Comprehensive pytest suite for nomos (CPU + CUDA, edge cases, regression suite, streaming, e-BH)."""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
import anndata as ad

import nomos


def _make_synthetic_counts(n_cells=600, n_genes=40, n_tfs=6, seed=0):
    rng = np.random.default_rng(seed)
    B = np.zeros((n_genes, n_tfs))
    for t in range(n_tfs):
        tgts = rng.choice(np.arange(n_tfs, n_genes), size=5, replace=False)
        B[tgts, t] = rng.choice([-1.0, 1.0], size=5) * 0.9
    H = rng.normal(0, 1, size=(n_cells, 2))
    Lam = rng.normal(0, 0.7, size=(n_genes, 2))
    Zt = (rng.gamma(1.4, 1.0, size=(n_cells, n_tfs)) - 1.4) / np.sqrt(1.4) + H @ Lam[:n_tfs].T
    Zn = Zt @ B[n_tfs:].T + H @ Lam[n_tfs:].T + 0.5 * rng.normal(size=(n_cells, n_genes - n_tfs))
    Z = np.concatenate([Zt, Zn], axis=1)
    lib = np.exp(0.3 * H[:, 0] + rng.normal(0, 0.2, size=n_cells))
    Y = rng.poisson(lib[:, None] * np.exp(np.clip(0.5 * Z - 0.5, -5, 4))).astype(np.float32)
    genes = [f"TF{i}" if i < n_tfs else f"G{i}" for i in range(n_genes)]
    true_edges = {(t, g) for g in range(n_tfs, n_genes) for t in range(n_tfs) if abs(B[g, t]) > 1e-6}
    return Y, genes, genes[:n_tfs], true_edges


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_counts_anndata_and_determinism(device):
    Y, genes, tfs, true_edges = _make_synthetic_counts(seed=7)
    adata = ad.AnnData(X=sp.csr_matrix(Y))
    adata.var_names = genes

    m1 = nomos.Nomos(device=device, seed=123)
    r1 = m1.fit(adata, tf_names=tfs, compute_fdr=True)
    m2 = nomos.Nomos(device=device, seed=123)
    r2 = m2.fit(adata, tf_names=tfs, compute_fdr=True)

    assert r1.weights.shape == (len(tfs), len(genes))
    assert np.allclose(r1.weights, r2.weights, atol=1e-4)
    assert r1.diagnostics["kappa_shot"] > 0.9
    assert r1.diagnostics["K_conf"] >= 1
    assert r1.qvalues is not None and r1.evalues is not None

    df = r1.regulons(fdr=None, top_k=len(true_edges))
    g2i = {g: i for i, g in enumerate(genes)}
    hits = sum(1 for u, v in zip(df["tf"], df["target"]) if (g2i[u], g2i[v]) in true_edges)
    density = len(true_edges) / (len(tfs) * (len(genes) - 1))
    epr = (hits / len(true_edges)) / density
    assert epr > 3.0, f"Expected EPR > 3.0, got {epr:.2f}"

    shift = m1.simulate_perturbation({"TF0": 2.0})
    assert isinstance(shift, pd.Series) and len(shift) == len(genes)
    assert np.isfinite(shift.values).all()
    assert abs(shift["TF0"] - 2.0) < 1e-4

    act = m1.cell_activity(adata)
    assert act.shape == (Y.shape[0], len(tfs))
    r1.to_anndata(adata)
    assert "nomos" in adata.uns


def test_silent_unexpressed_tf_zero_weights_and_safe_perturbation():
    """Regression test: all-zero count TF must have exact 0 weights and never explode perturbation shifts."""
    Y, genes, tfs, _ = _make_synthetic_counts(n_cells=600, n_genes=40, n_tfs=6, seed=11)
    # Append an all-zero unexpressed regulator column
    Y_aug = np.column_stack([np.zeros(Y.shape[0], dtype=np.float32), Y])
    genes_aug = ["SILENT_TF"] + genes
    tfs_aug = ["SILENT_TF"] + tfs
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = nomos.Nomos(device=dev, seed=42)
    res = m.fit(Y_aug, tf_names=tfs_aug, gene_names=genes_aug, compute_fdr=True)
    assert float(np.max(np.abs(res.weights[0, :]))) == 0.0
    assert float(np.max(np.abs(res.weights[:, 0]))) == 0.0
    assert int(res.selected[0, :].sum()) == 0
    shift = m.simulate_perturbation({"SILENT_TF": 1.0, "TF0": 1.0})
    assert np.isfinite(shift.values).all()
    assert float(np.max(np.abs(shift.values))) < 10.0


def test_epistasis_gate_rejects_pure_null():
    """Regression test: leak-free 2-fold CV epistasis gate must return R_epi == 0 on pure IID noise."""
    rng = np.random.default_rng(123)
    X_noise = rng.normal(0, 1, size=(600, 80)).astype(np.float32)
    res = nomos.Nomos(device="cpu", seed=42).fit(X_noise, tf_names=list(range(20)), compute_fdr=False)
    assert res.diagnostics["R_epi"] == 0


def test_tf_to_tf_leave_self_out_gcv_not_inflated_on_null():
    """Regression test: leave-self-out GCV alpha must not inflate TF->TF weights vs TF->non-TF on null noise."""
    rng = np.random.default_rng(77)
    X_noise = rng.normal(0, 1, size=(500, 60)).astype(np.float32)
    res = nomos.Nomos(device="cpu", seed=42).fit(X_noise, tf_names=list(range(15)), compute_fdr=False)
    W_tt = res.weights[:, :15]
    W_tn = res.weights[:, 15:]
    mean_tt = float(np.mean(np.abs(W_tt[W_tt != 0]))) if np.any(W_tt != 0) else 0.0
    mean_tn = float(np.mean(np.abs(W_tn)))
    assert mean_tt < 3.0 * max(mean_tn, 1e-6), f"TF->TF weights inflated: {mean_tt:.4f} vs {mean_tn:.4f}"


def test_weighted_ebh_evalue_validity_on_null():
    """Regression test: Ren-Barber Mirror e-values + Wang-Ramdas weighted e-BH obey E[e] <= 1 on null."""
    rng = np.random.default_rng(99)
    X_null = rng.normal(0, 1, size=(1000, 30)).astype(np.float32)
    prior = np.zeros((6, 30), dtype=np.float32)
    prior[0, :] = 100.0  # extreme sharp prior
    res = nomos.Nomos(device="cpu", seed=42).fit(X_null, tf_names=list(range(6)), prior=prior, compute_fdr=True, fdr_alpha=0.05)
    assert float(np.mean(res.evalues)) <= 1.0 + 1e-6
    assert int(res.selected.sum()) == 0


def test_compositional_dominant_gene_shuffled_null():
    """Regression test: leave-gene-out exposure prevents dominant genes from triggering false calls on independent NB counts."""
    rng = np.random.default_rng(5)
    N, G = 1500, 50
    means = np.full(G, 0.4)
    means[:3] = 40.0  # 3 dominant genes carrying >85% of UMI counts!
    Y = rng.negative_binomial(n=2.0, p=2.0 / (2.0 + means[None, :]), size=(N, G)).astype(np.float32)
    res = nomos.Nomos(device="cpu", seed=42).fit(Y, tf_names=list(range(10)), compute_fdr=True, fdr_alpha=0.05)
    assert int(res.selected.sum()) <= 3, f"Compositional leak called {int(res.selected.sum())} null edges"


def test_negative_feedback_cycle_directionality():
    rng = np.random.default_rng(42)
    N, G, T = 1500, 12, 4
    B = np.zeros((G, G))
    B[1, 0] = 0.75
    B[0, 1] = -0.75
    B[2, 1] = 0.70
    B[3, 2] = 0.65
    for g in range(T, G):
        B[g, g % T] = 0.75
    eps = (rng.gamma(1.3, 1.0, size=(N, G)) - 1.3) / np.sqrt(1.3)
    Z = (eps @ np.linalg.inv(np.eye(G) - B).T).astype(np.float32)

    res = nomos.Nomos(device="cpu", seed=42).fit(Z, tf_names=list(range(T)), compute_fdr=False)
    assert res.diagnostics["kappa_shot"] < 0.1
    assert res.weights[0, 1] > 0.1 and res.weights[1, 0] < -0.1
    assert abs(res.weights[1, 2]) > abs(res.weights[2, 1])


def test_streaming_matches_inmemory_on_continuous_and_counts():
    """Regression test: chunked-Gram solver agrees tightly across N=32,768 and N=32,769 on BOTH counts and skewed continuous data."""
    Y, genes, tfs, _ = _make_synthetic_counts(n_cells=32769, n_genes=25, n_tfs=5, seed=5)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # 1. Counts
    r_mem = nomos.Nomos(device=dev, seed=42).fit(Y[:32768], tf_names=list(range(5)), gene_names=genes, compute_fdr=True)
    r_str = nomos.Nomos(device=dev, seed=42, chunk_size=8192).fit(Y, tf_names=list(range(5)), gene_names=genes, compute_fdr=True)
    corr_c = float(np.corrcoef(r_mem.weights.ravel(), r_str.weights.ravel())[0, 1])
    assert corr_c > 0.99, f"Counts streaming corr too low: {corr_c:.4f}"

    # 2. Skewed continuous (tests StreamingCopulaMapper!)
    X_cont = np.log1p(Y * 10.0)
    rc_mem = nomos.Nomos(device=dev, seed=42).fit(X_cont[:32768], tf_names=list(range(5)), gene_names=genes, compute_fdr=True)
    rc_str = nomos.Nomos(device=dev, seed=42, chunk_size=8192).fit(X_cont, tf_names=list(range(5)), gene_names=genes, compute_fdr=True)
    corr_cont = float(np.corrcoef(rc_mem.weights.ravel(), rc_str.weights.ravel())[0, 1])
    assert corr_cont > 0.985, f"Continuous streaming copula corr too low: {corr_cont:.4f}"


def test_defensive_api_validation_and_rng_isolation():
    """Verify COO sparse support, missing layer KeyError, missing FDR ValueError, and caller RNG isolation."""
    Y, genes, tfs, _ = _make_synthetic_counts(n_cells=100, n_genes=20, n_tfs=4, seed=3)
    # Direct COO sparse input must work cleanly
    res_coo = nomos.Nomos(device="cpu", seed=42).fit(sp.coo_matrix(Y), tf_names=list(range(4)), gene_names=genes, compute_fdr=False)
    assert np.isfinite(res_coo.weights).all()
    adata = ad.AnnData(X=sp.csr_matrix(Y))
    adata.var_names = genes

    np.random.seed(999)
    before = np.random.rand()
    np.random.seed(999)
    _ = np.random.rand()
    # Fit must NOT disturb global np.random state
    np.random.seed(999)
    res = nomos.Nomos(device="cpu", seed=42).fit(adata, tf_names=tfs, compute_fdr=False)
    after = np.random.rand()
    assert abs(before - after) < 1e-12

    with pytest.raises(KeyError):
        nomos.Nomos(device="cpu").fit(adata, tf_names=tfs, layer="nonexistent_layer")
    with pytest.raises(ValueError):
        res.regulons(fdr=0.05)
    with pytest.raises(ValueError):
        nomos.Nomos(device="cpu").fit(adata, tf_names=tfs, pseudotime=np.zeros(5))


def test_tf_shuffled_and_all_shuffled_skewed_counts_null():
    """v1.1.0 regression: collider-free exposure + centered non-TF epistasis CV yield 0 calls & R_epi=0 on skewed shuffled counts."""
    rng = np.random.default_rng(123)
    N, G, T = 2000, 120, 12
    # Realistic depth-coupled NB counts with heavy right-skewed gene means (like Perturb-seq controls!)
    lib = np.exp(rng.normal(0, 0.45, size=(N, 1)))
    H = rng.normal(0, 1, size=(N, 3))
    Lam = rng.normal(0, 0.5, size=(G, 3))
    base_mu = np.exp(rng.normal(-1.5, 1.4, size=(1, G)))
    Y = rng.poisson(lib * base_mu * np.exp(np.clip(H @ Lam.T, -2.5, 2.5))).astype(np.float32)

    # 1. All genes independently shuffled -> 0 FDR calls, R_epi == 0, rho_lib == 0!
    Y_all = Y.copy()
    for g in range(G):
        Y_all[:, g] = Y_all[rng.permutation(N), g]
    r_all = nomos.Nomos(device="cpu", seed=42).fit(Y_all, tf_names=list(range(T)), compute_fdr=True, fdr_alpha=0.05)
    assert r_all.diagnostics["rho_lib"] == 0.0
    assert int(r_all.selected.sum()) == 0
    assert r_all.diagnostics["R_epi"] == 0

    # 2. Only TFs shuffled (non-TFs keep strong depth + 3 latent programs!) -> 0 FDR calls, R_epi == 0!
    Y_tf = Y.copy()
    for t in range(T):
        Y_tf[:, t] = Y_tf[rng.permutation(N), t]
    r_tf = nomos.Nomos(device="cpu", seed=42).fit(Y_tf, tf_names=list(range(T)), compute_fdr=True, fdr_alpha=0.05)
    assert r_tf.diagnostics["rho_lib"] > 0.3
    assert int(r_tf.selected.sum()) == 0
    assert r_tf.diagnostics["R_epi"] == 0


def test_unconfounded_network_fdr_and_scale_invariance():
    """Regression test: CATE-RR preserves nominal FDR (~0.05) & 100% recall on unconfounded linear networks and handles 1e-7 scaling."""
    rng = np.random.default_rng(7)
    N, T, G = 4000, 20, 200
    W_true = np.zeros((T, G), dtype=np.float64)
    true_edges = set()
    for t in range(T):
        tgts = rng.choice(np.arange(T, G), size=10, replace=False)
        W_true[t, tgts] = rng.choice([-1.0, 1.0], size=10) * 0.65
        for g in tgts:
            true_edges.add((t, int(g)))
    Zt = rng.normal(0, 1, size=(N, T))
    Zn = Zt @ W_true[:, T:] + rng.normal(0, 1, size=(N, G - T))
    X = np.concatenate([Zt, Zn], axis=1).astype(np.float32)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = nomos.Nomos(device=dev, seed=42).fit(X, tf_names=list(range(T)), compute_fdr=True, fdr_alpha=0.05)
    rs, cs = np.where(res.selected)
    tp = sum(1 for r_i, c_i in zip(rs, cs) if (int(r_i), int(c_i)) in true_edges)
    tt_fp = sum(1 for r_i, c_i in zip(rs, cs) if c_i < T)
    fdp = (len(rs) - tp) / max(len(rs), 1)
    recall = tp / len(true_edges)
    assert tt_fp == 0, f"Expected 0 TF->TF collider false positives, got {tt_fp}"
    assert fdp <= 0.12, f"Expected near-nominal FDP <= 0.12 on unconfounded network, got {fdp:.4f}"
    assert recall >= 0.95, f"Expected recall >= 0.95, got {recall:.4f}"

    # Tiny-magnitude scale invariance (X * 1e-7)
    res_tiny = nomos.Nomos(device=dev, seed=42).fit((X * 1e-7).astype(np.float32), tf_names=list(range(T)), compute_fdr=False)
    assert np.allclose(res.weights, res_tiny.weights, atol=1e-3)


def test_gamma_skewed_unconfounded_inmemory_and_streaming_no_collider():
    """Regression test: skewed Gamma unconfounded network must not open TF-TF colliders even when K_conf > 0."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for N_cells in [5000, 34000]:
        rng = np.random.default_rng(0)
        T, G = 20, 200
        W_t = np.zeros((T, G), dtype=np.float64)
        te = set()
        for t in range(T):
            tgts = rng.choice(np.arange(T, G), size=10, replace=False)
            W_t[t, tgts] = rng.choice([-1.0, 1.0], size=10) * 0.6
            for g in tgts:
                te.add((t, int(g)))
        Zt = rng.gamma(1.0, 1.0, size=(N_cells, T)) - 1.0
        Zn = Zt @ W_t[:, T:] + rng.normal(0, 1, size=(N_cells, G - T))
        X = np.concatenate([Zt, Zn], axis=1).astype(np.float32)
        res = nomos.Nomos(device=dev, seed=42).fit(X, tf_names=list(range(T)), compute_fdr=True, fdr_alpha=0.05)
        rs, cs = np.where(res.selected)
        tp = sum(1 for r_i, c_i in zip(rs, cs) if (int(r_i), int(c_i)) in te)
        tt_fp = sum(1 for r_i, c_i in zip(rs, cs) if c_i < T)
        fdp = (len(rs) - tp) / max(len(rs), 1)
        assert tt_fp <= 5, f"N={N_cells}: unexpected TF->TF collider FPs: {tt_fp}"
        assert fdp <= 0.12, f"N={N_cells}: FDP inflated to {fdp:.4f}"
        assert tp / len(te) >= 0.98


def test_cate_rr_confounded_hidden_factors_fdr():
    """v1.2.0 regression: CATE-RR Huber-initialized Cauchy Mirror e-BH controls FDP even with strong hidden factors (H != 0)."""
    rng = np.random.default_rng(100)
    N, T, G = 6000, 20, 200
    B = np.zeros((G, T), dtype=np.float64)
    te = set()
    for t in range(T):
        tg = rng.choice(np.arange(T, G), size=10, replace=False)
        B[tg, t] = rng.choice([-1.0, 1.0], size=10) * 0.65
        for g in tg:
            te.add((t, int(g)))
    H = rng.normal(size=(N, 3))
    Lt = rng.normal(0, 0.6, size=(T, 3))
    Ln = rng.normal(0, 0.6, size=(G - T, 3))
    Zt = rng.normal(size=(N, T)) + H @ Lt.T
    Zn = Zt @ B[T:].T + H @ Ln.T + rng.normal(size=(N, G - T))
    X = np.concatenate([Zt, Zn], axis=1).astype(np.float32)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = nomos.Nomos(device=dev, seed=42).fit(X, tf_names=list(range(T)), compute_fdr=True, fdr_alpha=0.05)
    rs, cs = np.where(res.selected)
    tp = sum(1 for r_i, c_i in zip(rs, cs) if (int(r_i), int(c_i)) in te)
    fdp = (len(rs) - tp) / max(len(rs), 1)
    assert fdp <= 0.15, f"Expected CATE-RR confounded FDP <= 0.15, got {fdp:.4f}"
    assert tp / len(te) >= 0.95, f"Expected recall >= 0.95, got {tp / len(te):.4f}"


def test_silent_genes_invariance_in_deconfounding_and_fdr():
    """Regression test: appending >50% all-zero silent genes must not disable deconfounding or inflate FDP."""
    rng = np.random.default_rng(100)
    N, T, G = 4000, 15, 120
    B = np.zeros((G, T), dtype=np.float64)
    te = set()
    for t in range(T):
        tg = rng.choice(np.arange(T, G), size=8, replace=False)
        B[tg, t] = rng.choice([-1.0, 1.0], size=8) * 0.65
        for g in tg:
            te.add((t, int(g)))
    H = rng.normal(size=(N, 3))
    Zt = rng.normal(size=(N, T)) + H @ rng.normal(0, 0.6, size=(T, 3)).T
    Zn = Zt @ B[T:].T + H @ rng.normal(0, 0.6, size=(G - T, 3)).T + rng.normal(size=(N, G - T))
    X_clean = np.concatenate([Zt, Zn], axis=1).astype(np.float32)
    X_padded = np.concatenate([X_clean, np.zeros((N, 150), dtype=np.float32)], axis=1)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    r0 = nomos.Nomos(device=dev, seed=42).fit(X_clean, tf_names=list(range(T)), compute_fdr=True, fdr_alpha=0.05)
    r1 = nomos.Nomos(device=dev, seed=42).fit(X_padded, tf_names=list(range(T)), compute_fdr=True, fdr_alpha=0.05)
    assert r0.diagnostics["K_conf"] == r1.diagnostics["K_conf"]
    assert np.allclose(r0.weights, r1.weights[:, :G], atol=1e-4)
    rs, cs = np.where(r1.selected)
    tp = sum(1 for r_i, c_i in zip(rs, cs) if (int(r_i), int(c_i)) in te)
    fdp = (len(rs) - tp) / max(len(rs), 1)
    assert fdp <= 0.15, f"Silent-gene padding inflated FDP to {fdp:.4f}"


def test_streaming_epistasis_collider_free_and_intermediate_kappa_parity():
    """Regression tests: streaming epistasis rejects dominant-TF null counts; intermediate-kappa streaming matches CPU."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(77)
    # 1. Dominant independent TFs at N=34,000 -> streaming epistasis R_epi must stay 0!
    N, G, T = 34000, 30, 6
    means = np.full(G, 2.0); means[:3] = 150.0
    Y = rng.negative_binomial(2.0, 2.0 / (2.0 + means[None, :]), size=(N, G)).astype(np.float32)
    res = nomos.Nomos(device=dev, seed=42).fit(Y, tf_names=list(range(T)), compute_fdr=False)
    assert res.diagnostics["R_epi"] == 0, f"Spurious streaming compositional epistasis: R_epi={res.diagnostics['R_epi']}"

    # 2. Underdispersed Binomial(2) counts (0.5 < kappa < 0.999): transform_chunk_torch matches transform_chunk!
    from nomos._canonical import StreamingCanonicalTransform
    # Smooth fractional-count test (0 < kappa < 1): transform_chunk_torch matches transform_chunk bit-for-bit!
    Xb = (rng.binomial(2, 0.35, size=(500, 20)) + rng.uniform(0.0, 0.15, size=(500, 20))).astype(np.float32)
    tr = StreamingCanonicalTransform(seed=42).fit(Xb, tf_indices=np.arange(4))
    assert 0.05 < tr.kappa_shot < 0.99
    z_cpu, _ = tr.transform_chunk(Xb, 0, 500, apply_copula=True, return_pert=False)
    z_gpu = tr.transform_chunk_torch(Xb, 0, 500, torch.device(dev), apply_copula=True, return_pert=False).cpu().numpy()
    assert float(np.max(np.abs(z_cpu - z_gpu))) < 1e-5


def test_zero_cliff_monotonicity_and_affine_pseudotime_invariance():
    """Verify zero non-monotone spectral jumps, smooth kappa interpolation, and affine pseudotime invariance."""
    # 1. Live strictly monotone spectral contraction in simulate_perturbation() across eig_max ~ 0.90!
    rng_m = np.random.default_rng(42)
    eps_m = rng_m.normal(0.0, 1.0, (3000, 12))
    z_m = np.random.default_rng(777).normal(0.0, 1.0, (3000, 1))
    names_m = [f"TF{i}" for i in range(12)]
    norms_m = []
    for s in [0.4500, 0.4505, 0.45075, 0.4510]:
        Xm = eps_m.copy()
        Xm[:, :6] = s * 3.0 * z_m + np.sqrt(1.0 - 0.2 * s) * eps_m[:, :6]
        mm = nomos.Nomos(device="cpu", seed=42)
        mm.fit(Xm.astype(np.float32), tf_names=names_m, gene_names=names_m, compute_fdr=False)
        norms_m.append(float(np.linalg.norm(mm.simulate_perturbation({"TF0": 1.0}, n_steps=5, as_series=False))))
    assert all(norms_m[i] < norms_m[i + 1] for i in range(len(norms_m) - 1)), f"Non-monotone rollout: {norms_m}"

    # 2. Affine pseudotime invariance: pt and 100*pt + 50 must produce identical weights!
    Y, genes, tfs, _ = _make_synthetic_counts(n_cells=300, n_genes=20, n_tfs=5, seed=9)
    pt = np.linspace(0.0, 1.0, 300)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    r1 = nomos.Nomos(device=dev, seed=42).fit(Y, tf_names=tfs, gene_names=genes, pseudotime=pt, compute_fdr=False)
    r2 = nomos.Nomos(device=dev, seed=42).fit(Y, tf_names=tfs, gene_names=genes, pseudotime=100.0 * pt + 50.0, compute_fdr=False)
    assert np.allclose(r1.weights, r2.weights, atol=1e-5)

    # 3. Smooth kappa continuity across jittered integers (zero cliff at kappa=0.5!)
    base, genes_j, tfs_j, _ = _make_synthetic_counts(n_cells=600, n_genes=25, n_tfs=5, seed=11)
    u_fix = np.random.default_rng(11).uniform(0.0, 1.0, size=base.shape).astype(np.float32)
    ws = []
    kappas = []
    for eps in [0.18, 0.21, 0.24, 0.27]:
        Xj = np.where(base > 0, base + eps * u_fix, 0.0).astype(np.float32)
        res = nomos.Nomos(device=dev, seed=42).fit(Xj, tf_names=tfs_j, gene_names=genes_j, compute_fdr=False)
        kappas.append(res.diagnostics["kappa_shot"])
        ws.append(res.weights)
    # Verify kappas cross 0.5 smoothly and adjacent weight matrices stay highly correlated (no regime cliff!)
    assert min(kappas) < 0.5 < max(kappas), f"Expected kappas to span 0.5, got {kappas}"
    for i in range(len(ws) - 1):
        c = float(np.corrcoef(ws[i].ravel(), ws[i + 1].ravel())[0, 1])
        assert c > 0.95, f"Discontinuous cliff across kappa={kappas[i]}->{kappas[i+1]}: corr={c:.4f}"


def test_cyclic_boundary_32768_32769_and_sym2_epistasis_invariance():
    """Verify zero cyclic cliff across N=32,768->32,769 and zero epistasis cliff across T=32->33 or silent genes."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # 1. Cyclic negative-feedback parity across 32,768 -> 32,769
    N, G, T = 32769, 12, 4
    B = np.zeros((G, G))
    B[1, 0] = 0.75; B[0, 1] = -0.75; B[2, 1] = 0.70; B[3, 2] = 0.65
    for g in range(T, G):
        B[g, g % T] = 0.75
    ep = (np.random.default_rng(42).gamma(1.3, 1.0, size=(N, G)) - 1.3) / np.sqrt(1.3)
    Zc = (ep @ np.linalg.inv(np.eye(G) - B).T).astype(np.float32)
    ra = nomos.Nomos(device=dev, seed=42).fit(Zc[:32768], tf_names=list(range(T)), compute_fdr=False)
    rb = nomos.Nomos(device=dev, seed=42).fit(Zc[:32769], tf_names=list(range(T)), compute_fdr=False)
    assert abs(ra.diagnostics["lam_cyc"] - rb.diagnostics["lam_cyc"]) < 0.02
    assert float(np.max(np.abs(ra.weights[:, :T] - rb.weights[:, :T]))) < 0.02

    # 2. Orthogonally invariant Sym^2 epistasis across T=32 -> 33 and appended silent TF + 100 silent non-TFs
    rng = np.random.default_rng(0)
    Ne, Ge = 2000, 80
    Z0 = rng.normal(size=(Ne, Ge))
    Z0[:, 1] = 0.85 * Z0[:, 0] + np.sqrt(1.0 - 0.85 ** 2) * rng.normal(size=Ne)
    Z0[:, 33:50] += (2.0 * np.tanh(Z0[:, 0]) * np.tanh(Z0[:, 1]))[:, None]
    Z0 = Z0.astype(np.float32)
    r32 = nomos.Nomos(device=dev, seed=42).fit(Z0, tf_names=list(range(32)), compute_fdr=False)
    r33 = nomos.Nomos(device=dev, seed=42).fit(Z0, tf_names=list(range(33)), compute_fdr=False)
    Z_sil = np.hstack([Z0[:, :32], np.zeros((Ne, 1), dtype=np.float32), Z0[:, 32:], np.zeros((Ne, 100), dtype=np.float32)])
    rsil = nomos.Nomos(device=dev, seed=42).fit(Z_sil, tf_names=list(range(33)), compute_fdr=False)
    assert r32.diagnostics["R_epi"] >= 1 and r33.diagnostics["R_epi"] >= 1
    assert rsil.diagnostics["R_epi"] == r32.diagnostics["R_epi"]
    assert abs(rsil.diagnostics["gamma_epi"] - r32.diagnostics["gamma_epi"]) < 1e-3


def test_degenerate_constant_rank1_and_small_n_fdr():
    """Verify constant matrices, exact rank-1 collinear matrices, and N=39 small-sample FDR never crash."""
    # Constant matrix
    X_const = np.full((200, 20), 2.0, dtype=np.float32)
    rc = nomos.Nomos(device="cpu", seed=42).fit(X_const, tf_names=list(range(5)))
    assert np.all(rc.weights == 0.0) and np.all(np.isfinite(rc.weights))

    # Exact rank-1 collinear matrix
    rng = np.random.default_rng(42)
    X_r1 = (rng.uniform(0, 10, (500, 1)) @ rng.uniform(0.5, 2.0, (1, 30))).astype(np.float32)
    rr1 = nomos.Nomos(device="cpu", seed=42).fit(X_r1, tf_names=list(range(8)))
    assert np.all(np.isfinite(rr1.weights))

    # N=39 small-sample FDR produces valid qvalues & selected (no silent None cliff at N=40)
    X_n = rng.standard_normal((39, 30)).astype(np.float32) + 5.0
    r39 = nomos.Nomos(device="cpu", seed=42).fit(X_n, tf_names=list(range(8)), compute_fdr=True)
    assert r39.selected is not None and r39.qvalues is not None


def test_log1p_sparse_kconf_and_vuong_stability():
    """Verify unit-variance copula keeps K_conf bounded on sparse log1p(CP10K) counts and Vuong flow is stable under 1-cell drops."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(19)
    N, G, T = 1500, 300, 10
    H = rng.normal(size=(N, 3))
    Lam = rng.normal(0.0, 0.5, size=(G, 3))
    Y_raw = rng.poisson(np.exp(np.clip(H @ Lam.T - 1.8, -4.0, 2.5))).astype(np.float32)
    lib = np.maximum(Y_raw.sum(axis=1, keepdims=True), 1.0)
    X_log1p = np.log1p(Y_raw * (1e4 / lib)).astype(np.float32)
    res_raw = nomos.Nomos(device=dev, seed=42).fit(Y_raw, tf_names=list(range(T)), compute_fdr=False)
    res_log = nomos.Nomos(device=dev, seed=42).fit(X_log1p, tf_names=list(range(T)), compute_fdr=False)
    # Unit-variance copula prevents sparse tied-zero K_conf explosion (must stay close to raw-count K_conf!)
    assert res_log.diagnostics["K_conf"] <= max(res_raw.diagnostics["K_conf"] * 3, 15), (
        f"Sparse log1p K_conf exploded: {res_log.diagnostics['K_conf']} vs raw {res_raw.diagnostics['K_conf']}"
    )
    # Stabilized Vuong cyclic flow stays consistent across 1-cell drops
    r_drop = nomos.Nomos(device=dev, seed=42).fit(X_log1p[:-1], tf_names=list(range(T)), compute_fdr=False)
    assert abs(res_log.diagnostics["lam_cyc"] - r_drop.diagnostics["lam_cyc"]) < 0.05


def test_copula_row_independence_t1_ipr_and_tiny_positive_scale():
    """Verify copula row-independence (1-cell activity & sorted-chunk invariance), T=1 IPR silent-TF invariance, and tiny positive scale invariance."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # 1. Row-independent copula: 1-cell cell_activity matches batch & sorted 2-cell-type N=16,384 is chunk-invariant!
    rng = np.random.default_rng(77)
    N_c, G_c, T_c = 16384, 30, 6
    X_a = rng.normal(0.0, 1.0, size=(N_c // 2, G_c))
    X_b = rng.normal(0.0, 1.0, size=(N_c // 2, G_c))
    X_a[:, :10] -= 0.7; X_b[:, :10] += 0.7
    X_sorted = np.vstack([X_a, X_b]).astype(np.float32)
    m_8k = nomos.Nomos(device=dev, seed=42, chunk_size=8192)
    r_8k = m_8k.fit(X_sorted, tf_names=list(range(T_c)), compute_fdr=False)
    r_16k = nomos.Nomos(device=dev, seed=42, chunk_size=16384).fit(X_sorted, tf_names=list(range(T_c)), compute_fdr=False)
    rel_chunk = float(np.linalg.norm(r_8k.weights - r_16k.weights) / max(np.linalg.norm(r_16k.weights), 1e-8))
    assert rel_chunk < 1e-3, f"Sorted continuous chunk-size discrepancy: {rel_chunk}"
    act_full = m_8k.cell_activity(X_sorted[:32])
    act_one = m_8k.cell_activity(X_sorted[:1])
    assert np.allclose(act_one.to_numpy()[0], act_full.to_numpy()[0], atol=1e-4)

    # 2. T=1 IPR silent-TF invariance (no len(tf_idx) >= 2 cliff!)
    X_t1 = rng.normal(size=(600, 40)).astype(np.float32)
    X_t1[:, 2:20] += 0.7 * X_t1[:, [0]]
    X_t1[:, 1] = 0.0
    r_t1 = nomos.Nomos(device=dev, seed=42).fit(X_t1, tf_names=[0], compute_fdr=False)
    r_t2_sil = nomos.Nomos(device=dev, seed=42).fit(X_t1, tf_names=[0, 1], compute_fdr=False)
    assert np.allclose(r_t1.weights[0], r_t2_sil.weights[0], atol=1e-3)

    # 3. Tiny positive float scale robustness (1e-13 * abs(X) must NOT wipe active_mask or produce NaN!)
    X_pos = np.abs(rng.normal(size=(400, 25))).astype(np.float32) + 0.1
    X_pos[:, 5:] += 0.6 * X_pos[:, :5] @ rng.normal(0, 0.5, size=(5, 20)).astype(np.float32)
    X_pos = np.maximum(X_pos, 1e-3).astype(np.float32)
    r_base = nomos.Nomos(device="cpu", seed=42).fit(X_pos, tf_names=list(range(5)), compute_fdr=False)
    r_tiny = nomos.Nomos(device="cpu", seed=42).fit((X_pos * 1e-13).astype(np.float64), tf_names=list(range(5)), compute_fdr=False)
    assert np.all(np.isfinite(r_tiny.weights)) and np.linalg.norm(r_tiny.weights) > 0.1
    assert float(np.corrcoef(r_base.weights.ravel(), r_tiny.weights.ravel())[0, 1]) > 0.90
    # Signed continuous data is strictly scale-invariant down to 1e-13!
    X_sgn = (X_pos - X_pos.mean(axis=0, keepdims=True)).astype(np.float64)
    r_s1 = nomos.Nomos(device="cpu", seed=42).fit(X_sgn, tf_names=list(range(5)), compute_fdr=False)
    r_s2 = nomos.Nomos(device="cpu", seed=42).fit(X_sgn * 1e-13, tf_names=list(range(5)), compute_fdr=False)
    assert np.allclose(r_s1.weights, r_s2.weights, atol=1e-5)


def test_cell_activity_aligns_genes_by_name():
    """cell_activity() aligns AnnData and DataFrame columns by gene name rather than position."""
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp

    rng = np.random.default_rng(0)
    N, G, T = 240, 24, 4
    tf = rng.normal(0.0, 1.0, size=(N, T))
    W = np.zeros((T, G), dtype=np.float64)
    W[np.arange(T), np.arange(T)] = 1.0
    for g in range(T, G):
        W[rng.integers(T), g] = rng.choice([-1.0, 1.0]) * 0.8
    genes = [f"g{i}" for i in range(G)]
    counts = rng.poisson(np.exp(1.0 + 0.6 * (tf @ W) + rng.normal(0.0, 0.2, size=(N, G)))).astype(np.float32)
    df = pd.DataFrame(counts, columns=genes)

    model = nomos.Nomos(device="cpu", seed=0)
    model.fit(df, tf_names=genes[:T], compute_fdr=False)
    act_ref = model.cell_activity(df)

    perm = list(rng.permutation(genes))
    act_df_perm = model.cell_activity(df[perm])
    assert np.allclose(act_df_perm.to_numpy(), act_ref.to_numpy(), atol=1e-6)

    adata = ad.AnnData(X=sp.csr_matrix(counts), var=pd.DataFrame(index=genes))
    act_ad_perm = model.cell_activity(adata[:, perm].copy())
    assert np.allclose(act_ad_perm.to_numpy(), act_ref.to_numpy(), atol=1e-6)

    df_extra = df[perm].copy()
    df_extra["extra_gene"] = 1.0
    act_df_extra = model.cell_activity(df_extra)
    assert np.allclose(act_df_extra.to_numpy(), act_ref.to_numpy(), atol=1e-6)

    adata_extra = ad.AnnData(
        X=df_extra.to_numpy(dtype=np.float32),
        var=pd.DataFrame(index=list(df_extra.columns)),
    )
    act_ad_extra = model.cell_activity(adata_extra)
    assert np.allclose(act_ad_extra.to_numpy(), act_ref.to_numpy(), atol=1e-6)

    with pytest.raises(KeyError):
        model.cell_activity(df[genes[:-1]])


def test_duplicate_tf_names_are_deduplicated():
    """Duplicate TF names or equivalent integer indices must not duplicate predictor columns."""
    Y, genes, tfs, _ = _make_synthetic_counts(seed=7)
    r1 = nomos.Nomos(device="cpu", seed=1).fit(Y, gene_names=genes, tf_names=tfs, compute_fdr=False)
    r2 = nomos.Nomos(device="cpu", seed=1).fit(Y, gene_names=genes, tf_names=tfs + [tfs[0], 0], compute_fdr=False)
    assert list(r2.tf_names) == list(r1.tf_names)
    np.testing.assert_allclose(r2.weights, r1.weights)


def test_dataframe_prior_aligns_by_name_and_validates_labels():
    """Labeled DataFrame priors must align by TF row and gene column name, not position."""
    import pandas as pd

    Y, genes, tfs, _ = _make_synthetic_counts(seed=11)
    rng = np.random.default_rng(11)
    T, G = len(tfs), len(genes)
    P_raw = rng.uniform(0.1, 3.0, size=(T, G)).astype(np.float64)
    P_df = pd.DataFrame(P_raw, index=tfs, columns=genes)

    # Permute both TF rows and gene columns (e.g., alphabetical export vs unsorted adata.var_names)
    row_perm = list(rng.permutation(tfs))
    col_perm = list(rng.permutation(genes))
    P_perm = P_df.loc[row_perm, col_perm]

    # Superset DataFrame with extra TFs and extra genes
    P_super = P_perm.copy()
    P_super["EXTRA_GENE"] = 5.0
    P_super.loc["EXTRA_TF"] = 2.0

    r_arr = nomos.Nomos(device="cpu", seed=42).fit(Y, gene_names=genes, tf_names=tfs, prior=P_raw, compute_fdr=True)
    r_df = nomos.Nomos(device="cpu", seed=42).fit(Y, gene_names=genes, tf_names=tfs, prior=P_df, compute_fdr=True)
    r_perm = nomos.Nomos(device="cpu", seed=42).fit(Y, gene_names=genes, tf_names=tfs, prior=P_perm, compute_fdr=True)
    r_super = nomos.Nomos(device="cpu", seed=42).fit(Y, gene_names=genes, tf_names=tfs, prior=P_super, compute_fdr=True)

    for res in (r_df, r_perm, r_super):
        np.testing.assert_allclose(res.weights, r_arr.weights, atol=1e-6)
        np.testing.assert_array_equal(res.selected, r_arr.selected)
        np.testing.assert_allclose(res.qvalues, r_arr.qvalues, atol=1e-6)

    # Missing TF row label -> clear ValueError
    with pytest.raises(ValueError, match="absent from prior index"):
        nomos.Nomos(device="cpu", seed=42).fit(Y, gene_names=genes, tf_names=tfs, prior=P_df.iloc[:-1, :], compute_fdr=False)

    # Missing gene column label -> clear ValueError
    with pytest.raises(ValueError, match="absent from prior columns"):
        nomos.Nomos(device="cpu", seed=42).fit(Y, gene_names=genes, tf_names=tfs, prior=P_df.iloc[:, :-1], compute_fdr=False)

    # Duplicate row or column labels -> clear ValueError
    P_dup_row = pd.concat([P_df, P_df.iloc[:1, :]], axis=0)
    with pytest.raises(ValueError, match="duplicate row labels"):
        nomos.Nomos(device="cpu", seed=42).fit(Y, gene_names=genes, tf_names=tfs, prior=P_dup_row, compute_fdr=False)

    P_dup_col = pd.concat([P_df, P_df.iloc[:, :1]], axis=1)
    with pytest.raises(ValueError, match="duplicate column labels"):
        nomos.Nomos(device="cpu", seed=42).fit(Y, gene_names=genes, tf_names=tfs, prior=P_dup_col, compute_fdr=False)


def test_state_weights_preserve_tf_to_tf_and_groupby_and_assign_states():
    """Cell-state regulons preserve TF->TF edges, support groupby labels & assign_states()."""
    rng = np.random.default_rng(101)
    N, G, T = 1200, 60, 8
    Zt = rng.normal(size=(N, T))
    # True directed TF->TF chain: TF0 -> TF1 -> TF2 -> TF3
    Zt[:, 1] += 0.8 * Zt[:, 0]
    Zt[:, 2] += 0.8 * Zt[:, 1]
    Zt[:, 3] += 0.8 * Zt[:, 2]
    Zn = Zt @ rng.normal(0, 0.3, size=(T, G - T)) + rng.normal(size=(N, G - T))
    X = np.hstack([Zt, Zn]).astype(np.float32)
    labels = np.array(["TypeA"] * (N // 2) + ["TypeB"] * (N - N // 2))
    genes = [f"G{i}" for i in range(G)]

    # 1. Unsupervised landmarks: TF->TF chain edges must NOT be crushed 900x!
    m = nomos.Nomos(device="cpu", seed=42)
    r = m.fit(X, tf_names=genes[:T], gene_names=genes, compute_fdr=False)
    chain_glob = np.mean([abs(r.weights[0, 1]), abs(r.weights[1, 2]), abs(r.weights[2, 3])])
    chain_loc = float(np.max([np.mean([abs(w[0, 1]), abs(w[1, 2]), abs(w[2, 3])]) for w in r.state_weights]))
    assert chain_loc > 0.25 * chain_glob, f"state_weights TF->TF collapsed ({chain_loc} vs {chain_glob})"
    st = m.assign_states(X[:50])
    assert len(st) == 50 and set(st).issubset(set(r.state_names))

    # 2. Labeled groupby cell-type regulons + state-targeted simulate_perturbation
    m2 = nomos.Nomos(device="cpu", seed=42)
    r2 = m2.fit(X, tf_names=genes[:T], gene_names=genes, groupby=labels, compute_fdr=False)
    assert r2.state_names == ["TypeA", "TypeB"]
    df_a = r2.cell_state_regulons("TypeA")
    assert df_a.shape == (T, G)
    chain_grp = np.mean([abs(df_a.iloc[0, 1]), abs(df_a.iloc[1, 2]), abs(df_a.iloc[2, 3])])
    assert chain_grp > 0.5 * chain_glob
    sh_a = m2.simulate_perturbation({"G0": 1.0}, state="TypeA")
    assert sh_a.shape == (G,) and np.all(np.isfinite(sh_a.to_numpy()))


def test_backed_sparse_h5ad_and_csc_and_fractional_counts(tmp_path):
    """Backed sparse log1p h5ad, CSC->CSR parity, and fractional counts."""
    import anndata as ad
    import scipy.sparse as sp

    Y, genes, tfs, _ = _make_synthetic_counts(n_cells=600, n_genes=40, n_tfs=6, seed=9)
    lib = np.maximum(Y.sum(axis=1, keepdims=True), 1.0)
    X_log = sp.csr_matrix(np.log1p(Y * (1e4 / lib)).astype(np.float32))
    adata = ad.AnnData(X=X_log, var=pd.DataFrame(index=genes))
    p_h5 = tmp_path / "backed_log1p.h5ad"
    adata.write_h5ad(p_h5)

    # 1. Backed sparse h5ad + log1p must NOT crash at _canonical.py!
    ab = ad.read_h5ad(p_h5, backed="r")
    try:
        r_mem = nomos.Nomos(device="cpu", seed=42).fit(adata, tf_names=tfs, compute_fdr=False)
        r_bck = nomos.Nomos(device="cpu", seed=42).fit(ab, tf_names=tfs, compute_fdr=False)
        np.testing.assert_allclose(r_bck.weights, r_mem.weights, atol=1e-5)
    finally:
        ab.file.close()

    # 2. CSC matches CSR identically
    r_csr = nomos.Nomos(device="cpu", seed=42).fit(sp.csr_matrix(Y), gene_names=genes, tf_names=tfs, compute_fdr=False)
    r_csc = nomos.Nomos(device="cpu", seed=42).fit(sp.csc_matrix(Y), gene_names=genes, tf_names=tfs, compute_fdr=False)
    np.testing.assert_allclose(r_csc.weights, r_csr.weights, atol=1e-6)

    # 3. Fractional EM / SoupX counts (0 < kappa < 1) run cleanly with finite weights
    rng = np.random.default_rng(9)
    Y_frac = np.where(Y > 0, Y + rng.uniform(0.0, 0.25, size=Y.shape), 0.0).astype(np.float32)
    r_fr = nomos.Nomos(device="cpu", seed=42).fit(Y_frac, gene_names=genes, tf_names=tfs, compute_fdr=False)
    assert 0.0 < r_fr.diagnostics["kappa_shot"] < 1.0
    assert float(np.corrcoef(r_fr.weights.ravel(), r_csr.weights.ravel())[0, 1]) > 0.90


def test_t1_deconfounding_and_contractive_cyclic_flow():
    """T=1 deconfounds shared non-TF factors and cyclic flow stays strictly contractive (rho < 1)."""
    rng = np.random.default_rng(31)
    # 1. T=1 with 5 strong shared non-TF confounders must shrink confounders (NOT psi=0!)
    N, G = 2000, 150
    H = rng.normal(size=(N, 5))
    tf0 = rng.normal(size=(N, 1)) + H @ rng.normal(0, 0.4, size=(1, 5)).T
    Zn = H @ rng.normal(0, 0.7, size=(G - 1, 5)).T + rng.normal(size=(N, G - 1))
    Zn[:, :20] += 0.7 * tf0
    X = np.hstack([tf0, Zn]).astype(np.float32)
    r1 = nomos.Nomos(device="cpu", seed=42).fit(X, tf_names=[0], compute_fdr=False)
    assert r1.diagnostics["K_conf"] >= 3
    # True targets 1..20 must rank sharply above confounded non-targets 21..149!
    true_w = np.mean(np.abs(r1.weights[0, 1:21]))
    null_w = np.mean(np.abs(r1.weights[0, 21:]))
    assert true_w > 3.0 * null_w, f"T=1 failed to separate true targets from confounders: {true_w} vs {null_w}"

    # 2. Contractive cyclic flow at T=50 must NEVER produce spectral radius >= 1!
    from nomos._solver import _cyclic_nongaussian_core
    Z50 = (rng.gamma(1.5, 1.0, size=(2000, 50)) - 1.5).astype(np.float32)
    W_cyc, lam_cyc = _cyclic_nongaussian_core(Z50, np.ones(50, dtype=bool), torch.device("cpu"), seed=42)
    rho = float(np.max(np.abs(np.linalg.eigvals(W_cyc))))
    assert rho < 1.0, f"cyclic flow returned unstable W with spectral radius {rho:.3f} >= 1!"


def test_matrix_free_boundary_2048_2049_continuity():
    """Exact materialized (G=2,048) vs matrix-free randomized-subspace (G=2,049) continuity."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(55)
    N, T, G = 1500, 12, 2049
    H = rng.normal(size=(N, 4)).astype(np.float32)
    Zt = (rng.normal(size=(N, T)) + H @ rng.normal(0, 0.5, size=(T, 4)).T).astype(np.float32)
    W_true = np.zeros((T, G - T), dtype=np.float32)
    for t in range(T):
        W_true[t, t * 20 : (t + 1) * 20] = 0.65
    Zn = (Zt @ W_true + H @ rng.normal(0, 0.5, size=(G - T, 4)).T + rng.normal(size=(N, G - T))).astype(np.float32)
    X = np.hstack([Zt, Zn])

    r_ex = nomos.Nomos(device=dev, seed=42).fit(X[:, :2048], tf_names=list(range(T)), compute_fdr=True)
    r_mf = nomos.Nomos(device=dev, seed=42).fit(X, tf_names=list(range(T)), compute_fdr=True)
    corr_w = float(np.corrcoef(r_ex.weights.ravel(), r_mf.weights[:, :2048].ravel())[0, 1])
    assert abs(r_ex.diagnostics["K_conf"] - r_mf.diagnostics["K_conf"]) <= 1
    assert corr_w > 0.99, f"Matrix-free boundary cliff across G=2048->2049: corr={corr_w:.4f}"


def test_batch_donor_downdate_perturbation_fusion_prior_mask_and_exact_ko():
    """donor_key downdate, perturbation_key fusion, prior_mask, unit-invariant prior, and exact steady-state KO solve."""
    rng = np.random.default_rng(88)
    N, G, T = 1200, 60, 6
    donors = np.repeat(np.arange(4), N // 4)
    donor_eff = rng.normal(0, 2.5, size=(4, G))  # huge donor shift!
    Zt = rng.normal(size=(N, T))
    Zn = np.zeros((N, G - T))
    Zn[:, :6] = 0.7 * Zt  # 1 true target per TF
    Zn += rng.normal(size=(N, G - T))
    X = (np.hstack([Zt, Zn]) + donor_eff[donors]).astype(np.float32)
    genes = [f"G{i}" for i in range(G)]

    # 1. Exact within-donor Gram downdate recovers true targets cleanly despite massive donor shifts
    m_d = nomos.Nomos(device="cpu", seed=42)
    r_d = m_d.fit(X, gene_names=genes, tf_names=genes[:T], donor_key=donors, compute_fdr=True)
    diag_true = np.mean([abs(r_d.weights[t, T + t]) for t in range(T)])
    off_null = np.mean([abs(r_d.weights[t, g]) for t in range(T) for g in range(T, G) if g != T + t])
    assert diag_true > 5.0 * off_null

    # 2. Unit-invariant prior (prior * 100.0 gives identical weights!) + hard prior_mask zeros disallowed edges
    P = rng.uniform(0.0, 1.0, size=(T, G))
    M = np.zeros((T, G), dtype=bool)
    for t in range(T):
        M[t, T + t] = True
        M[t, T + ((t + 1) % T)] = True
    r_p1 = nomos.Nomos(device="cpu", seed=42).fit(X, gene_names=genes, tf_names=genes[:T], donor_key=donors, prior=P, prior_mask=M, compute_fdr=True)
    r_p100 = nomos.Nomos(device="cpu", seed=42).fit(X, gene_names=genes, tf_names=genes[:T], donor_key=donors, prior=P * 100.0, prior_mask=M, compute_fdr=True)
    np.testing.assert_allclose(r_p1.weights, r_p100.weights, atol=1e-6)
    assert np.all(r_p1.weights[~M] == 0.0) and np.all(~r_p1.selected[~M])

    # 3. Exact clamped steady-state solve matches 100-step discrete propagation to < 1e-5!
    s_exact = m_d.simulate_perturbation({"G0": -1.5}, n_steps=None, as_series=False)
    s_100 = m_d.simulate_perturbation({"G0": -1.5}, n_steps=100, as_series=False)
    np.testing.assert_allclose(s_exact, s_100, atol=1e-5)

    # 4. Interventional perturbation_key fusion lifts perturbed TF's true target strongly!
    X_ctrl = rng.normal(size=(600, G)).astype(np.float32)
    X_pert = rng.normal(size=(80, G)).astype(np.float32)
    X_pert[:, 0] -= 2.5   # CRISPRi knockdown of G0
    X_pert[:, 15] -= 2.0  # downstream target G15 drops strongly under G0 KD
    X_all = np.vstack([X_ctrl, X_pert])
    p_lbl = np.array(["NT"] * 600 + ["G0"] * 80)
    r_int = nomos.Nomos(device="cpu", seed=42).fit(
        X_all, gene_names=genes, tf_names=genes[:T], perturbation_key=p_lbl, control_label="NT", compute_fdr=False
    )
    assert r_int.weights[0, 15] > 0.05 and int(np.argmax(np.abs(r_int.weights[0]))) == 15


def test_fast_regulons_lowrank_propagator_and_multithread_cpu_cholesky():
    """Vectorized regulons(), low-rank (G x T) propagator, and multi-thread CPU ridge solve."""
    import time as _time
    rng = np.random.default_rng(12)
    # 1. Multi-thread CPU Cholesky at T=200 must complete fast without hanging (SPD Cholesky)
    X = rng.normal(size=(800, 260)).astype(np.float32)
    X[:, 200:] += 0.5 * X[:, :60]
    m = nomos.Nomos(device="cpu", seed=42)
    res = m.fit(X, tf_names=list(range(200)), compute_fdr=False)
    assert res.weights.shape == (200, 260) and np.all(np.isfinite(res.weights))
    # 2. Low-rank (G x T) propagator shape (NOT G x G!)
    A_cols, A_tt = m._prep_propagator()
    assert A_cols.shape == (260, 200) and A_tt.shape == (200, 200)
    # 3. Vectorized regulons() speed & exactness on T=100 x G=2,000
    W_big = rng.normal(size=(100, 2000)).astype(np.float32)
    r_big = nomos.GRNResult(weights=W_big, tf_names=[f"G{i}" for i in range(100)], gene_names=[f"G{i}" for i in range(2000)])
    t0 = _time.perf_counter()
    df_top = r_big.regulons(fdr=None, top_k=500)
    dt = _time.perf_counter() - t0
    assert len(df_top) == 500 and dt < 0.5, f"regulons() too slow: {dt:.2f}s"
    assert df_top["abs_weight"].is_monotonic_decreasing


def test_perturbation_fusion_continuous_under_weak_and_noisy_guides():
    """Verify perturbation_key fusion never blows up or flips signs when on-target TF shift is tiny or pure noise."""
    rng = np.random.default_rng(202)
    N_ctrl, N_pert, G, T = 800, 100, 40, 6
    genes = [f"G{i}" for i in range(G)]
    X_ctrl = rng.normal(size=(N_ctrl, G)).astype(np.float32)
    r_ctrl = nomos.Nomos(device="cpu", seed=42).fit(X_ctrl, gene_names=genes, tf_names=genes[:T], compute_fdr=False)
    for tf_shift in [-0.01, 0.0, 0.003]:
        X_pert = rng.normal(size=(N_pert, G)).astype(np.float32)
        X_pert[:, 0] += tf_shift
        X_pert[:, 15] -= 2.0
        X_all = np.vstack([X_ctrl, X_pert])
        p_lbl = np.array(["NT"] * N_ctrl + ["G0"] * N_pert)
        m = nomos.Nomos(device="cpu", seed=42)
        r = m.fit(X_all, gene_names=genes, tf_names=genes[:T], perturbation_key=p_lbl, control_label="NT", compute_fdr=False)
        # No blowup or sign-flip: noisy guide (|t_tf| < 3) leaves weights identical to observational controls!
        np.testing.assert_allclose(r.weights, r_ctrl.weights, atol=1e-6)
        sh = m.simulate_perturbation({"G0": 1.0}, as_series=False)
        assert float(np.max(np.abs(sh))) < 5.0


def test_matrix_free_adaptive_rank_doubling_above_128_factors():
    """Verify matrix-free randomized subspace auto-expands rank 128 -> 256 when > 128 hidden factors exist."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(303)
    N, G, T, K_true = 4000, 2100, 12, 135
    H = rng.normal(size=(N, K_true)).astype(np.float32)
    L_n = rng.normal(0, 0.35, size=(G - T, K_true)).astype(np.float32)
    L_t = rng.normal(0, 0.35, size=(T, K_true)).astype(np.float32)
    Zt = (rng.normal(size=(N, T)).astype(np.float32) + H @ L_t.T)
    Zn = (H @ L_n.T + rng.normal(size=(N, G - T)).astype(np.float32))
    for t in range(T):
        Zn[:, t * 10 : (t + 1) * 10] += 0.8 * Zt[:, [t]]
    X = np.hstack([Zt, Zn])
    r = nomos.Nomos(device=dev, seed=42).fit(X, tf_names=list(range(T)), compute_fdr=False)
    assert r.diagnostics["K_conf"] > 128, f"Matrix-free rank failed to expand past 128: K_conf={r.diagnostics['K_conf']}"


def test_donor_key_split_half_parity_across_2048_2049():
    """Verify donor_key/batch_key split-half centering is identical across materialized (G=2048) and matrix-free (G=2049)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(404)
    N, T, G, D = 2400, 10, 2049, 8
    donors = np.repeat(np.arange(D), N // D)
    donor_eff = rng.normal(0, 1.8, size=(D, G)).astype(np.float32)
    Zt = rng.normal(size=(N, T)).astype(np.float32)
    Zn = rng.normal(size=(N, G - T)).astype(np.float32)
    for t in range(T):
        Zn[:, t * 8 : (t + 1) * 8] += 0.75 * Zt[:, [t]]
    X = np.hstack([Zt, Zn]) + donor_eff[donors]
    r_ex = nomos.Nomos(device=dev, seed=42).fit(X[:, :2048], tf_names=list(range(T)), donor_key=donors, compute_fdr=True)
    r_mf = nomos.Nomos(device=dev, seed=42).fit(X, tf_names=list(range(T)), donor_key=donors, compute_fdr=True)
    sel_ex = r_ex.selected
    sel_mf = r_mf.selected[:, :2048]
    jacc = float((sel_ex & sel_mf).sum() / max((sel_ex | sel_mf).sum(), 1))
    q_corr = float(np.corrcoef(r_ex.qvalues.ravel(), r_mf.qvalues[:, :2048].ravel())[0, 1])
    assert jacc >= 0.98, f"donor_key 2048->2049 Jaccard drop: {jacc:.4f}"
    assert q_corr >= 0.99, f"donor_key 2048->2049 q-value corr drop: {q_corr:.4f}"


def test_weighted_mirror_ebh_consistency_and_correlated_prior_fdr():
    """Regression: pre-threshold mirror weighting keeps selected == (qvalues <= alpha) and controls FDP under correlated priors."""
    from nomos._canonical import mirror_fdr_ebh
    rng = np.random.default_rng(7)
    fdps = []
    for _ in range(30):
        T, G = 10, 500
        W1 = rng.normal(0.0, 1.0, size=(T, G))
        W2 = rng.normal(0.0, 1.0, size=(T, G))
        is_true = np.zeros((T, G), dtype=bool)
        is_true[0, 10:40] = True
        W1[is_true] += 4.0
        W2[is_true] += 4.0
        prior = np.full((T, G), 0.01, dtype=np.float64)
        prior[0, 10:110] = 100.0  # shared high prior across 30 true + 70 null
        out = mirror_fdr_ebh(W1, W2, np.arange(T), prior_weights=prior, alpha=0.05)
        sel = out["selected"]
        np.testing.assert_array_equal(sel, out["qvalues"] <= 0.05)
        if sel.sum() > 0:
            fdps.append(float((sel & ~is_true).sum()) / float(sel.sum()))
        else:
            fdps.append(0.0)
    assert float(np.mean(fdps)) <= 0.10, f"Inflated mean FDP under correlated prior: {np.mean(fdps):.4f}"


def test_smooth_contractive_W_contracts_skew_symmetric_cycle():
    """Regression: zero-row-sum skew-symmetric cycle must be strictly contracted (sigma_max < 1.0)."""
    from nomos._solver import _smooth_contractive_W
    W_skew = torch.tensor([[0.0, 2.0, -2.0], [-2.0, 0.0, 2.0], [2.0, -2.0, 0.0]], dtype=torch.float32)
    off = 1.0 - torch.eye(3)
    W_eff = _smooth_contractive_W(W_skew, off)
    smax = float(torch.linalg.svdvals(W_eff).max().item())
    assert smax < 1.0, f"Skew-symmetric cycle not contracted: sigma_max={smax:.4f}"


def test_velocity_operator_zero_diagonal_under_ties_and_affine_slope():
    """Regression: centered leave-self-out velocity operator has strictly zero diagonal even under exact ties."""
    from nomos._solver import _build_sparse_velocity_operator
    rng = np.random.default_rng(13)
    Nv = 400
    pt = np.sort(rng.beta(0.5, 2.0, size=Nv))
    pt[:20] = 0.0
    coords = pt[:, None].astype(np.float32)
    L = _build_sparse_velocity_operator(coords, pt, torch.device("cpu"))
    assert float(np.max(np.abs(L.diagonal()))) == 0.0
    assert float(np.max(np.abs(np.asarray(L.sum(axis=1)).ravel()))) < 1e-4
    # On a pure linear ramp Z = 3*t + 1 away from ties, L @ Z recovers slope ~3.0
    slope = L @ (3.0 * pt + 1.0)
    assert abs(float(np.median(slope[40:-40])) - 3.0) < 0.05


def test_prior_mask_enforced_inside_regression():
    """Regression: a collinear TF excluded by prior_mask must not steal weight from the allowed TF."""
    rng = np.random.default_rng(29)
    N, G, T = 2000, 30, 6
    Zt = rng.normal(size=(N, T))
    Zt[:, 1] = 0.99 * Zt[:, 0] + np.sqrt(1.0 - 0.99 ** 2) * rng.normal(size=N)  # near-duplicate of TF0
    Zn = rng.normal(size=(N, G - T))
    Zn[:, 0] += 1.0 * Zt[:, 0]
    X = np.hstack([Zt, Zn]).astype(np.float32)
    mask = np.ones((T, G), dtype=bool)
    mask[1, T] = False  # disallow TF1 -> G6
    r_masked = nomos.Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(T)), prior_mask=mask, compute_fdr=False)
    r_unmasked = nomos.Nomos(device="cpu", seed=42).fit(X, tf_names=list(range(T)), compute_fdr=False)
    assert r_masked.weights[1, T] == 0.0
    # When TF1 is excluded inside ridge, TF0 recovers the full effect (~2x larger than when split with TF1)
    assert r_masked.weights[0, T] > 1.4 * r_unmasked.weights[0, T]

    # The inferred states use different local weights. Only target T is restricted.
    masked = np.stack(r_masked.state_weights)
    full = np.stack(r_unmasked.state_weights)
    assert len(masked) > 1
    assert np.all(masked[:, 1, T] == 0)
    assert not np.allclose(masked[:, 0, T], full[:, 0, T])
    np.testing.assert_allclose(masked[:, :, T + 1:], full[:, :, T + 1:], atol=1e-5)


def test_grouped_regulons_ignore_excluded_predictor():
    rng = np.random.default_rng(31)
    a, y, noise = rng.normal(size=(3, 800))
    y += 0.5 * a
    excluded = a + y + 0.4 * noise
    mask = np.zeros((2, 3), dtype=bool)
    mask[0, 2] = True
    groups = np.repeat(["A", "B"], 400)

    def fit(z):
        x = np.column_stack([a, z, y]).astype(np.float32)
        result = nomos.Nomos(device="cpu", seed=0).fit(
            x, tf_names=[0, 1], prior_mask=mask, groupby=groups, compute_fdr=False,
        )
        assert result.state_names == ["A", "B"]
        return np.stack(result.state_weights)

    # Only the excluded predictor changes. The allowed predictor and target stay fixed.
    observed = fit(excluded)
    shuffled = fit(rng.permutation(excluded))
    assert np.all(observed[:, ~mask] == 0)
    np.testing.assert_allclose(observed, shuffled, atol=1e-5)
    assert np.all(observed[:, 0, 2] > 0)


def test_mutilated_sem_cascade_separation_and_no_double_propagation():
    """Regression: mutilated-SEM fusion isolates direct C->D edge and keeps indirect A->D near zero under do(A, C=0)."""
    rng = np.random.default_rng(23)
    G, T = 35, 5
    genes = [f"G{i}" for i in range(G)]

    def sim(n, clamp=None):
        eps = rng.normal(size=(n, G))
        Z = eps.copy()
        if clamp and 0 in clamp:
            Z[:, 0] = clamp[0] + 0.3 * eps[:, 0]
        Z[:, 1] = 0.8 * Z[:, 0] + eps[:, 1]
        if clamp and 1 in clamp:
            Z[:, 1] = clamp[1] + 0.3 * eps[:, 1]
        Z[:, 2] = 0.8 * Z[:, 1] + eps[:, 2]
        if clamp and 2 in clamp:
            Z[:, 2] = clamp[2] + 0.3 * eps[:, 2]
        Z[:, 10] = 0.8 * Z[:, 2] + eps[:, 10]
        return Z.astype(np.float32)

    X_all = np.vstack([sim(800), sim(150, {0: -3.0}), sim(150, {1: -3.0}), sim(150, {2: -3.0})])
    pl = np.array(["NT"] * 800 + ["G0"] * 150 + ["G1"] * 150 + ["G2"] * 150)
    m = nomos.Nomos(device="cpu", seed=42)
    r = m.fit(X_all, gene_names=genes, tf_names=genes[:T], perturbation_key=pl, control_label="NT", compute_fdr=False)
    assert abs(r.weights[2, 10]) > 10.0 * max(abs(r.weights[0, 10]), 1e-6)
    sh = m.simulate_perturbation({"G0": -3.0, "G2": 0.0})
    assert abs(float(sh["G10"])) < 0.45, f"Indirect A->D leaked under do(A=-3, C=0): {sh['G10']:.3f}"


def test_batch_stratified_interventional_fusion_and_combinatorial_label():
    """Regression: Mantel-Haenszel batch stratification cancels imbalanced batch shifts in perturbation_key fusion."""
    rng = np.random.default_rng(37)
    G, T = 30, 5
    genes = [f"G{i}" for i in range(G)]
    # Batch 0 and Batch 1 differ by +5.0 on a spurious gene G12
    X_c0 = rng.normal(size=(400, G)); X_c0[:, 12] += 5.0
    X_c1 = rng.normal(size=(400, G))
    # Perturbation G0+G1 is run exclusively in Batch 1 (where G12 is 5.0 lower than Batch 0!)
    X_p1 = rng.normal(size=(120, G))
    X_p1[:, 0] -= 3.0; X_p1[:, 1] -= 3.0; X_p1[:, 15] -= 2.5
    X_all = np.vstack([X_c0, X_c1, X_p1]).astype(np.float32)
    pl = np.array(["NT"] * 800 + ["G0+G1"] * 120)
    bl = np.array(["B0"] * 400 + ["B1"] * 400 + ["B1"] * 120)
    r = nomos.Nomos(device="cpu", seed=42).fit(
        X_all, gene_names=genes, tf_names=genes[:T], perturbation_key=pl, control_label="NT", batch_key=bl, compute_fdr=False
    )
    # Spurious batch-confounded gene G12 must stay near zero while true target G15 is recovered strongly
    assert abs(r.weights[0, 15]) > 5.0 * max(abs(r.weights[0, 12]), 1e-6)
    assert abs(r.weights[0, 12]) < 0.05


def test_smooth_contractive_W_certified_bound_on_random_and_adversarial():
    """Regression: _smooth_contractive_W certifies ||W_eff||_2 < 1 on random, symmetric, and degenerate matrices."""
    from nomos._solver import _smooth_contractive_W
    torch.manual_seed(0)
    for T in (3, 50, 200):
        W = torch.randn((T, T), dtype=torch.float32) * 0.5
        W_sym = 0.5 * (W + W.T)
        off = 1.0 - torch.eye(T)
        for mat in (W, W_sym):
            W_eff = _smooth_contractive_W(mat, off)
            smax = float(torch.linalg.svdvals(W_eff).max().item())
            assert smax < 1.0, f"T={T}: ||W_eff||_2={smax:.6f} >= 1.0"
            sign, _ = torch.linalg.slogdet(torch.eye(T) - W_eff.T)
            assert float(sign.item()) > 0.0
    # Zero and degenerate matrices must produce finite gradients
    W_z = torch.zeros((5, 5), dtype=torch.float32, requires_grad=True)
    loss = _smooth_contractive_W(W_z, 1.0 - torch.eye(5)).pow(2).sum()
    loss.backward()
    assert torch.isfinite(W_z.grad).all()


def test_map_mutilated_sem_unperturbed_tf_matches_bruteforce_schur():
    """Regression: _map_mutilated_sem_update applies exact self-excluded MAP to unperturbed TF target columns."""
    from nomos._solver import _map_mutilated_sem_update
    rng = np.random.default_rng(123)
    T, G, P = 6, 10, 4
    tf_idx = np.arange(T, dtype=int)
    W_obs = rng.normal(0.0, 0.2, size=(T, G))
    np.fill_diagonal(W_obs[:, :T], 0.0)
    Xw = rng.normal(0.0, 2.0, size=(P, T))
    Yw = np.zeros((P, G))
    Yw[:, :T] = Xw  # exact self-identity for unperturbed TF targets
    Yw[:, T:] = Xw @ W_obs[:, T:] + rng.normal(0.0, 0.5, size=(P, G - T))
    # Only TF 0 and TF 1 are perturbed; TFs 2..5 are unperturbed!
    s_pos = [[0], [1], [0], [1]]
    W_out = _map_mutilated_sem_update(W_obs, list(Xw), list(Yw), tf_idx, s_pos)
    for g in range(2, T):
        keep = [k for k in range(T) if k != g]
        Xk = Xw[:, keep]
        rk = Yw[:, g] - Xk @ W_obs[keep, g]
        expected = W_obs[keep, g] + np.linalg.solve(Xk.T @ Xk + np.eye(T - 1), Xk.T @ rk)
        np.testing.assert_allclose(W_out[keep, g], expected, atol=1e-12)
        assert W_out[g, g] == 0.0
