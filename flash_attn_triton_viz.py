"""
Triton FlashAttention (forward) + learning visualizations.

Runs in two modes automatically:
  * NVIDIA GPU found  -> real Triton kernel on CUDA (+ timing and memory numbers)
  * No GPU            -> Triton INTERPRETER mode (TRITON_INTERPRET=1): the same
                         kernel code is executed on CPU with numpy. Slow, but
                         perfect for learning and for checking correctness.

Usage:
    python flash_attn_triton_viz.py                 # structured data (clear diagonal pattern)
    python flash_attn_triton_viz.py --data random   # pure random Q/K/V
    python flash_attn_triton_viz.py --seq 256
"""
import os
import argparse
import torch

USE_GPU = torch.cuda.is_available()
if not USE_GPU:
    os.environ["TRITON_INTERPRET"] = "1"

import triton
import triton.language as tl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

DEVICE = "cuda"


# =====================================================================
# 1. TRITON KERNEL  (one "program" = one block of BLOCK_M query rows
#                    for one (batch, head) pair)
# =====================================================================
@triton.jit
def _flash_attn_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, N_CTX,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0)       # which block of query rows
    pid_head = tl.program_id(1)    # which head
    pid_batch = tl.program_id(2)   # which batch item

    Q_ptr = Q_ptr + pid_batch * stride_qz + pid_head * stride_qh
    K_ptr = K_ptr + pid_batch * stride_kz + pid_head * stride_kh
    V_ptr = V_ptr + pid_batch * stride_vz + pid_head * stride_vh
    O_ptr = O_ptr + pid_batch * stride_oz + pid_head * stride_oh

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(Q_ptr + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)  # running row max
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)                # running row sum of exp
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)      # running (unnormalized) output

    scale = 1.0 / (HEAD_DIM ** 0.5)

    for start_n in range(0, N_CTX, BLOCK_N):
        k = tl.load(K_ptr + (start_n + offs_n)[:, None] * stride_kn + offs_d[None, :] * stride_kk)
        v = tl.load(V_ptr + (start_n + offs_n)[:, None] * stride_vn + offs_d[None, :] * stride_vk)

        qk = tl.dot(q, tl.trans(k)) * scale          # [BLOCK_M, BLOCK_N] scores for this tile only

        m_ij = tl.max(qk, axis=1)
        m_next = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_next)                 # rescale factor for old stats
        p = tl.exp(qk - m_next[:, None])             # tile's (unnormalized) probabilities

        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(tl.float16), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_next

    acc = acc / l_i[:, None]
    tl.store(O_ptr + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok, acc.to(tl.float16))


def flash_attention_triton(q, k, v, block_m=64, block_n=64):
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    Z, H, N_CTX, HEAD_DIM = q.shape
    assert N_CTX % block_m == 0 and N_CTX % block_n == 0, "this basic kernel has no boundary masks"
    o = torch.empty_like(q)
    grid = (triton.cdiv(N_CTX, block_m), H, Z)
    _flash_attn_fwd_kernel[grid](
        q, k, v, o,
        *q.stride(), *k.stride(), *v.stride(), *o.stride(),
        Z, H, N_CTX,
        BLOCK_M=block_m, BLOCK_N=block_n, HEAD_DIM=HEAD_DIM,
    )
    return o


# =====================================================================
# 2. REFERENCES / EMULATION (plain PyTorch, float32)
# =====================================================================
def reference_attention(q, k, v):
    """Standard attention in fp32. Materializes the full NxN matrix."""
    d = q.shape[-1]
    scores = (q.float() @ k.float().transpose(-2, -1)) / d ** 0.5
    probs = torch.softmax(scores, dim=-1)
    return probs @ v.float(), probs


def emulate_online_softmax(q2d, k2d, v2d, block_m, block_n, pid_m):
    """
    Re-runs exactly what ONE Triton program does (one query block, one head),
    but records m_i, l_i and the partial output after every K/V tile.
    q2d, k2d, v2d: [N, D] float32.
    """
    d = q2d.shape[-1]
    n = k2d.shape[0]
    scale = 1.0 / d ** 0.5
    q_blk = q2d[pid_m * block_m:(pid_m + 1) * block_m]
    m = torch.full((block_m,), float("-inf"))
    l = torch.zeros(block_m)
    acc = torch.zeros(block_m, d)
    hist = {"m": [], "l": [], "partial_out": []}
    for s in range(0, n, block_n):
        k_blk, v_blk = k2d[s:s + block_n], v2d[s:s + block_n]
        qk = q_blk @ k_blk.T * scale
        m_next = torch.maximum(m, qk.max(dim=1).values)
        alpha = torch.exp(m - m_next)
        p = torch.exp(qk - m_next[:, None])
        acc = acc * alpha[:, None] + p @ v_blk
        l = l * alpha + p.sum(dim=1)
        m = m_next
        hist["m"].append(m.clone())
        hist["l"].append(l.clone())
        hist["partial_out"].append(acc / l[:, None])
    return hist, acc / l[:, None]


# =====================================================================
# 3. METRICS
# =====================================================================
def compute_metrics(out, ref):
    out, ref = out.float().cpu(), ref.float().cpu()
    diff = (out - ref).abs()
    cos = torch.nn.functional.cosine_similarity(out.reshape(-1, out.shape[-1]),
                                                ref.reshape(-1, ref.shape[-1]), dim=-1)
    return {
        "max_abs_err": diff.max().item(),
        "mean_abs_err": diff.mean().item(),
        "mean_rel_err": (diff / (ref.abs() + 1e-3)).mean().item(),
        "min_cosine_sim": cos.min().item(),
        "allclose(1e-2)": torch.allclose(out, ref, atol=1e-2, rtol=1e-2),
    }, diff


# =====================================================================
# 4. PLOTS
# =====================================================================
def plot_results(probs, ref_out, tri_out, diff, block_m, block_n, tag):
    """Figure 1: what attention looks like and how Triton output compares."""
    n = probs.shape[0]
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(f"Triton FlashAttention vs PyTorch reference  ({tag}, batch 0 / head 0)", fontsize=14)

    a = ax[0, 0]
    im = a.imshow(probs.cpu(), cmap="viridis", aspect="auto")
    a.set_title("Attention probabilities (softmax(QK^T))\nNEVER stored by Triton, only recomputed per tile")
    a.set_xlabel("key position (K tiles of BLOCK_N)")
    a.set_ylabel("query position (Q blocks of BLOCK_M)")
    for x in range(0, n, block_n):
        a.axvline(x - 0.5, color="white", lw=0.4, alpha=0.5)
    for y in range(0, n, block_m):
        a.axhline(y - 0.5, color="white", lw=0.4, alpha=0.5)
    a.add_patch(Rectangle((-0.5, -0.5), n, block_m, fill=False, ec="red", lw=2))
    a.text(n * 0.02, block_m * 0.5, "one Triton program\n(pid_m=0) sweeps this row-band", color="red", va="center", fontsize=8)
    fig.colorbar(im, ax=a, fraction=0.046)

    vmin, vmax = ref_out.min().item(), ref_out.max().item()
    for a, data, title in [(ax[0, 1], ref_out, "PyTorch reference output"),
                           (ax[0, 2], tri_out, "Triton output")]:
        im = a.imshow(data.float().cpu(), cmap="coolwarm", aspect="auto", vmin=vmin, vmax=vmax)
        a.set_title(title + "\n[sequence position x head_dim]")
        a.set_xlabel("head_dim")
        a.set_ylabel("sequence position")
        fig.colorbar(im, ax=a, fraction=0.046)

    a = ax[1, 0]
    im = a.imshow(diff.cpu(), cmap="magma", aspect="auto")
    a.set_title("|Triton - reference|  (should be ~1e-3, fp16 noise)")
    a.set_xlabel("head_dim")
    a.set_ylabel("sequence position")
    fig.colorbar(im, ax=a, fraction=0.046)

    a = ax[1, 1]
    a.hist(diff.flatten().cpu().numpy(), bins=60, color="tab:purple")
    a.set_yscale("log")
    a.set_title("Error histogram (all elements)")
    a.set_xlabel("absolute error")
    a.set_ylabel("count (log)")

    a = ax[1, 2]
    a.plot(diff.max(dim=1).values.cpu().numpy(), lw=1)
    a.set_title("Max error per sequence position")
    a.set_xlabel("sequence position")
    a.set_ylabel("max abs error")
    for x in range(0, n, block_m):
        a.axvline(x, color="gray", lw=0.4, ls="--")

    plt.tight_layout()
    plt.savefig("fig1_results.png", dpi=130)


def plot_online_softmax(hist, final_blk, ref_blk, row, block_m, block_n, n):
    """Figure 2: step-by-step view of the online softmax for ONE query row."""
    n_tiles = len(hist["m"])
    tiles = list(range(1, n_tiles + 1))
    m = [h[row].item() for h in hist["m"]]
    l = [h[row].item() for h in hist["l"]]
    err = [(p[row] - ref_blk[row]).abs().max().item() for p in hist["partial_out"]]

    fig, ax = plt.subplots(1, 4, figsize=(18, 4.5))
    fig.suptitle(f"Online softmax inside ONE Triton program (query row {row} of block 0). "
                 f"Each x-step = one K/V tile of {block_n} keys", fontsize=12)

    ax[0].step(tiles, m, where="post", marker="o")
    ax[0].set_title("m_i : running row max\n(only ever goes UP)")
    ax[0].set_xlabel("K/V tile processed")

    ax[1].plot(tiles, l, marker="o", color="tab:orange")
    ax[1].set_title("l_i : running softmax denominator\n(rescaled by alpha when m_i changes)")
    ax[1].set_xlabel("K/V tile processed")

    ax[2].semilogy(tiles, [max(e, 1e-9) for e in err], marker="o", color="tab:red")
    ax[2].set_title("max |partial output - final output|\n(after each tile; ends at ~0)")
    ax[2].set_xlabel("K/V tile processed")

    w = 0.4
    d = ref_blk.shape[-1]
    idx = torch.arange(d).numpy()
    ax[3].bar(idx - w / 2, ref_blk[row].numpy(), w, label="reference")
    ax[3].bar(idx + w / 2, final_blk[row].numpy(), w, label="online emulation")
    ax[3].set_title("Final output vector of this row\n(emulation == reference)")
    ax[3].set_xlabel("head_dim")
    ax[3].legend()

    plt.tight_layout()
    plt.savefig("fig2_online_softmax.png", dpi=130)


def plot_memory_scaling(batch=2, heads=8, d=64, block_m=64):
    """Figure 3: why FlashAttention exists. Analytic memory, works on CPU too."""
    ns = [2 ** i for i in range(8, 16)]                       # 256 .. 32768
    naive = [batch * heads * n * n * 2 / 2**20 for n in ns]   # NxN fp16 scores, MB
    # Flash only needs per-row stats m_i, l_i (fp32) kept in registers/SRAM;
    # even if written to HBM it is O(N): 2 * 4 bytes per row.
    flash = [batch * heads * n * 2 * 4 / 2**20 for n in ns]
    fig, a = plt.subplots(figsize=(7, 4.5))
    a.loglog(ns, naive, marker="o", label="naive: full NxN score matrix  O(N^2)")
    a.loglog(ns, flash, marker="s", label="flash: running m_i, l_i only  O(N)")
    a.set_xlabel("sequence length N")
    a.set_ylabel("extra memory for attention scores (MB)")
    a.set_title(f"Intermediate memory (batch={batch}, heads={heads}, fp16)")
    a.grid(True, which="both", alpha=0.3)
    a.legend()
    plt.tight_layout()
    plt.savefig("fig3_memory_scaling.png", dpi=130)


# =====================================================================
# 5. MAIN
# =====================================================================
def make_data(batch, heads, n, d, mode):
    g = torch.Generator().manual_seed(0)
    base = torch.randn(batch, heads, n, d, generator=g)
    v = torch.randn(batch, heads, n, d, generator=g)
    if mode == "random":
        q = torch.randn(batch, heads, n, d, generator=g)
        k = torch.randn(batch, heads, n, d, generator=g)
    else:  # "structured": each key resembles the query at the same position -> diagonal band
        q = 0.5 * base
        k = base + 0.5 * torch.randn(batch, heads, n, d, generator=g)
        # smooth along the sequence so neighbours are similar too (wider band)
        kernel = torch.ones(1, 1, 5) / 5
        def smooth(x):
            b, h, n_, d_ = x.shape
            y = x.permute(0, 1, 3, 2).reshape(-1, 1, n_)
            y = torch.nn.functional.conv1d(y, kernel, padding=2)
            return y.reshape(b, h, d_, n_).permute(0, 1, 3, 2) * 2.0
        q, k = smooth(q), smooth(k)
    return [t.to(torch.float16).to(DEVICE) for t in (q, k, v)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", type=int, default=1024 if USE_GPU else 128)
    parser.add_argument("--data", choices=["structured", "random"], default="structured")
    parser.add_argument("--dim", type=int, default=64)
    args = parser.parse_args()

    BATCH, HEADS = (2, 8) if USE_GPU else (1, 2)
    N, D = args.seq, args.dim
    BLOCK_M = BLOCK_N = 64 if USE_GPU else 32     # smaller tiles on CPU -> more tiles to look at
    mode_name = "CUDA GPU" if USE_GPU else "CPU (TRITON_INTERPRET=1)"
    print(f"Mode: {mode_name}")
    print(f"Shape: batch={BATCH}, heads={HEADS}, seq={N}, head_dim={D}, "
          f"BLOCK_M={BLOCK_M}, BLOCK_N={BLOCK_N}")
    print(f"Grid (programs launched) = ({N // BLOCK_M} q-blocks, {HEADS} heads, {BATCH} batch) "
          f"= {N // BLOCK_M * HEADS * BATCH} programs\n")

    q, k, v = make_data(BATCH, HEADS, N, D, args.data)

    print("Running Triton kernel...")
    tri = flash_attention_triton(q, k, v, BLOCK_M, BLOCK_N)
    ref, probs = reference_attention(q.cpu(), k.cpu(), v.cpu())

    metrics, diff = compute_metrics(tri, ref)
    print("\n=============== METRICS (Triton fp16 vs PyTorch fp32) ===============")
    for key, val in metrics.items():
        print(f"{key:>16}: {val:.3e}" if isinstance(val, float) else f"{key:>16}: {val}")
    print("=====================================================================")
    print("PASS" if metrics["allclose(1e-2)"] else "FAIL")

    # ---- Figure 1
    tri0, ref0, diff0, probs0 = tri[0, 0].float().cpu(), ref[0, 0], diff[0, 0], probs[0, 0]
    plot_results(probs0, ref0, tri0, diff0, BLOCK_M, BLOCK_N, mode_name)

    # ---- Figure 2: online softmax walk-through (query block 0, one row)
    hist, final_blk = emulate_online_softmax(
        q[0, 0].float().cpu(), k[0, 0].float().cpu(), v[0, 0].float().cpu(), BLOCK_M, BLOCK_N, pid_m=0)
    ref_blk = ref0[:BLOCK_M]
    print(f"\nEmulation vs reference (block 0): max err = {(final_blk - ref_blk).abs().max().item():.2e}")
    plot_online_softmax(hist, final_blk, ref_blk, row=5, block_m=BLOCK_M, block_n=BLOCK_N, n=N)

    # ---- Figure 3
    plot_memory_scaling(BATCH, HEADS, D, BLOCK_M)

    # ---- GPU only: speed + peak memory
    if USE_GPU:
        def naive():
            s = (q @ k.transpose(-2, -1)) / D ** 0.5
            return torch.softmax(s, dim=-1) @ v
        for name, fn in [("PyTorch naive", naive), ("Triton flash", lambda: flash_attention_triton(q, k, v))]:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            ms = triton.testing.do_bench(fn)
            print(f"{name:>14}: {ms:7.3f} ms | peak mem {torch.cuda.max_memory_allocated() / 2**20:8.1f} MB")
    else:
        print("\n(CPU interpreter mode: timing is meaningless, so it is skipped.)")

    print("\nSaved: fig1_results.png, fig2_online_softmax.png, fig3_memory_scaling.png")
    plt.show()


if __name__ == "__main__":
    main()