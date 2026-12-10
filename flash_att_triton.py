import torch
import triton
import triton.language as tl

@triton.jit
def _flash_attn_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, N_CTX,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr
):
    # 1. Identify which Batch (Z), Head (H), and Query Block (M) this program is processing
    pid_m = tl.program_id(0)
    pid_head = tl.program_id(1)
    pid_batch = tl.program_id(2)

    # 2. Compute base pointers for Q, K, V for this specific batch and head
    Q_ptr = Q_ptr + pid_batch * stride_qz + pid_head * stride_qh
    K_ptr = K_ptr + pid_batch * stride_kz + pid_head * stride_kh
    V_ptr = V_ptr + pid_batch * stride_vz + pid_head * stride_vh
    O_ptr = O_ptr + pid_batch * stride_oz + pid_head * stride_oh

    # 3. Initialize row offsets for the block matrices
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    # Load Q block into fast SRAM
    q_ptrs = Q_ptr + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    q = tl.load(q_ptrs)

    # 4. Initialize running online-softmax variables to maintain numerical stability
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # 5. LOOP over all Key and Value blocks horizontally (along sequence length)
    for start_n in range(0, N_CTX, BLOCK_N):
        # Load blocks of K and V
        k_ptrs = K_ptr + (start_n + offs_n)[:, None] * stride_kn + offs_d[None, :] * stride_kk
        v_ptrs = V_ptr + (start_n + offs_n)[:, None] * stride_vn + offs_d[None, :] * stride_vk
        k = tl.load(k_ptrs)
        v = tl.load(v_ptrs)

        # Compute QK^T matrix multiplication inside SRAM
        qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        qk += tl.dot(q, tl.trans(k))
        qk *= 0.125  # Scale factor (e.g., 1 / sqrt(HEAD_DIM))

        # Online Softmax updates: keep track of max value (m_ij) and sum (l_ij)
        m_ij = tl.max(qk, axis=1)
        m_next = tl.maximum(m_i, m_ij)
        
        alpha = tl.math.exp(m_i - m_next)
        p = tl.math.exp(qk - m_next[:, None])
        
        acc = acc * alpha[:, None]
        
        # Compute Attention * V matrix multiplication
        acc += tl.dot(p.to(tl.float16), v)

        # Update tracking variables for the next loop iteration
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_next

    # 6. Normalize the final accumulated output matrix and write back to VRAM
    acc = acc / l_i[:, None]
    out_ptrs = O_ptr + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
    tl.store(out_ptrs, acc.to(tl.float16))
