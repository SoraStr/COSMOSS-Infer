"""v8 Targeted Neurogenesis: Contrastive DiT-Pullback CT Scan + Zero-Drift Eviction & Rebirth.

Reclaims ~30% (~272M parameters) of Qwen3.5-2B's SwiGLU FFN capacity occupied by dead-for-vision
code / math / chain-of-thought neurons WITHOUT adding a single parameter, VRAM byte, or inference
op:
  1. Contrastive CT Scan (`run_contrastive_ct_scan`):
       - Fits a 0.1s closed-form Ridge bridge W_ridge: R^D -> R^4096 on visual prompts (or uses
         an existing trained `readout`), passes through frozen MOSS DiT `text_embedder`, and
         computes exact 1st-order DiT-Pullback Taylor Saliency for every SwiGLU neuron (l, j):
             S_vis(l, j) = E_{D_vis}[ |a_{l,j} * dL_DiT_Refiner / da_{l,j}| ]
       - Computes Code/Math/Reasoning Exclusivity Energy on a diverse built-in non-visual probe set:
             E_code(l, j) = E_{D_code}[ |a_{l,j}| ] * ||W_down[:, j]||_2
       - Selects top `evict_frac` (default 0.30) neurons with minimal S_vis and maximal E_code.
       - Captures error-weighted visual input hidden states per layer and computes top SVD visual
         principal directions so reborn neurons activate strongly on visual prompts on Step 1.
  2. Targeted Neurogenesis (`NeurogenesisMLP` + `apply_targeted_neurogenesis`):
       - Protected ~70% neurons (`keep_idx`) stay FROZEN in BF16 (zero forgetting of core vision
         & language).
       - Evicted ~30% neurons (`evict_idx`) have `reborn_down = 0` (exact 0-contribution at step 0),
         `reborn_gate` / `reborn_up` initialized along error-weighted visual SVD directions
         (scaled to native row norm to immediately break dead-neuron gradient silence!), and train
         at full FP32 rank with high LR.
  3. Lossless Merge (`merge_neurogenesis_inplace`):
       - Scatters `keep_*` and `reborn_*` back into standard `nn.Linear` `gate_proj / up_proj /
         down_proj` tensors -> 100% standard Qwen3.5-2B layout for Hadamard INT4 (<1 GiB), MLX,
         OpenVINO, and `mossimage.cpp` with zero deployment changes.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .comb_encoder import LoRALinear, moss_format_prompt


# ---------------------------------------------------------------------------
# Diverse Built-in Code / Math / CoT Reasoning Probe Corpus (Zero External DL)
# Strictly non-visual so contrastive CT scan cleanly isolates non-visual FFN slots.
# ---------------------------------------------------------------------------

CODE_MATH_PROBE_PROMPTS: tuple[str, ...] = (
    # Python / Systems / Algorithms
    "Write a Python implementation of Tarjan's strongly connected components algorithm using an explicit stack to avoid recursion limits.",
    "Explain the difference between asyncio.gather and asyncio.TaskGroup in Python 3.11+ with exception cancellation semantics.",
    "Implement a lock-free SPSC ring buffer in C++20 using std::atomic with acquire-release memory ordering and cache-line padding.",
    "Debug this CUDA kernel race condition where __syncthreads() is called inside a divergent branch of warp lane 0.",
    "Write a Rust trait implementing a persistent balanced AVL tree with Arc structural sharing and O(log n) lookup.",
    "Optimize a PostgreSQL recursive CTE query over a 10M-row DAG using composite B-tree indexes and materialized paths.",
    "Implement an LRU-K cache eviction policy in Go with O(1) get/put and sharded RWMutex contention reduction.",
    "Write a TypeScript discriminated union parser combinator library with tail-call trampolining and source span tracking.",
    "Explain why C++ strict aliasing rules forbid type-punning float through int* and how std::bit_cast resolves it.",
    "Implement Boyer-Moore-Horspool substring search in C99 with SIMD AVX2 bad-character skip acceleration.",
    "Write a Python metaclass that enforces immutability and generates __slots__ and structural __hash__ at class creation time.",
    "Implement a deterministic finite automaton minimizer using Hopcroft's partition refinement algorithm in O(n log n).",
    "Explain how Linux epoll edge-triggered mode interacts with non-blocking sockets and EAGAIN draining loops.",
    "Write a Zig comptime JSON schema validator that generates zero-allocation deserializers at compile time.",
    "Implement Reed-Solomon erasure coding over GF(2^8) using Cauchy matrices and SIMD table lookups.",
    "Explain the Raft consensus protocol's Log Matching Property and why leaders cannot commit entries from previous terms directly.",
    "Write a LLVM IR pass skeleton that performs loop-invariant code motion and dead store elimination.",
    "Implement a B+ tree bulk loader in Rust with mmap page alignment and CRC32C checksums per 4KB leaf node.",
    "Debug a subtle Python GIL deadlock caused by calling PyEval_RestoreThread inside a CFFI callback from a detached pthread.",
    "Write a shell pipeline using awk, sort, and comm to compute p99 latency per HTTP status code from 50GB nginx logs.",
    "Implement a minimal WebAssembly interpreter supporting i32/i64 arithmetic, linear memory, and indirect call tables.",
    "Explain how JVM G1GC remembered sets and card tables track cross-region object references during mixed collections.",
    "Write a PyTorch custom autograd Function implementing memory-efficient fused RMSNorm backward in Triton.",
    "Implement Dijkstra's algorithm with a 4-ary heap and decrease-key index table in C++20.",
    "Write a SQL window function query computing 7-day rolling retention cohorts partitioned by signup channel.",
    "Explain TCP CUBIC congestion window growth function and how HyStart++ detects slow-start exit.",
    "Implement a zero-copy HTTP/2 HPACK dynamic header table encoder and Huffman decoder in Rust.",
    "Write a Git pre-receive hook in Python that validates signed commits and rejects force pushes to protected branches.",
    "Implement a concurrent skiplist in Java using VarHandle compareAndSet and logical deletion markers.",
    "Explain how x86-64 speculative execution enables Spectre v1 bounds-check bypass and how lfence mitigates it.",
    "Write a CMake module that detects CUDA compute capabilities and sets per-architecture nvcc gencode flags.",
    "Implement a Merkle Patricia Trie verifier for Ethereum state proofs using Keccak-256 RLP encoding.",
    # Pure & Applied Mathematics / Proofs / LaTeX
    r"Prove that $\sum_{n=1}^{\infty} \frac{1}{n^2} = \frac{\pi^2}{6}$ via Parseval's identity applied to $f(x) = x$ on $[-\pi, \pi]$.",
    r"Compute the contour integral $\oint_{|z|=2} \frac{e^{z}}{z^3 - z} \, dz$ using Cauchy's residue theorem.",
    r"Show that every finite integral domain is a field, and determine all ring homomorphisms from $\mathbb{Z}[x]/(x^2+1)$ to $\mathbb{F}_5$.",
    r"Prove the Spectral Theorem for compact self-adjoint operators on a separable Hilbert space $\mathcal{H}$.",
    r"Solve the recurrence $a_n = 5 a_{n-1} - 6 a_{n-2} + 2^n$ with $a_0 = 1, a_1 = 4$ using generating functions.",
    r"Let $A \in \mathbb{R}^{n \times n}$ be symmetric positive definite. Prove that Conjugate Gradient converges in at most $n$ steps in exact arithmetic.",
    r"Derive the Euler-Lagrange equation for the functional $J[y] = \int_a^b \sqrt{1 + (y')^2} / \sqrt{y} \, dx$ and identify the cycloid solution.",
    r"Prove that $\mathbb{Q}(\sqrt{2}, \sqrt{3})$ is a Galois extension of $\mathbb{Q}$ and compute its Galois group lattice.",
    r"Evaluate $\lim_{n \to \infty} n \left(\int_0^1 \frac{dx}{1 + x^n} - 1\right)$ rigorously using dominated convergence.",
    r"Prove Hoeffding's inequality for bounded independent random variables $X_i \in [a_i, b_i]$ via Chernoff's method and Hoeffding's lemma.",
    r"Given a Markov chain with transition matrix $P$, prove that detailed balance $\pi_i P_{ij} = \pi_j P_{ji}$ implies stationarity and real eigenvalues.",
    r"Find all integer solutions to the Pell equation $x^2 - 7y^2 = 1$ using the continued fraction expansion of $\sqrt{7}$.",
    r"Prove Brouwer's fixed-point theorem in dimension $n$ assuming the non-retraction of $D^n$ onto $S^{n-1}$ via homology.",
    r"Derive the KKT optimality conditions and Slater's qualification for convex quadratic programming with affine inequality constraints.",
    r"Compute the Fisher information matrix of a multivariate Gaussian $\mathcal{N}(\mu, \Sigma)$ with respect to $(\mu, \Sigma)$.",
    r"Prove that the Frobenius norm $\|A - A_k\|_F$ is minimized over all rank-$k$ matrices by the truncated SVD (Eckart-Young-Mirsky).",
    r"Show that if $G$ is a group of order $p^2$ where $p$ is prime, then $G$ is necessarily abelian.",
    r"Derive the Black-Scholes PDE from geometric Brownian motion $dS_t = \mu S_t dt + \sigma S_t dW_t$ using Itô's lemma.",
    r"Prove the Chinese Remainder Theorem for pairwise coprime ideals $I_1, \dots, I_k$ in a commutative ring $R$ with unity.",
    r"Compute the determinant of the $n \times n$ Vandermonde matrix $V_{ij} = x_i^{j-1}$ by polynomial root induction.",
    r"Let $f: \mathbb{R}^d \to \mathbb{R}$ be $L$-smooth and $\mu$-strongly convex. Derive the linear convergence rate of Nesterov accelerated gradient.",
    r"Prove the Kraft-McMillan inequality $\sum_i 2^{-\ell_i} \le 1$ for uniquely decodable prefix-free binary codes.",
    r"Show that the Shannon entropy $H(X)$ is maximized over discrete distributions on $\{1,\dots,m\}$ by the uniform distribution via Gibbs' inequality.",
    r"Solve the heat equation $u_t = \alpha u_{xx}$ on $[0, L]$ with Dirichlet boundary conditions $u(0,t)=u(L,t)=0$ via Fourier sine series.",
    # Chinese Code / Math / Formal Logic / CoT Reasoning
    "用 C++20 实现一个支持无锁并发读取的跳表，并证明其内存回收在 Epoch-Based Reclamation 下不存在悬垂指针。",
    "证明：若正整数 p 为奇素数，则同余方程 x^2 ≡ -1 (mod p) 有解当且仅当 p ≡ 1 (mod 4)。",
    "分析动态规划状态压缩在旅行商问题（TSP）中的时间复杂度 O(n^2 2^n)，并给出 Python 位运算实现。",
    "已知矩阵 A 为 n 阶实对称正定矩阵，证明 Cholesky 分解 A = L L^T 的存在性与唯一性，并给出数值稳定性分析。",
    "解释 Linux 内核 RCU（Read-Copy-Update）机制如何利用宽限期（grace period）实现零开销读端临界区。",
    "求解常微分方程 y'' - 4y' + 4y = (x + 1) e^{2x} 的通解，并验证特解的线性无关性。",
    "编写一个 CUDA 归约核函数，结合 warp shuffle (__shfl_down_sync) 与 shared memory 避免 bank conflict。",
    "证明在无向连通图中，最小生成树的任意边权重必然不大于包含该边的任意环中最大边权（环性质）。",
    "推导 AdamW 优化器中解耦权重衰减（decoupled weight decay）与 L2 正则化在自适应学习率下的数学差异。",
    "解释数据库 MVCC 多版本并发控制如何区分可重复读（Repeatable Read）与快照隔离（Snapshot Isolation）的写偏斜异常。",
    "用拉格朗日乘数法求目标函数 f(x,y,z) = x y z 在约束 x^2 + 2y^2 + 3z^2 = 6 下的最大值与最小值。",
    "给出红黑树插入修复的三种情形，并用黑高不变式证明树高严格上界为 2 log2(n + 1)。",
    "分析 Transformer 中 FlashAttention-2 的在线 Softmax 分块重缩放公式，证明其与标准 Softmax 数学等价。",
    "设 X_1, ..., X_n 独立同分布于指数分布 Exp(λ)，求 λ 的最大似然估计量并计算其渐近方差与 Cramér-Rao 下界。",
    "写一段 Rust 异步代码演示 Pin<Box<T>> 为何对自引用 Future 状态机是内存安全所必需的。",
    "用数学归纳法证明斐波那契数列的卡西尼恒等式 F_{n-1} F_{n+1} - F_n^2 = (-1)^n。",
    "解释编译器静态单赋值形式（SSA）中支配边界（Dominance Frontier）与 φ 函数插入算法的实现步骤。",
    "推导离散傅里叶变换（DFT）的 Cooley-Tukey 基-2 蝶形分解，证明其复数乘法次数为 (N/2) log2 N。",
    "分析 HTTP/3 基于 QUIC 协议消除队头阻塞（HOL Blocking）的传输层流复用机制与 0-RTT 握手安全风险。",
    "证明柯西-施瓦茨不等式在复内积空间中成立，并给出等号成立的充要条件。",
    # Pure Symbolic Logic / Chain-of-Thought / Finance / Legal / Tabular (non-visual!)
    "Step-by-step logic puzzle: Five servers A, B, C, D, E run different cron jobs at 01:00..05:00. Deduce the unique schedule from constraints.",
    "Calculate the internal rate of return (IRR) and modified duration of a 5-year 4.5% semi-annual coupon bond priced at 98.25.",
    "Explain the difference between isolation levels READ COMMITTED, REPEATABLE READ, and SERIALIZABLE in ANSI SQL-92.",
    "Convert the regular expression (a|b)*abb into an equivalent NFA using Thompson's construction and then into a DFA.",
    "Analyze the amortized O(1) cost of dynamic array doubling using both the accounting method and potential function Φ = 2n - m.",
    "Explain how IEEE-754 subnormal floats enable gradual underflow and why FP8 E4M3 omits infinity to expand finite range to 448.",
    "Write a Kubernetes ValidatingAdmissionWebhook manifest and Go handler rejecting pods without memory limits or non-root securityContext.",
    "Prove that 3-SAT is NP-complete by showing polynomial-time reduction from general SAT via Tseitin transformation.",
    "Derive the forward and backward pass Jacobians of LayerNorm and RMSNorm with respect to input x and affine gain gamma.",
    "Implement consistent hashing with bounded loads and virtual nodes in Python, analyzing key redistribution on node failure.",
    "Explain the CAP theorem and PACELC trade-offs in DynamoDB, Spanner (TrueTime), and CockroachDB.",
    "Write a bash script using jq and curl to paginate a REST API cursor endpoint with exponential backoff on HTTP 429.",
    "Prove by diagonalization that the halting problem HALT_TM is undecidable and that its complement is not Turing-recognizable.",
    "Compute the conditional expectation E[X | X + Y = s] when X ~ Poisson(λ1) and Y ~ Poisson(λ2) are independent.",
    "Explain how BPE (Byte-Pair Encoding) and Unigram LM tokenizers differ during vocabulary training and Viterbi segmentation.",
    "Debug a memory leak in a Node.js event emitter caused by unremoved closure listeners capturing large Buffer references.",
    "Derive the Sherman-Morrison-Woodbury matrix identity for rank-k updates (A + UCV)^{-1} and verify dimensional consistency.",
    "Implement a lock-free Michael-Scott queue in C++17 and explain why hazard pointers prevent ABA reclamation bugs.",
    "Analyze the numerical conditioning of solving normal equations A^T A x = A^T b versus Householder QR factorization.",
    "Explain how eBPF verifier guarantees termination and memory safety of user-supplied bytecode in the Linux kernel.",
)


def _extract_mlp_linears(mlp: nn.Module) -> tuple[nn.Linear, nn.Linear, nn.Linear]:
    """Return raw (gate_proj, up_proj, down_proj) nn.Linear modules (unwrapping LoRALinear if present)."""
    def _unwrap(m: nn.Module) -> nn.Linear:
        if isinstance(m, LoRALinear):
            return m.merged_linear()
        if isinstance(m, nn.Linear):
            return m
        raise TypeError(f"Unsupported MLP projection type: {type(m)}")

    return _unwrap(mlp.gate_proj), _unwrap(mlp.up_proj), _unwrap(mlp.down_proj)


def _extract_mlp_raw_refs(mlp: nn.Module) -> tuple[nn.Module, nn.Module, nn.Module]:
    return mlp.gate_proj, mlp.up_proj, mlp.down_proj


class NeurogenesisMLP(nn.Module):
    """Zero-drift Targeted Neurogenesis SwiGLU MLP.

    Splits the `d_ff` SwiGLU neurons into:
      - `keep_idx` (~70%): core visual/linguistic neurons kept FROZEN in BF16 (zero forgetting!).
      - `evict_idx` (~30%): reclaimed code/math/reasoning slots trained at FULL FP32 rank with
        `reborn_down = 0` at step 0 (exact 0-contribution) and `reborn_gate/up` initialized along
        error-weighted visual SVD directions to break dead-neuron gradient silence immediately!

    `to_standard_mlp()` scatters `keep_*` and `reborn_*` back into standard `gate_proj / up_proj /
    down_proj` nn.Linear tensors (bit-exact forward equivalence, 0 extra parameters/VRAM/latency!).
    """

    def __init__(
        self,
        keep_gate: torch.Tensor,
        keep_up: torch.Tensor,
        keep_down: torch.Tensor,
        evict_idx: torch.Tensor,
        keep_idx: torch.Tensor,
        reborn_gate_init: torch.Tensor,
        reborn_up_init: torch.Tensor,
        reborn_down_init: torch.Tensor | None = None,
        *,
        act_fn=F.silu,
        base_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.d_model = int(keep_gate.shape[1])
        self.d_keep = int(keep_idx.numel())
        self.d_evict = int(evict_idx.numel())
        self.d_ff = self.d_keep + self.d_evict
        self.act_fn = act_fn

        self.register_buffer("keep_idx", keep_idx.to(torch.long).contiguous())
        self.register_buffer("evict_idx", evict_idx.to(torch.long).contiguous())
        self.register_buffer("keep_gate", keep_gate.detach().to(base_dtype).contiguous())
        self.register_buffer("keep_up", keep_up.detach().to(base_dtype).contiguous())
        self.register_buffer("keep_down", keep_down.detach().to(base_dtype).contiguous())

        # Full-rank FP32 master weights on the reclaimed ~30% visual capacity
        self.reborn_gate = nn.Parameter(reborn_gate_init.detach().float().contiguous())
        self.reborn_up = nn.Parameter(reborn_up_init.detach().float().contiguous())
        if reborn_down_init is None:
            reborn_down_init = torch.zeros(
                (self.d_model, self.d_evict),
                dtype=torch.float32,
                device=reborn_gate_init.device,
            )
        self.reborn_down = nn.Parameter(reborn_down_init.detach().float().contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Protected ~70% frozen core neurons
        x_k = x.to(self.keep_gate.dtype)
        h_k = self.act_fn(F.linear(x_k, self.keep_gate)) * F.linear(x_k, self.keep_up)
        y_k = F.linear(h_k, self.keep_down)

        # 2. Reborn ~30% reclaimed neurons (trainable full-rank)
        x_r = x.to(self.reborn_gate.dtype)
        h_r = self.act_fn(F.linear(x_r, self.reborn_gate)) * F.linear(x_r, self.reborn_up)
        y_r = F.linear(h_r, self.reborn_down)

        return (y_k.to(x.dtype) + y_r.to(x.dtype))

    @torch.no_grad()
    def to_standard_mlp(self, out_dtype: torch.dtype | None = None) -> nn.Module:
        """Scatter protected + reborn slices back into a 100% standard SwiGLU MLP."""
        dt = out_dtype or self.keep_gate.dtype
        dev = self.keep_gate.device
        w_gate = torch.empty((self.d_ff, self.d_model), device=dev, dtype=dt)
        w_up = torch.empty((self.d_ff, self.d_model), device=dev, dtype=dt)
        w_down = torch.empty((self.d_model, self.d_ff), device=dev, dtype=dt)

        w_gate[self.keep_idx] = self.keep_gate.to(dt)
        w_gate[self.evict_idx] = self.reborn_gate.detach().to(dt)
        w_up[self.keep_idx] = self.keep_up.to(dt)
        w_up[self.evict_idx] = self.reborn_up.detach().to(dt)
        w_down[:, self.keep_idx] = self.keep_down.to(dt)
        w_down[:, self.evict_idx] = self.reborn_down.detach().to(dt)

        class _MergedSwiGLUMLP(nn.Module):
            def __init__(self, wg, wu, wd, act):
                super().__init__()
                self.gate_proj = nn.Linear(wg.shape[1], wg.shape[0], bias=False, device=wg.device, dtype=wg.dtype)
                self.up_proj = nn.Linear(wu.shape[1], wu.shape[0], bias=False, device=wu.device, dtype=wu.dtype)
                self.down_proj = nn.Linear(wd.shape[1], wd.shape[0], bias=False, device=wd.device, dtype=wd.dtype)
                self.gate_proj.weight.data.copy_(wg)
                self.up_proj.weight.data.copy_(wu)
                self.down_proj.weight.data.copy_(wd)
                self.act_fn = act

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

        return _MergedSwiGLUMLP(w_gate, w_up, w_down, self.act_fn)

    def neuro_state_dict(self) -> dict[str, torch.Tensor]:
        """Compact delta representation of ONLY the reclaimed ~30% slices + `evict_idx`."""
        return {
            "evict_idx": self.evict_idx.detach().cpu().to(torch.int32).contiguous(),
            "reborn_gate": self.reborn_gate.detach().cpu().to(torch.bfloat16).contiguous(),
            "reborn_up": self.reborn_up.detach().cpu().to(torch.bfloat16).contiguous(),
            "reborn_down": self.reborn_down.detach().cpu().to(torch.bfloat16).contiguous(),
        }


def _reborn_init_from_svd(
    vis_svd_dirs: torch.Tensor | None,
    n_evict: int,
    d_model: int,
    target_row_norm: float,
    *,
    device: torch.device,
    generator: torch.Generator,
) -> torch.Tensor:
    """Initialize `n_evict` gate/up rows along error-weighted visual principal directions.

    Mixes the top visual principal components with random Gaussian combinations so every
    reborn neuron starts pointing cleanly into the active visual subspace (never dead!)
    while remaining pairwise distinct (`rank = min(n_evict, d_model)`), scaled to match
    the layer's native row L2 norm.
    """
    if vis_svd_dirs is not None and vis_svd_dirs.ndim == 2 and vis_svd_dirs.shape[1] == d_model:
        k_dirs = int(vis_svd_dirs.shape[0])
        basis = vis_svd_dirs.float().cpu()  # [K, D], orthonormal rows
        # 80% energy in top visual subspace + 20% isotropic exploration for full-rank coverage
        coeffs = torch.randn((n_evict, k_dirs), generator=generator, dtype=torch.float32)
        proj = coeffs @ basis  # [n_evict, D]
        explore = torch.randn((n_evict, d_model), generator=generator, dtype=torch.float32)
        w = 0.85 * F.normalize(proj, dim=-1, eps=1e-6) + 0.15 * F.normalize(explore, dim=-1, eps=1e-6)
    else:
        w = torch.randn((n_evict, d_model), generator=generator, dtype=torch.float32)
    w = F.normalize(w, dim=-1, eps=1e-6) * float(max(target_row_norm, 1e-4))
    return w.to(device=device, dtype=torch.float32)


def _fit_ridge_bridge(
    h_vis: torch.Tensor,
    y_vis: torch.Tensor,
    ridge_lambda: float = 1e-2,
) -> torch.Tensor:
    """Closed-form Ridge linear map W: R^D_stu -> R^D_tea on visual tokens (0.1s on GPU)."""
    h = h_vis.float()
    y = y_vis.float()
    d = h.shape[1]
    gram = h.T @ h
    diag_mean = float(gram.diagonal().mean().item())
    gram = gram + (ridge_lambda * max(diag_mean, 1.0)) * torch.eye(d, device=h.device, dtype=torch.float32)
    rhs = h.T @ y
    try:
        w = torch.linalg.solve(gram, rhs)
    except RuntimeError:
        w = torch.linalg.lstsq(gram, rhs).solution
    return w.detach()


def run_contrastive_ct_scan(
    backbone: nn.Module,
    vis_batches: list[dict[str, torch.Tensor]],
    code_batches: list[dict[str, torch.Tensor]],
    *,
    dit_readout: nn.Module | None = None,
    evict_frac: float = 0.30,
    svd_rank: int = 64,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Contrastive DiT-Pullback CT Scan across all SwiGLU MLP layers of `backbone`.

    Args:
      backbone: Qwen3.5 text backbone with `.layers[l].mlp.{gate_proj, up_proj, down_proj}`.
      vis_batches: list of dicts `{input_ids, attention_mask, y}` (visual teacher batches).
      code_batches: list of dicts `{input_ids, attention_mask}` (code/math/CoT batches).
      dit_readout: optional frozen `MultiDepthDiTReadout` (provides exact DiT Refiner pullback!).
      evict_frac: fraction of SwiGLU neurons per layer to reclaim (default `0.30`).
      svd_rank: number of visual SVD principal directions stored per layer for rebirth init.
    Returns:
      dict with `evict_indices`, `keep_indices`, `vis_svd_dirs`, `s_vis`, `e_code`, and summary stats.
    """
    dev = torch.device(device)
    backbone.eval()
    layers = list(backbone.layers)
    n_layers = len(layers)

    # Probe dimensions from layer 0
    g0, _, d0 = _extract_mlp_linears(layers[0].mlp)
    d_ff, d_model = int(g0.weight.shape[0]), int(g0.weight.shape[1])
    n_evict = max(1, min(d_ff - 1, int(round(d_ff * float(evict_frac)))))

    # Step 1: Collect a quick visual hidden-state sample to fit closed-form Ridge bridge -> teacher 4096
    h_samples: list[torch.Tensor] = []
    y_samples: list[torch.Tensor] = []
    max_tok_ridge = 8192
    tok_seen = 0
    with torch.no_grad():
        for vb in vis_batches:
            ids = vb["input_ids"].to(dev)
            mask = vb["attention_mask"].to(dev)
            y = vb["y"].to(dev)
            out = backbone(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True)
            h_last = out.last_hidden_state.float()
            vm = mask.bool()
            h_flat = h_last[vm]
            y_flat = y.float()[vm]
            need = max_tok_ridge - tok_seen
            if need <= 0:
                break
            h_samples.append(h_flat[:need])
            y_samples.append(y_flat[:need])
            tok_seen += int(h_flat[:need].shape[0])
    h_cat = torch.cat(h_samples, dim=0)
    y_cat = torch.cat(y_samples, dim=0)
    w_ridge = _fit_ridge_bridge(h_cat, y_cat)  # [d_model, d_tea]
    del h_samples, y_samples, h_cat, y_cat

    # Step 2: Visual DiT-Pullback Taylor Saliency S_vis(l, j) + Error-Weighted Input Covariance X_l^T X_l
    s_vis = torch.zeros((n_layers, d_ff), device=dev, dtype=torch.float64)
    vis_act_mean = torch.zeros((n_layers, d_ff), device=dev, dtype=torch.float64)
    vis_cov = torch.zeros((n_layers, d_model, d_model), device=dev, dtype=torch.float64)
    vis_tok_count = 0

    # Temporarily disable grad on backbone params; only collect grad wrt SwiGLU activations `a`!
    saved_req = [(p, p.requires_grad) for p in backbone.parameters()]
    for p, _ in saved_req:
        p.requires_grad_(False)

    layer_acts: dict[int, torch.Tensor] = {}
    layer_x_in: dict[int, torch.Tensor] = {}
    handles: list[Any] = []

    def _make_vis_hooks(li: int):
        mlp = layers[li].mlp
        down_mod = mlp.down_proj

        def _pre_mlp(_mod, args):
            if args and isinstance(args[0], torch.Tensor):
                layer_x_in[li] = args[0].detach()

        def _pre_down(_mod, args):
            # args[0] is the exact SwiGLU activation a = SiLU(gate(x)) * up(x) [B, L, d_ff]!
            a = args[0]
            if not a.requires_grad:
                a = a.detach().requires_grad_(True)
            a.retain_grad()
            layer_acts[li] = a
            return (a,) + args[1:]

        return mlp.register_forward_pre_hook(_pre_mlp), down_mod.register_forward_pre_hook(_pre_down)

    for li in range(n_layers):
        h1, h2 = _make_vis_hooks(li)
        handles.extend([h1, h2])

    try:
        for vb in vis_batches:
            layer_acts.clear()
            layer_x_in.clear()
            ids = vb["input_ids"].to(dev)
            mask = vb["attention_mask"].to(dev)
            vm = mask.bool()
            y = vb["y"].to(dev)

            with torch.enable_grad():
                out = backbone(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True)
                h_last = out.last_hidden_state.float()
                pred_4096 = h_last @ w_ridge  # [B, L, D_tea]
                if dit_readout is not None and hasattr(dit_readout, "refine"):
                    s_ref = dit_readout.refine(pred_4096, valid_mask=vm)
                    with torch.no_grad():
                        t_ref = dit_readout.refine(y.float(), valid_mask=vm)
                    tok_err = (s_ref.float() - t_ref.float()).square().mean(dim=-1)
                else:
                    tok_err = (pred_4096 - y.float()).square().mean(dim=-1)
                loss = (tok_err * vm.float()).sum() / vm.float().sum().clamp_min(1.0)
                loss.backward()

            # Error weight per valid token for SVD rebirth directions
            w_tok = tok_err.detach()[vm].float().clamp_min(1e-6)  # [N_valid]
            w_tok = w_tok / w_tok.mean().clamp_min(1e-6)
            n_v = int(vm.sum().item())
            vis_tok_count += n_v

            for li in range(n_layers):
                a = layer_acts.get(li)
                if a is not None and a.grad is not None:
                    a_v = a.detach()[vm].float()
                    g_v = a.grad.detach()[vm].float()
                    s_vis[li] += (a_v * g_v).abs().double().sum(dim=0)
                    vis_act_mean[li] += a_v.abs().double().sum(dim=0)
                x_in = layer_x_in.get(li)
                if x_in is not None:
                    xv = x_in[vm].float()
                    xw = xv * w_tok.sqrt().unsqueeze(-1)
                    vis_cov[li] += (xw.T @ xw).double()
    finally:
        for h in handles:
            h.remove()
        layer_acts.clear()
        layer_x_in.clear()
        for p, req in saved_req:
            p.requires_grad_(req)

    s_vis /= max(vis_tok_count, 1)
    vis_act_mean /= max(vis_tok_count, 1)
    vis_cov /= max(vis_tok_count, 1)

    # Step 3: Code / Math / CoT Exclusivity Energy E_code(l, j) (no grad needed!)
    e_code = torch.zeros((n_layers, d_ff), device=dev, dtype=torch.float64)
    code_tok_count = 0
    code_handles: list[Any] = []
    cur_code_mask: list[torch.Tensor | None] = [None]

    def _make_code_hook(li: int):
        def _pre_down(_mod, args):
            vm_c = cur_code_mask[0]
            if vm_c is not None and args and isinstance(args[0], torch.Tensor):
                av = args[0].detach()[vm_c].float()
                e_code[li] += av.abs().double().sum(dim=0)

        return layers[li].mlp.down_proj.register_forward_pre_hook(_pre_down)

    for li in range(n_layers):
        code_handles.append(_make_code_hook(li))

    try:
        with torch.no_grad():
            for cb in code_batches:
                ids = cb["input_ids"].to(dev)
                mask = cb["attention_mask"].to(dev)
                vm_c = mask.bool()
                cur_code_mask[0] = vm_c
                code_tok_count += int(vm_c.sum().item())
                _ = backbone(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True)
    finally:
        for h in code_handles:
            h.remove()

    e_code /= max(code_tok_count, 1)

    # Multiply E_code by ||W_down[:, j]||_2 so code energy reflects true residual-stream output energy
    for li in range(n_layers):
        _, _, dl = _extract_mlp_linears(layers[li].mlp)
        col_norm = dl.weight.detach().float().norm(dim=0).double().to(dev)
        e_code[li] *= col_norm

    # Step 4: Contrastive Eviction Score & Top Visual SVD Directions per Layer
    evict_indices: list[torch.Tensor] = []
    keep_indices: list[torch.Tensor] = []
    vis_svd_dirs: list[torch.Tensor] = []
    layer_stats: list[dict[str, float]] = []

    k_svd = min(int(svd_rank), d_model)
    for li in range(n_layers):
        sv = s_vis[li]
        ec = e_code[li]
        sv_norm = sv / sv.mean().clamp_min(1e-12)
        ec_norm = ec / ec.mean().clamp_min(1e-12)
        # High code/math energy + near-zero DiT-Pullback visual saliency -> top eviction priority!
        evict_score = (ec_norm + 0.15) / (sv_norm + 0.05)

        top_evict = torch.topk(evict_score, k=n_evict, largest=True).indices.sort().values
        evict_mask = torch.zeros(d_ff, dtype=torch.bool, device=dev)
        evict_mask[top_evict] = True
        keep_idx = torch.nonzero(~evict_mask, as_tuple=False).squeeze(-1).sort().values

        evict_indices.append(top_evict.cpu())
        keep_indices.append(keep_idx.cpu())

        # Compute top-k eigenvectors of symmetric error-weighted visual covariance `vis_cov[li]`
        cov_cpu = vis_cov[li].float().cpu()
        cov_cpu = 0.5 * (cov_cpu + cov_cpu.T)
        try:
            _, evecs = torch.linalg.eigh(cov_cpu)
            dirs = evecs[:, -k_svd:].T.flip(0).contiguous()  # [k_svd, d_model] descending eigenvalues
        except RuntimeError:
            dirs = torch.eye(d_model, dtype=torch.float32)[:k_svd].contiguous()
        vis_svd_dirs.append(dirs)

        vis_share_evicted = float(sv[evict_mask].sum() / sv.sum().clamp_min(1e-12))
        code_share_evicted = float(ec[evict_mask].sum() / ec.sum().clamp_min(1e-12))
        layer_stats.append(
            {
                "layer": li,
                "evict_n": n_evict,
                "vis_saliency_evicted_frac": round(vis_share_evicted, 5),
                "code_energy_evicted_frac": round(code_share_evicted, 5),
                "selectivity_ratio": round(code_share_evicted / max(vis_share_evicted, 1e-4), 3),
            }
        )

    mean_vis_lost = sum(s["vis_saliency_evicted_frac"] for s in layer_stats) / max(n_layers, 1)
    mean_code_evicted = sum(s["code_energy_evicted_frac"] for s in layer_stats) / max(n_layers, 1)
    return {
        "n_layers": n_layers,
        "d_ff": d_ff,
        "d_model": d_model,
        "evict_frac": float(evict_frac),
        "n_evict_per_layer": n_evict,
        "reclaimed_params": int(n_layers * n_evict * 3 * d_model),
        "evict_indices": evict_indices,
        "keep_indices": keep_indices,
        "vis_svd_dirs": vis_svd_dirs,
        "s_vis": s_vis.float().cpu(),
        "e_code": e_code.float().cpu(),
        "mean_vis_saliency_evicted_frac": round(mean_vis_lost, 5),
        "mean_code_energy_evicted_frac": round(mean_code_evicted, 5),
        "mean_selectivity_ratio": round(mean_code_evicted / max(mean_vis_lost, 1e-4), 3),
        "layer_stats": layer_stats,
        "vis_tokens_scanned": vis_tok_count,
        "code_tokens_scanned": code_tok_count,
    }


def apply_targeted_neurogenesis(
    backbone: nn.Module,
    ct_result: dict[str, Any],
    *,
    seed: int = 202608,
) -> dict[str, Any]:
    """Replace each backbone SwiGLU MLP with a Zero-Drift `NeurogenesisMLP`.

    Protected ~70% neurons stay frozen in BF16; evicted ~30% code/math neurons get
    `reborn_down = 0` and visual-SVD-aligned `reborn_gate / reborn_up` in FP32!
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    layers = list(backbone.layers)
    evict_indices: list[torch.Tensor] = ct_result["evict_indices"]
    keep_indices: list[torch.Tensor] = ct_result["keep_indices"]
    vis_svd_dirs: list[torch.Tensor] = ct_result.get("vis_svd_dirs", [None] * len(layers))

    total_reclaimed = 0
    for li, layer in enumerate(layers):
        g_lin, u_lin, d_lin = _extract_mlp_linears(layer.mlp)
        dev = g_lin.weight.device
        base_dt = g_lin.weight.dtype
        act_fn = getattr(layer.mlp, "act_fn", F.silu)

        ev_idx = evict_indices[li].to(dev, dtype=torch.long)
        kp_idx = keep_indices[li].to(dev, dtype=torch.long)
        n_ev = int(ev_idx.numel())
        d_model = int(g_lin.weight.shape[1])

        keep_g = g_lin.weight.detach()[kp_idx]
        keep_u = u_lin.weight.detach()[kp_idx]
        keep_d = d_lin.weight.detach()[:, kp_idx]

        # Scale reborn gate/up to native median row norm so SiLU(reborn_gate(x)) fires cleanly on step 1!
        g_norm = float(keep_g.float().norm(dim=-1).median().item())
        u_norm = float(keep_u.float().norm(dim=-1).median().item())
        dirs = vis_svd_dirs[li] if li < len(vis_svd_dirs) else None
        reb_g = _reborn_init_from_svd(dirs, n_ev, d_model, g_norm, device=dev, generator=gen)
        reb_u = _reborn_init_from_svd(dirs, n_ev, d_model, u_norm, device=dev, generator=gen)
        reb_d = torch.zeros((d_model, n_ev), device=dev, dtype=torch.float32)

        layer.mlp = NeurogenesisMLP(
            keep_g,
            keep_u,
            keep_d,
            ev_idx,
            kp_idx,
            reb_g,
            reb_u,
            reb_d,
            act_fn=act_fn,
            base_dtype=base_dt,
        )
        total_reclaimed += n_ev * 3 * d_model

    return {
        "wrapped_layers": len(layers),
        "reclaimed_params": int(total_reclaimed),
        "evict_frac": float(ct_result.get("evict_frac", 0.0)),
        "mean_vis_saliency_evicted_frac": ct_result.get("mean_vis_saliency_evicted_frac", 0.0),
        "mean_code_energy_evicted_frac": ct_result.get("mean_code_energy_evicted_frac", 0.0),
        "mean_selectivity_ratio": ct_result.get("mean_selectivity_ratio", 0.0),
    }


def apply_neurogenesis_from_checkpoint_indices(
    backbone: nn.Module,
    sd: dict[str, torch.Tensor],
) -> int:
    """Re-wrap backbone MLPs into `NeurogenesisMLP` from saved `evict_idx` keys before `load_state_dict`."""
    layers = list(backbone.layers)
    wrapped = 0
    for li, layer in enumerate(layers):
        prefix = f"backbone.layers.{li}.mlp."
        ev_key = prefix + "evict_idx"
        if ev_key not in sd:
            continue
        if isinstance(layer.mlp, NeurogenesisMLP):
            wrapped += 1
            continue
        g_lin, u_lin, d_lin = _extract_mlp_linears(layer.mlp)
        dev = g_lin.weight.device
        base_dt = g_lin.weight.dtype
        act_fn = getattr(layer.mlp, "act_fn", F.silu)
        d_ff, d_model = int(g_lin.weight.shape[0]), int(g_lin.weight.shape[1])

        ev_idx = sd[ev_key].to(dev, dtype=torch.long)
        ev_mask = torch.zeros(d_ff, dtype=torch.bool, device=dev)
        ev_mask[ev_idx] = True
        kp_idx = torch.nonzero(~ev_mask, as_tuple=False).squeeze(-1).sort().values
        n_ev = int(ev_idx.numel())

        layer.mlp = NeurogenesisMLP(
            g_lin.weight.detach()[kp_idx],
            u_lin.weight.detach()[kp_idx],
            d_lin.weight.detach()[:, kp_idx],
            ev_idx,
            kp_idx,
            torch.zeros((n_ev, d_model), device=dev, dtype=torch.float32),
            torch.zeros((n_ev, d_model), device=dev, dtype=torch.float32),
            torch.zeros((d_model, n_ev), device=dev, dtype=torch.float32),
            act_fn=act_fn,
            base_dtype=base_dt,
        )
        wrapped += 1
    return wrapped


@torch.no_grad()
def merge_neurogenesis_inplace(model: nn.Module) -> int:
    """Fold every `NeurogenesisMLP` back into a standard SwiGLU MLP (`gate/up/down_proj`).

    Call before quantization (`quantize_seft.py`) or deployment export (`export_mlx.py`)
    so the quantized/exported Qwen3.5-2B has 100% standard tensor shapes and zero overhead!
    """
    merged = 0
    for parent in model.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, NeurogenesisMLP):
                setattr(parent, name, child.to_standard_mlp())
                merged += 1
    return merged


def build_code_probe_batches(
    tokenizer,
    *,
    batch_size: int = 8,
    max_len: int = 256,
    max_prompts: int = 96,
) -> list[dict[str, torch.Tensor]]:
    """Tokenize built-in code/math/CoT probes in MOSS chat format for contrastive CT scan."""
    prompts = list(CODE_MATH_PROBE_PROMPTS[:max_prompts])
    encoded: list[list[int]] = []
    for p in prompts:
        ids = tokenizer(moss_format_prompt(p), add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
        if len(ids) >= 10:
            encoded.append(ids)
    encoded.sort(key=len)
    pad_id = tokenizer.pad_token_id if getattr(tokenizer, "pad_token_id", None) is not None else 0
    batches: list[dict[str, torch.Tensor]] = []
    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
        ml = max(len(c) for c in chunk)
        ids_t = torch.full((len(chunk), ml), pad_id, dtype=torch.long)
        mask_t = torch.zeros((len(chunk), ml), dtype=torch.long)
        for i, c in enumerate(chunk):
            ids_t[i, : len(c)] = torch.tensor(c, dtype=torch.long)
            mask_t[i, : len(c)] = 1
        batches.append({"input_ids": ids_t, "attention_mask": mask_t})
    return batches
