"""bench_i8k: libi8k.so vs torch._weight_int8pack_mm (bf16 act) on SmolLM2 shapes; checks error vs fp32 reference."""
import ctypes, os, time, torch
torch.set_num_threads(4)
L = ctypes.CDLL(os.path.expanduser('~/llm/lib/libi8k.so'))
L.i8k_rhs_size.restype = ctypes.c_size_t; L.i8k_rhs_size.argtypes = [ctypes.c_size_t] * 2
L.i8k_pack_rhs.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
L.i8k_mm.argtypes = [ctypes.c_size_t] * 3 + [ctypes.c_void_p] * 3 + [ctypes.c_int]
print('check', L.i8k_check())
def tm(f, n):
    f(); t = time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter() - t) / n * 1000
for N, K in ((2048, 2048), (8192, 2048), (2048, 8192)):
    W = torch.randn(N, K) * 0.02; s = W.abs().amax(1) / 127; q = (W / s[:, None]).round().clamp(-127, 127).to(torch.int8)
    pk = torch.empty(L.i8k_rhs_size(N, K), dtype=torch.uint8); sf = s.float().contiguous()
    L.i8k_pack_rhs(N, K, q.data_ptr(), sf.data_ptr(), pk.data_ptr())
    sb = s.bfloat16()
    for M in (1, 256):
        x = torch.randn(M, K); xb = x.bfloat16(); out = torch.empty(M, N)
        def k(): L.i8k_mm(M, N, K, x.data_ptr(), pk.data_ptr(), out.data_ptr(), 4)
        if M == 1:
            for nt in (1, 2):
                print(f'   N{N} K{K} M1 nth{nt}: %.2f ms' % tm(lambda: L.i8k_mm(M, N, K, x.data_ptr(), pk.data_ptr(), out.data_ptr(), nt), 30))
        def tch(): return torch._weight_int8pack_mm(xb, q, sb)
        n = 30 if M == 1 else 3
        tk, tt = tm(k, n), tm(tch, n); k()
        ref = x @ (q.float() * s[:, None]).T
        e = float((out - ref).norm() / ref.norm()); et = float((tch().float() - ref).norm() / ref.norm())
        print(f'N{N} K{K} M{M}: i8k {tk:.2f} ms  torch {tt:.2f} ms  x{tt/tk:.1f}  relerr i8k {e:.4f} torch {et:.4f}')
