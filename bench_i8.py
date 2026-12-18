import torch,time
torch.set_num_threads(2)
x=torch.randn(1,2048).bfloat16(); W=torch.randn(8192,2048)
s=W.abs().amax(1)/127; q=(W/s[:,None]).round().clamp(-127,127).to(torch.int8)
def t(f,n=20):
    f(); a=time.time()
    for _ in range(n): f()
    return (time.time()-a)/n*1000
wb=W.bfloat16()
print('bf16 linear', round(t(lambda: torch.nn.functional.linear(x,wb)),2),'ms')
try:
    sb=s.bfloat16(); print('int8pack_mm', round(t(lambda: torch._weight_int8pack_mm(x,q,sb)),2),'ms', (torch._weight_int8pack_mm(x,q,sb).float()-(x.float()@W.T)).abs().mean().item())
except Exception as e: print('int8pack ERR',e)
print('dequant+linear', round(t(lambda: torch.nn.functional.linear(x,q.to(torch.bfloat16)*sb[:,None] if False else (q.to(torch.bfloat16)*s.bfloat16()[:,None]))),2),'ms')
