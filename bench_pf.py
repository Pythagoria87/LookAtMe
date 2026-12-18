import torch,time
torch.set_num_threads(4)
W=torch.randn(8192,2048); s=W.abs().amax(1)/127; q=(W/s[:,None]).round().clamp(-127,127).to(torch.int8); sb=s.bfloat16()
def t(f,n=3):
    f(); a=time.time()
    for _ in range(n): f()
    return (time.time()-a)/n*1000
for M in (64,256):
    x=torch.randn(M,2048).bfloat16()
    i8=t(lambda: torch._weight_int8pack_mm(x,q,sb)); dq=t(lambda: torch.nn.functional.linear(x,q.to(torch.bfloat16)*sb[:,None]))
    f32=t(lambda: torch.nn.functional.linear(x.float(),q.float()*s[:,None]))
    print(M,'int8pack',round(i8),'ms  dequant-bf16',round(dq),'ms  dequant-f32',round(f32),'ms  => tok/s(model ~105 such mats):',[round(M/(v*105/1000),1) for v in (i8,dq,f32)])
