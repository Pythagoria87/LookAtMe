import torch,time
torch.set_num_threads(4)
x32=torch.randn(1,2048); W=torch.randn(8192,2048)
def t(f,n=20):
    f(); s=time.time()
    for _ in range(n): f()
    return (time.time()-s)/n*1000
for dt in [torch.float32,torch.bfloat16,torch.float16]:
    w=W.to(dt); x=x32.to(dt)
    try: print(dt, round(t(lambda: torch.nn.functional.linear(x,w)),2),'ms')
    except Exception as e: print(dt,'ERR',e)
try:
    lin=torch.nn.Linear(2048,8192,bias=False); lin.weight.data=W
    q=torch.ao.quantization.quantize_dynamic(torch.nn.Sequential(lin),{torch.nn.Linear},dtype=torch.qint8)
    print('qint8', round(t(lambda: q(x32)),2),'ms', torch.backends.quantized.engine, torch.backends.quantized.supported_engines)
except Exception as e: print('q ERR',e)
