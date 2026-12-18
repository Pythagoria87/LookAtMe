import json,time,urllib.request,subprocess,os,sys
P=int(sys.argv[1]) if len(sys.argv)>1 else 8085
def post(p,o,t=900):
    r=urllib.request.Request(f'http://127.0.0.1:{P}{p}',json.dumps(o).encode(),{'Content-Type':'application/json'});return json.load(urllib.request.urlopen(r,timeout=t))
def mem():
    m={l.split(':')[0]:int(l.split()[1])//1024 for l in open('/proc/meminfo')}
    return f"avail={m['MemAvailable']}MB swapused={m['SwapTotal']-m['SwapFree']}MB"
def rss(pid):
    s=open(f'/proc/{pid}/status').read(); g=lambda k:int(s.split(k+':')[1].split()[0])//1024
    return f"rss={g('VmRSS')}MB (anon={g('RssAnon')} file={g('RssFile')}) swap={g('VmSwap')}MB"
pid=int(open(os.path.expanduser('~/llm/run/smol-bench.pid')).read())
sysmsg="You are dap, a concise assistant. Use the notes when relevant. "
q="<|im_start|>system\n"+sysmsg+"<|im_end|>\n<|im_start|>user\nName one use of hemp. /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
for i,o in enumerate([{'temperature':0,'n_predict':16},{'temperature':0.8,'n_predict':16,'seed':42}]):
    o['prompt']=q; t=time.time(); r=post('/completion',o); tm=r['timings']
    print(f"run{i}: prompt {r['tokens_evaluated']} tok (cache {tm['cache_n']}) {tm['prompt_per_second']:.1f} tok/s; gen {tm['predicted_n']} tok {tm['predicted_per_second']:.2f} tok/s; wall {time.time()-t:.1f}s | {rss(pid)} | {mem()}")
    if i==0: print('TEXT:',r['content'][:300].replace('\n',' '))
