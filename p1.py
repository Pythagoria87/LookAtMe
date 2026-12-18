import os,re,sys
H=os.path.expanduser('~/llm/')
def sub(path, old, new, count=1):
    p=H+path; s=open(p).read()
    if old not in s: sys.exit(f'MISSING in {path}: {old[:70]!r}')
    s=s.replace(old,new) if count==0 else s.replace(old,new,count); open(p,'w').write(s)
sub('config.env','LLM_CHAT_MODEL="${LLM_CHAT_MODEL:-$LLM_HOME/models/Qwen3-1.7B-Q4_K_M.gguf}"',
 '# chat model (Super Charge, 2026-12-15): SmolLM2-1.7B-Instruct, official Safetensors -> int8 weight-only (rag/quant_int8.py), served by rag/smol_server.py (PyTorch)\nLLM_CHAT_MODEL="${LLM_CHAT_MODEL:-$LLM_HOME/models/SmolLM2-1.7B-Instruct-int8}"')
sub('config.env','LLM_CTX="${LLM_CTX:-2048}"','LLM_CTX="${LLM_CTX:-2048}"\n# chat context (KV cache is filled lazily; 4096 at first, try 8192 once memory is confirmed)\nLLM_CHAT_CTX="${LLM_CHAT_CTX:-4096}"')
sub('bin/llm-serve','CHAT_MODEL="${LLM_CHAT_MODEL:-$LLM/models/Qwen3-1.7B-Q4_K_M.gguf}"','CHAT_MODEL="${LLM_CHAT_MODEL:-$LLM/models/SmolLM2-1.7B-Instruct-int8}"')
sub('bin/llm-serve',"grep -q 'llama-server'","grep -qE 'llama-server|smol_server'")
sub('bin/llm-serve','''    nohup llama-server --host "$HOST" --port "$CHAT_PORT" \\
      -m "$CHAT_MODEL" -t "${LLM_THREADS:-4}" -c "${LLM_CTX:-2048}" -ngl 0 \\
      --parallel 1 --fit off --no-ui \\
      ${SLOT_ARG:-} \\''','''    nohup "${LLM_PY:-python3}" "$LLM/rag/smol_server.py" --host "$HOST" --port "$CHAT_PORT" \\
      -m "$CHAT_MODEL" -t "${LLM_THREADS:-4}" -c "${LLM_CHAT_CTX:-4096}" \\
      ${SLOT_ARG:-} \\''')
sub('bin/llm-serve','# help: llama-server control','# help: chat = rag/smol_server.py (SmolLM2, PyTorch), emb = llama-server;')
sub('rag/ask.py',"os.path.expanduser('~/llm/models/Qwen3-1.7B-Q4_K_M.gguf')","os.path.expanduser('~/llm/models/SmolLM2-1.7B-Instruct-int8')",0)
sub('rag/ask.py',"""        ver = subprocess.run(['llama-server', '--version'], capture_output=True, text=True, timeout=10)
        ver = (ver.stdout + ver.stderr).strip()""","""        ver = 'smol_server ' + _sha(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'smol_server.py'))""")
sub('rag/ask.py',"parts = [SLOT_FORMAT, _sha(model),","model = os.path.join(model, 'model.safetensors') if os.path.isdir(model) else model\n    parts = [SLOT_FORMAT, _sha(model),")
sub('rag/ask.py',"num(os.environ.get('LLM_CTX', '2048'), '2048')","num(os.environ.get('LLM_CHAT_CTX', '4096'), '4096')")
print('patched')
