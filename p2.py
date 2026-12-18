import os,sys
p=os.path.expanduser('~/llm/rag/ask.py'); s=open(p).read()
old="""        if retrieve.server_up(retrieve.CHAT_URL):
            via = 'http'
    except Exception:
        via = 'spawn'"""
new="""        if not retrieve.server_up(retrieve.CHAT_URL) and not args.no_server:  # SmolLM2 runs only in rag/smol_server.py: start it
            import subprocess
            subprocess.run([os.path.expanduser(os.environ.get('LLM_HOME', '~/llm')) + '/bin/llm-serve', 'start-chat'], stdout=sys.stderr)
        if retrieve.server_up(retrieve.CHAT_URL, timeout=2):
            via = 'http'
    except Exception:
        via = 'spawn'"""
assert old in s; s=s.replace(old,new); open(p,'w').write(s)
import re; print(re.search(r"def pick_template.*?\n(?:    .*\n)+", s).group(0)[:600])
