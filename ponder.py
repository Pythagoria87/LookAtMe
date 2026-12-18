"""ponder: the Plan-Expand-Compact controller (Ponder design), sized to need. It runs on EVERY response of dap's pipeline
(rag/pipeline.py): a normal turn is a one-section plan (no compaction); the deep pass (BigBrain) is the 4-section plan.
run(task, sections, prompt_fn, generate): expands one skeleton section at a time; after each section a two-pass compaction
(pass 1: summarize it; pass 2: dependency check - keep anchors later sections still need) folds it into a bounded rollup
(active anchors + recent surrogates + frozen rollups written once). A one-section response skips compaction.
Placeholder files in $LLM_HOME/run/ponder are always overwritten, never accumulate:
skeleton, compacted, raw_tail, active_output, chat_state (chat_state carries across turns)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llmconf as C
D = os.path.join(C.need('LLM_HOME'), 'run', 'ponder')
RECENT = 2   # surrogates kept verbatim before they freeze into the rollup

def _w(name, text):
    os.makedirs(D, exist_ok=True)
    with open(os.path.join(D, name), 'w', encoding='utf-8') as f: f.write(text)

def _chat(p):
    import core
    return core.prompt('You are a concise assistant.', p)

def state(**kv):
    """Fold values into the single overwritten chat_state placeholder; returns the state."""
    p = os.path.join(D, 'chat_state')
    try:
        st = json.load(open(p)) if os.path.exists(p) else {}
    except ValueError:
        st = {}
    st.update(kv); _w('chat_state', json.dumps(st))
    return st

def run(task, sections, prompt_fn, generate, n_predict=220, deep=False):
    _w('skeleton', json.dumps({'task': task, 'sections': sections}, indent=1))
    out, surrogates, frozen, anchors = [], [], '', []
    for i, sec in enumerate(sections):
        compacted = '\n'.join(filter(None, [frozen, *surrogates, ('Anchors: ' + '; '.join(anchors)) if anchors else '']))
        _w('compacted', compacted)
        text = generate(prompt_fn(sec, compacted), n_predict)
        text = text[0] if isinstance(text, tuple) else (text or '')
        out.append(text if len(sections) == 1 else f'## {sec}\n{text}'); _w('raw_tail', text); _w('active_output', '\n\n'.join(out))
        if len(sections) == 1 or i == len(sections) - 1: continue
        s = generate(_chat(f"Summarize in at most 2 sentences:\n{text}"), 80)                      # pass 1
        s = s[0] if isinstance(s, tuple) else s
        rest = ', '.join(sections[i + 1:])
        keep = generate(_chat(f"Later sections: {rest}.\nFrom this text, list at most 3 specific names or claims those sections "
                              f"will still need, separated by semicolons, nothing else:\n{text}"), 60)  # pass 2: dependency check
        keep = keep[0] if isinstance(keep, tuple) else keep
        anchors = [a.strip() for a in keep.split(';') if a.strip()][:6]
        surrogates.append(f'[{sec}] {s}')
        if len(surrogates) > RECENT: frozen = (frozen + ' ' + surrogates.pop(0)).strip()            # frozen rollup, written once
    result = '\n\n'.join(out)
    kv = dict(last_task=task[:300], last_anchors=anchors, last_sections=sections, last_answer_head=result[:300])
    if deep:
        kv['last_deep'] = {'task': task[:300], 'anchors': anchors}
    state(**kv)
    return result
