#!/usr/bin/env python3
"""dap's ONE pipeline (Douglas, 2026-12-16). Every user query, from 'llm chat' (the only entry point; 'llm ask' and 'llm deep'
are one-shot aliases into it), takes this path, in this order (STAGES):

  parse_route   deep wording (/deep, 'deep:', 'go deep on', 'grokthought') + script routing of obvious tool intents (tools.route)
  retrieval     grokthought v3 store: recall_store -> gt3.smart_recall (SCThinker retcache when promoted); deep: gt3 considerations walk
  prompt_build  constant cached system prefix (agent.TOOL_SYSTEM, slot 0) + history + notes + question, fitted to DAP_PROMPT_BUDGET
  agent         one model turn + at most one tool call (agent.run_turn; tools from ~/llm/tools)
  ponder        Ponder (Plan-Expand-Compact) controls every response: 1 section normally, the 4 deep sections for the deep pass;
                writes run/ponder/{skeleton,compacted,raw_tail,active_output,chat_state} (overwritten, never accumulated)
  deep          BigBrain deep pass, only when the user asks for it: considerations -> Ponder (Thesis, Tensions, Synthesis,
                Open questions) -> synthesis note (GT_SAVE). Douglas's next message after a deep answer is kept in chat_state
                as its feedback (BigBrain learns only from his follow-up critique).
SCThinker: scthinker_speedup.begin/lap/end wraps every request (one record per turn, kind 'chat'); core.run_llm_http marks
llm_http, agent marks tool_exec, smol_server.py reports server steps.
No automatic quick/deep router and no model handoffs: deep runs only on the user's explicit request."""
import os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llmconf as C, core
SP = core.SP

STAGES = ('parse_route', 'retrieval', 'prompt_build', 'agent', 'ponder', 'deep')
SYSTEM_RAG = ("You are a concise assistant. Answer from the notes when they are relevant. "
              "If the notes do not cover the question, say so and then give your best brief answer.")
SYSTEM_BARE = "You are a concise assistant. Answer the question in a few sentences."
DEEP_RE = re.compile(r'^\s*(?:/deep\b|deep\s*:|go deep (?:on|into)\b|grokthought\b)\s*(.*)$', re.I | re.S)
DEEP_SECTIONS = ['Thesis', 'Tensions', 'Synthesis', 'Open questions']
DEEP_TARGET = 'find what is new: new to Douglas, new to his notes, or new to the world'   # BigBrain targeting value (Ponder skeleton)

def deep_request(msg):
    """Explicit deep wording -> the subjects text, else None."""
    m = DEEP_RE.match(msg or '')
    return m.group(1).strip() if m else None

def split_subjects(text):
    return [s.strip() for s in (text or '').split('+') if s.strip()]

def ensure_server():
    """Start the chat server if it is down. Returns True when this call started it."""
    import retrieve, subprocess
    if retrieve.server_up(retrieve.CHAT_URL):
        return False
    print('dap: starting the model server (first turn loads the model)...', file=sys.stderr, flush=True)
    r = subprocess.run([os.path.join(C.need('LLM_HOME'), 'bin', 'llm-serve'), 'start-chat'], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit('dap: could not start the chat server:\n' + (r.stderr or r.stdout)[-300:])
    return True

def generate(prompt, n):
    return core.run_llm_http(prompt, n_predict=n)

def ntok(text):
    try:
        import retrieve
        return len(retrieve.http_json(retrieve.CHAT_URL + '/tokenize', {'content': text}, timeout=10)['tokens'])
    except Exception:
        return int(len(text) / 3) + 1

def ponder_stage(task, sections, write_fn, prompt_fn=None, n=None):
    """Ponder runs every response. write_fn(section, prompt) -> text expands one section."""
    import ponder
    return ponder.run(task, sections, prompt_fn or (lambda sec, compacted: sec), lambda p, _n: write_fn(p), n_predict=n or C.knobs()['ponder_n'])

def deep_stage(subjects, save=None, gen=None):
    """BigBrain deep pass over the grokthought store (also what gt3.deep / 'gt deep' call)."""
    import gt3
    save = (C.need('GT_SAVE') != '0') if save is None else save
    gen = gen or (lambda p, n: core.run_llm_http(p, n_predict=n, temperature=0.7)[0])
    t0 = time.time()
    seeds, cons = gt3.considerations(subjects)
    SP.lap('retrieval', method='deep')
    S = gt3.Store.get()
    seeds_ev = [(S.note(S.ids[v]), [S.note(S.ids[v])['title']]) for ss in seeds for v in ss[:1]]
    ev = '\n'.join(f"- {x['title']}: {(x.get('definition') or x['body'])[:220]} (path: {' > '.join(p[:5])})" for x, p in seeds_ev + cons)
    subj = ' + '.join(subjects)
    def prompt_fn(sec, compacted):
        return core.prompt(f"You write one section of a profound formulation about {subj}, drawing on the evidence notes and their "
                           f"link paths. Be concrete; cite note titles.",
                           f"Evidence:\n{ev}\n\nEarlier sections (compacted):\n{compacted or '(none)'}\n\nWrite the section '{sec}' in 3-5 sentences.")
    SP.lap('prompt_build')
    k = C.knobs()['ponder_n']
    import ponder
    text = ponder.run(f'grokthought {subj} ({DEEP_TARGET})', DEEP_SECTIONS, prompt_fn, gen, n_predict=k, deep=True)
    SP.lap('ponder')
    if save:
        nid = gt3.save_synthesis(subjects, text, [x['id'] for x, _ in cons] + [S.ids[n] for ss in seeds for n in ss])
        print(f'saved: {nid}', file=sys.stderr)
    print(f'deep: {len(cons)} considerations, {time.time() - t0:.0f} s', file=sys.stderr)
    SP.lap('deep')
    return text


class Pipeline:
    def __init__(self, confirm=None, rag=True, agent_on=True, retrieval='trie', k=None, show_context=False, echo_stats=None):
        import tools as T
        self.T = T
        self.confirm = confirm
        self.rag, self.agent_on, self.retrieval, self.k, self.show_context = rag, agent_on, retrieval, k, show_context
        self.history, self.log = [], []          # rolling window / whole session [(user, answer)]
        self.last_ctx, self.last_source = [], 'none'
        self.turn_ms = []
        self.after_deep = False

    # ---- retrieval ----
    def _hybrid(self, q):
        import retrieve
        return retrieve.hybrid(q, k=max(1, self.k or retrieve.DEFAULT_K), min_rrf=retrieve.MIN_RRF, min_score=retrieve.MIN_SCORE)

    def recall(self, msg):
        import recall_store as R
        if self.retrieval == 'hybrid':
            hits, source = SP.memo_recall(lambda q, **_k: self._hybrid(q), msg, mode='hybrid'), 'hybrid'
        else:
            hits, source = SP.memo_recall(R.smart_recall, msg, k=max(1, self.k or R.K), fallback=True, hybrid=self._hybrid)
            if source == 'none' and self.history:   # follow-up like "what hormone causes it?": add the previous question
                hits, source = R.smart_recall(self.history[-1][0] + ' ' + msg, k=max(1, self.k or R.K), fallback=True, hybrid=self._hybrid)
                if hits:
                    source += '(+prev)'
        lines, _ = core.build_context(hits or [])
        return lines, source or 'none'

    # ---- prompt ----
    def build(self, lines, msg, skill):
        kn = C.knobs()
        hist, lines = list(self.history[-kn['max_ex']:]), list(lines)
        while True:
            if not self.rag:
                instr, body = SYSTEM_BARE, msg
            elif lines:
                instr, body = SYSTEM_RAG, 'Notes:\n' + '\n'.join(lines) + '\n\nQuestion: ' + msg
            else:
                instr, body = C.NO_NOTES, msg
            if not self.agent_on:   # bare model turn: the instruction is the system turn
                return core.prompt(instr, body, hist), hist, lines
            user = instr + '\n\n' + (('Skill: ' + skill + '\n\n') if skill else '') + body
            p = core.prompt(core.cache_system(), user, hist)
            if not hist and len(lines) <= 1:
                return p, hist, lines
            if ntok(p) <= kn['budget']:
                return p, hist, lines
            if hist:
                hist = hist[1:]
            elif len(lines) > 1:
                lines = lines[:-1]
            else:
                return p, hist, lines

    # ---- one turn: the whole pipeline ----
    def turn(self, msg, deep=False):
        SP.begin('chat', msg)
        t0 = time.perf_counter()
        info = ''
        try:
            import ponder
            if self.after_deep:   # BigBrain feedback: Douglas's follow-up to a deep answer, kept verbatim for the next deep pass
                ponder.state(deep_feedback=msg[:600]); self.after_deep = False
            d = deep_request(msg)
            if deep or d is not None:
                subs = split_subjects(d if d is not None else msg)
                SP.lap('parse_route', deep=True)
                if not subs:
                    return 'deep: name one or more subjects, e.g. /deep sleep + memory'
                answer = deep_stage(subs)
                self.after_deep = True
                info = f'deep {len(subs)} subjects'
            else:
                routed = self.T.route(msg) if self.agent_on else None
                SP.lap('parse_route')
                if routed:
                    name, rargs = routed
                    print(f'tool: {name} (routed)', file=sys.stderr, flush=True)
                    answer = ponder_stage(msg, ['Answer'], lambda _p: self.T.handle_routed(name, rargs, msg, generate, self.confirm))
                    SP.lap('agent', routed=name)
                    info = f'tool {name} (routed)'
                else:
                    lines, source = self.recall(msg) if self.rag else ([], 'off')
                    SP.lap('retrieval', embed_ms=SP.embed_ms(), method=source)
                    skill = self.T.skill_for(msg) if self.agent_on else ''
                    prompt, hist, lines = self.build(lines, msg, skill)
                    self.last_ctx, self.last_source = lines, source
                    SP.lap('prompt_build')
                    if self.show_context:
                        print('# prompt\n' + prompt, file=sys.stderr)
                    def write(_p):
                        if not self.agent_on:
                            return generate(prompt, C.knobs()['n_follow'])[0]
                        import agent
                        return agent.run_turn(prompt, generate, self.confirm)[0]
                    answer = ponder_stage(msg, ['Answer'], write)
                    SP.lap('agent')
                    info = f'{source}, {len(lines)} notes, history {len(hist)}'
            answer = (answer or '').strip() or '(no answer)'
            self.history = (self.history + [(msg, answer)])[-C.knobs()['max_ex']:]
            self.log.append((msg, answer))
            return answer
        finally:
            dt = time.perf_counter() - t0
            self.turn_ms.append(dt * 1000)
            self.last_info = f'{info}, turn {dt:.1f} s' if info else f'turn {dt:.1f} s'
            SP.end()
            try:
                import embsvc; embsvc.release()   # embedding server per use: stop it after each turn
            except Exception:
                pass

    # ---- session summary (chat exit, /save) ----
    def summarize(self, since=0):
        ex = self.log[since:]
        text = '\n'.join(f'User: {u[:300]}\nAssistant: {a[:300]}' for u, a in ex[-8:])
        system = ('Summarize this conversation in 1 to 3 plain sentences. Start with the main topic. '
                  'Include any facts the user stated. No preamble, no lists.')
        out, _ = core.run_llm_http(core.prompt(system, text), n_predict=C.knobs()['summary_n'])
        return ' '.join(out.replace('ANSWER:', '').split())
