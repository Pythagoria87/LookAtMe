#!/usr/bin/env python3
"""llm chat: dap's ONLY user entry point to the local model. Every turn runs the one pipeline in rag/pipeline.py
(route -> grokthought recall -> prompt -> agent turn + tools -> Ponder; BigBrain deep pass on request; SCThinker timings).

  llm chat                      interactive chat (slash commands below)
  llm chat --once "question"    one turn, then exit ('llm ask "q"' is this)
  llm chat --once --deep A + B  one deep turn ('llm deep A + B' is this)
Deep runs only when asked: /deep A + B, 'llm deep', or a message starting with 'deep:', 'go deep on' or 'grokthought'.
Server: uses the chat server if up, else starts it (llm-serve start-chat); an interactive session stops what it started.
State-changing tools ask y/n in an interactive chat; one-shot turns need --yes (or DAP_YES=1).
On exit a session with >= 2 exchanges is summarised by the model and saved as a #3.2 note."""
import argparse, atexit, os, resource, signal, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llmconf as C, pipeline as P

# help: chat slash commands (read by 'llm help' and doctor.py; keep one "# help:" line per command)
SLASH_COMMANDS = (
    ('/quit', 'leave the chat (also /exit, Ctrl-D, or Ctrl-C at the prompt); saves a summary if the session had >= 2 exchanges'),  # help:
    ('/deep', 'BigBrain deep pass through Ponder: /deep A + B [+ C] (saved as a synthesis note; GT_SAVE=0 in config.env skips)'),  # help:
    ('/save', 'summarise the session now and save it as a #3.2 snippet'),  # help:
    ('/ctx', 'show the notes used for the last answer'),  # help:
    ('/clear', 'forget the conversation history (the session log is kept for the summary)'),  # help:
    ('/tools', 'list the tools dap can call (state-changing ones ask y/n first)'),  # help:
)
SLASH_NAMES = ' '.join(c for c, _ in SLASH_COMMANDS)


class Chat:
    def __init__(self, p):
        self.p, self.started, self.saved_upto = p, False, 0

    @staticmethod
    def confirm(desc):
        if not sys.stdin.isatty():
            return os.environ.get('DAP_YES') == '1'
        try:
            return input(f'allow {desc}? [y/N] ').strip().lower() in ('y', 'yes')
        except (EOFError, KeyboardInterrupt):
            return False

    def stop_server(self):
        if self.started:
            self.started = False
            subprocess.run([os.path.join(C.need('LLM_HOME'), 'bin', 'llm-serve'), 'stop-chat'], capture_output=True, text=True)
            print('chat: stopped the chat server I started', file=sys.stderr)

    def save_summary(self, min_ex=2):
        if len(self.p.log) - self.saved_upto < min_ex:
            print('chat: nothing to save (too short)')
            return
        try:
            import agent, time
            summ = self.p.summarize(self.saved_upto)
            if not summ:
                raise ValueError('empty summary')
            nid = agent.save_note(f"chat-{time.strftime('%Y%m%d-%H%M')} summary", summ, definition=summ[:300])
            self.saved_upto = len(self.p.log)
            print(f'chat: saved {nid}: {summ}')
        except Exception as e:
            print(f'chat: summary not saved ({type(e).__name__}: {str(e)[:100]})')

    def command(self, line):
        c = line.split()[0]
        if c == '/deep':
            self.say(line, deep=True)
        elif c == '/ctx':
            print(f'source: {self.p.last_source}')
            for l in self.p.last_ctx or ['(no notes)']:
                print('  ' + l)
        elif c == '/clear':
            self.p.history = []
            print('chat: history cleared')
        elif c == '/save':
            self.save_summary(min_ex=1)
        elif c == '/tools':
            for n, m in sorted(self.p.T.registry().items()):
                print(f"  {n:<12} {m.DESC}{' [asks y/n]' if m.CONFIRM else ''}")
        else:
            print('commands: ' + SLASH_NAMES)

    def say(self, line, deep=False):
        try:
            print(self.p.turn(line, deep=deep))
            print(f'  [{self.p.last_info}]', flush=True)
        except KeyboardInterrupt:
            print('\n(interrupted; turn dropped)')
        except Exception as e:
            print(f'chat: turn failed ({type(e).__name__}: {str(e)[:150]})')

    def run(self):
        tty = sys.stdin.isatty()
        self.started = P.ensure_server()
        print('chat ready. ' + SLASH_NAMES + ('' if tty else ' (stdin script)'), flush=True)
        while True:
            try:
                line = input('you> ' if tty else '').strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not tty and line:
                print(f'you> {line}')
            if not line:
                continue
            if line in ('/quit', '/exit'):
                break
            if line.startswith('/'):
                self.command(line)
            else:
                self.say(line)
        try:
            self.save_summary()
        except KeyboardInterrupt:
            print('\nchat: summary skipped')
        import retrieve
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        srv = ' '.join(f'{k}={v:.0f}MB' for k, v in retrieve.server_rss().items())
        print(f'# stats: turns={len(self.p.turn_ms)} ms={[round(x) for x in self.p.turn_ms]} chat.py_peak_rss={rss:.0f}MB server_rss: {srv or "-"}')


def main(argv=None):
    ap = argparse.ArgumentParser(description='dap chat: the one entry point (llm ask = --once, llm deep = --once --deep)')
    ap.add_argument('question', nargs='*', help='with --once: the question (or deep subjects A + B)')
    ap.add_argument('--once', action='store_true', help='answer one turn and exit')
    ap.add_argument('--deep', action='store_true', help='run the BigBrain deep pass (subjects separated by +)')
    ap.add_argument('--yes', '-y', action='store_true', help='allow state-changing tools without asking')
    ap.add_argument('--no-rag', action='store_true', help='no notes')
    ap.add_argument('--no-agent', action='store_true', help='plain model turn, no tools')
    ap.add_argument('--retrieval', choices=['trie', 'hybrid'], default='trie')
    ap.add_argument('--k', type=int, default=None, help='notes to recall')
    ap.add_argument('--show-context', action='store_true', help='print the prompt to stderr')
    a = ap.parse_args(argv)
    if a.yes:
        os.environ['DAP_YES'] = '1'
    once = a.once or bool(a.question)
    p = P.Pipeline(confirm=(lambda d: True) if a.yes else (Chat.confirm if not once else None), rag=not a.no_rag,
                   agent_on=not a.no_agent, retrieval=a.retrieval, k=a.k, show_context=a.show_context)
    if once:
        q = ' '.join(a.question).strip()
        if not q:
            ap.error('question required')
        P.ensure_server()   # a one-shot turn leaves the server running (next turn is fast)
        print(p.turn(q, deep=a.deep))
        print(f'[{p.last_info}]', file=sys.stderr)
        return
    c = Chat(p)
    atexit.register(c.stop_server)
    for sig in (signal.SIGTERM, signal.SIGHUP):  # session closed: still stop what we started
        signal.signal(sig, lambda *_: sys.exit(1))
    c.run()

if __name__ == '__main__':
    main()
