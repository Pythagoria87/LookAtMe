#!/usr/bin/env python3
"""Blind cannabis recall test (questions written 2026-12-08 from source topics BEFORE the import entries existed).
hit@3 = an expected substring occurs in one of the top-3 recalled aliases (trie.smart_recall, as llm ask uses it)."""
import os, sys, time, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recall_store as trie
Q = [
 [
  "What is myrcene?",
  [
   "myrcene"
  ]
 ],
 [
  "What is limonene?",
  [
   "limonene"
  ]
 ],
 [
  "What is beta-caryophyllene and how does it act on CB2 receptors?",
  [
   "caryophyllene"
  ]
 ],
 [
  "What is linalool?",
  [
   "linalool"
  ]
 ],
 [
  "What is pinene?",
  [
   "pinene"
  ]
 ],
 [
  "What is tetrahydrocannabivarin (THCV)?",
  [
   "tetrahydrocannabivarin",
   "thcv"
  ]
 ],
 [
  "What is cannabigerol?",
  [
   "cannabigerol",
   "cbg"
  ]
 ],
 [
  "What is delta-8-THC?",
  [
   "delta-8",
   "δ-8",
   "8-tetrahydrocannabinol",
   "δ8"
  ]
 ],
 [
  "What is the endocannabinoid 2-AG?",
  [
   "arachidonoylglycerol",
   "2-ag"
  ]
 ],
 [
  "What is anandamide?",
  [
   "anandamide"
  ]
 ],
 [
  "What is cannabinoid hyperemesis syndrome?",
  [
   "hyperemesis"
  ]
 ],
 [
  "What is cannabis use disorder?",
  [
   "use-disorder"
  ]
 ],
 [
  "Is cannabis used to treat nausea from chemotherapy?",
  [
   "nausea",
   "chemotherapy",
   "medical-cannabis",
   "dronabinol",
   "nabilone"
  ]
 ],
 [
  "What is Epidiolex?",
  [
   "epidiolex",
   "cannabidiol"
  ]
 ],
 [
  "What is nabiximols (Sativex)?",
  [
   "nabiximols",
   "sativex"
  ]
 ],
 [
  "When did Uruguay legalize cannabis?",
  [
   "uruguay"
  ]
 ],
 [
  "What is the legal status of cannabis in the Netherlands?",
  [
   "netherlands"
  ]
 ],
 [
  "Is cannabis legal in Thailand?",
  [
   "thailand"
  ]
 ],
 [
  "What are the cannabis laws in Colorado?",
  [
   "colorado"
  ]
 ],
 [
  "When did California legalize recreational cannabis?",
  [
   "california",
   "proposition-64",
   "prop-64"
  ]
 ],
 [
  "What was the Marihuana Tax Act of 1937?",
  [
   "marihuana-tax-act"
  ]
 ],
 [
  "How is cannabis scheduled under the Controlled Substances Act?",
  [
   "controlled-substances",
   "schedule",
   "rescheduling"
  ]
 ],
 [
  "What is the Single Convention on Narcotic Drugs?",
  [
   "single-convention"
  ]
 ],
 [
  "What is the Acapulco Gold strain?",
  [
   "acapulco-gold"
  ]
 ],
 [
  "What is the Charlotte's Web cannabis strain?",
  [
   "charlotte"
  ]
 ],
 [
  "What is an autoflowering cannabis plant?",
  [
   "autoflower"
  ]
 ],
 [
  "How is cannabis grown hydroponically?",
  [
   "hydropon",
   "cannabis-cultivation"
  ]
 ],
 [
  "What is sinsemilla?",
  [
   "sinsemilla"
  ]
 ],
 [
  "What is hashish and how is it made?",
  [
   "hashish",
   "hash"
  ]
 ],
 [
  "What was cannabis used for in ancient China?",
  [
   "history-of-cannabis",
   "china",
   "ancient"
  ]
 ],
 [
  "What is hempcrete?",
  [
   "hempcrete"
  ]
 ],
 [
  "What was Reefer Madness?",
  [
   "reefer-madness"
  ]
 ]
]
hits, ms, srcs = 0, [], {}
for q, keys in Q:
    t = time.perf_counter(); h, src = trie.smart_recall(q, k=3); ms.append((time.perf_counter() - t) * 1000)
    top = [(n.get('alias') or '') for n, _ in h[:3]]
    ok = any(k.lower() in a.lower() for k in keys for a in top); hits += ok; srcs[src] = srcs.get(src, 0) + 1
    print(('HIT ' if ok else 'MISS'), f'{src:18} {ms[-1]:6.0f}ms', q[:60], '->', top)
print(f'blind hit@3 = {hits}/{len(Q)}; median {statistics.median(ms):.0f} ms, max {max(ms):.0f} ms; sources {srcs}')
