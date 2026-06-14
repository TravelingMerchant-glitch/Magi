#!/usr/bin/env python3
import json
from pathlib import Path
mm = Path('/home/commander/Desktop/Magi/docs/plans/explore/ast_map/module_map.json')
out = Path('/home/commander/Desktop/Magi/docs/plans/explore/ast_map')
mmj = json.load(mm.open())

# module_dependencies.json: map module -> imports (first-level)
mod_deps = {}
for mod,info in mmj.items():
    mod_deps[mod]={
        'imports': sorted(list(set(info.get('imports',[])))),
        'from_imports': sorted(list(set([m for m,_ in info.get('from_imports',[])])))
    }

with open(out/'module_dependencies.json','w') as f:
    json.dump(mod_deps,f,indent=2)

# COACH_SIGNAL_MAPPING.md: find modules that mention signal, coach, gate, arbiter
keywords = ['signal','coach','gate','arbiter','toy','poc','l1_l2','gating','gate_logic','cognitive']
matches = {}
for mod,info in mmj.items():
    text = ' '.join([mod, info.get('module',''), ' '.join(info.get('imports',[])), ' '.join(info.get('functions',[])), ' '.join(info.get('classes',[]))]).lower()
    for kw in keywords:
        if kw in text:
            matches.setdefault(kw, []).append(mod)

# consolidate modules that likely handle signals
signal_modules = set()
for kw in ['signal','coach','arbiter','gating','gate_logic','l1_l2']:
    for m in matches.get(kw,[]):
        signal_modules.add(m)

with open(out/'COACH_SIGNAL_MAPPING.md','w') as f:
    f.write('# Coach/Signal Mapping (auto-generated)\n\n')
    f.write('Detected modules likely related to coaching/signals/gating:\n\n')
    for m in sorted(signal_modules):
        f.write('- %s\n' % m)
    f.write('\n\nKeyword matches (full):\n')
    for k,v in sorted(matches.items()):
        f.write('\n## %s\n' % k)
        for m in sorted(set(v)):
            f.write('- %s\n' % m)

# Prepare SQL update statements for discovery_questions
# For each question id, match modules by keyword presence
question_keywords = {
  'q-router-files': ['router','uni_router','uni_router'],
  'q-router-interaction': ['router','uni_router','level1','level2'],
  'q-router-comparison': ['router','uni_router','hum_gpt','playground'],
  'q-embedding-flow': ['embed','jsonl','embedding'],
  'q-embeddings-source': ['embed','embedding','jsonl'],
  'q-toy-schema': ['toy','poc','poc/','dict_fetch'],
  'q-poc-toys': ['poc','toy','runtime_generation'],
  'q-dict-learn-games': ['dict','dictionary','dictgen','dict_fetch'],
  'q-coach-signal-impl': ['signal','cognitive','arbiter','coach'],
  'q-coach-peer-mapping': ['coach','peer','gate','gating'],
  'q-playground-structure': ['playground','sandbox','user','home'],
  'q-poc-toys': ['poc','toy','dict_fetch'],
  'q-reading-time-semantics': ['reading','reading time','reading_time','playground']
}

sql_updates = []
for qid, kws in question_keywords.items():
    found = set()
    for mod, info in mmj.items():
        text = ' '.join([mod, ' '.join(info.get('imports',[])), ' '.join(info.get('functions',[])), ' '.join(info.get('classes',[]))]).lower()
        for kw in kws:
            if kw.lower() in text:
                found.add(mod)
    # prepare single-line module list
    modules_str = ','.join(sorted(found))
    modules_str_escaped = modules_str.replace("'","''")
    sql = f"UPDATE discovery_questions SET context = 'modules:{modules_str_escaped}' WHERE id = '{qid}';"
    sql_updates.append(sql)

with open(out/'discovery_updates.sql','w') as f:
    f.write('\n'.join(sql_updates))

print('Wrote module_dependencies.json, COACH_SIGNAL_MAPPING.md, discovery_updates.sql to', out)
