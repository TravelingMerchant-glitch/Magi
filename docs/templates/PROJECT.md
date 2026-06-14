<!--
## How to Use

1. **Machine parsing** – extract the YAML frontmatter (between the `---` lines) using any YAML library.
2. **Human editing** – edit the YAML section directly, or use the markdown notes below for reference.
3. **Placeholders** – empty strings `""` represent blank lines/dashes from the original. Fill them with actual content.

## Example Parsing (Python)

```python
import yaml
with open('project.md', 'r') as f:
    content = f.read()
    frontmatter = content.split('---')[1]
    data = yaml.safe_load(frontmatter)
    print(data['project']['phases'][0]['todo_items'][0])  # first todo item of phase 1
-->
---
# ============================================
# PROJECT TEMPLATE - VERSION-0.1
# ============================================
# Converted from: project.md
# Preserves all sections: STATE (HIGH_LEVEL, MID_LEVEL, LOW_LEVEL, LINKS),
# DEPS, GOALS, PLANS, PHASES (1 & 2), DIFFS, and all file references.
# Empty placeholders (dashes, blank lines) become empty strings or arrays.
# ============================================

project:
  metadata:
    files:
      - path: "{''}/project.md"
        comment: "This file"
      - path: "{''}/docs"
      - path: "{''}/plan.md"
      - path: "{''}/TODO.md"
      - path: "{''}/components"
      - path: "{''}/requirements.txt"
      - path: "{''}/CHANGELOG.txt"
      - path: "{''}/COMMANDS.md"
      - path: "{''}/README.md"
      - path: "{''}/logs"
      - path: "{''}/main"
      - path: "{''}/src"
      - path: "{''}/tests"
      - path: "{''}/dist"

  state:
    high_level:
      label: "#[PROJECT ABSTRACT/PREAMBLE]"
      lines: ["", "", "", "", ""]   # original 5 dashes
    mid_level:
      label: "#[CURRENT CONTEXT,CONSTRAINTS,PHASE-NAMES & ACTIVE PHASE]"
      lines: ["", "", "", "", "", ""]  # original 6 dashes
    low_level:
      label: "#[STRATEGIES,METHODS,TODO-REFS]"
      lines: ["", "", "", "", "", "", "", ""]  # original 8 dashes
    links:
      label: "#[KEY_PATHS]"
      lines: ["", "", "", "", "", "", "", "", "", "", "", ""]  # 12 dashes

  deps:
    packages_stack_langs:
      label: "[PACKAGES/STACK/LANGS]"
      items: ["", "", "", ""]   # 4 dashes
    tools_scripts_debug_utils:
      label: "[TOOLS/SCRIPTS/DEBUG-UTILS]"
      items: ["", "", "", "", ""]  # 5 dashes

  goals:
    items:
      - id: "G1"
        description: ""
        subitems: [""]
      - id: "G2"
        description: ""
        subitems: [""]
      - id: "G3"
        description: ""
        subitems: [""]
      - id: "G4"
        description: ""
        subitems: [""]

  plans:
    active_plan:
      label: "#[ACTIVE_PLAN]"
      reference: "{'DOCS/TODO.MD'}"
      status: "[TODOS: N — N DONE, N PENDING, N OPEN]"
      lines: ["", "", "", ""]   # 4 dashes under the plan

  phases:
    - id: 1
      plan_description: ""          # originally empty after #[PLAN(S)]:
      todo_file: "-[FILE(S)]:['/<PATH>']"
      checklist:
        total: 0
        items: ["[none]"]
      todo_items:
        - id: "0.1"
          desc: ""
          lines: ""
          func_sig: ""
        - id: "0.2"
          desc: ""
          lines: ""
          func_sig: ""
        - id: "0.3"
          desc: ""
          lines: ""
          func_sig: ""
        - id: "0.4"
          desc: ""
          lines: ""
          func_sig: ""
        - id: "0.5"
          desc: ""
          lines: ""
          func_sig: ""
        - id: "0.6"
          desc: ""
          lines: ""
          func_sig: ""
        - id: "0.7"
          desc: ""
          lines: ""
          func_sig: ""
        - id: "0.8"
          desc: ""
          lines: ""
          func_sig: ""
        - id: "0.9"
          desc: ""
          lines: ""
          func_sig: ""
        - id: "1.0"
          desc: ""
          lines: ""
          func_sig: ""

    - id: 2
      plan_description: ""
      todo_file: "-[FILE(S)]:['/<PATH>']"
      checklist:
        total: 0
        items: ["[none]"]
      todo_items:
        - id: "0.1"
          desc: ""
          lines: ""
          func_sig: ""
        - id: "0.2"
          desc: ""
          lines: ""
          func_sig: ""
        - id: "0.3"
          desc: ""
          lines: ""
          func_sig: ""
        - id: "0.4"
          desc: ""
          lines: ""
          func_sig: ""
        - id: "0.5"
          desc: ""
          lines: ""
          func_sig: ""
        - id: "0.6"
          desc: ""
          lines: ""
          func_sig: ""
        - id: "0.7"
          desc: ""
          lines: ""
          func_sig: ""
        - id: "0.8"
          desc: ""
          lines: ""
          func_sig: ""
        - id: "0.9"
          desc: ""
          lines: ""
          func_sig: ""
        - id: "1.0"
          desc: ""
          lines: ""
          func_sig: ""

  diffs:
    label: "(NEW/MODIFY/REMOVE) #[DIFF-LOGS: 'LOGS/CHANGELOG.TXT'] #[LATEST_DIFF: DATE | TIME]"
    entries:
      - header: "-"
        lines: ["", "", "", ""]
      - header: "-"
        lines: ["", ""]
    events:
      - id: "EVENT:001"
        tests:
          - "TESTS/"
          - "TESTS/"
          - "TESTS/"
          - "TESTS/"
          - "TESTS/"
      - id: "EVENT:002"
        passing_tests: "N TESTS PASSING AS OF 20##-##-##"

---
