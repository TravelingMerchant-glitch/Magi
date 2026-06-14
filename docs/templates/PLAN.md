<!--
# Human-Readable PLAN Document

This document contains machine-parsable PLAN data in the YAML frontmatter below.

## How to Use This File

1. **Machine Parsing**: Extract the YAML frontmatter using any YAML parser
2. **Human Reading**: The markdown below is easy to read and edit
3. **Editing**: Update the YAML section to change structured data

### Example Parsing Commands

**Python**:
```python
import yaml
with open('<name>-PLAN.md', 'r') as f:
    content = f.read()
    # Extract frontmatter (between --- and ---)
    frontmatter = content.split('---')[1]
    data = yaml.safe_load(frontmatter)
-->
---
todo:
  version: "1.0"
  
  phases:
    # ==================== PHASE MAIN: DEFINE|PLAN ====================
    - id: 1
      name: "define|plan"
      plans:
        - path: "/path/*.md|txt|json"
      desc: ""
      cmd: ""
      todo_items:
        - id: "0.1"
          desc: ""
          lines: ""
        - id: "0.2"
          desc: ""
        - id: "0.3"
          desc: ""
        - id: "0.4"
          desc: ""
        - id: "0.5"
          desc: ""
        - id: "0.6"
          desc: ""
        - id: "0.7"
          desc: ""
        - id: "0.8"
          desc: ""
        - id: "0.9"
          desc: ""
        - id: "1.0"
          desc: "Checklist."
    
    # ==================== PHASE 2: EXPLORE|MAP ====================
    - id: 2
      name: "explore|map"
      plans:
        - path: "/path/*.md|txt|json"
      desc: ""
      cmd: ""
      files:
        - path: "/path"
      todo_items:
        - id: "0.1"
          desc: ""
          lines: ""
        - id: "0.2"
          desc: ""
        - id: "0.3"
          desc: ""
        - id: "0.4"
          desc: ""
        - id: "0.5"
          desc: ""
        - id: "0.6"
          desc: ""
        - id: "0.7"
          desc: ""
        - id: "0.8"
          desc: ""
        - id: "0.9"
          desc: ""
        - id: "1.0"
          desc: "Checklist."
    
    # ==================== PHASE 3: SPEC|IMPLEMENT ====================
    - id: 3
      name: "spec|implement"
      plans:
        - path: "/path/*.md|txt|json"
      desc: ""
      cmd: ""
      files:
        - path: "/path"
      todo_items:
        - id: "0.1"
          desc: ""
          lines: ""
        - id: "0.2"
          desc: ""
        - id: "0.3"
          desc: ""
        - id: "0.4"
          desc: ""
        - id: "0.5"
          desc: ""
        - id: "0.6"
          desc: ""
        - id: "0.7"
          desc: ""
        - id: "0.8"
          desc: ""
        - id: "0.9"
          desc: ""
        - id: "1.0"
          desc: ""
    
    # ==================== PHASE 4: TEST|DEBUG ====================
    - id: 4
      name: "test|debug"
      plans:
        - path: "/path/*.md|txt|json"
      desc: ""
      cmd: ""
      files:
        - path: "/path"
      todo_items:
        - id: "0.1"
          desc: ""
          lines: ""
        - id: "0.2"
          desc: ""
        - id: "0.3"
          desc: ""
        - id: "0.4"
          desc: ""
        - id: "0.5"
          desc: ""
        - id: "0.6"
          desc: ""
        - id: "0.7"
          desc: ""
        - id: "0.8"
          desc: ""
        - id: "0.9"
          desc: ""
        - id: "1.0"
          desc: "Checklist."

---
