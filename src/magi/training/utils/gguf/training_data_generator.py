#!/usr/bin/env python3
"""
Training Data Generator for OpenCode Tools
Generates comprehensive training data for all tool scenarios
"""

import json
from typing import List, Dict, Any
from pathlib import Path
import random

class TrainingDataGenerator:
    """Generate comprehensive training data for tool usage"""

    def __init__(self):
        self.tools_schemas = self._load_tool_schemas()

    def _load_tool_schemas(self) -> Dict[str, Any]:
        """Load OpenCode tool schemas"""
        return {
            "file_read": {
                "description": "Read contents of a file",
                "parameters": ["file_path", "start_line", "end_line"],
                "required": ["file_path"]
            },
            "file_write": {
                "description": "Create or overwrite a file with content",
                "parameters": ["file_path", "content", "create_dirs"],
                "required": ["file_path", "content"]
            },
            "file_edit": {
                "description": "Edit file by replacing text",
                "parameters": ["file_path", "old_text", "new_text"],
                "required": ["file_path", "old_text", "new_text"]
            },
            "file_search": {
                "description": "Search for files by name pattern",
                "parameters": ["pattern", "path", "max_results", "case_sensitive"],
                "required": ["pattern"]
            },
            "file_delete": {
                "description": "Delete a file",
                "parameters": ["file_path"],
                "required": ["file_path"]
            },
            "file_copy": {
                "description": "Copy a file to new location",
                "parameters": ["source_path", "dest_path"],
                "required": ["source_path", "dest_path"]
            },
            "file_move": {
                "description": "Move a file to new location",
                "parameters": ["source_path", "dest_path"],
                "required": ["source_path", "dest_path"]
            },
            "directory_list": {
                "description": "List directory contents",
                "parameters": ["path", "recursive", "show_hidden"],
                "required": []
            },
            "grep_search": {
                "description": "Search for text pattern in files",
                "parameters": ["pattern", "path", "file_pattern"],
                "required": ["pattern"]
            },
            "bash_execute": {
                "description": "Execute bash command",
                "parameters": ["command", "cwd"],
                "required": ["command"]
            },
            "git_operations": {
                "description": "Git operations",
                "parameters": ["operation", "args"],
                "required": ["operation"]
            },
            "system_info": {
                "description": "Get system information",
                "parameters": [],
                "required": []
            },
            "process_manage": {
                "description": "Manage system processes",
                "parameters": ["operation", "pattern", "pid"],
                "required": ["operation"]
            },
            "web_search": {
                "description": "Search the web",
                "parameters": ["query", "max_results"],
                "required": ["query"]
            },
            "web_fetch": {
                "description": "Fetch web content",
                "parameters": ["url", "extract_text"],
                "required": ["url"]
            },
            "code_analyze": {
                "description": "Analyze code structure",
                "parameters": ["file_path", "language"],
                "required": ["file_path"]
            },
            "change_directory": {
                "description": "Change working directory",
                "parameters": ["path"],
                "required": ["path"]
            }
        }

    def generate_conversation_flow(self, scenario: str) -> List[Dict[str, str]]:
        """Generate a conversation flow for a given scenario"""
        flows = {
            "file_analysis": self._file_analysis_flow(),
            "code_review": self._code_review_flow(),
            "system_inspection": self._system_inspection_flow(),
            "web_research": self._web_research_flow(),
            "multi_tool_workflow": self._multi_tool_workflow(),
            "git_workflow": self._git_workflow(),
            "debug_session": self._debug_session_flow(),
            "project_setup": self._project_setup_flow()
        }

        return flows.get(scenario, [])

    def _file_analysis_flow(self) -> List[Dict[str, str]]:
        """File analysis conversation flow"""
        return [
            {"role": "user", "content": "Find all Python files in the project and analyze their structure"},
            {"role": "assistant", "content": '{"type":"tool_call","name":"file_search","args":{"pattern":"*.py","path":".","max_results":5}}'},
            {"role": "system", "content": '{"success":true,"output":"main.py\\nutils.py\\nconfig.py","data":{"matches":3}}'},
            {"role": "assistant", "content": '{"type":"tool_call","name":"file_read","args":{"file_path":"main.py"}}'},
            {"role": "system", "content": '{"success":true,"output":"import sys\\ndef main():\\n    print(\\"Hello\\")\\nif __name__ == \\"__main__\\":\\n    main()"}'},
            {"role": "assistant", "content": '{"type":"tool_call","name":"code_analyze","args":{"file_path":"main.py","language":"python"}}'},
            {"role": "system", "content": '{"success":true,"output":"Code Analysis (python):\\nLines: 6\\nFunctions: 1\\nClasses: 0\\nImports: 1","data":{"lines":6,"functions":1}}'},
            {"role": "assistant", "content": "Found 3 Python files. main.py has 6 lines with 1 function (main) and 1 import. The structure looks clean."}
        ]

    def _code_review_flow(self) -> List[Dict[str, str]]:
        """Code review conversation flow"""
        return [
            {"role": "user", "content": "Review the utils.py file for any issues or TODOs"},
            {"role": "assistant", "content": '{"type":"tool_call","name":"file_read","args":{"file_path":"utils.py"}}'},
            {"role": "system", "content": '{"success":true,"output":"def calculate(x):\\n    return x * 2\\n\\ndef process_data(data):\\n    # TODO: implement this\\n    pass"}'},
            {"role": "assistant", "content": '{"type":"tool_call","name":"grep_search","args":{"pattern":"TODO|FIXME|XXX","path":".","file_pattern":"*.py"}}'},
            {"role": "system", "content": '{"success":true,"output":"utils.py:4:    # TODO: implement this\\nconfig.py:15:    # FIXME: hardcoded value","data":{"matches":2}}'},
            {"role": "assistant", "content": "Found 2 issues in the codebase:\\n1. utils.py line 4: TODO - process_data() needs implementation\\n2. config.py line 15: FIXME - hardcoded value needs to be configurable"}
        ]

    def _system_inspection_flow(self) -> List[Dict[str, str]]:
        """System inspection conversation flow"""
        return [
            {"role": "user", "content": "Check system resources and show me what Python processes are running"},
            {"role": "assistant", "content": '{"type":"tool_call","name":"system_info","args":{}}'},
            {"role": "system", "content": '{"success":true,"output":"System Information:\\nCPU: 25% (8 cores)\\nMemory: 8.5GB / 16.0GB (53%)\\nDisk: 120GB / 512GB (23%)\\nPlatform: Linux 6.8","data":{"cpu_percent":25,"memory_percent":53}}'},
            {"role": "assistant", "content": '{"type":"tool_call","name":"process_manage","args":{"operation":"list","pattern":"python"}}'},
            {"role": "system", "content": '{"success":true,"output":"PID 1234: python3 main.py (CPU: 15%, MEM: 2.5%)\\nPID 5678: python script.py (CPU: 5%, MEM: 1.8%)","data":{"count":2}}'},
            {"role": "assistant", "content": "System status: CPU at 25%, Memory 8.5GB/16GB (53%), Disk 120GB/512GB (23%). Found 2 Python processes using 20% CPU combined."}
        ]

    def _web_research_flow(self) -> List[Dict[str, str]]:
        """Web research conversation flow"""
        return [
            {"role": "user", "content": "Find information about Python async best practices"},
            {"role": "assistant", "content": '{"type":"tool_call","name":"web_search","args":{"query":"Python async await best practices","max_results":3}}'},
            {"role": "system", "content": '{"success":true,"output":"• Real Python - Async IO Best Practices\\n  Comprehensive guide to asyncio...\\n  Source: https://realpython.com/async-io-python\\n\\n• Python Docs - Asyncio\\n  Official documentation...","data":{"result_count":3}}'},
            {"role": "assistant", "content": '{"type":"tool_call","name":"web_fetch","args":{"url":"https://realpython.com/async-io-python","extract_text":true}}'},
            {"role": "system", "content": '{"success":true,"output":"Async IO Best Practices:\\n1. Use async/await syntax\\n2. Avoid blocking calls\\n3. Use asyncio.gather() for concurrent tasks...","data":{"size":2500}}'},
            {"role": "assistant", "content": "Found comprehensive information on Python async best practices. Key points: use async/await syntax, avoid blocking calls, and use asyncio.gather() for concurrent tasks."}
        ]

    def _multi_tool_workflow(self) -> List[Dict[str, str]]:
        """Complex multi-tool workflow"""
        return [
            {"role": "user", "content": "Set up a new Python project with git"},
            {"role": "assistant", "content": '{"type":"tool_call","name":"bash_execute","args":{"command":"mkdir -p myproject/src myproject/tests myproject/docs"}}'},
            {"role": "system", "content": '{"success":true,"output":""}'},
            {"role": "assistant", "content": '{"type":"tool_call","name":"file_write","args":{"file_path":"myproject/README.md","content":"# My Project\\n\\nA new Python project.\\n\\n## Setup\\n\\npip install -r requirements.txt"}}'},
            {"role": "system", "content": '{"success":true,"output":"File written successfully: myproject/README.md"}'},
            {"role": "assistant", "content": '{"type":"tool_call","name":"file_write","args":{"file_path":"myproject/requirements.txt","content":"# Project dependencies\\n"}}'},
            {"role": "system", "content": '{"success":true,"output":"File written successfully: myproject/requirements.txt"}'},
            {"role": "assistant", "content": '{"type":"tool_call","name":"change_directory","args":{"path":"myproject"}}'},
            {"role": "system", "content": '{"success":true,"output":"Changed directory to: myproject"}'},
            {"role": "assistant", "content": '{"type":"tool_call","name":"git_operations","args":{"operation":"init"}}'},
            {"role": "system", "content": '{"success":true,"output":"Initialized empty Git repository in myproject/.git/"}'},
            {"role": "assistant", "content": "Project setup complete! Created directory structure, added README.md and requirements.txt, and initialized git repository."}
        ]

    def _git_workflow(self) -> List[Dict[str, str]]:
        """Git workflow conversation"""
        return [
            {"role": "user", "content": "Show me the git status and recent commits"},
            {"role": "assistant", "content": '{"type":"tool_call","name":"git_operations","args":{"operation":"status"}}'},
            {"role": "system", "content": '{"success":true,"output":" M src/main.py\\n M src/utils.py\\n?? new_file.txt"}'},
            {"role": "assistant", "content": '{"type":"tool_call","name":"git_operations","args":{"operation":"log","limit":5}}'},
            {"role": "system", "content": '{"success":true,"output":"a1b2c3d Fix bug in utils\\nd4e5f6g Add new feature\\ng7h8i9j Update docs\\ni9j0k1l Initial commit"}'},
            {"role": "assistant", "content": "Git status shows:\\n- Modified: src/main.py, src/utils.py\\n- Untracked: new_file.txt\\n\\nRecent commits:\\n- a1b2c3d: Fix bug in utils\\n- d4e5f6g: Add new feature\\n- g7h8i9j: Update docs"}
        ]

    def _debug_session_flow(self) -> List[Dict[str, str]]:
        """Debugging session flow"""
        return [
            {"role": "user", "content": "I'm getting an error in my script, help me debug it"},
            {"role": "assistant", "content": '{"type":"tool_call","name":"bash_execute","args":{"command":"python main.py"}}'},
            {"role": "system", "content": '{"success":false,"output":"","error":"Traceback (most recent call last):\\n  File \\"main.py\\", line 15\\n    def process(data\\nSyntaxError: invalid syntax"}'},
            {"role": "assistant", "content": '{"type":"tool_call","name":"file_read","args":{"file_path":"main.py","start_line":10,"end_line":20}}'},
            {"role": "system", "content": '{"success":true,"output":"10: import utils\\n11: \\n12: def main():\\n13:     data = [1,2,3]\\n14:     \\n15: def process(data\\n16:     return data * 2\\n17: \\n18: if __name__ == \\"__main__\\":\\n19:     main()"}'},
            {"role": "assistant", "content": "Found the issue! Line 15 is missing a closing parenthesis. The function definition should be `def process(data):` not `def process(data`"},
            {"role": "assistant", "content": '{"type":"tool_call","name":"file_edit","args":{"file_path":"main.py","old_text":"def process(data","new_text":"def process(data):"}}'},
            {"role": "system", "content": '{"success":true,"output":"File edited successfully"}'},
            {"role": "assistant", "content": "Fixed! Added the missing closing parenthesis and colon."}
        ]

    def _project_setup_flow(self) -> List[Dict[str, str]]:
        """Project setup flow"""
        return [
            {"role": "user", "content": "Create a complete Python package structure"},
            {"role": "assistant", "content": '{"type":"tool_call","name":"bash_execute","args":{"command":"mkdir -p mypackage/mypackage mypackage/tests mypackage/docs"}}'},
            {"role": "system", "content": '{"success":true,"output":""}'},
            {"role": "assistant", "content": '{"type":"tool_call","name":"file_write","args":{"file_path":"mypackage/setup.py","content":"from setuptools import setup, find_packages\\n\\nsetup(\\n    name=\\"mypackage\\",\\n    version=\\"0.1.0\\",\\n    packages=find_packages(),\\n)"}}'},
            {"role": "system", "content": '{"success":true,"output":"File written successfully"}'},
            {"role": "assistant", "content": '{"type":"tool_call","name":"file_write","args":{"file_path":"mypackage/mypackage/__init__.py","content":"__version__ = \\"0.1.0\\""}}'},
            {"role": "system", "content": '{"success":true,"output":"File written successfully"}'},
            {"role": "assistant", "content": '{"type":"tool_call","name":"file_write","args":{"file_path":"mypackage/.gitignore","content":"__pycache__/\\n*.pyc\\n*.pyo\\n*.egg-info/\\ndist/\\nbuild/"}}'},
            {"role": "system", "content": '{"success":true,"output":"File written successfully"}'},
            {"role": "assistant", "content": "Package structure created! Set up directories, setup.py, __init__.py, and .gitignore for a complete Python package."}
        ]

    def generate_error_recovery_examples(self) -> List[Dict[str, Any]]:
        """Generate examples of handling errors gracefully"""
        examples = []

        # File not found recovery
        examples.append({
            "conversation": [
                {"role": "user", "content": "Read the config file"},
                {"role": "assistant", "content": '{"type":"tool_call","name":"file_read","args":{"file_path":"config.yaml"}}'},
                {"role": "system", "content": '{"success":false,"error":"File not found: config.yaml"}'},
                {"role": "assistant", "content": "The config file doesn't exist. Let me search for any config files."},
                {"role": "assistant", "content": '{"type":"tool_call","name":"file_search","args":{"pattern":"config*","path":"."}}'},
                {"role": "system", "content": '{"success":true,"output":"config.json\\nconfig.ini"}'},
                {"role": "assistant", "content": "I found config.json and config.ini instead. Which one should I read?"}
            ]
        })

        # Permission denied recovery
        examples.append({
            "conversation": [
                {"role": "user", "content": "Delete the old log file"},
                {"role": "assistant", "content": '{"type":"tool_call","name":"file_delete","args":{"file_path":"old.log"}}'},
                {"role": "system", "content": '{"success":false,"error":"Permission denied: old.log"}'},
                {"role": "assistant", "content": "Can't delete old.log due to permissions. You may need to run with elevated privileges or check file ownership."}
            ]
        })

        return examples

    # T27: Standard GGUF/Ollama tool_calls format training flows
    def generate_tool_call_flow(self) -> List[Dict[str, Any]]:
        """Generate training examples in standard GGUF/Ollama tool_calls format.

        Uses the OpenAI-compatible format expected by llama.cpp/Ollama:
          assistant turn: {"role": "assistant", "tool_calls": [{"type": "function",
                          "function": {"name": "...", "arguments": {...}}}]}
          tool result:    {"role": "tool", "name": "...", "content": "..."}
        """
        examples = []

        # Example 1: single tool call — file read
        examples.append({
            "scenario": "tool_call_file_read",
            "format": "ollama_tool_calls",
            "conversation": [
                {"role": "system", "content": "You are a helpful assistant with access to file system tools."},
                {"role": "user", "content": "What is in requirements.txt?"},
                {"role": "assistant", "tool_calls": [
                    {"type": "function", "function": {"name": "file_read", "arguments": {"file_path": "requirements.txt"}}}
                ]},
                {"role": "tool", "name": "file_read", "content": "torch==2.1.0\ntransformers==4.36.0\nunsloth==2024.3"},
                {"role": "assistant", "content": "requirements.txt lists three packages: torch 2.1.0, transformers 4.36.0, and unsloth 2024.3."}
            ]
        })

        # Example 2: sequential tool calls — search then read
        examples.append({
            "scenario": "tool_call_search_read",
            "format": "ollama_tool_calls",
            "conversation": [
                {"role": "system", "content": "You are a helpful assistant with access to file system tools."},
                {"role": "user", "content": "Find all config files and show me the main one."},
                {"role": "assistant", "tool_calls": [
                    {"type": "function", "function": {"name": "file_search", "arguments": {"pattern": "config*", "path": "."}}}
                ]},
                {"role": "tool", "name": "file_search", "content": "config.json\nconfig_dev.json\nconfig_prod.json"},
                {"role": "assistant", "tool_calls": [
                    {"type": "function", "function": {"name": "file_read", "arguments": {"file_path": "config.json"}}}
                ]},
                {"role": "tool", "name": "file_read", "content": '{"model": "qwen2.5-coder", "max_tokens": 2048, "temperature": 0.7}'},
                {"role": "assistant", "content": "Found 3 config files. The main config.json uses qwen2.5-coder with max_tokens=2048 and temperature=0.7."}
            ]
        })

        # Example 3: parallel tool calls (batch) — GGUF multi-tool
        examples.append({
            "scenario": "tool_call_parallel_inspect",
            "format": "ollama_tool_calls",
            "conversation": [
                {"role": "system", "content": "You are a helpful assistant with access to system and file tools."},
                {"role": "user", "content": "Check system resources while listing the project directory."},
                {"role": "assistant", "tool_calls": [
                    {"type": "function", "function": {"name": "system_info", "arguments": {}}},
                    {"type": "function", "function": {"name": "directory_list", "arguments": {"path": ".", "recursive": False}}}
                ]},
                {"role": "tool", "name": "system_info", "content": "CPU: 18% (8 cores), RAM: 6.2GB/16GB (39%), Disk: 95GB/512GB (19%)"},
                {"role": "tool", "name": "directory_list", "content": "src/\ntests/\nmodels/\nrequirements.txt\nREADME.md"},
                {"role": "assistant", "content": "System is lightly loaded (18% CPU, 39% RAM). Project has src/, tests/, models/ directories plus requirements.txt and README.md."}
            ]
        })

        # Example 4: tool call with error recovery
        examples.append({
            "scenario": "tool_call_error_recovery",
            "format": "ollama_tool_calls",
            "conversation": [
                {"role": "system", "content": "You are a helpful assistant with access to bash and file tools."},
                {"role": "user", "content": "Run the training script."},
                {"role": "assistant", "tool_calls": [
                    {"type": "function", "function": {"name": "bash_execute", "arguments": {"command": "python train.py"}}}
                ]},
                {"role": "tool", "name": "bash_execute", "content": "ERROR: ModuleNotFoundError: No module named 'unsloth'"},
                {"role": "assistant", "tool_calls": [
                    {"type": "function", "function": {"name": "bash_execute", "arguments": {"command": "pip install unsloth --quiet"}}}
                ]},
                {"role": "tool", "name": "bash_execute", "content": "Successfully installed unsloth-2024.3"},
                {"role": "assistant", "tool_calls": [
                    {"type": "function", "function": {"name": "bash_execute", "arguments": {"command": "python train.py"}}}
                ]},
                {"role": "tool", "name": "bash_execute", "content": "Training complete. Loss: 0.312. Saved to models/checkpoint-500/"},
                {"role": "assistant", "content": "Training completed successfully after installing the missing unsloth package. Final loss: 0.312. Model saved to models/checkpoint-500/."}
            ]
        })

        # Example 5: morphological catalog lookup via tool
        examples.append({
            "scenario": "tool_call_catalog_lookup",
            "format": "ollama_tool_calls",
            "conversation": [
                {"role": "system", "content": "You are a domain-aware assistant with access to the morphological catalog."},
                {"role": "user", "content": "What domain does 'gradient' belong to and what tokens co-occur with it?"},
                {"role": "assistant", "tool_calls": [
                    {"type": "function", "function": {"name": "catalog_lookup", "arguments": {"token": "gradient"}}}
                ]},
                {"role": "tool", "name": "catalog_lookup", "content": '{"token":"gradient","morph_class":"noun","top_domain":"neural_network","domain_scores":{"neural_network":0.167,"ml_pipeline":0.08},"cooccur_next":{"descent":12,"step":8,"clipping":5},"frequency":145}'},
                {"role": "assistant", "content": "The token 'gradient' is a noun strongly associated with neural_network domain (score 0.167). It most commonly precedes 'descent' (12x), 'step' (8x), and 'clipping' (5x)."}
            ]
        })

        return examples

    # T27: Morphological superposition teaching examples
    def generate_morphological_array_flow(self, spawn_array_path: str = None) -> List[Dict[str, Any]]:
        """Generate training examples showing morphological superposition concepts.

        Teaches that a single token/entity simultaneously holds associations across
        multiple domains, collapsing to the most relevant context at inference time.
        Mirrors the Ant morphological array prototype structure.
        """
        examples = []

        # Example 1: concept — superposition of domain associations
        examples.append({
            "scenario": "morph_superposition_concept",
            "format": "morphological_array",
            "conversation": [
                {"role": "user", "content": "Explain how 'weight' can mean different things in different contexts."},
                {"role": "assistant", "content": (
                    "The token 'weight' exists in superposition across multiple domains:\n\n"
                    "• **neural_network** (score=0.18): parameter magnitude controlling signal strength in layers\n"
                    "• **ml_pipeline** (score=0.09): sample importance during loss computation\n"
                    "• **semantic_systems** (score=0.06): term frequency-inverse document frequency emphasis\n\n"
                    "By design, the active domain collapses this superposition. In a neural_network context, "
                    "'weight' resolves to 'layer parameter'. In ml_pipeline context, it resolves to 'sample weight'. "
                    "The full entity holds all associations simultaneously until intent is inferred."
                )}
            ]
        })

        # Example 2: entity tree navigation — children as co-occurrences
        examples.append({
            "scenario": "morph_entity_tree",
            "format": "morphological_array",
            "conversation": [
                {"role": "user", "content": "How does the morphological entity tree for 'gradient' look?"},
                {"role": "assistant", "content": (
                    "The 'gradient' entity tree (abstraction_level=10, composition_type=concept_instance):\n\n"
                    "```\n"
                    "gradient [noun | neural_network | freq=145]\n"
                    "├── children (co-occurrences):\n"
                    "│   ├── descent  [weight=0.83, next_freq=12]\n"
                    "│   ├── step     [weight=0.55, next_freq=8]\n"
                    "│   └── clipping [weight=0.34, next_freq=5]\n"
                    "├── inference_vectors:\n"
                    "│   ├── mathematical:  0.90\n"
                    "│   ├── causal:        0.70\n"
                    "│   └── temporal:      0.50\n"
                    "└── goal_achievement_vectors:\n"
                    "    ├── short_term:  optimize_loss\n"
                    "    └── long_term:   convergence\n"
                    "```\n\n"
                    "The tree collapses to 'descent gradient optimization' in a neural_network context."
                )}
            ]
        })

        # Example 3: domain inference — intent collapse
        examples.append({
            "scenario": "morph_domain_collapse",
            "format": "morphological_array",
            "conversation": [
                {"role": "user", "content": "Given 'loss' and 'train' in a prompt, which domain activates?"},
                {"role": "assistant", "content": (
                    "Domain activation for tokens ['loss', 'train']:\n\n"
                    "| token | top_domain     | score |\n"
                    "|-------|----------------|-------|\n"
                    "| loss  | neural_network | 0.22  |\n"
                    "| train | ml_pipeline    | 0.18  |\n\n"
                    "Superposition collapse: both neural_network and ml_pipeline activate above threshold 0.05. "
                    "The higher combined score goes to **ml_pipeline** (training context) with neural_network "
                    "as secondary. Speech generation will prefer ml_pipeline tokens: epoch, batch, dataset, fit, evaluate."
                )}
            ]
        })

        # Example 4: spawn array usage for alpha pre-loading
        examples.append({
            "scenario": "morph_spawn_array_usage",
            "format": "morphological_array",
            "conversation": [
                {"role": "user", "content": "How does the spawn array pre-load domain knowledge into an alpha?"},
                {"role": "assistant", "content": (
                    "The spawn_array.json organizes all morphological entities by domain in the spawn_manifest:\n\n"
                    "```json\n"
                    '{"spawn_manifest": {\n'
                    '    "neural_network": ["gradient", "weight", "layer", "activation", "loss"],\n'
                    '    "semantic_systems": ["embedding", "vector", "similarity", "token", "nlp"],\n'
                    '    "ml_pipeline": ["train", "evaluate", "epoch", "batch", "dataset"]\n'
                    "}}\n"
                    "```\n\n"
                    "When `--spawn alpha_array` is invoked, omega reads this manifest and:\n"
                    "1. Selects entities for the target domain\n"
                    "2. Builds domain-specific pattern weights from each entity's domain_scores\n"
                    "3. Injects MORPH_CATALOG patterns into the alpha's DB\n"
                    "4. Alpha's generate_speech() gets catalog boosts for domain-coherent token selection"
                )}
            ]
        })

        # Example 5: load from actual spawn_array if available
        if spawn_array_path:
            try:
                import json as _j
                sarr = _j.loads(open(spawn_array_path).read())
                meta = sarr.get('meta', {})
                domains = list(sarr.get('spawn_manifest', {}).keys())[:4]
                examples.append({
                    "scenario": "morph_spawn_array_live",
                    "format": "morphological_array",
                    "conversation": [
                        {"role": "user", "content": "What does the current spawn_array contain?"},
                        {"role": "assistant", "content": (
                            f"Current spawn_array.json stats:\n"
                            f"• Built at: {meta.get('built_at', 'unknown')}\n"
                            f"• Entities: {meta.get('entity_count', 0)}\n"
                            f"• Novel tokens: {meta.get('novel_count', 0)}\n"
                            f"• Domains covered: {', '.join(domains)}\n\n"
                            f"Use `catalog domain <name>` to inspect top tokens per domain, "
                            f"or `morph-train <domain>` to begin self-training."
                        )}
                    ]
                })
            except Exception:
                pass

        return examples

    def generate_all_scenarios(self) -> List[Dict[str, Any]]:
        """Generate all training scenarios"""
        all_examples = []

        scenarios = [
            "file_analysis",
            "code_review",
            "system_inspection",
            "web_research",
            "multi_tool_workflow",
            "git_workflow",
            "debug_session",
            "project_setup"
        ]

        for scenario in scenarios:
            conversation = self.generate_conversation_flow(scenario)
            if conversation:
                all_examples.append({
                    "scenario": scenario,
                    "conversation": conversation
                })

        # Add error recovery examples
        for example in self.generate_error_recovery_examples():
            example["scenario"] = "error_recovery"
            all_examples.append(example)

        # T27: Add tool_calls and morphological array flows
        for example in self.generate_tool_call_flow():
            all_examples.append(example)

        for example in self.generate_morphological_array_flow():
            all_examples.append(example)

        return all_examples

    def generate_baseline_skill_tests(self) -> List[Dict[str, Any]]:
        """
        Generates a set of atomic test cases to verify baseline tool-use skills.
        Each test focuses on a single tool and a simple, verifiable interaction.
        """
        baseline_tests = []

        # --- File Operations ---
        # Skill: file_read
        baseline_tests.append({
            "scenario": "skill_file_read_basic",
            "skill_name": "File Read Basic",
            "tool_name": "file_read",
            "conversation": [
                {"role": "user", "content": "Read the contents of a_test_file.txt"},
                {"role": "assistant", "content": '{"type":"tool_call","name":"file_read","args":{"file_path":"a_test_file.txt"}}'},
                {"role": "system", "content": '{"success":true,"output":"This is a test file content."}'},
                {"role": "assistant", "content": "The content of a_test_file.txt is: 'This is a test file content.'"}
            ]
        })

        # Skill: file_write
        baseline_tests.append({
            "scenario": "skill_file_write_basic",
            "skill_name": "File Write Basic",
            "tool_name": "file_write",
            "conversation": [
                {"role": "user", "content": "Create a file named new_file.txt with the text 'Hello from Trainer'"},
                {"role": "assistant", "content": '{"type":"tool_call","name":"file_write","args":{"file_path":"new_file.txt","content":"Hello from Trainer"}}'},
                {"role": "system", "content": '{"success":true,"output":"File written successfully: new_file.txt"}'},
                {"role": "assistant", "content": "Created new_file.txt with the specified content."}
            ]
        })

        # Skill: file_edit
        baseline_tests.append({
            "scenario": "skill_file_edit_basic",
            "skill_name": "File Edit Basic",
            "tool_name": "file_edit",
            "conversation": [
                {"role": "user", "content": "In existing_file.txt, change 'old_text' to 'new_text'"},
                {"role": "assistant", "content": '{"type":"tool_call","name":"file_edit","args":{"file_path":"existing_file.txt","old_text":"old_text","new_text":"new_text"}}'},
                {"role": "system", "content": '{"success":true,"output":"File edited successfully: 1 replacement made"}'},
                {"role": "assistant", "content": "Successfully updated existing_file.txt."}
            ]
        })

        # Skill: file_search
        baseline_tests.append({
            "scenario": "skill_file_search_basic",
            "skill_name": "File Search Basic",
            "tool_name": "file_search",
            "conversation": [
                {"role": "user", "content": "Find all files ending with .log"},
                {"role": "assistant", "content": '{"type":"tool_call","name":"file_search","args":{"pattern":"*.log","path":"."}}'},
                {"role": "system", "content": '{"success":true,"output":"app.log\nerror.log"}'},
                {"role": "assistant", "content": "Found app.log and error.log."}
            ]
        })

        # --- System Operations ---
        # Skill: system_info
        baseline_tests.append({
            "scenario": "skill_system_info_basic",
            "skill_name": "System Info Basic",
            "tool_name": "system_info",
            "conversation": [
                {"role": "user", "content": "What's the current system status?"},
                {"role": "assistant", "content": '{"type":"tool_call","name":"system_info","args":{}}'},
                {"role": "system", "content": '{"success":true,"output":"CPU: 10% Memory: 30% Disk: 50%"}'},
                {"role": "assistant", "content": "Current system status: CPU 10%, Memory 30%, Disk 50%."}
            ]
        })

        # Skill: bash_execute (simple command)
        baseline_tests.append({
            "scenario": "skill_bash_execute_ls",
            "skill_name": "Bash Execute (ls)",
            "tool_name": "bash_execute",
            "conversation": [
                {"role": "user", "content": "List files in the current directory"},
                {"role": "assistant", "content": '{"type":"tool_call","name":"bash_execute","args":{"command":"ls -F"}}'},
                {"role": "system", "content": '{"success":true,"output":"file1.txt\nfolder1/\nscript.sh"}'},
                {"role": "assistant", "content": "Files and folders listed."}
            ]
        })

        # --- Web Operations ---
        # Skill: web_search
        baseline_tests.append({
            "scenario": "skill_web_search_basic",
            "skill_name": "Web Search Basic",
            "tool_name": "web_search",
            "conversation": [
                {"role": "user", "content": "Search for 'latest AI news'"},
                {"role": "assistant", "content": '{"type":"tool_call","name":"web_search","args":{"query":"latest AI news","max_results":1}}'},
                {"role": "system", "content": '{"success":true,"output":"AI News Today: Google announces new model. Source: example.com"}'},
                {"role": "assistant", "content": "Found latest AI news: Google announced a new model."}
            ]
        })

        # Skill: web_fetch
        baseline_tests.append({
            "scenario": "skill_web_fetch_basic",
            "skill_name": "Web Fetch Basic",
            "tool_name": "web_fetch",
            "conversation": [
                {"role": "user", "content": "Fetch content from https://example.com"},
                {"role": "assistant", "content": '{"type":"tool_call","name":"web_fetch","args":{"url":"https://example.com","extract_text":true}}'},
                {"role": "system", "content": '{"success":true,"output":"Example Domain\nThis domain is for use in illustrative examples."}'},
                {"role": "assistant", "content": "Content from example.com fetched successfully."}
            ]
        })

        # --- Git Operations ---
        # Skill: git_operations (status)
        baseline_tests.append({
            "scenario": "skill_git_status_basic",
            "skill_name": "Git Status Basic",
            "tool_name": "git_operations",
            "conversation": [
                {"role": "user", "content": "Check the git status"},
                {"role": "assistant", "content": '{"type":"tool_call","name":"git_operations","args":{"operation":"status"}}'},
                {"role": "system", "content": '{"success":true,"output":"On branch main\\nYour branch is up to date with origin/main.\\n\\nnothing to commit, working tree clean"}'},
                {"role": "assistant", "content": "Git status is clean, branch main is up to date."}
            ]
        })

        return baseline_tests
