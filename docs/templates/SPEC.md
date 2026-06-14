<!--
# ============================================
# <''> PIPELINE SPECIFICATION - VERSION 0.1
# ============================================
#
# This spec defines:
#   - Package dependencies and module structure
#   - File inventory with imports and line references
#   - Example: Build/test/deploy pipeline phases ( Replace as needed, leverage common workflows )
# ============================================

## Machine-Readable Format

The YAML frontmatter above contains all structured data. Parse it with:

```python
import yaml

with open('*-pipeline-spec.md', 'r') as f:
    content = f.read()
    frontmatter = content.split('---')[1]
    data = yaml.safe_load(frontmatter)
    
    # Access pipeline data
    pipeline = data['pipeline']
    for file in pipeline['files']:
        print(f"{file['id']}: {file['path']} ({file['language']})")
-->
---
pipeline:
  version: "0.1"
  generated_from: "pipeline-spec.md"
  
  # ==================== PACKAGE DEFINITIONS ====================
  packages:
    - id: 1
      name: "core_pkg"
      plans:
        - path: "/path/*.md"
        - path: "/path/*.txt"
        - path: "/path/*.json"
      description: ""
      
      # Module definitions
      modules:
        - name: "module_1"
          path: "/path/to/module_1"
          dependencies:
            - name: "dependency_1"
            - name: "dependency_2"
      
      # Requirements / imports
      requirements:
        - name: "requests>=2.28.0"
          imports: ["requests", "requests.auth"]
        - name: "pydantic>=2.0.0"
          imports: ["pydantic", "pydantic.BaseModel"]
  
  # ==================== FILE INVENTORY ====================
  # Each file tracks: language, imports, line numbers, call relationships
  
  files:
    # File 0.1
    - id: "0.1"
      path: "/path/to/file.py"
      language: "python"
      imports:
        - "os"
        - "sys"
        - "json"
      lines:
        - "1-50"
        - "100-150"
      calls_to:
        - "module_1.function_a"
        - "module_2.function_b"
      used_by:
        - "file_0.2"
        - "file_0.3"
    
    # File 0.2
    - id: "0.2"
      path: "/path/to/script.sh"
      language: "bash"
      imports: []
      lines:
        - "1-30"
      calls_to:
        - "python script.py"
      used_by:
        - "pipeline_step_1"
    
    # File 0.3
    - id: "0.3"
      path: "/path/to/config.json"
      language: "json"
      imports: []
      lines:
        - "1-100"
      calls_to: []
      used_by:
        - "file_0.1"
        - "file_0.4"
    
    # File 0.4
    - id: "0.4"
      path: "/path/to/module.py"
      language: "python"
      imports:
        - "numpy"
        - "pandas"
        - "from local import helper"
      lines:
        - "1-200"
        - "250-300"
      calls_to:
        - "helper.process"
        - "numpy.array"
      used_by:
        - "file_0.1"
        - "file_0.5"
    
    # File 0.5
    - id: "0.5"
      path: "/path/to/test_runner.py"
      language: "python"
      imports:
        - "pytest"
        - "unittest.mock"
      lines:
        - "1-150"
      calls_to:
        - "pytest.main"
      used_by:
        - "pipeline.test"
    
    # File 0.6
    - id: "0.6"
      path: "/path/to/build.sh"
      language: "bash"
      imports: []
      lines:
        - "1-80"
      calls_to:
        - "docker build"
        - "pip install"
      used_by:
        - "pipeline.build"
    
    # File 0.7
    - id: "0.7"
      path: "/path/to/deploy.py"
      language: "python"
      imports:
        - "boto3"
        - "kubernetes"
      lines:
        - "1-300"
      calls_to:
        - "boto3.client"
        - "k8s.deploy"
      used_by:
        - "pipeline.deploy"
    
    # File 0.8
    - id: "0.8"
      path: "/path/to/docker-compose.yml"
      language: "yaml"
      imports: []
      lines:
        - "1-150"
      calls_to: []
      used_by:
        - "file_0.6"
        - "file_0.7"
    
    # File 0.9
    - id: "0.9"
      path: "/path/to/__init__.py"
      language: "python"
      imports:
        - "from .module import *"
        - "from .subpkg import *"
      lines:
        - "1-20"
      calls_to: []
      used_by:
        - "all_modules"
    
    # File 1.0
    - id: "1.0"
      path: "/path/to/Makefile"
      language: "make"
      imports: []
      lines:
        - "1-200"
      calls_to:
        - "gcc"
        - "python setup.py"
      used_by:
        - "pipeline.all"
  
  # ==================== PIPELINE STAGES ====================
  stages:
    - name: "check"
      description: "Pre-flight checks and validation"
      commands:
        - "python scripts/validate_config.py"
        - "pytest tests/check/"
      artifacts:
        - "validation_report.json"
    
    - name: "build"
      description: "Build artifacts and containers"
      commands:
        - "./build.sh"
        - "docker build -t app:latest ."
      artifacts:
        - "dist/"
        - "app:latest"
      dependencies: ["check"]
    
    - name: "test"
      description: "Run test suites"
      commands:
        - "pytest tests/ --cov=src"
        - "flake8 src/"
      artifacts:
        - "coverage.xml"
        - "test_results.json"
      dependencies: ["build"]
    
    - name: "deploy"
      description: "Deploy to target environment"
      commands:
        - "./deploy.py --env staging"
        - "kubectl apply -f k8s/"
      artifacts:
        - "deployment_status.json"
      dependencies: ["test"]
      manual_approval: true

---
