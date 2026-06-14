---
# ============================================
# SOFTWARE ARCHITURE BLUEPRINT
# ============================================
# Version: 0.1
# Template for formal description of a Python package
# ============================================

blueprint:
  meta:
    name: ""
    version: "0.1.0"
    status: "concept"  # concept | design | review | implemented
    created: "YYYY-MM-DD"
    updated: "YYYY-MM-DD"
    authors: []
    license: ""

  # ========== ARCHITECTURAL METHOD ==========
  # Choose one or describe custom approach
  architectural_method: "layered"  # layered | hexagonal | clean | microservices | event-driven | pipes-and-filters | plugin | custom
  
  custom_method_description: ""  # if "custom" chosen

  # ========== CONTEXT & GOALS ==========
  context:
    problem_statement: ""
    business_goals: []
    technical_goals: []
    constraints: []
    stakeholders: []
    users: []
    
  # ========== PRINCIPLES ==========
  principles:
    - name: ""
      description: ""
    # add more

  # ========== HIGH-LEVEL STRUCTURE ==========
  structure:
    layers:
      - name: "presentation"
        description: "CLI/API/UI entry points"
        components: []
      - name: "application"
        description: "Orchestration, use cases, services"
        components: []
      - name: "domain"
        description: "Core business logic, entities, value objects"
        components: []
      - name: "infrastructure"
        description: "DB, external APIs, file system, logging"
        components: []
    
    modules: []  # list of module objects (see below)
    
    packages:  # Python package hierarchy
      - name: "src/"
        description: "main source root"
        subpackages:
          - name: "core"
            description: "domain and application logic"
            modules: ["entities.py", "use_cases.py"]
          - name: "adapters"
            description: "interfaces to external systems"
            modules: ["db_repo.py", "api_client.py"]
          - name: "entrypoints"
            description: "CLI, web, etc."
            modules: ["cli.py", "server.py"]

  # ========== COMPONENT CATALOG ==========
  components:
    - id: "comp-001"
      name: ""
      type: "service"  # service | repository | controller | entity | value_object | port | adapter
      layer: "application"
      description: ""
      responsibilities: []
      dependencies: []  # references to other component ids
      interfaces: []    # ports / APIs exposed
      technologies: []  # e.g., "FastAPI", "SQLAlchemy"

  # ========== DATA MODELS ==========
  data_models:
    - name: ""
      description: ""
      fields:
        - name: ""
          type: ""
          description: ""
          constraints: []  # e.g., required, unique
      relations: []  # to other models
      owned_by_component: "comp-001"

  # ========== INTERFACES & PROTOCOLS ==========
  interfaces:
    - name: ""
      type: "REST"  # REST | CLI | Python API | message queue | DB
      endpoint: "/path"
      method: "GET"
      input_schema: {}
      output_schema: {}
      error_handling: ""
      authentication: ""
      rate_limiting: ""
      implemented_by_component: ""

  # ========== DEPENDENCIES ==========
  dependencies:
    external_pypi:
      - name: ""
        version: ""
        purpose: ""
    internal_packages:
      - path: ""
        description: ""
    system_libraries: []
    build_tools: []
    test_frameworks: []

  # ========== DEPLOYMENT & OPERATIONS ==========
  deployment:
    environment: "container"  # container | virtualenv | serverless | embedded
    target_platforms: []      # e.g., "Linux", "Windows"
    container_registry: ""
    orchestration: ""          # Kubernetes, Docker Compose, etc.
    configuration:
      environment_variables: []
      config_files: []
    observability:
      logging: ""
      metrics: ""
      tracing: ""

  # ========== QUALITY ATTRIBUTES ==========
  quality_attributes:
    performance:
      expected_load: ""
      response_time_ms: 0
      throughput: ""
    security:
      threat_model: ""
      mitigation: []
    scalability:
      strategy: ""
    maintainability:
      code_coverage_target: 80
      documentation_target: "README + docstrings"
    reliability:
      expected_uptime: ""
      backup_strategy: ""

  # ========== RISKS & DECISIONS ==========
  risks:
    - id: "RISK-001"
      description: ""
      impact: "high"
      probability: "medium"
      mitigation: ""

  decisions:
    - id: "ADR-001"
      title: ""
      status: "accepted"
      context: ""
      decision: ""
      consequences: ""

---

# Human-Readable Architecture Blueprint

This document describes the architecture of a Python package using a formalized method (see `architectural_method` in frontmatter).

## How to Use

1. Edit the YAML frontmatter (between the `---` lines) to describe your package.
2. The markdown below can contain additional explanatory text, diagrams, or references.
3. Parse the YAML with any standard library to generate documentation or enforce constraints.

## Example: Parsing with Python

```python
import yaml

with open("architecture-blueprint.md") as f:
    content = f.read()
    parts = content.split("---", 2)
    if len(parts) >= 2:
        data = yaml.safe_load(parts[1])
        print(f"Blueprint for {data['blueprint']['meta']['name']}")
        print(f"Architectural method: {data['blueprint']['architectural_method']}")