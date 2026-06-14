from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Tuple, Set, Optional

class AnalysisLevel(Enum):
    GRAPHOLOGY = "level_1_graphology"
    MORPHOLOGY = "level_2_morphology"
    LEXICAL = "level_3_lexical"
    SYNTAX = "level_4_syntax"
    SEMANTICS = "level_5_semantics"
    PRAGMATICS = "level_6_pragmatics"
    DISCOURSE = "level_7_discourse"
    DOMAIN_ACADEMIC = "domain_academic"
    DOMAIN_TECHNICAL = "domain_technical"
    DOMAIN_INFORMAL = "domain_informal"
    DOMAIN_META = "domain_meta"
    ENTITIES_TEMPORAL = "entities_temporal"
    ENTITIES_NUMERICAL = "entities_numerical"
    ENTITIES_PROPERTIES = "entities_properties"

@dataclass
class PatternResult:
    pattern_name: str
    pattern: str
    level: AnalysisLevel
    matched: bool
    matched_text: List[str]
    reason: str = ""

@dataclass
class GapAnalysis:
    text: str
    recognized_tokens: Set[str]
    unrecognized_tokens: List[str]
    pattern_results: List[PatternResult]
    confidence_score: float
    primary_gaps: List[Tuple[str, str]]  # (token, suggested_pattern)
    recommendations: List[str]

@dataclass
class MetastateWeights:
    """
    Epistemic metastate weights for inference priority.
    Implements 'the more you know, the more you know you don't know' principle.
    """
    category_weights: Dict[str, float]  # category -> priority% (0-1)
    understanding_pct: float  # overall understanding% (0-1)
    priority_pct: float  # overall priority% (0-1)
    weighted_categories: Dict[str, float]  # category -> priority% × understanding%
    gap_severity: str  # "low", "medium", "high", "critical"
    recommended_action: str  # what to do next based on weights
