"""
XP Calculator Module
Computes XP awards based on stat improvements, achievements, and milestones
Feat: XP/Grades/Promotions
Deps: Your alias map, domain grading modules and imports below.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import logging

# Import helpers
try:
    from Data.config import load_model_profile, get_stat, log_variant_event
except ImportError:
    try:
        from config import load_model_profile, get_stat, log_variant_event
    except ImportError:
        load_model_profile = None
        get_stat = None
        log_variant_event = None

# Set up logging
logger = logging.getLogger(__name__)


class XPCalculator:
    """
    Calculates XP awards for model variants based on achievements and improvements.

    XP Sources:
    - Stat improvements (delta-based)
    - Skill acquisitions
    - Evaluation completions
    - Grade improvements
    - Training milestones
    - Special achievements
    """

    # Base XP awards for different activities
    BASE_XP_AWARDS = {
        'skill_learned': 50,           # Learning a new skill
        'evaluation_passed': 25,       # Passing an evaluation
        'evaluation_perfect': 100,     # Perfect evaluation score
        'training_completed': 30,      # Completing training session
        'grade_improvement': 75,       # Improving a stat grade
        'stat_milestone': 50,          # Reaching stat milestone (0.75, 0.85, 0.95)
        'hybrid_created': 200,         # Creating a hybrid variant
        'adapter_linked': 100,         # Linking an adapter
    }

    # Multipliers based on current class level
    CLASS_MULTIPLIERS = {
        'Novice': 1.0,
        'Skilled': 1.2,
        'Adept': 1.5,
        'Expert': 2.0,
        'Master': 2.5,
        'Grand Master': 3.0
    }

    # Stat delta bonuses (XP per 0.01 improvement)
    STAT_DELTA_XP = {
        'performance': 5,    # 5 XP per 1% improvement in performance stats
        'quality': 8,        # 8 XP per 1% improvement in quality stats
        'composite': 10,     # 10 XP per 1% improvement in composite stats
    }

    # Milestone thresholds for bonus XP
    STAT_MILESTONES = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98]

    def __init__(self, profiles_dir: str = "Data/profiles"):
        """
        Initialize XP Calculator

        Args:
            profiles_dir: Path to profiles directory
        """
        self.profiles_dir = Path(profiles_dir)
        self.profiles_dir.mkdir(parents=True, exist_ok=True)

    def get_current_xp(self, variant_id: str) -> int:
        """
        Get current XP for a variant

        Args:
            variant_id: Variant identifier

        Returns:
            Current XP total
        """
        try:
            profile = load_model_profile(variant_id)
            if not profile:
                return 0

            xp_data = profile.get('xp', 0)
            # Handle both old format (int) and new format (dict with 'total')
            if isinstance(xp_data, dict):
                return xp_data.get('total', 0)
            else:
                return int(xp_data) if xp_data else 0

        except Exception as e:
            logger.error(f"Error getting XP for {variant_id}: {e}")
            return 0

    def calculate_stat_delta_xp(self,
                                 old_value: float,
                                 new_value: float,
                                 stat_category: str) -> int:
        """
        Calculate XP award for stat improvement

        Args:
            old_value: Previous stat value (0.0-1.0)
            new_value: New stat value (0.0-1.0)
            stat_category: Stat category ('performance', 'quality', 'composite')

        Returns:
            XP award amount
        """
        if new_value <= old_value:
            return 0  # No improvement, no XP

        delta = new_value - old_value
        xp_per_percent = self.STAT_DELTA_XP.get(stat_category, 5)

        # XP = (improvement * 100) * xp_per_percent
        xp = int(delta * 100 * xp_per_percent)

        # Check for milestone bonuses
        milestone_bonus = 0
        for milestone in self.STAT_MILESTONES:
            if old_value < milestone <= new_value:
                milestone_bonus += self.BASE_XP_AWARDS['stat_milestone']

        return xp + milestone_bonus

    def calculate_grade_improvement_xp(self, old_grade: str, new_grade: str) -> int:
        """
        Calculate XP for grade improvement

        Args:
            old_grade: Previous grade (F, D, C, B, A, AA, AAA)
            new_grade: New grade

        Returns:
            XP award amount
        """
        grade_values = {
            'F': 0,
            'D': 1,
            'C': 2,
            'B': 3,
            'A': 4,
            'AA': 5,
            'AAA': 6
        }

        old_value = grade_values.get(old_grade.upper(), 0)
        new_value = grade_values.get(new_grade.upper(), 0)

        if new_value <= old_value:
            return 0

        # XP scales with grade improvement magnitude
        improvement_levels = new_value - old_value
        return self.BASE_XP_AWARDS['grade_improvement'] * improvement_levels

    def award_xp(self,
                 variant_id: str,
                 xp_amount: int,
                 reason: str,
                 details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Award XP to a variant

        Args:
            variant_id: Variant identifier
            xp_amount: Amount of XP to award
            reason: Reason for XP award (e.g., 'skill_learned', 'stat_improvement')
            details: Optional additional details

        Returns:
            Dict with success, new_total, xp_awarded, level_up
        """
        try:
            # Load profile
            profile = load_model_profile(variant_id)
            if not profile:
                return {
                    'success': False,
                    'message': f'Profile not found for {variant_id}',
                    'new_total': 0,
                    'xp_awarded': 0
                }

            # Get current class for multiplier
            current_class = profile.get('metadata', {}).get('class', 'Novice')
            class_multiplier = self.CLASS_MULTIPLIERS.get(current_class, 1.0)

            # Apply class multiplier
            final_xp = int(xp_amount * class_multiplier)

            # Initialize XP structure if needed
            if 'xp' not in profile:
                profile['xp'] = {
                    'total': 0,
                    'history': []
                }

            # Award XP
            old_total = profile['xp']['total']
            new_total = old_total + final_xp
            profile['xp']['total'] = new_total

            # Record XP award in history
            xp_record = {
                'timestamp': datetime.now().isoformat(),
                'amount': final_xp,
                'base_amount': xp_amount,
                'class_multiplier': class_multiplier,
                'reason': reason,
                'details': details or {},
                'old_total': old_total,
                'new_total': new_total
            }
            profile['xp']['history'].append(xp_record)

            # Save profile
            profile_path = self.profiles_dir / f"{variant_id}.json"
            with open(profile_path, 'w') as f:
                json.dump(profile, f, indent=2)

            # Log event
            log_variant_event(
                variant_id,
                'xp_awarded',
                {
                    'amount': final_xp,
                    'reason': reason,
                    'new_total': new_total
                }
            )

            return {
                'success': True,
                'message': f'Awarded {final_xp} XP for {reason}',
                'xp_awarded': final_xp,
                'base_amount': xp_amount,
                'class_multiplier': class_multiplier,
                'old_total': old_total,
                'new_total': new_total,
                'xp_record': xp_record
            }

        except Exception as e:
            logger.error(f"Error awarding XP to {variant_id}: {e}")
            return {
                'success': False,
                'message': f'Error awarding XP: {str(e)}',
                'new_total': 0,
                'xp_awarded': 0,
                'error': str(e)
            }

    def process_stat_improvements(self,
                                  variant_id: str,
                                  stat_changes: Dict[str, Tuple[float, float]]) -> Dict[str, Any]:
        """
        Process stat improvements and award XP

        Args:
            variant_id: Variant identifier
            stat_changes: Dict of {stat_path: (old_value, new_value)}

        Returns:
            Dict with total_xp_awarded, stat_xp_breakdown
        """
        try:
            total_xp = 0
            xp_breakdown = []

            for stat_path, (old_value, new_value) in stat_changes.items():
                # Determine stat category from path
                if 'performance' in stat_path:
                    category = 'performance'
                elif 'quality' in stat_path:
                    category = 'quality'
                elif 'composite' in stat_path:
                    category = 'composite'
                else:
                    category = 'performance'  # Default

                # Calculate XP for this stat
                stat_xp = self.calculate_stat_delta_xp(old_value, new_value, category)

                if stat_xp > 0:
                    total_xp += stat_xp
                    xp_breakdown.append({
                        'stat': stat_path,
                        'old_value': round(old_value, 3),
                        'new_value': round(new_value, 3),
                        'improvement': round(new_value - old_value, 3),
                        'xp_awarded': stat_xp
                    })

            # Award total XP
            if total_xp > 0:
                award_result = self.award_xp(
                    variant_id,
                    total_xp,
                    'stat_improvements',
                    {'improvements': xp_breakdown}
                )

                return {
                    'success': True,
                    'total_xp_awarded': award_result.get('xp_awarded', 0),
                    'base_xp': total_xp,
                    'stat_xp_breakdown': xp_breakdown,
                    'new_total': award_result.get('new_total', 0)
                }
            else:
                return {
                    'success': True,
                    'total_xp_awarded': 0,
                    'base_xp': 0,
                    'stat_xp_breakdown': [],
                    'message': 'No stat improvements detected'
                }

        except Exception as e:
            logger.error(f"Error processing stat improvements for {variant_id}: {e}")
            return {
                'success': False,
                'total_xp_awarded': 0,
                'message': f'Error: {str(e)}',
                'error': str(e)
            }

    def award_achievement_xp(self,
                            variant_id: str,
                            achievement_type: str,
                            details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Award XP for achievement (skill learned, evaluation passed, etc.)

        Args:
            variant_id: Variant identifier
            achievement_type: Type of achievement (key from BASE_XP_AWARDS)
            details: Optional achievement details

        Returns:
            Dict with success, xp_awarded, new_total
        """
        try:
            base_xp = self.BASE_XP_AWARDS.get(achievement_type, 0)

            if base_xp == 0:
                return {
                    'success': False,
                    'message': f'Unknown achievement type: {achievement_type}',
                    'xp_awarded': 0
                }

            # Award XP
            result = self.award_xp(variant_id, base_xp, achievement_type, details)

            return result

        except Exception as e:
            logger.error(f"Error awarding achievement XP to {variant_id}: {e}")
            return {
                'success': False,
                'message': f'Error: {str(e)}',
                'xp_awarded': 0,
                'error': str(e)
            }

    def get_xp_to_next_class(self, variant_id: str) -> Dict[str, Any]:
        """
        Get XP needed to reach next class level

        Args:
            variant_id: Variant identifier

        Returns:
            Dict with current_xp, next_class, xp_required, xp_remaining, progress_percent
        """
        try:
            from class_progression import get_current_class, get_class_progression_manager

            current_xp = self.get_current_xp(variant_id)
            current_class = get_current_class(variant_id)

            manager = get_class_progression_manager()
            next_class = manager.get_next_class(current_class)

            if next_class is None:
                return {
                    'current_xp': current_xp,
                    'current_class': current_class,
                    'next_class': None,
                    'xp_required': 0,
                    'xp_remaining': 0,
                    'progress_percent': 100.0,
                    'message': 'At maximum class level'
                }

            # Get XP threshold for next class
            from class_progression import ClassProgressionManager
            xp_required = ClassProgressionManager.XP_THRESHOLDS.get(next_class, 0)
            xp_remaining = max(0, xp_required - current_xp)
            progress_percent = min(100.0, (current_xp / xp_required * 100)) if xp_required > 0 else 0.0

            return {
                'current_xp': current_xp,
                'current_class': current_class,
                'next_class': next_class,
                'xp_required': xp_required,
                'xp_remaining': xp_remaining,
                'progress_percent': round(progress_percent, 1),
                'message': f'{xp_remaining} XP needed to reach {next_class}'
            }

        except Exception as e:
            logger.error(f"Error calculating XP to next class for {variant_id}: {e}")
            return {
                'current_xp': 0,
                'message': f'Error: {str(e)}',
                'error': str(e)
            }


# Module-level singleton
_xp_calculator = None

def get_xp_calculator(profiles_dir: str = "Data/profiles") -> XPCalculator:
    """Get or create the global XPCalculator instance"""
    global _xp_calculator
    if _xp_calculator is None:
        _xp_calculator = XPCalculator(profiles_dir)
    return _xp_calculator


# Convenience functions for direct access
def award_xp(variant_id: str, xp_amount: int, reason: str, details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Award XP to a variant"""
    return get_xp_calculator().award_xp(variant_id, xp_amount, reason, details)


def award_achievement_xp(variant_id: str, achievement_type: str, details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Award XP for an achievement"""
    return get_xp_calculator().award_achievement_xp(variant_id, achievement_type, details)


def process_stat_improvements(variant_id: str, stat_changes: Dict[str, Tuple[float, float]]) -> Dict[str, Any]:
    """Process stat improvements and award XP"""
    return get_xp_calculator().process_stat_improvements(variant_id, stat_changes)


def get_current_xp(variant_id: str) -> int:
    """Get current XP for variant"""
    return get_xp_calculator().get_current_xp(variant_id)


def get_xp_to_next_class(variant_id: str) -> Dict[str, Any]:
    """Get XP needed to reach next class"""
    return get_xp_calculator().get_xp_to_next_class(variant_id)
