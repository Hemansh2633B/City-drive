"""
Learning-facing components: the Gymnasium environment, scripted NPC AI and
baseline agents.
"""

from city_drive_rl.ai.heuristic import CheckpointHeuristicAgent
from city_drive_rl.ai.npc_ai import (
    AI_PROFILES,
    NPCAI,
    AIDecision,
    AIProfile,
    AIProfileConfig,
    create_npc_ai,
    get_ai_profile,
    list_ai_profiles,
)
from city_drive_rl.ai.training_env import (
    VECTOR_OBSERVATION_SIZE,
    ActionMode,
    ObservationMode,
    RacingEnv,
    TrainingConfig,
    make_racing_env,
    vector_observation_layout,
)

__all__ = [
    # Training environment
    "RacingEnv",
    "TrainingConfig",
    "ObservationMode",
    "ActionMode",
    "make_racing_env",
    "VECTOR_OBSERVATION_SIZE",
    "vector_observation_layout",
    # Baseline agents
    "CheckpointHeuristicAgent",
    # NPC AI
    "NPCAI",
    "AIProfile",
    "AIProfileConfig",
    "AIDecision",
    "AI_PROFILES",
    "create_npc_ai",
    "get_ai_profile",
    "list_ai_profiles",
]
