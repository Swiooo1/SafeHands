"""Assembly simulation (robosuite + MuJoCo): environment factory and damage labeler."""
from .env import make_assembly_env
from .damage import DamageLabeler

__all__ = ["make_assembly_env", "DamageLabeler"]
