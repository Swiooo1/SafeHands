"""Repository-relative path helpers.

All experiment scripts used to carry absolute paths of the development machine.
They now resolve through this module so that the release runs from any checkout:

  SAFEHANDS_ROOT  repository root (default: parent of this file's directory)
  SAFEHANDS_OUT   experiment outputs, checkpoints and run logs (default: <root>/output)
  SAFEHANDS_DATA  raw demonstration stages and external robot descriptions (default: <root>/data)
"""
import os

HB_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get('SAFEHANDS_ROOT', os.path.dirname(HB_DIR))
OUT = os.environ.get('SAFEHANDS_OUT', os.path.join(ROOT, 'output'))
DATA = os.environ.get('SAFEHANDS_DATA', os.path.join(ROOT, 'data'))


HB_OUT = OUT


def out(*parts):
    """Path under the experiment output directory."""
    return os.path.join(OUT, *parts)


def data(*parts):
    """Path under the raw data directory."""
    return os.path.join(DATA, *parts)


# aliases that cannot collide with local variables named `out` / `data` in the experiment scripts
hb_out = out
hb_data = data
