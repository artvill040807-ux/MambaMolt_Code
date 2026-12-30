"""Runs a script with the ablation variants: python abl_run.py SCRIPT.py [arguments]"""

import sys, runpy
import abl_modes  # noqa: F401

script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
