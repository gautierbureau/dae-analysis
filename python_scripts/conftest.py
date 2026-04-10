# This file makes python_scripts/ the pytest root so that
# "from model import ..." and "from analyses import ..." work in tests.
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
