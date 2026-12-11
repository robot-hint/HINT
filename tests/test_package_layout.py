"""Public package imports should not initialize heavyweight model runtimes."""
import ast
from pathlib import Path
import subprocess
import sys


def test_public_boundaries_are_lazy():
    result = subprocess.run([sys.executable, '-c', '''
import sys
import hint.agents.slow, hint.agents.fast, hint.agents.fast.router
import hint.interface, hint.tools, hint.core, hint.serving
assert not {'torch', 'transformers', 'sam2', 'groundingdino', 'fastapi'} & sys.modules.keys()
'''], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_core_has_no_agent_service_or_model_dependencies():
    root = Path(__file__).resolve().parents[1] / 'src/hint/core'
    forbidden = ('hint.agents', 'hint.serving', 'hint.dataset_export', 'hint.tools', 'torch', 'transformers')
    for path in root.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or '']
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            assert not any(name.startswith(forbidden) for name in names), str(path)
