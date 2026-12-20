"""MB-VLGC automatic-order implementation from the frozen notebook."""
import ast
from pathlib import Path

# Match the accepted benchmark loader: import definitions without executing
# notebook demonstration or experiment statements.
_definition_types = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)
for _index in (3, 5, 7):
    _path = Path(__file__).parent / 'source' / f'cell{_index}.txt'
    _tree = ast.parse(_path.read_text(), filename=str(_path))
    _tree.body = [node for node in _tree.body if isinstance(node, _definition_types)]
    exec(compile(_tree, str(_path), 'exec'), globals())

__all__ = ['VLGrangerCausality', 'FrequencyBandVLGranger', 'vlf_granger',
           'r_ccf_peak', 'r_regression_order', 'fishers_combined_test']
