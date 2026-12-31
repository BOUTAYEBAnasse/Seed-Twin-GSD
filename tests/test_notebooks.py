"""The notebooks on disk must carry the current version of the scripts."""
import ast, json, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from experiments.make_notebooks import NOTEBOOKS, build

class Notebooks(unittest.TestCase):
    def test_up_to_date(self):
        for n in NOTEBOOKS:
            disk = json.loads((ROOT/'notebooks'/f'{n}.ipynb').read_text())
            self.assertEqual([c['source'] for c in disk['cells']], [c['source'] for c in build(n)['cells']], f'{n}: run experiments/make_notebooks.py')

    def test_cells_parse(self):
        for n in NOTEBOOKS:
            for c in build(n)['cells']:
                s = ''.join(c['source'])
                if c['cell_type'] == 'code' and not (s.startswith('%%writefile') and not s.split('\n')[0].endswith('.py')):
                    ast.parse(s.split('\n', 1)[1] if s.startswith('%%') else s)

if __name__ == '__main__':
    unittest.main()
