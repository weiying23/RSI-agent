import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


class PrepareQ38DataTest(unittest.TestCase):
    def test_parquet_roundtrip_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'train.jsonl'
            heldout = root / 'heldout.jsonl'
            output = root / 'verl/train.parquet'
            rows = [
                {'id': f'train-{i}', 'messages': [{'role': 'user', 'content': f'训练题{i}'}],
                 'solution': str(i), 'template': 'test', 'difficulty': 1}
                for i in range(2)
            ]
            source.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
            heldout.write_text(json.dumps({'id': 'heldout-0', 'question': '独立题'}, ensure_ascii=False) + '\n')
            script = Path(__file__).resolve().parents[1] / 'scripts/prepare_q38_data.py'
            subprocess.run([sys.executable, str(script), '--input', str(source), '--output', str(output),
                            '--heldout', str(heldout)], check=True, capture_output=True, text=True)
            restored = pd.read_parquet(output)
            self.assertEqual(len(restored), 2)
            self.assertEqual(restored.iloc[1]['reward_model']['ground_truth'], '1')
            self.assertEqual(restored.iloc[1]['extra_info']['id'], 'train-1')
            manifest = json.loads(output.with_suffix('.manifest.json').read_text())
            self.assertEqual(manifest['backend'], 'verl')
            self.assertEqual(manifest['heldout']['id_overlap'], 0)
            self.assertEqual(manifest['heldout']['question_overlap'], 0)


if __name__ == '__main__':
    unittest.main()
