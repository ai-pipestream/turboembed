"""Exercise projection refinement across the GLiNER small checkpoint dimensions."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from gliner_calibration_binding import capture_receipt, digest
from refine_gliner_projection import LstmSeq2SeqEncoder, SpanMarkerV0, create_projection_layer, refine


class RefineProjectionTest(unittest.TestCase):
    def test_equal_and_unequal_projection_widths_keep_an_exact_original(self):
        # v2.1 projects to a narrower head; v2.5 keeps the encoder width.
        for hidden in (8, 12):
            with self.subTest(hidden=hidden), TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = SimpleNamespace(
                    base=root / 'base.safetensors', fitted=root / 'fitted.safetensors',
                    output=root / 'selected.safetensors', positions=root / 'positions.json',
                    chip=root / 'chip.npy', teacher=root / 'teacher.npy',
                    train_end=2, validation_end=4,
                )
                torch.manual_seed(116)
                modules = {
                    'token_rep_layer.projection': torch.nn.Linear(12, hidden),
                    'rnn': LstmSeq2SeqEncoder(SimpleNamespace(hidden_size=hidden)),
                    'prompt_rep_layer': create_projection_layer(hidden, 0.4),
                    'span_rep_layer.span_rep_layer': SpanMarkerV0(hidden, 12),
                }
                weights = {f'{prefix}.{k}': t for prefix, module in modules.items()
                           for k, t in module.state_dict().items()}
                save_file(weights, args.base)
                states = torch.randn(6, 5, 12).numpy()
                np.save(args.chip, states)
                np.save(args.teacher, states)
                hef = 'a' * 64
                capture_receipt(args.chip).write_text(json.dumps({'hef_sha256': hef, 'states_sha256': digest(args.chip)}))
                args.positions.write_text(json.dumps([[[2, 3, 4]] * 6, [[0]] * 6]))
                save_file(weights, args.fitted, metadata={'hef_sha256': hef, 'source_heads_sha256': digest(args.base)})
                output = StringIO()
                with redirect_stdout(output):
                    refine(args)
                self.assertEqual(json.loads(output.getvalue())['selected_from'], 'original')
                for key, value in load_file(args.output).items():
                    self.assertTrue(torch.equal(value, weights[key]), key)


if __name__ == '__main__':
    unittest.main()
