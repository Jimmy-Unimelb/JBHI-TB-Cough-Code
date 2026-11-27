import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import soundfile as sf

from scripts.extract_augmented_features import main as augment
from src.preprocessing.event_features import FEATURE_COLUMNS, extract_event_features


class DataPreparationTest(unittest.TestCase):
    def test_augmented_handcrafted_matches_16_khz_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "example.wav"
            sample_rate = 22050
            time = np.arange(sample_rate // 5) / sample_rate
            waveform = 0.2 * np.sin(2 * np.pi * 500 * time)
            sf.write(wav, waveform, sample_rate)
            manifest = root / "audio.csv"
            pd.DataFrame(
                [{"cough_mode": "solicited", "ID": "synthetic", "filename": wav.name,
                  "path": str(wav), "label": 0}]
            ).to_csv(manifest, index=False)
            output = root / "outputs"
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                status = augment([
                    "--input", str(manifest), "--output-root", str(output),
                    "--augmentations", "gain", "--feature-types", "Handcrafted",
                ])
            self.assertEqual(status, 0)
            extracted = pd.read_csv(output / "gain/Handcrafted/solicited_handcrafted_features.csv")
            self.assertEqual(len(extracted), 1)
            expected = extract_event_features(extracted.loc[0, "path"], sample_rate=16000)
            np.testing.assert_allclose(
                extracted.loc[0, FEATURE_COLUMNS].to_numpy(dtype=float),
                [expected[column] for column in FEATURE_COLUMNS],
            )


if __name__ == "__main__":
    unittest.main()
