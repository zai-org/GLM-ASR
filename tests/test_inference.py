import unittest
from unittest.mock import Mock, patch

import torch

from inference import build_prompt, get_audio_token_length


class AudioTokenLengthTest(unittest.TestCase):
    def test_last_sample_completes_a_token(self):
        samples = 207 * 160
        self.assertEqual(get_audio_token_length((samples - 1) / 16000, 4), 25)
        self.assertEqual(get_audio_token_length(samples / 16000, 4), 26)
        self.assertEqual(get_audio_token_length((samples + 1) / 16000, 4), 26)

    def test_partial_chunk_after_a_full_window(self):
        extractor = Mock(sampling_rate=16000)
        extractor.return_value = {"input_features": torch.zeros(1, 128, 3000)}
        tokenizer = Mock()
        tokenizer.encode.return_value = [1]
        waveform = torch.zeros(1, 30 * 16000 + 207 * 160)
        with patch("inference.torchaudio.load", return_value=(waveform, 16000)):
            batch = build_prompt("example.wav", tokenizer, extractor, merge_factor=4)

        self.assertEqual(batch["audio_length"], [[375, 26]])
        self.assertEqual((batch["input_ids"] == 0).sum().item(), 401)
