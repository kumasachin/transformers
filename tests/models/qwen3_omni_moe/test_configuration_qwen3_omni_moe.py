import unittest
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeTalkerCodePredictorConfig

class Qwen3OmniMoeConfigTester(unittest.TestCase):
    def test_code_predictor_config_init(self):
        """
        Check if Qwen3OmniMoeTalkerCodePredictorConfig can be initialized
        without crashing as was in issue #43531
        """

        config = Qwen3OmniMoeTalkerCodePredictorConfig()
        
        self.assertIsNotNone(config)
        
        # default behavior
        self.assertIsNone(config.sliding_window)
        
        # Verify we can explicitly set it
        config_with_arg = Qwen3OmniMoeTalkerCodePredictorConfig(sliding_window=1024)
        self.assertEqual(config_with_arg.sliding_window, 1024)

if __name__ == "__main__":
    unittest.main()