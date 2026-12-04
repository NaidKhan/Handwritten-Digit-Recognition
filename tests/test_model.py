import unittest
import torch

from src.models.digit_cnn import DigitCNN


class TestDigitCNN(unittest.TestCase):

    def test_model_output_shape(self):
        model = DigitCNN()
        sample_input = torch.randn(4, 1, 28, 28)

        output = model(sample_input)

        self.assertEqual(output.shape, (4, 10))


if __name__ == "__main__":
    unittest.main()