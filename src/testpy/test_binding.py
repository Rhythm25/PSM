import unittest
import torch
import numpy as np
import vredner

class TestBinding(unittest.TestCase):
    def test_binding(self):
        a = vredner.test_render()
        print(a)        