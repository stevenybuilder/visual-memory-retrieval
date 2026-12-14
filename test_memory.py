import unittest

import numpy as np

from memory import DIM, Memory, proposals, quantize, unpack


def frame(indices):
    n = len(indices)
    boxes = np.tile([0.5, 0.5, 0.1, 0.2], (n, 1))
    descriptors = np.eye(DIM, dtype=np.float32)[indices]
    return boxes, np.ones(n), descriptors, np.zeros(n), np.ones(n)


class Tests(unittest.TestCase):
    def test_query_after_write(self):
        bank = Memory()
        bank.add(*frame([0, 1]))
        a, b = np.eye(DIM)[:2]
        self.assertEqual(bank.query(a).slot, 0)
        self.assertEqual(bank.query(b).slot, 1)

    def test_payload_and_capacity(self):
        target = np.eye(DIM)[21]
        for bits, limit, budget in ((8, 12, 627072), (4, 22, 608640)):
            bank = Memory(bits, limit)
            for _ in range(96):
                bank.add(*frame(list(range(22))))
            self.assertEqual(bank.nbytes, budget)
            self.assertEqual(bank.query(target).logit, float(limit == 22))
            self.assertEqual(bank.query(target).tick, 95)

    def test_expiry(self):
        bank = Memory(window=2)
        a = np.eye(DIM)[0]
        self.assertIsNone(bank.query(a))
        bank.add(*frame([0]))
        bank.add(*frame([]))
        self.assertEqual(bank.query(a).tick, 0)
        bank.add(*frame([]))
        self.assertIsNone(bank.query(a))

    def test_padding_does_not_win(self):
        bank = Memory()
        bank.add(*frame([0]))
        self.assertAlmostEqual(bank.query(-np.eye(DIM)[0]).logit, -1.0)

    def test_age_and_calibration(self):
        a = np.eye(DIM)[0]
        bank = Memory()
        bank.add(*frame([0]))
        bank.add(*frame([1]))
        self.assertEqual(bank.query(a).tick, 0)
        self.assertEqual(bank.query(a, weights=(1, -2)).tick, 1)

    def test_quantization_error(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(22, DIM)).astype(np.float32)
        x[0] = 0
        for bits in (4, 8):
            code, scale = quantize(x, bits)
            reconstructed = unpack(code, bits) * scale[:, None]
            self.assertTrue(np.all(abs(reconstructed - x) <= scale[:, None] / 2 + 1e-6))
        with self.assertRaises(ValueError):
            unpack(np.full((1, DIM // 2), 255, np.uint8), 4)

    def test_proposal_order(self):
        boxes = np.array(
            [[0.5, 0.5, 0.1, 0.1], [0.5, 0.5, 0.1, 0.1], [0.2, 0.2, 0.1, 0.1], [0.0, 0.0, 0.1, 0.1]]
        )
        indices = proposals(boxes, np.array([0.2, 0.7, 0.3, 1.0]))
        self.assertEqual(indices.tolist(), [1, 2])


if __name__ == "__main__":
    unittest.main()
