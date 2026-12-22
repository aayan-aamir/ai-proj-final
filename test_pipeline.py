import itertools
import unittest
import numpy as np
from detector import load_model, analyse, events, states, START
from hmm import decode, INITIAL, EMISSION
from score import match


class Checks(unittest.TestCase):
    def test_viterbi_and_forward_against_enumeration(self):
        a = np.array([[0.8, 0.2], [0.1, 0.9]])
        v = [0, 1, 1, 1, 0]
        paths = list(itertools.product([0, 1], repeat=len(v)))

        def probability(z):
            result = INITIAL[z[0]] * EMISSION[z[0], v[0]]
            for i in range(1, len(v)):
                result *= a[z[i - 1], z[i]] * EMISSION[z[i], v[i]]
            return result

        probs = np.array(list(map(probability, paths)))
        path, f = decode(v, a)
        self.assertAlmostEqual(probability(path), max(probs))
        self.assertAlmostEqual(
            f[-1], probs[np.array(paths)[:, -1] == 1].sum() / probs.sum()
        )

    def test_uses_evidence(self):
        _, a = load_model()
        p = np.zeros((200, 2, 5))
        p[:, :, 0] = 1
        p[10:50, 1] = p[115, 0] = p[145:185, 1] = [0, 1, 0, 0, 0]
        votes, path, _ = states(p, a)
        self.assertFalse(votes[:START].any())
        self.assertEqual(votes[115, 0], 1)
        self.assertEqual(events(p, path), [(2, "Turn", 29.0, 37.0)])

    def test_model_and_shapes(self):
        m = load_model()
        np.testing.assert_allclose(m[1].sum(1), 1)
        p, _, z, _ = analyse(np.zeros((130, 144, 256, 3), np.uint8), m)
        self.assertEqual(p.shape, (130, 2, 5))
        np.testing.assert_allclose(p.sum(2), 1, atol=1e-5)
        self.assertFalse(z[:START].any())

    def test_matches_are_unique_and_seat_specific(self):
        truth = [(1, "T", 4, 7), (1, "R", 9, 15)]
        self.assertEqual(len(match(truth, [(1, "Turn", 4, 15)])), 1)
        self.assertFalse(match(truth, [(2, "Turn", 4, 15), (1, "Turn", 3, 4.8)]))


if __name__ == "__main__":
    unittest.main()
