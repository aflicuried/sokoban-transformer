"""Offline checks of the generated tensors, attention arithmetic and both graders."""
import hashlib
import json
import unittest

import numpy as np

import check
from build_model import build
from compare import compare
from compile_net import export
from fixtures import CASES, board
from net import HERE, attend, linear, load, predict
from solve import indexed, parse_board
import verify


class Weights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.w = load()

    def test_exact_export(self):
        cfg, w = build()
        self.assertEqual(cfg, self.cfg)
        self.assertEqual(w.keys(), self.w.keys())
        for name in w:
            np.testing.assert_array_equal(w[name], self.w[name], strict=True)
        self.assertEqual(sum(a.size for a in w.values()), 38651)
        self.assertEqual(sum(np.count_nonzero(a) for a in w.values()), 1341)
        header = hashlib.sha256(export(cfg, w).encode()).hexdigest()
        for name in ("test", "hard"):
            report = json.loads((HERE/"results"/(name+".json")).read_text())
            self.assertEqual(header, report["compiled_sha256"])

    def test_saturated_line_near_budget(self):
        # Use actual causal matrices, including a penalized duplicate at each ID.
        m = np.zeros((14, 30))
        m[:,8] = np.repeat(np.arange(31_999_994,32_000_001), 2)
        m[:,9] = m[:,8] ** 2
        m[::2,10] = 1
        m[:,12] = np.arange(len(m))
        m[:,2] = m[:,8]
        q,k,v = [linear(m, self.w["dec_00_"+suffix]) for suffix in "qkv"]
        np.testing.assert_array_equal(attend(q,k,v), v[np.arange(len(m))//2*2])

    def test_point_null_and_near_miss(self):
        m = np.zeros((3, 30))
        m[:,12] = [42, 42, 43]
        m[:,13] = m[:,12]**2
        m[:,14:18] = [[15,21,27,53],[15,21,27,54],[15,21,27,53]]
        m[:,18] = (m[:,14:18]**2).sum(axis=1)
        m[:,11] = [1,0,0]
        k = linear(m, self.w["dec_09_k"])
        v = linear(m, self.w["dec_09_v"])
        null = self.w["dec_09_null"]
        q = 8192*np.column_stack((2*m[:,12],2*m[:,14:18],np.ones(3),-m[:,13]-m[:,18]))
        got = attend(q, np.vstack((k,null[:-1])), np.vstack((v,null[-1:])))
        np.testing.assert_array_equal(got.ravel(), [1,0,0])

    def test_dense_small(self):
        model = self.cfg, self.w
        self.assertEqual(predict(model, CASES["done"]), ("","EOS",100))
        self.assertEqual(predict(model, CASES["one"])[:2], ("R","EOS"))
        self.assertEqual(predict(model, CASES["blocked"])[1], "FAIL")
        self.assertEqual(predict(model, CASES["corridor"], 10), ("","LIMIT",10))

    @unittest.skipUnless((HERE/"build/run").exists(), "compile_net.py enables the indexed checks")
    def test_compare(self):
        for name, grid in CASES.items():
            with self.subTest(name=name):
                compare((self.cfg,self.w), name, grid, 2000, HERE/"build/run")
        self.assertEqual(indexed(CASES["corridor"], 10), ("","LIMIT",10))


class Scoring(unittest.TestCase):
    def test_parse(self):
        g = CASES["one"]
        s = "\n".join(g[i:i+10] for i in range(0,100,10))
        self.assertEqual(parse_board(s), g)
        for bad in (s[1:], s.replace("@", "."), s.replace("*", "a"), s.replace("#", " ", 1)):
            with self.assertRaises(ValueError):
                parse_board(bad)

    def test_agreement_and_rejections(self):
        for g, moves, ok, pushes in [
                (CASES["one"], "R", True, 1), (CASES["one"], "", False, 0),
                (CASES["one"], "RR", False, 1), (CASES["one"], "U", False, 0),
                (CASES["one"], "R!", False, 1), (CASES["done"], "", True, 0),
                (board("@$$..**"), "R", False, 0),
                (CASES["corridor"], "RRDLLRRRU", True, 3)]:
            with self.subTest(moves=moves, grid=g):
                self.assertEqual(check.replay(g, moves)[:2], (ok, pushes))
                self.assertEqual(verify.replay(g, moves), (ok, pushes))


if __name__ == "__main__":
    unittest.main()
