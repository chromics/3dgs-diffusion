"""Meaningful CPU geometry checks; no dataset/model dependencies."""
import unittest
import numpy as np
from voxel_condition import build_grid, rasterize, augment_condition


class GeometryTests(unittest.TestCase):
    def test_adapter_preserves_measured_colour_and_marks_unknown(self):
        g = build_grid([[0, 0, 2.2]], np.ones((1, 1), bool), 1.)
        rgba = np.zeros((3, 3, 4), np.float32)
        depth = np.zeros((3, 3), np.float32)
        K = np.array([[2., 0, 1], [0, 2., 1], [0, 0, 1]])
        args = (g, 0, np.eye(4), K, np.zeros((3, 3), bool))
        out, z, ids = augment_condition(rgba, depth, *args)
        self.assertEqual(out[1, 1, 3], .5)
        self.assertEqual(z[1, 1], 2.)
        rgba[1, 1] = [.2, .3, .4, 1.]
        depth[1, 1] = 2.4
        out, z, ids = augment_condition(rgba, depth, *args)
        np.testing.assert_array_equal(out[1, 1], rgba[1, 1])
        self.assertEqual(z[1, 1], depth[1, 1])
        self.assertEqual(ids[1, 1], -1)

    def test_floor_and_union(self):
        g = build_grid([[-.01, 0, 2], [-.02, 0, 2]],
                       np.array([[True, False], [False, True]]), .1)
        self.assertEqual(g['keys'][0, 0], -1)
        self.assertTrue(g['observed'].all())

    def test_depth_occlusion_veto_and_global_id(self):
        g = build_grid([[0, 0, 2.2], [0, 0, 4.2]],
                       np.array([[False, True], [True, True]]), 1.)
        K = np.array([[2., 0, 1], [0, 2., 1], [0, 0, 1]])
        veto = np.zeros((3, 3), bool)
        z, ids = rasterize(g, 0, np.eye(4), K, 3, 3, veto, .1)
        self.assertEqual(z[1, 1], 4.)
        self.assertEqual(ids[1, 1], 1)  # global, not eligible-local index zero
        z, _ = rasterize(g, 1, np.eye(4), K, 3, 3, veto, .1)
        self.assertEqual(z[1, 1], 2.)
        veto[1, 1] = True
        z, ids = rasterize(g, 1, np.eye(4), K, 3, 3, veto, .1)
        self.assertEqual(z[1, 1], 0.)
        self.assertEqual(ids[1, 1], -1)

    def test_near_crossing_abstains_and_repeat(self):
        g = build_grid([[0, 0, .2]], np.ones((1, 1), bool), 1.)
        args = (g, 0, np.eye(4), np.eye(3), 2, 2, np.zeros((2, 2), bool), .1)
        a, ai = rasterize(*args)
        b, bi = rasterize(*args)
        self.assertTrue(np.array_equal(a, b) and np.array_equal(ai, bi))
        self.assertFalse(a.any())


if __name__ == '__main__':
    unittest.main()
