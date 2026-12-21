"""Reads the file from `cargo run --example vdb_sample` with the reference OpenVDB library and
compares every voxel. Needs Ubuntu's python3-openvdb."""
import sys

import numpy as np
import pyopenvdb as vdb

grids = {g.name: g for g in vdb.readAll(sys.argv[1])[0]}
shape = (40, 24, 150)
x, y, z = np.mgrid[0:40, 0:24, 0:150]

density = np.zeros(shape, np.float32)
grids["density"].copyToArray(density)
want = np.where((x >= 3) & (y >= 5) & (z >= 7), x + 0.25 * y + 0.125 * z, 0)
assert np.array_equal(density, want), "density differs"
assert grids["density"].activeVoxelCount() == (want != 0).sum(), "wrong active voxels"

velocity = np.zeros(shape + (3,), np.float32)
grids["velocity"].copyToArray(velocity)
assert np.array_equal(velocity, np.stack([x, -y, z * 0.5], -1)), "velocity differs"
assert np.allclose(grids["density"].transform.indexToWorld((0, 0, 0)), (-0.975, 2.025, 0.525))
print("VDB file matches the reference library exactly")
