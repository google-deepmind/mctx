# Copyright 2021 DeepMind Technologies Limited. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for action selection."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from mctx._src import action_selection
import numpy as np


class MaskedArgmaxTest(parameterized.TestCase):

  @parameterized.parameters(False, True)
  def test_negative_infinity_ties(self, jit):
    select = action_selection.masked_argmax
    if jit:
      select = jax.jit(select)

    scores = jnp.array([10., -jnp.inf, -jnp.inf])
    mask = jnp.array([True, False, False])
    self.assertEqual(select(scores, mask), 1)

  @parameterized.parameters(False, True)
  def test_batched_masks(self, jit):
    select = action_selection.masked_argmax
    if jit:
      select = jax.jit(select)

    scores = jnp.array([[10., -jnp.inf, -jnp.inf],
                        [3., 9., 3.],
                        [9., 2., 1.],
                        [9., 2., 1.]])
    mask = jnp.array([[1, 1, 0],
                      [0, 1, 0],
                      [1, 1, 1],
                      [0, 0, 0]])
    actual = select(scores, mask)
    self.assertEqual(actual.dtype, jnp.int32)
    np.testing.assert_array_equal(actual, [2, 0, 0, 0])

  def test_no_mask(self):
    scores = jnp.array([-jnp.inf, -jnp.inf, -jnp.inf])
    self.assertEqual(action_selection.masked_argmax(scores, None), 0)


if __name__ == "__main__":
  absltest.main()
