# Copyright 2019-2021 Canaan Inc.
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
# pylint: disable=invalid-name, unused-argument, import-outside-toplevel

import pytest
import onnx
import numpy as np
from onnx import helper
from onnx import TensorProto
from onnx_test_runner import OnnxTestRunner


def _make_module(in_shape, axis, epsilon):
    rank = len(in_shape)
    norm_shape = in_shape[axis if axis >= 0 else axis + rank:]

    input = helper.make_tensor_value_info('input', TensorProto.FLOAT, in_shape)
    output = helper.make_tensor_value_info('output', TensorProto.FLOAT, in_shape)

    initializers = [
        helper.make_tensor('scale', TensorProto.FLOAT, norm_shape,
                           np.random.rand(*norm_shape).astype(np.float32).flatten().tolist()),
        helper.make_tensor('bias', TensorProto.FLOAT, norm_shape,
                           np.random.rand(*norm_shape).astype(np.float32).flatten().tolist()),
    ]

    attributes_dict = {}
    if axis is not None:
        attributes_dict['axis'] = axis
    if epsilon is not None:
        attributes_dict['epsilon'] = epsilon

    node = onnx.helper.make_node(
        'LayerNormalization',
        inputs=['input', 'scale', 'bias'],
        outputs=['output'],
        **attributes_dict
    )

    graph_def = helper.make_graph([node], 'test-model', [input], [output], initializer=initializers)

    op = onnx.OperatorSetIdProto()
    op.version = 17
    return helper.make_model(graph_def, producer_name='onnx', opset_imports=[op])


in_shapes = [
    [1, 77, 768],
    [1, 3, 16, 16],
]

axes = [
    -1,
    1,
]

epsilons = [
    None,
    1e-6,
]


@pytest.mark.parametrize('in_shape', in_shapes)
@pytest.mark.parametrize('axis', axes)
@pytest.mark.parametrize('epsilon', epsilons)
def test_layer_normalization(in_shape, axis, epsilon, request):
    model_def = _make_module(in_shape, axis, epsilon)

    runner = OnnxTestRunner(request.node.name)
    model_file = runner.from_onnx_helper(model_def)
    runner.run(model_file)


if __name__ == "__main__":
    pytest.main(['-vv', 'test_layer_normalization.py'])
