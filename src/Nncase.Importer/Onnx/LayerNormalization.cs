// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System;
using Nncase.IR;
using Onnx;
using static Nncase.IR.F.NN;

namespace Nncase.Importer
{
    public partial class OnnxImporter
    {
        private Expr VisitLayerNormalization(in NodeProto op)
        {
            if (op.Output.Count != 1)
            {
                throw new NotSupportedException("LayerNormalization optional mean and inverse standard deviation outputs are not supported");
            }

            var input = GetInputExpr(op, 0);
            var scale = GetInputExpr(op, 1);
            var bias = GetInputExpr(op, 2);
            var axis = checked((int)GetIntAttribute(op, "axis", -1));
            var epsilon = GetFloatAttribute(op, "epsilon", 1e-5f);
            var stashType = GetIntAttribute(op, "stash_type", 1);
            if (stashType != 1)
            {
                throw new NotSupportedException($"LayerNormalization stash_type {stashType} is not supported");
            }

            return LayerNorm(axis, epsilon, input, scale, bias);
        }
    }
}
