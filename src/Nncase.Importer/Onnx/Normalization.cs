// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System;
using System.IO;
using Nncase.IR;
using Nncase.IR.Math;
using Nncase.IR.NN;
using Nncase.IR.Tensors;
using Onnx;
using F = Nncase.IR.F;

namespace Nncase.Importer
{
    public partial class OnnxImporter
    {
        public static Expr ReshapeToByChannel(Expr v)
        {
            return F.Tensors.Reshape(
                v, F.Tensors.Concat(
                    new IR.Tuple(F.Tensors.ShapeOf(v), new long[] { 1 }, new long[] { 1 }), 0));
        }

        private Expr VisitBatchNormalization(in NodeProto op)
        {
            var x = GetInputExpr(op, 0);
            var (scale, bias) = GetInputExprs(op, 1, 2);
            var (mean, var) = GetInputExprs(op, 3, 4);
            var eps = GetFloatAttribute(op, "epsilon", 1e-05f);
            var mom = GetFloatAttribute(op, "momentum", 0.9f);
            return F.NN.BatchNormalization(x, scale, bias, mean, var, eps, mom);
        }

        private Expr VisitInstanceNormalization(in NodeProto op)
        {
            var input = GetInputExpr(op, 0);
            var (scale, bias) = GetInputExprs(op, 1, 2);
            var eps = GetFloatAttribute(op, "epsilon", 1e-05f);
            return F.NN.InstanceNormalization(input, scale, bias, eps);
        }

        private Expr VisitLpNormalization(in NodeProto op)
        {
            var input = GetInputExpr(op, 0);
            var axis = GetIntAttribute(op, "axis", -1);
            var p = GetIntAttribute(op, "p", 2);
            if (p is not 1 and not 2)
            {
                throw new NotSupportedException($"LpNormalization p {p} is not supported; only p=1 and p=2 are defined by ONNX");
            }

            if (input.CheckedShape.IsRanked)
            {
                var rank = input.CheckedShape.Rank;
                if (axis < -rank || axis >= rank)
                {
                    throw new InvalidDataException($"LpNormalization axis {axis} is out of range for input rank {rank}");
                }

                axis = axis < 0 ? axis + rank : axis;
            }

            var zero = F.Tensors.Cast(0, input.CheckedDataType);
            var norm = p == 1
                ? F.Tensors.ReduceSum(F.Math.Abs(input), new[] { axis }, zero, true)
                : F.Math.Sqrt(F.Tensors.ReduceSum(F.Math.Square(input), new[] { axis }, zero, true));
            return F.Tensors.Where(F.Math.Equal(norm, zero), zero, F.Math.Div(input, norm));
        }

        private Expr VisitLRN(in NodeProto op)
        {
            var input = GetInputExpr(op, 0);
            var alpha = GetFloatAttribute(op, "alpha", 0.0001f);
            var beta = GetFloatAttribute(op, "beta", 0.75f);
            var bias = GetFloatAttribute(op, "bias", 1.0f);
            var size = GetIntAttribute(op, "size");
            return F.NN.LRN(input, alpha, beta, bias, size);
        }
    }
}
