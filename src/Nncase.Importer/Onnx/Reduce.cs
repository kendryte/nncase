// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System;
using Nncase.IR;
using Onnx;
using F = Nncase.IR.F;

namespace Nncase.Importer
{
    public partial class OnnxImporter
    {
        private Expr VisitReduce(in NodeProto op, ReduceOp reduceOp, Expr initValue)
        {
            return ReduceCore(op, reduceOp, initValue, expr => expr, expr => expr, GetOpSet(op));
        }

        private Expr ReduceCore(
            in NodeProto op,
            ReduceOp reduceOp,
            Expr initValue,
            Func<Expr, Expr> inputTransform,
            Func<Expr, Expr> outputTransform,
            long opVersion = 999)
        {
            var input = GetInputExpr(op, 0);
            Expr axis;

            if ((reduceOp == ReduceOp.Sum && opVersion < 13) || (reduceOp != ReduceOp.Sum && GetOpSet(op) < 18))
            {
                axis = GetAxesAttribute(op, input);
            }
            else
            {
                if (op.Input.Count > 1)
                {
                    axis = GetInputExpr(op, 1);
                    if (axis.CheckedShape.IsFixed && axis.CheckedShape.Size == 0)
                    {
                        var noopWithEmptyAxes = GetOptionIntAttribute(op, "noop_with_empty_axes").Or(0);
                        if (noopWithEmptyAxes == 1)
                        {
                            return input;
                        }

                        axis = ComputeDefaultAxes(input);
                    }
                }
                else
                {
                    var noopWithEmptyAxes = GetOptionIntAttribute(op, "noop_with_empty_axes").Or(0);
                    if (noopWithEmptyAxes == 1)
                    {
                        return input;
                    }
                    else
                    {
                        axis = ComputeDefaultAxes(input);
                    }
                }
            }

            var keepDims = GetBoolAttribute(op, "keepdims", true);
            var reduced = reduceOp switch
            {
                var x when x == ReduceOp.Max && input.CheckedDataType == DataTypes.Int64 => F.Tensors.Reduce(reduceOp, inputTransform(input), axis, long.MinValue, keepDims),
                var x when x == ReduceOp.Max && input.CheckedDataType == DataTypes.Int32 => F.Tensors.Reduce(reduceOp, inputTransform(input), axis, int.MinValue, keepDims),
                var x when x == ReduceOp.Min && input.CheckedDataType == DataTypes.Int64 => F.Tensors.Reduce(reduceOp, inputTransform(input), axis, long.MaxValue, keepDims),
                var x when x == ReduceOp.Min && input.CheckedDataType == DataTypes.Int32 => F.Tensors.Reduce(reduceOp, inputTransform(input), axis, int.MaxValue, keepDims),
                var x when x == ReduceOp.Max && input.CheckedDataType == DataTypes.Float32 => F.Tensors.Reduce(reduceOp, inputTransform(input), axis, float.MinValue, keepDims),
                var x when x == ReduceOp.Max && input.CheckedDataType == DataTypes.Float16 => F.Tensors.Reduce(reduceOp, inputTransform(input), axis, Half.MinValue, keepDims),
                var x when x == ReduceOp.Max && input.CheckedDataType == DataTypes.BFloat16 => F.Tensors.Reduce(reduceOp, inputTransform(input), axis, BFloat16.RoundToBFloat16(float.MinValue), keepDims),
                var x when x == ReduceOp.Min && input.CheckedDataType == DataTypes.Float32 => F.Tensors.Reduce(reduceOp, inputTransform(input), axis, float.MaxValue, keepDims),
                var x when x == ReduceOp.Min && input.CheckedDataType == DataTypes.Float16 => F.Tensors.Reduce(reduceOp, inputTransform(input), axis, Half.MaxValue, keepDims),
                var x when x == ReduceOp.Min && input.CheckedDataType == DataTypes.BFloat16 => F.Tensors.Reduce(reduceOp, inputTransform(input), axis, BFloat16.RoundToBFloat16(float.MaxValue), keepDims),
                _ => F.Tensors.Reduce(reduceOp, inputTransform(input), axis, F.Tensors.Cast(initValue, input.CheckedDataType), keepDims),
            };
            return outputTransform(reduced);
        }

        private Expr ReduceSumZero(in NodeProto op, Func<Expr, Expr> inputTransform, Func<Expr, Expr> outputTransform)
        {
            // Reduce_sum opVersion 13 == other reduce opVersion 18. Axis is not Attributes.
            // If GetOpSet(op) > 13, use reduce_sum opVersion 11. Axis is Attributes.
            return ReduceCore(op, ReduceOp.Sum, 0f, inputTransform, outputTransform, GetOpSet(op) >= 18 ? 13 : 11);
        }

        private Expr VisitReduceL1(in NodeProto op)
        {
            return ReduceSumZero(op, F.Math.Abs, expr => expr);
        }

        private Expr VisitReduceL2(in NodeProto op)
        {
            return ReduceSumZero(op, F.Math.Square, F.Math.Sqrt);
        }

        // ReduceLogSum(x) = Log(ReduceSum(x))
        private Expr VisitReduceLogSum(in NodeProto op)
        {
            return ReduceSumZero(op, expr => expr, F.Math.Log);
        }

        // ReduceLogSumExp(x) = Log(Sum(Exp(x)))
        private Expr VisitReduceLogSumExp(in NodeProto op)
        {
            return ReduceSumZero(op, F.Math.Exp, F.Math.Log);
        }

        // ReduceSumSquare(x) = Sum(Square(x))
        private Expr VisitReduceSumSquare(in NodeProto op)
        {
            return ReduceSumZero(op, F.Math.Square, expr => expr);
        }
    }
}
