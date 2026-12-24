// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using Nncase.IR;
using Nncase.IR.Math;
using Onnx;
using F = Nncase.IR.F;

namespace Nncase.Importer
{
    public partial class OnnxImporter
    {
        private Expr VisitUnary(NodeProto op, UnaryOp unaryOp)
        {
            var input = GetInputExpr(op, 0);
            return F.Math.Unary(unaryOp, input);
        }

        private Expr VisitTan(NodeProto op)
        {
            var input = GetInputExpr(op, 0);
            return F.Math.Div(F.Math.Sin(input), F.Math.Cos(input));
        }

        private Expr VisitRound(NodeProto op)
        {
            var input = GetInputExpr(op, 0);
            var zero = F.Tensors.Cast(0, input.CheckedDataType);
            return F.Tensors.Where(
                F.Math.LessThan(input, zero),
                F.Math.Neg(F.Math.Round(F.Math.Neg(input))),
                F.Math.Round(input));
        }
    }
}
