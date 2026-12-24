// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using Nncase.IR;
using Onnx;
using static Nncase.IR.F.NN;
using static Nncase.IR.F.Tensors;

namespace Nncase.Importer
{
    public partial class OnnxImporter
    {
        private Expr VisitOneHot(in NodeProto op)
        {
            var (indices, depth) = GetInputExprs(op, 0, 1);
            var values = GetInputExpr(op, 2);
            var axis = GetIntAttribute(op, "axis", -1);
            var normalizedIndices = indices.CheckedDataType == DataTypes.Int32
                || indices.CheckedDataType == DataTypes.Int64
                ? indices
                : Cast(indices, DataTypes.Int64);
            return OneHot(OneHotMode.ProcessNeg, normalizedIndices, depth, values, axis);
        }
    }
}
