// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Diagnostics;
using System.IO;
using System.Linq;
using Google.Protobuf;
using Google.Protobuf.Collections;
using LanguageExt;
using NetFabric.Hyperlinq;
using Nncase.IR;
using Nncase.IR.Tensors;
using Onnx;
using Tuple = Nncase.IR.Tuple;

namespace Nncase.Importer;

public sealed partial class OnnxImporter : BaseImporter
{
    private readonly ModelProto _model;
    private readonly GraphProto _graph;
    private readonly Dictionary<string, long> _opSetMap;
    private Dictionary<string, Expr>? _outputTensors;
    private Dictionary<string, TensorProto>? _constTensors;
    private Dictionary<string, Var> _dynVarMap = new();
    private Dictionary<string, int> _fixVarMap = new();

    /// <summary>
    /// Initializes a new instance of the <see cref="OnnxImporter"/> class.
    /// </summary>
    /// <param name="onnxModel">Onnx model stream.</param>
    /// <param name="compileSession">Compile session.</param>
    public OnnxImporter(Stream onnxModel, CompileSession compileSession)
        : base(compileSession)
    {
        _opSetMap = new Dictionary<string, long>();
        _model = ModelProto.Parser.ParseFrom(new CodedInputStream(onnxModel, true));

        foreach (var opSet in _model.OpsetImport)
        {
            // Merged models (e.g. onnx.compose.merge_models) can repeat a domain; ONNX Runtime accepts
            // repeats with the same version, so only conflicting versions are an invalid model.
            if (_opSetMap.TryGetValue(opSet.Domain, out var version))
            {
                if (version != opSet.Version)
                {
                    throw new InvalidDataException($"ONNX opset_import declares domain '{opSet.Domain}' with conflicting versions {version} and {opSet.Version}.");
                }

                continue;
            }

            _opSetMap.Add(opSet.Domain, opSet.Version);
        }

        _graph = _model.Graph;
    }

    /// <inheritdoc/>
    protected override (IEnumerable<Var> Inputs, Dictionary<Var, Expr[]> VarMap) CreateInputs()
    {
        var bucketOptions = CompileSession.CompileOptions.ShapeBucketOptions;
        _fixVarMap = bucketOptions.FixVarMap;
        _constTensors = _graph.Initializer
            .ToDictionary(tensor => tensor.Name, tensor => tensor);

        var originInputs = _graph.Input
            .Where(n => !_constTensors.ContainsKey(n.Name));
        var createdInputs = originInputs.Select(n => new Var(n.Name, GetIRType(n))).ToArray();
        _dynVarMap = _graph.Input.SelectMany(input => input.Type.TensorType.Shape.Dim.Where(d => IsDynamicDim(d)))
            .Select(v => v.DimParam).ToHashSet().Select(v => new Var(v, new TensorType(DataTypes.Int32, Shape.Scalar)))
            .ToDictionary(v => v.Name, v => v);
        var varMap = originInputs
            .Select((v, i) => (createdInputs[i], GetOriginShape(v)))
            .ToDictionary(tup => tup.Item1, tup => tup.Item2);

        CompileSession.CompileOptions.ShapeBucketOptions =
            bucketOptions with { VarMap = varMap };
        _outputTensors = createdInputs.ToDictionary(n => n.Name, n => (Expr)n);
        return (createdInputs, varMap);
    }

    /// <inheritdoc/>
    protected override void ConvertOp()
    {
        foreach (var node in _graph.Node)
        {
            try
            {
                Visit(node);
            }
            catch (Exception) when (HasUnsupportedOps)
            {
                // Nodes fed by an unsupported op see a None input and cannot be converted; keep going so the
                // import reports UNSUPPORTED_OP with every unsupported op instead of this follow-up failure.
                foreach (var output in node.Output)
                {
                    _outputTensors![output] = None.Default;
                }
            }
        }

        CompileSession.Diagnostics.NodeOp = null;
        CompileSession.Diagnostics.NodeName = null;
    }

    /// <inheritdoc/>
    protected override Expr CreateOutputs()
    {
        var outputs = _graph.Output.Select(o => _outputTensors![o.Name]).ToArray();
        var body = outputs.Length > 1 ? new IR.Tuple(outputs) : outputs[0];
        return body;
    }

    private void Visit(NodeProto op)
    {
        CompileSession.Diagnostics.NodeOp = op.OpType;
        CompileSession.Diagnostics.NodeName = op.Name;
        AddOpInModel(op.OpType);
        var output = op.OpType switch
        {
            "Abs" => VisitUnary(op, UnaryOp.Abs),
            "Acos" => VisitUnary(op, UnaryOp.Acos),
            "Acosh" => VisitUnary(op, UnaryOp.Acosh),
            "And" => VisitBinary(op, BinaryOp.LogicalAnd),
            "ArgMax" => VisitReduceArg(op, ReduceArgOp.ArgMax),
            "ArgMin" => VisitReduceArg(op, ReduceArgOp.ArgMin),
            "Asin" => VisitUnary(op, UnaryOp.Asin),
            "Asinh" => VisitUnary(op, UnaryOp.Asinh),
            "Add" => VisitBinary(op, BinaryOp.Add),
            "AveragePool" => VisitReduceWindow2D(op, ReduceOp.Mean, 0f),
            "BatchNormalization" => VisitBatchNormalization(op),
            "Cast" => VisitCast(op),
            "Ceil" => VisitUnary(op, UnaryOp.Ceil),
            "Celu" => VisitCelu(op),
            "Clip" => VisitClip(op),
            "Concat" => VisitConcat(op),
            "Constant" => VisitConstant(op),
            "ConstantOfShape" => VisitConstantOfShape(op),
            "Conv" => VisitConv2D(op),
            "ConvTranspose" => VisitConv2DTranspose(op),
            "Cos" => VisitUnary(op, UnaryOp.Cos),
            "Cosh" => VisitUnary(op, UnaryOp.Cosh),
            "CumSum" => VisitCumSum(op),
            "DepthToSpace" => VisitDepthToSpace(op),

            "DequantizeLinear" => VisitDequantizeLinear(op),
            "Div" => VisitBinary(op, BinaryOp.Div),
            "Dropout" => VisitDropout(op),
            "Einsum" => VisitEinsum(op),
            "Elu" => VisitElu(op),
            "Equal" => VisitCompare(op, CompareOp.Equal),
            "Exp" => VisitUnary(op, UnaryOp.Exp),
            "Erf" => VisitErf(op),
            "Expand" => VisitExpand(op),
            "Flatten" => VisitFlatten(op),
            "Floor" => VisitUnary(op, UnaryOp.Floor),
            "Gather" => VisitGather(op),
            "GatherElements" => VisitGatherElements(op),
            "GatherND" => VisitGatherND(op),
            "Gemm" => VisitGemm(op),
            "GlobalAveragePool" => VisitReduceWindow2D(op, ReduceOp.Mean, 0f, true),
            "GlobalMaxPool" => VisitReduceWindow2D(op, ReduceOp.Max, float.MinValue, true),
            "Greater" => VisitCompare(op, CompareOp.GreaterThan),
            "GreaterOrEqual" => VisitCompare(op, CompareOp.GreaterOrEqual),
            "GridSample" => VisitGridSample(op),
            "Hardmax" => VisitHardmax(op),
            "HardSigmoid" => VisitHardSigmoid(op),
            "HardSwish" => VisitHardSwish(op),
            "Identity" => VisitIdentity(op),
            "InstanceNormalization" => VisitInstanceNormalization(op),
            "LayerNormalization" => VisitLayerNormalization(op),
            "LpNormalization" => VisitLpNormalization(op),
            "LeakyRelu" => VisitLeakyRelu(op),
            "Less" => VisitCompare(op, CompareOp.LowerThan),
            "LessOrEqual" => VisitCompare(op, CompareOp.LowerOrEqual),
            "Log" => VisitUnary(op, UnaryOp.Log),
            "LogSoftmax" => VisitLogSoftmax(op),
            "LRN" => VisitLRN(op),
            "LSTM" => VisitLSTM(op),
            "MatMul" => VisitMatMul(op),
            "MaxPool" => VisitReduceWindow2D(op, ReduceOp.Max, float.MinValue),
            "Max" => VisitBinary(op, BinaryOp.Max),
            "Min" => VisitBinary(op, BinaryOp.Min),
            "Mod" => VisitBinary(op, BinaryOp.Mod),
            "Mul" => VisitBinary(op, BinaryOp.Mul),
            "Neg" => VisitUnary(op, UnaryOp.Neg),
            "Not" => VisitUnary(op, UnaryOp.LogicalNot),
            "Or" => VisitBinary(op, BinaryOp.LogicalOr),
            "OneHot" => VisitOneHot(op),
            "Pad" => VisitPad(op),
            "Pow" => VisitBinary(op, BinaryOp.Pow),
            "PRelu" => VisitPRelu(op),

            "QuantizeLinear" => VisitQuantizeLinear(op),
            "QLinearConv" => VisitQLinearConv(op),
            "QLinearMatMul" => VisitQLinearMatMul(op),
            "RandomNormal" => VisitRandomNormal(op),
            "RandomNormalLike" => VisitRandomNormalLike(op),
            "RandomUniform" => VisitRandomUniform(op),
            "RandomUniformLike" => VisitRandomUniformLike(op),
            "Range" => VisitRange(op),
            "ReduceL1" => VisitReduceL1(op),
            "ReduceL2" => VisitReduceL2(op),
            "ReduceLogSum" => VisitReduceLogSum(op),
            "ReduceLogSumExp" => VisitReduceLogSumExp(op),
            "ReduceMax" => VisitReduce(op, ReduceOp.Max, float.MinValue),
            "ReduceMean" => VisitReduce(op, ReduceOp.Mean, 0f),
            "ReduceMin" => VisitReduce(op, ReduceOp.Min, float.MaxValue),
            "ReduceProd" => VisitReduce(op, ReduceOp.Prod, 1f),
            "ReduceSum" => VisitReduce(op, ReduceOp.Sum, 0f),
            "ReduceSumSquare" => VisitReduceSumSquare(op),
            "Relu" => VisitRelu(op),
            "Reshape" => VisitReshape(op),

            "Resize" => VisitResize(op),
            "ReverseSequence" => VisitReverseSequence(op),
            "Round" => VisitRound(op),
            "ScatterND" => VisitScatterND(op),
            "Selu" => VisitSelu(op),
            "Shape" => VisitShape(op),
            "Sin" => VisitUnary(op, UnaryOp.Sin),
            "Sinh" => VisitUnary(op, UnaryOp.Sinh),
            "Sigmoid" => VisitSigmoid(op),
            "Sign" => VisitUnary(op, UnaryOp.Sign),
            "Size" => VisitSize(op),
            "Slice" => VisitSlice(op),
            "Softmax" => VisitSoftmax(op),
            "Softplus" => VisitSoftplus(op),
            "Softsign" => VisitSoftsign(op),
            "SpaceToDepth" => VisitSpaceToDepth(op),
            "Split" => VisitSplit(op),
            "Sqrt" => VisitUnary(op, UnaryOp.Sqrt),
            "Squeeze" => VisitSqueeze(op),
            "Sub" => VisitBinary(op, BinaryOp.Sub),
            "Sum" => VisitSum(op),
            "Tan" => VisitTan(op),
            "Tanh" => VisitUnary(op, UnaryOp.Tanh),
            "Tile" => VisitTile(op),
            "Trilu" => VisitTrilu(op),
            "TopK" => VisitTopK(op),
            "Transpose" => VisitTranspose(op),

            "Upsample" => VisitUpsample(op),
            "Unsqueeze" => VisitUnsqueeze(op),
            "Where" => VisitWhere(op),
            _ => UnSupportedOp(op.OpType),
        };

        List<string> outputNames = new();

        var outputsCount = op.Output.Count;
        for (int i = 0; i < outputsCount; i++)
        {
            outputNames.Add(op.Output[i]);
        }

        output.Metadata.OutputNames = outputNames;

        AddToOutputs(_outputTensors!, op.Output.ToArray(), output);
    }

    // about op set: https://github.com/onnx/onnx/issues/3678
    private long GetOpSet(string domain)
    {
        return _opSetMap[domain];
    }

    private long GetOpSet(NodeProto node)
    {
        return _opSetMap[node.Domain];
    }
}
