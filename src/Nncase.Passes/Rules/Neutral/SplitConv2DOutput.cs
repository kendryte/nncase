// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System.Linq;
using Nncase.IR;
using Nncase.Passes.Analysis;
using Nncase.PatternMatch;
using static Nncase.IR.F.NN;
using static Nncase.PatternMatch.F.NN;
using static Nncase.PatternMatch.F.Tensors;
using static Nncase.PatternMatch.Utility;

namespace Nncase.Passes.Rules.Neutral;

/// <summary>
/// GetItem(Split(Conv2D(x, w, b), axis 1, sections), i) => Conv2D(x, w[s_i], b[s_i]).
/// Attention blocks (EfficientViT) split one qkv convolution into q, k and v by output channel; the split runs on
/// the CPU and every part is quantized by a separate KPU call. Convolutions of the parts output their own ranges
/// directly. Only ungrouped convolutions whose output is used by the split alone.
/// </summary>
[RuleGenerator]
public sealed partial class SplitConv2DOutputChannels : IRewriteRule
{
    /// <inheritdoc/>
    public IPattern Pattern { get; } = IsGetItem(
        null,
        "getItem",
        IsSplit(
            "split",
            "splitCall",
            _ => true,
            IsConv2D(
                "conv",
                "convCall",
                _ => true,
                IsWildcard("input"),
                IsTensorConst("weights"),
                IsTensorConst("bias"),
                IsWildcard("strides"),
                IsWildcard("paddings"),
                IsWildcard("dilation"),
                IsTensorConst("groups"),
                IsWildcard("fusedClamp")),
            IsTensorConst("axis"),
            IsTensorConst("sections")),
        IsTensorConst("index"));

    private Expr? GetReplace(IR.NN.Conv2D conv, Call convCall, Call splitCall, Expr input, Tensor<float> weights, Tensor<float> bias, Expr strides, Expr paddings, Expr dilation, int groups, Expr fusedClamp, int axis, long[] sections, int index, RunPassContext context)
    {
        if (groups != 1 || convCall.CheckedShape.Rank != 4 || (axis != 1 && axis != -3) || index < 0 || index >= sections.Length)
        {
            return null;
        }

        if (context.Driver is DataflowPass && context.GetAnalysis<IExprUserAnalysisResult>()[convCall].Count() != 1)
        {
            return null;
        }

        int start = (int)sections.Take(index).Sum();
        int count = (int)sections[index];
        int oc = weights.Shape[0].FixedValue;
        if (sections.Sum() != oc)
        {
            return null;
        }

        var w = weights.ToArray();
        int perOc = w.Length / oc;
        var newWeights = Tensor.From(w.Skip(start * perOc).Take(count * perOc).ToArray(), new[] { count, weights.Shape[1].FixedValue, weights.Shape[2].FixedValue, weights.Shape[3].FixedValue });
        var newBias = Tensor.From(bias.ToArray().Skip(start).Take(count).ToArray(), new[] { count });
        return Conv2D(input, newWeights, newBias, strides, paddings, dilation, conv.PadMode, groups, fusedClamp);
    }
}

/// <summary>
/// GetItem(Split(Swish(Conv2D(x, w, b)), axis 1, sections), i) => Swish(Conv2D(x, w[s_i], b[s_i])).
/// The YOLOv8/YOLO11 C2f block splits the SiLU output of its first 1x1 convolution into two halves; the split is a
/// separate KPU copy of a float tensor. Swish is elementwise, so it commutes with the channel split.
/// </summary>
[RuleGenerator]
public sealed partial class SplitSwishConv2DOutputChannels : IRewriteRule
{
    /// <inheritdoc/>
    public IPattern Pattern { get; } = IsGetItem(
        null,
        "getItem",
        IsSplit(
            "split",
            "splitCall",
            _ => true,
            IsWildcard("act"),
            IsTensorConst("axis"),
            IsTensorConst("sections")),
        IsTensorConst("index"));

    private Expr? GetReplace(Expr act, int axis, long[] sections, int index, RunPassContext context)
    {
        if (act is not Call { Target: IR.NN.Swish } swish || swish.Arguments[0] is not Call { Target: IR.NN.Conv2D conv } convCall
            || convCall.CheckedShape.Rank != 4 || (axis != 1 && axis != -3) || index < 0 || index >= sections.Length
            || convCall[IR.NN.Conv2D.Weights] is not TensorConst wc || convCall[IR.NN.Conv2D.Bias] is not TensorConst bc
            || convCall[IR.NN.Conv2D.Groups] is not TensorConst gc || gc.Value.ToScalar<int>() != 1)
        {
            return null;
        }

        if (context.Driver is DataflowPass
            && (context.GetAnalysis<IExprUserAnalysisResult>()[convCall].Count() != 1 || context.GetAnalysis<IExprUserAnalysisResult>()[swish].Count() != 1))
        {
            return null;
        }

        var weights = wc.Value.Cast<float>();
        int oc = weights.Shape[0].FixedValue;
        if (sections.Sum() != oc)
        {
            return null;
        }

        int start = (int)sections.Take(index).Sum();
        int count = (int)sections[index];
        var w = weights.ToArray();
        int perOc = w.Length / oc;
        var newWeights = Tensor.From(w.Skip(start * perOc).Take(count * perOc).ToArray(), new[] { count, weights.Shape[1].FixedValue, weights.Shape[2].FixedValue, weights.Shape[3].FixedValue });
        var newBias = Tensor.From(bc.Value.Cast<float>().ToArray().Skip(start).Take(count).ToArray(), new[] { count });
        var part = Conv2D(convCall[IR.NN.Conv2D.Input], newWeights, newBias, convCall[IR.NN.Conv2D.Stride], convCall[IR.NN.Conv2D.Padding], convCall[IR.NN.Conv2D.Dilation], conv.PadMode, 1, convCall[IR.NN.Conv2D.FusedClamp]);
        return Swish(part, swish.Arguments[1]);
    }
}

/// <summary>
/// Slice(Swish(Conv2D(x, w, b)), [s, e) on axis 1) => Swish(Conv2D(x, w[s:e], b[s:e])) when every user of the Swish is
/// such a channel slice: the C2f split of exports that write it as two Slices (k230_yolov8n); see
/// <see cref="SplitSwishConv2DOutputChannels"/>.
/// </summary>
[RuleGenerator]
public sealed partial class SliceSwishConv2DOutputChannels : IRewriteRule
{
    /// <inheritdoc/>
    public IPattern Pattern { get; } = IsSlice(
        "slice",
        "sliceCall",
        _ => true,
        IsWildcard("act"),
        IsTensorConst("begins"),
        IsTensorConst("ends"),
        IsTensorConst("axes"),
        IsTensorConst("strides"));

    private static (int Start, int End)? ChannelRange(Call slice, int channels)
    {
        if (slice[IR.Tensors.Slice.Begins] is not TensorConst b || slice[IR.Tensors.Slice.Ends] is not TensorConst e
            || slice[IR.Tensors.Slice.Axes] is not TensorConst a || slice[IR.Tensors.Slice.Strides] is not TensorConst s)
        {
            return null;
        }

        var axes = a.Value.ToArray<long>();
        if (axes.Length != 1 || (axes[0] != 1 && axes[0] != -3) || s.Value.ToArray<long>()[0] != 1)
        {
            return null;
        }

        long begin = b.Value.ToArray<long>()[0], end = e.Value.ToArray<long>()[0];
        begin = begin < 0 ? begin + channels : begin;
        end = System.Math.Min(end < 0 ? end + channels : end, channels);
        return begin >= 0 && begin < end ? ((int)begin, (int)end) : null;
    }

    private Expr? GetReplace(Call sliceCall, Expr act, RunPassContext context)
    {
        if (act is not Call { Target: IR.NN.Swish } swish || swish.Arguments[0] is not Call { Target: IR.NN.Conv2D conv } convCall
            || convCall.CheckedShape.Rank != 4 || convCall[IR.NN.Conv2D.Weights] is not TensorConst wc || convCall[IR.NN.Conv2D.Bias] is not TensorConst bc
            || convCall[IR.NN.Conv2D.Groups] is not TensorConst gc || gc.Value.ToScalar<int>() != 1 || context.Driver is not DataflowPass)
        {
            return null;
        }

        var weights = wc.Value.Cast<float>();
        int oc = weights.Shape[0].FixedValue;
        var users = context.GetAnalysis<IExprUserAnalysisResult>();
        if (users[convCall].Count() != 1 || !users[swish].All(u => u is Call { Target: IR.Tensors.Slice } us && ChannelRange(us, oc) is not null)
            || ChannelRange(sliceCall, oc) is not { } range)
        {
            return null;
        }

        int count = range.End - range.Start;
        var w = weights.ToArray();
        int perOc = w.Length / oc;
        var newWeights = Tensor.From(w.Skip(range.Start * perOc).Take(count * perOc).ToArray(), new[] { count, weights.Shape[1].FixedValue, weights.Shape[2].FixedValue, weights.Shape[3].FixedValue });
        var newBias = Tensor.From(bc.Value.Cast<float>().ToArray().Skip(range.Start).Take(count).ToArray(), new[] { count });
        var part = Conv2D(convCall[IR.NN.Conv2D.Input], newWeights, newBias, convCall[IR.NN.Conv2D.Stride], convCall[IR.NN.Conv2D.Padding], convCall[IR.NN.Conv2D.Dilation], conv.PadMode, 1, convCall[IR.NN.Conv2D.FusedClamp]);
        return Swish(part, swish.Arguments[1]);
    }
}
