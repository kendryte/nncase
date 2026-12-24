// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System.Security.AccessControl;
using System.Text.Json;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Nncase.CodeGen;
using Nncase.Diagnostics;
using Nncase.Evaluator;
using Nncase.Hosting;
using Nncase.IR;
using Nncase.IR.NN;
using Nncase.IR.Tensors;
using Nncase.Passes;
using Nncase.Passes.Mutators;
using Nncase.Passes.Rules.Lower;
using Nncase.Passes.Rules.Neutral;
using Nncase.Passes.Rules.ShapeBucket;
using Nncase.Passes.Rules.ShapeExpr;
using Nncase.Passes.Rules.WithMarker;
using Nncase.Passes.Transforms;
using Nncase.Quantization;
using static Nncase.Passes.Rules.ShapeBucket.ShapeBucketRegister;
using CombinePadTranspose = Nncase.Passes.Rules.WithMarker.CombinePadTranspose;
using CombineReshapePad = Nncase.Passes.Rules.Neutral.CombineReshapePad;
using FoldConstCall = Nncase.Passes.Rules.Neutral.FoldConstCall;

namespace Nncase.Compiler;

internal class Compiler : ICompiler
{
    private readonly CompileSession _compileSession;
    private readonly IModelBuilder _modelBuilder;
    private readonly IDumpper _dumpper;
    private IRModule? _module;
    private int _runPassCount;

    public Compiler(CompileSession compileSession, IModelBuilder modelBuilder, IDumpperFactory dumpperFactory)
    {
        _compileSession = compileSession;
        _modelBuilder = modelBuilder;
        _dumpper = dumpperFactory.Root;
        _runPassCount = 0;
    }

    public IRModule Module => _module ?? throw new InvalidOperationException("Module has not been imported");

    /// <summary>
    /// Gets compile session.
    /// </summary>
    public CompileSession Session => _compileSession;

    /// <inheritdoc/>
    public void ImportIRModule(IRModule module) => _module = module;

    public Task<IRModule> ImportTFLiteModuleAsync(Stream content)
    {
        var module = Import("ImportTFLite", () => Importers.ImportTFLite(content, _compileSession));
        return InitializeModuleAsync(module);
    }

    public Task<IRModule> ImportOnnxModuleAsync(Stream content)
    {
        var module = Import("ImportOnnx", () => Importers.ImportOnnx(content, _compileSession));
        return InitializeModuleAsync(module);
    }

    public Task<IRModule> ImportNcnnModuleAsync(Stream ncnnParam, Stream ncnnBin)
    {
        var module = Import("ImportNcnn", () => Importers.ImportNcnn(ncnnParam, ncnnBin, _compileSession));
        return InitializeModuleAsync(module);
    }

    public void BroadcastOutputNamesAfterImportPass(IPassManager passManager)
    {
        passManager.AddWithName<DataflowPass>("BroadcastOutputNamesAfterImportPass").Configure(p =>
        {
            p.Add<Passes.Rules.Neutral.BroadcastTransposeOutputNames>();
            p.Add<Passes.Rules.Neutral.BroadcastReshapeOutputNames>();
            p.Add<Passes.Rules.Neutral.BroadcastNopPadOutputNames>();
        });
    }

    public void AddPreAndPostProcess(IPassManager passManager)
    {
        passManager.Add<AddPreProcess>();
        passManager.Add<AddPostProcess>();
        passManager.AddWithName<DataflowPass>("FoldNopBinary").Configure(p =>
        {
            p.Add<Passes.Rules.Neutral.FoldNopBinary>();
        });
    }

    public void TargetIndependentPass(IPassManager passManager)
    {
        passManager.AddWithName<DataflowPass>("NormAxisAndShape").Configure(p =>
        {
            p.Add<Passes.Rules.Neutral.ReshapeMatMul>();
            p.Add<Passes.Rules.Neutral.NormAxisGather>();
            p.Add<Passes.Rules.Neutral.NormAxisConcat>();
            p.Add<Passes.Rules.Neutral.NormAxisReduce>();
            p.Add<Passes.Rules.Neutral.NormAxisReshape>();
            p.Add<Passes.Rules.Neutral.NormAxisReduceArg>();
            p.Add<Passes.Rules.Neutral.NormAxisSlice>();
            p.Add<Passes.Rules.Neutral.SqueezeTransposeShape>();
            p.Add<Passes.Rules.Neutral.Squeeze5DTranspose>();
            p.Add<Passes.Rules.Neutral.SqueezeBinaryShape>();
            p.Add<Passes.Rules.Neutral.FoldLayerNormPattern1>();
            p.Add<Passes.Rules.Neutral.FoldLayerNormPattern2>();
            p.Add<Passes.Rules.Neutral.FoldLayerNormPattern3>();
            p.Add<Passes.Rules.Neutral.FoldLayerNormPattern4>();
            p.Add<Passes.Rules.Neutral.FoldLayerNormPattern5>();
            p.Add<Passes.Rules.Neutral.ConvertLayerNormChannelFirstToLast>();
            p.Add<Passes.Rules.Neutral.FoldGeluWithScale>();
            p.Add<Passes.Rules.Neutral.FoldGeneralGelu>();
            p.Add<Passes.Rules.Neutral.FoldSwishPattern1>();
            p.Add<Passes.Rules.Neutral.FoldSwishPattern2>();
            p.Add<Passes.Rules.Neutral.FoldHardSwish1>();
            p.Add<Passes.Rules.Neutral.FoldHardSwish2>();
            p.Add<Passes.Rules.Neutral.FoldHardSwish3>();
            p.Add<Passes.Rules.Neutral.FoldHardSwish4>();
            p.Add<Passes.Rules.Neutral.FoldHardSwish5>();
            p.Add<Passes.Rules.Neutral.FoldTwoSlices>();
            p.Add<Passes.Rules.Neutral.FocusFull>();
            p.Add<Passes.Rules.Neutral.ReshapeMatMul>();
            p.Add<Passes.Rules.Neutral.FoldConstCall>();
            p.Add<Passes.Rules.Neutral.FoldShapeOf>();
            p.Add<Passes.Rules.Neutral.FoldTwoReshapes>();
            p.Add<Passes.Rules.Neutral.FoldTwoSlices>();
            p.Add<Passes.Rules.Neutral.FoldNopBinary>();
            p.Add<Passes.Rules.Neutral.FoldNopCast>();
            p.Add<Passes.Rules.Neutral.FoldNopReshape>();
            p.Add<Passes.Rules.Neutral.FoldNopSlice>();
            p.Add<Passes.Rules.Neutral.FoldSqueezeUnsqueeze>();
            p.Add<Passes.Rules.Neutral.FoldUnsqueezeSqueeze>();
            p.Add<Passes.Rules.Neutral.FoldTwoTransposes>();
            p.Add<Passes.Rules.Neutral.FoldNopClamp>();
            p.Add<Passes.Rules.ShapeBucket.FoldRepeatMarker>();
            p.Add<Passes.Rules.Neutral.SqueezeToReshape>();
            p.Add<Passes.Rules.Neutral.UnSqueezeToReshape>();
            p.Add<Passes.Rules.ShapeExpr.GatherToGetItem>();
            p.Add<Passes.Rules.ShapeExpr.FoldGetItemShapeOf>();
            p.Add<Passes.Rules.Neutral.FoldNopReduce>();
            p.Add<Passes.Rules.Neutral.SliceToGetItem>();
            p.Add<Passes.Rules.Neutral.FoldTwoPads>();
            p.Add<Passes.Rules.Neutral.SwapBinaryArgs>();
            p.Add<Passes.Rules.Neutral.FoldDilatedConv2D>();
            p.Add<Passes.Rules.Neutral.PowOf2ToSquare>();
            if (Environment.GetEnvironmentVariable("ENABLE_FP16_SOFTMAX") != null
                || Environment.GetEnvironmentVariable("ENABLE_FP16") != null)
            {
                p.Add<Passes.Rules.Neutral.ConvertSoftmaxToHalf>();
                p.Add<Passes.Rules.Neutral.SwapCastReshape>();
                p.Add<Passes.Rules.Neutral.SwapReshapeCast>();
            }
        });

        passManager.AddWithName<EGraphRulesPass>("NeutralOptimizeTranspose").Configure(p =>
        {
            p.Add<Passes.Rules.Neutral.FoldConstCall>();
            p.Add<Passes.Rules.Neutral.FoldNopTranspose>();
            p.Add<Passes.Rules.Neutral.FoldTwoTransposes>();
            p.Add<Passes.Rules.Neutral.FoldReshapeSoftmaxReshape>();
            p.Add<Passes.Rules.Neutral.FoldTransposeSoftmaxTranspose>();
            p.Add<FoldRepeatMarker>();
            p.Add<Passes.Rules.WithMarker.FoldTransposeActTranspose>();
            p.Add<Passes.Rules.WithMarker.FoldTransposeBinaryActTranspose>();
            p.Add<Passes.Rules.WithMarker.CombineReshapePad>();
            p.Add<Passes.Rules.WithMarker.CombinePadTranspose>();
            p.Add<Passes.Rules.Neutral.CombineTransposeUnary>();
            if (_compileSession.CompileOptions.ShapeBucketOptions.Enable)
            {
                p.Add<Passes.Rules.WithMarker.CombineTransposePad>();
            }
            else
            {
                p.Add<Passes.Rules.Neutral.CombineTransposePad>();
            }

            p.Add<Passes.Rules.Neutral.CombinePadTranspose>();
            p.Add<Passes.Rules.Neutral.CombineBinaryTranspose>();
            p.Add<Passes.Rules.Neutral.CombineConstBinaryTranspose>();
            p.Add<Passes.Rules.Neutral.CombineTransposeConstBinary>();
            p.Add<Passes.Rules.Neutral.CombineTransposeReduce>();
            p.Add<Passes.Rules.Neutral.CombineTransposeActivations>();
            p.Add<Passes.Rules.Neutral.CombineActivationsTranspose>();
            p.Add<Passes.Rules.Neutral.CombineTransposeConcat>();
            p.Add<Passes.Rules.Neutral.CombineBinaryReshape>();
            p.Add<Passes.Rules.Neutral.CombineConstBinaryReshape>();
            p.Add<Passes.Rules.Neutral.CombineUnaryReshape>();
            p.Add<Passes.Rules.Neutral.CombineActivationsReshape>();
            p.Add<Passes.Rules.Neutral.CombineReshapePad>();
            p.Add<Passes.Rules.Neutral.CombineReshapeTranspose>();
            p.Add<Passes.Rules.Neutral.CombineTransposeReshape>();
            p.Add<Passes.Rules.Neutral.FoldNopPad>();
            p.Add<Passes.Rules.Neutral.FoldConv2DPads>();
            p.Add<Passes.Rules.Neutral.FuseClampConv2D>();
            p.Add<Passes.Rules.Neutral.FoldReduceWindow2DPads>();
            p.Add<Passes.Rules.Neutral.SqueezeToReshape>();
            p.Add<Passes.Rules.Neutral.UnSqueezeToReshape>();
            p.Add<Passes.Rules.Neutral.TransposeToReshape>();
            p.Add<Passes.Rules.Neutral.FlattenToReshape>();
            p.Add<Passes.Rules.Neutral.ReshapeToTranspose>();
            p.Add<Passes.Rules.Neutral.FoldNopReshape>();
            p.Add<Passes.Rules.Neutral.FoldTwoReshapes>();
            p.Add<Passes.Rules.Neutral.FoldReshapeBinaryConstReshape>();
            p.Add<Passes.Rules.Neutral.ReluToClamp>();
            p.Add<Passes.Rules.Neutral.Relu6ToClamp>();
            p.Add<Passes.Rules.Neutral.FoldNopSlice>();
            p.Add<Passes.Rules.Neutral.FoldTwoSlices>();
            p.Add<Passes.Rules.Neutral.SpaceToBatchToPad>();
            p.Add<Passes.Rules.Neutral.FoldConv2DAddMul>();
        });

        // On every suite model whose extraction here stops at the deterministic limit, the search reaches its final
        // solution within 10 s of deterministic time, so the default 30 s only adds search time.
        passManager.Add<EGraphExtractPass>().Configure(p => p.MaxDeterministicTime = 10);

        // A convolution whose output is only split by channel becomes one convolution per part, so the parts are not
        // split on the CPU and requantized by separate KPU calls.
        passManager.AddWithName<DataflowPass>("SplitConvOutputs").Configure(p =>
        {
            p.AddAnalysis<Passes.Analysis.IExprUserAnalysisResult>();
            p.Add<Passes.Rules.Neutral.SplitConv2DOutputChannels>();
            p.Add<Passes.Rules.Neutral.SplitSwishConv2DOutputChannels>();
            p.Add<Passes.Rules.Neutral.SliceSwishConv2DOutputChannels>();
        });

        _compileSession.Target.RegisterTargetInDependentPass(passManager, _compileSession.CompileOptions);

        passManager.AddWithName<DataflowPass>("BroadcastMarker").Configure(p =>
        {
            p.Add<FoldTransposeActTranspose>();
            p.Add<BroadcastInputMarker>();
            p.Add<BroadcastOutputMarker>();
        });

        // passManager.AddWithName<EGraphPass>("NeutralOptimizeClamp").Configure(p =>
        // {
        //     p.Add<Passes.Rules.Neutral.FoldConstCall>();
        //     p.Add<Passes.Rules.Neutral.FoldConv2DAddMul>();
        //     p.Add<Passes.Rules.Neutral.ReluToClamp>();
        //     p.Add<Passes.Rules.Neutral.Relu6ToClamp>();
        //     p.Add<Passes.Rules.Neutral.CombineClampAdd>();
        //     p.Add<Passes.Rules.Neutral.CombineClampMul>();
        //     p.Add<Passes.Rules.Neutral.FoldNopClamp>();
        // });
    }

    public void RegisterShapeBucket(IPassManager p)
    {
        var options = _compileSession.CompileOptions.ShapeBucketOptions;
        if (!options.Enable)
        {
            return;
        }

        var singleVar = options.VarMap.Values.SelectMany(x => x).OfType<Var>().ToHashSet().Count <= 1;
        CheckShapeBucketOptions(options);

        if (HasNotBucketOp(_module!.Entry!) || !singleVar)
        {
            ToFusion(p);
            MergeOp(p, true);
            LostToFusion(p, singleVar);
            MergeOp(p, true);
            ClearMarker(p);
            MergeFusion(p, singleVar, true);
            Rebuild(p, singleVar);
            Bucket(p);
            Simplify(p);
        }
        else
        {
            p.AddWithName<FullBucket>("FullBucket");
        }
    }

    public void ClearFixShape(IPassManager p)
    {
        if (!_compileSession.CompileOptions.ShapeBucketOptions.Enable)
        {
            return;
        }

        p.AddWithName<DataflowPass>("ClearUnused").Configure(c =>
        {
            c.Add<FoldFixShape>();
            c.Add<ClearRequire>();
        });
    }

    public async Task CompileAsync(IProgress<int>? progress = null, CancellationToken token = default)
    {
        var target = _compileSession.Target;
        _compileSession.Diagnostics.EnterStage("compile", null);
        using var profileScope = BeginModuleScope("compile", "Compile");
        profileScope.AddAttribute("quant_mode", _compileSession.CompileOptions.QuantizeOptions.ModelQuantMode.ToString());
        await RunPassAsync(p => TargetIndependentPass(p), "TargetIndependentPass", progress, token);
        await RunPassAsync(p => RegisterTargetIndependQuantPass(p), "TargetIndependentQuantPass", progress, token);
        if (_compileSession.CompileOptions.ShapeBucketOptions.Enable)
        {
            await RunPassAsync(p => RegisterShapeBucket(p), "ShapeBucket", progress, token);
            await RunPassAsync(p => TargetIndependentPass(p), "TargetIndependentPass", progress, token);
        }

        await RunPassAsync(
            p => target.RegisterTargetDependentPass(p, _compileSession.CompileOptions),
            "TargetDependentPass",
            progress,
            token);
        await RunPassAsync(p => target.RegisterQuantizePass(p, _compileSession.CompileOptions), "QuantizePass", progress, token);
        await RunPassAsync(
            p => target.RegisterTargetDependentAfterQuantPass(p, _compileSession.CompileOptions),
            "TargetDependentAfterQuantPass",
            progress,
            token);
        await RunPassAsync(p => ClearFixShape(p), "ClearFixShape", progress, token);
        await RunPassAsync(
            p => target.RegisterTargetDependentBeforeCodeGen(p, _compileSession.CompileOptions),
            "TargetDependentBeforeCodeGen",
            progress,
            token);
        if (_dumpper.IsEnabled(DumpFlags.Compile))
        {
            DumpScope.Current.DumpModule(_module!, "ModuleAfterCompile");
        }

        EndModuleScope(profileScope);
    }

    public void Gencode(Stream output)
    {
        _compileSession.Diagnostics.EnterStage("gencode", "Gencode");
        var profiler = _compileSession.Profiler;
        using var profileScope = profiler.BeginScope("gencode", "Gencode");
        ILinkedModel linkedModel;
        using (profiler.BeginScope("gencode", "Build"))
        {
            linkedModel = _modelBuilder.Build(Module);
        }

        using (profiler.BeginScope("gencode", "Serialize"))
        {
            var start = output.CanSeek ? output.Position : 0;
            linkedModel.Serialize(output);
            if (output.CanSeek)
            {
                profileScope.AddCounter("output_bytes", output.Position - start);
            }
        }
    }

    /// <summary>
    /// Find the call that introduced an invalid type: its own type is invalid while its arguments are not.
    /// </summary>
    private static (Call Call, InvalidType Type)? FindFirstInvalidCall(IR.BaseFunction function)
    {
        // ExprCollector visits operands before users, so the first match is the earliest failure.
        foreach (var expr in ExprCollector.Collect(function))
        {
            if (expr is Call call && call.CheckedType is InvalidType invalid
                && call.Arguments.ToArray().All(argument => argument.CheckedType is not InvalidType))
            {
                return (call, invalid);
            }
        }

        return null;
    }

    private IRModule Import(string name, Func<IRModule> import)
    {
        _compileSession.Diagnostics.EnterStage("import", name);
        var profiler = _compileSession.Profiler;
        using var profileScope = profiler.BeginScope("import", name);
        var module = import();
        if (profileScope.IsEnabled)
        {
            profileScope.Exit(null, profiler.MeasureGraph(module));
        }

        return module;
    }

    private ProfileScope BeginModuleScope(string kind, string name)
    {
        var profiler = _compileSession.Profiler;
        if (!profiler.IsEnabled)
        {
            return ProfileScope.Disabled;
        }

        var scope = profiler.CreateAccumulatedScope(kind, name);
        scope.Enter(null, profiler.MeasureGraph(_module));
        return scope;
    }

    private void EndModuleScope(ProfileScope scope)
    {
        if (scope.IsEnabled)
        {
            scope.Exit(null, _compileSession.Profiler.MeasureGraph(_module));
        }
    }

    private async Task<IRModule> InitializeModuleAsync(IRModule module)
    {
        _compileSession.Diagnostics.EnterStage("initialize", null);
        using var profileScope = _compileSession.Profiler.BeginScope("initialize", "InitializeModule");
        _module = module;

        if (_dumpper.IsEnabled(DumpFlags.Compile))
        {
            _dumpper.DumpModule(module, "IRImport");
        }

        var preprocess_option = _compileSession.CompileOptions;

        await RunPassAsync(pmg => BroadcastOutputNamesAfterImportPass(pmg), "BroadcastOutputNamesAfterImport");
        await RunPassAsync(pmg => pmg.Add<ShapeInferPass>(), "ShapeInferAfterImport");
        await RunPassAsync(pmg => AddPreAndPostProcess(pmg), "AddPreAndPostProcessAfterImport");

        var inferSucc = CompilerServices.InferenceType(module.Entry!);
        if (!inferSucc)
        {
            var diagnostics = _compileSession.Diagnostics;
            diagnostics.StageName = "InferType";
            var message = "InferShape Failed For This Model!";
            if (FindFirstInvalidCall(module.Entry!) is (Call call, InvalidType invalid))
            {
                diagnostics.NodeOp = call.Target.GetType().Name;
                diagnostics.NodeName = call.Metadata.OutputNames is { Count: > 0 } names ? names[0] : null;
                message += $" First invalid node: {diagnostics.NodeOp} '{diagnostics.NodeName}': {invalid.Reason}";
            }

            throw new InvalidOperationException(message);
        }

        return module;
    }

    private void RegisterTargetIndependQuantPass(IPassManager passManager)
    {
        var quantMode = _compileSession.CompileOptions.QuantizeOptions.ModelQuantMode;
        if (quantMode == ModelQuantMode.UsePTQ)
        {
            passManager.AddWithName<DataflowPass>("AddRangeOfMarker").Configure(p =>
            {
                p.Add<Passes.Rules.Neutral.AddRangeOfAndMarker>();
            });
            passManager.AddWithName<EGraphPassWithQuantize>("AssignRanges");
        }
    }

    private async Task RunPassAsync(Action<IPassManager> register, string name, IProgress<int>? progress = null, CancellationToken token = default)
    {
        var newName = $"{_runPassCount++}_" + name;
        var diagnostics = _compileSession.Diagnostics;
        diagnostics.StageName = newName;
        diagnostics.Pass = null;
        diagnostics.Function = null;
        var pmgr = _compileSession.CreatePassManager(newName);
        register(pmgr);
        using var profileScope = BeginModuleScope("stage", newName);
        _module = await pmgr.RunAsync(Module).ConfigureAwait(false);
        EndModuleScope(profileScope);
        diagnostics.Pass = null;
        diagnostics.Function = null;

        if (_dumpper.IsEnabled(DumpFlags.Compile))
        {
            _dumpper.DumpModule(_module, newName);
            _dumpper.DumpDotIR(_module.Entry!, newName);
        }

        progress?.Report(_runPassCount);
        token.ThrowIfCancellationRequested();
    }
}
