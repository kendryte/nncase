// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using DryIoc;
using Microsoft.Extensions.DependencyInjection;
using Nncase.CodeGen;
using Nncase.Diagnostics;
using Nncase.IR;
using Nncase.Passes;

namespace Nncase;

/// <summary>
/// Compile session.
/// </summary>
public sealed class CompileSession : IServiceProvider, IDisposable
{
    private readonly IResolverContext _serviceProvider;

    private bool _disposedValue;
    private ICompiler? _compiler;
    private CompileProfiler? _profiler;

    /// <summary>
    /// Initializes a new instance of the <see cref="CompileSession"/> class.
    /// </summary>
    /// <param name="serviceProvider">Service provider.</param>
    /// <param name="target">Target.</param>
    /// <param name="compileOptions">Compile options.</param>
    internal CompileSession(IResolverContext serviceProvider, ITarget target, CompileOptions compileOptions)
    {
        _serviceProvider = serviceProvider;
        Target = target;
        CompileOptions = compileOptions;
    }

    /// <summary>
    /// Gets target.
    /// </summary>
    public ITarget Target { get; }

    /// <summary>
    /// Gets compile options.
    /// </summary>
    public CompileOptions CompileOptions { get; }

    /// <summary>
    /// Gets compiler.
    /// </summary>
    public ICompiler Compiler => _compiler ??= this.GetRequiredService<ICompiler>();

    /// <summary>
    /// Gets where the compiler currently is, used to report failures with context.
    /// </summary>
    public CompileDiagnosticContext Diagnostics { get; } = new();

    /// <summary>
    /// Gets compile profiler, disabled unless <see cref="CompileProfiler.PathEnvName"/> is set.
    /// </summary>
    public CompileProfiler Profiler
    {
        get
        {
            if (_profiler is null)
            {
                var profiler = CompileProfiler.Create(this);
                if (Interlocked.CompareExchange(ref _profiler, profiler, null) is not null)
                {
                    profiler.Dispose();
                }
            }

            return _profiler!;
        }
    }

    /// <summary>
    /// Create new compile session.
    /// </summary>
    /// <param name="target">Compile target.</param>
    /// <param name="compileOptions">Compile options.</param>
    /// <returns>Created compile session.</returns>
    public static CompileSession Create(ITarget target, CompileOptions compileOptions)
    {
        var childContainer = CompilerServices.CreateScope();
        childContainer.RegisterInstance(target);
        childContainer.RegisterInstance(compileOptions);

        var session = new CompileSession(childContainer, target, compileOptions);
        childContainer.RegisterInstance(session);
        return session;
    }

    /// <inheritdoc/>
    public object? GetService(Type serviceType) => _serviceProvider.GetService(serviceType);

    /// <summary>
    /// Create new pass manager.
    /// </summary>
    /// <param name="name">Name.</param>
    /// <returns>Created pass manager.</returns>
    public IPassManager CreatePassManager(string name)
        => _serviceProvider.GetRequiredService<IPassManagerFactory>().Create(name, this);

    /// <inheritdoc/>
    public void Dispose()
    {
        Dispose(disposing: true);
    }

    private void Dispose(bool disposing)
    {
        if (!_disposedValue)
        {
            if (disposing)
            {
                _profiler?.Dispose();
                _serviceProvider.Dispose();
            }

            _disposedValue = true;
        }
    }
}
