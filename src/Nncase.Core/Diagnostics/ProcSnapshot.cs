// Copyright (c) Canaan Inc. All rights reserved.
// Licensed under the Apache license. See LICENSE file in the project root for full license information.

using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Nncase.Diagnostics;

/// <summary>
/// Cheap process resource snapshot.
/// </summary>
internal struct ProcSnapshot
{
    public long Timestamp;
    public long CpuNs;
    public long Rss;
    public long PeakRss;
    public long ManagedBytes;
    public long AllocatedBytes;
    public long Gen0;
    public long Gen1;
    public long Gen2;
    public long PauseTicks;

    private static readonly bool _isLinux = OperatingSystem.IsLinux();

    public static ProcSnapshot Take()
    {
        var snapshot = new ProcSnapshot
        {
            Timestamp = Stopwatch.GetTimestamp(),
            ManagedBytes = GC.GetTotalMemory(false),
            AllocatedBytes = GC.GetTotalAllocatedBytes(false),
            Gen0 = GC.CollectionCount(0),
            Gen1 = GC.CollectionCount(1),
            Gen2 = GC.CollectionCount(2),
            PauseTicks = GC.GetTotalPauseDuration().Ticks * Stopwatch.Frequency / TimeSpan.TicksPerSecond,
        };

        if (_isLinux)
        {
            snapshot.CpuNs = ClockGetTime(2 /* CLOCK_PROCESS_CPUTIME_ID */, out var ts) == 0 ? (ts.Sec * 1_000_000_000) + ts.NSec : 0;
            ReadLinuxStatus(ref snapshot);
        }
        else
        {
            using var process = Process.GetCurrentProcess();
            snapshot.CpuNs = process.TotalProcessorTime.Ticks * 100;
            snapshot.Rss = process.WorkingSet64;
            snapshot.PeakRss = process.PeakWorkingSet64;
        }

        return snapshot;
    }

    [DllImport("libc", EntryPoint = "clock_gettime", SetLastError = false)]
    private static extern int ClockGetTime(int clockId, out Timespec ts);

    private static void ReadLinuxStatus(ref ProcSnapshot snapshot)
    {
        try
        {
            foreach (var line in File.ReadLines("/proc/self/status"))
            {
                if (line.StartsWith("VmRSS:", StringComparison.Ordinal))
                {
                    snapshot.Rss = ParseKiB(line);
                }
                else if (line.StartsWith("VmHWM:", StringComparison.Ordinal))
                {
                    snapshot.PeakRss = ParseKiB(line);
                }
            }
        }
        catch (IOException)
        {
            snapshot.Rss = Environment.WorkingSet;
        }
    }

    private static long ParseKiB(string line)
    {
        var span = line.AsSpan(line.IndexOf(':', StringComparison.Ordinal) + 1).Trim();
        var space = span.IndexOf(' ');
        return long.TryParse(space < 0 ? span : span[..space], out var kib) ? kib * 1024 : 0;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Timespec
    {
        public long Sec;
        public long NSec;
    }
}
