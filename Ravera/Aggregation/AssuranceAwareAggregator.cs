using Ravera.Core;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;


namespace Ravera.Aggregation;

public sealed class AssuranceAwareAggregator
{
    // Scaled dot-product attention over expert vectors (decoupled from router scores).
    public ReadOnlySpan<double> FuseVectors(
        ReadOnlySpan<double> query,
        ReadOnlySpan<ReadOnlyMemory<double>> expertVectors,
        double temperature = 1.0)
    {
        int d = query.Length;
        Span<double> scores = stackalloc double[expertVectors.Length];

        for (int i = 0; i < expertVectors.Length; i++)
        {
            ReadOnlySpan<double> expertVec = expertVectors[i].Span;
            double dot = TensorPrimitives.Dot(query, expertVec);
            scores[i] = dot / Math.Sqrt(d) / Math.Max(1e-6, temperature);
        }

        Span<double> weights = stackalloc double[scores.Length];
        Softmax(scores, weights);

        var result = new double[d];
        Span<double> output = result.AsSpan();
        output.Clear();

        for (int i = 0; i < expertVectors.Length; i++)
        {
            ReadOnlySpan<double> expertVec = expertVectors[i].Span;
            TensorPrimitives.MultiplyAddEstimate(expertVec, weights[i], output, output);
        }

        return result;
    }

    // Wasserstein (entropic) barycenter for probability distributions on a fixed support.
    public ReadOnlySpan<double> FuseDistributions(
        scoped ReadOnlySpan<ReadOnlyMemory<double>> distributions,
        ReadOnlySpan<double> weights,
        ReadOnlySpan<double> groundCostFlat, // flattened n×n matrix
        double epsilon = 0.05,
        int iterations = 40)
    {
        int n = distributions[0].Length;
        ArgumentOutOfRangeException.ThrowIfNotEqual(groundCostFlat.Length, n * n);

        // Pre-compute kernel matrix
        var kernel = new double[n * n];
        Span<double> kernelSpan = kernel.AsSpan();

        for (int i = 0; i < n * n; i++)
        {
            kernelSpan[i] = Math.Exp(-groundCostFlat[i] / Math.Max(1e-8, epsilon));
        }

        // Initialize barycenter uniformly
        var barycenter = new double[n];
        Span<double> bar = barycenter.AsSpan();
        bar.Fill(1.0 / n);

        // Temporary arrays for Sinkhorn iterations
        Span<double> u = stackalloc double[n];
        Span<double> v = stackalloc double[n];
        Span<double> transported = stackalloc double[n];
        Span<double> logAccumulator = stackalloc double[n];

        // Iterative Bregman projections (Sinkhorn barycenter)
        for (int t = 0; t < iterations; t++)
        {
            logAccumulator.Clear();

            for (int m = 0; m < distributions.Length; m++)
            {
                ReadOnlySpan<double> p = distributions[m].Span;
                u.Fill(1.0);
                v.Fill(1.0);

                // Simplified Sinkhorn steps
                for (int s = 0; s < 2; s++)
                {
                    // v = p ./ (K^T u)
                    UpdateV(kernelSpan, u, p, v, n);
                    // u = bar ./ (K v)  
                    UpdateU(kernelSpan, v, bar, u, n);
                }

                // Compute transported measure and accumulate in log space
                ComputeTransported(kernelSpan, u, v, transported, n);
                AccumulateLogWeighted(transported, weights[m], logAccumulator);
            }

            // Update barycenter from log accumulator
            UpdateBarycenter(logAccumulator, bar);
        }

        return barycenter;
    }

    // Conservative composition of certificates with pattern matching
    public CertificateBase ComposeCertificates(
        IEnumerable<CertificateBase> certificates,
        string fusedLabel)
    {
        var certsByType = certificates.ToLookup(c => c.Type);

        // Pattern match on certificate types with modern switch expressions
        return certsByType.FirstOrDefault()?.Key switch
        {
            "smooth" when TryComposeSmoothCertificates(certsByType["smooth"], fusedLabel, out var smooth) => smooth,
            "geom" when TryComposeGeomCertificates(certsByType["geom"], fusedLabel, out var geom) => geom,
            "logic" when TryComposeLogicCertificates(certsByType["logic"], fusedLabel, out var logic) => logic,
            _ => new GeomCertificate(fusedLabel, RobustAtEps: false, Eps: 0, BoundMargin: 0, Verifier: "none")
        };
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool TryComposeSmoothCertificates(
        IEnumerable<CertificateBase> certs,
        string fusedLabel,
        out CertificateBase result)
    {
        var smoothCerts = certs.Cast<SmoothCertificate>()
            .Where(c => c.Label == fusedLabel)
            .ToList();

        if (smoothCerts.Count > 0)
        {
            var minRadius = smoothCerts.Min(c => c.Radius);
            var bestCert = smoothCerts.MaxBy(c => c.Radius)!;
            result = bestCert with { Radius = minRadius };
            return true;
        }

        result = default!;
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool TryComposeGeomCertificates(
        IEnumerable<CertificateBase> certs,
        string fusedLabel,
        out CertificateBase result)
    {
        var geomCerts = certs.Cast<GeomCertificate>().ToList();
        if (geomCerts.Count > 0)
        {
            bool allRobust = geomCerts.All(c => c.RobustAtEps);
            double minEps = geomCerts.Min(c => c.Eps);
            double minMargin = geomCerts.Min(c => c.BoundMargin);

            result = new GeomCertificate(
                Label: fusedLabel,
                RobustAtEps: allRobust,
                Eps: minEps,
                BoundMargin: minMargin,
                Verifier: "compose");
            return true;
        }

        result = default!;
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool TryComposeLogicCertificates(
        IEnumerable<CertificateBase> certs,
        string fusedLabel,
        out CertificateBase result)
    {
        var logicCerts = certs.Cast<LogicCertificate>().ToList();
        if (logicCerts.Count > 0)
        {
            double minSat = logicCerts.Min(c => c.Satisfiability);
            var combinedTrace = logicCerts.SelectMany(c => c.Trace).ToList();

            result = new LogicCertificate(
                Label: fusedLabel,
                Satisfiability: minSat,
                KnowledgeBaseId: logicCerts[0].KnowledgeBaseId,
                Trace: combinedTrace,
                Engine: logicCerts[0].Engine);
            return true;
        }

        result = default!;
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Softmax(ReadOnlySpan<double> input, Span<double> output)
    {
        double maxVal = input[0];
        for (int i = 1; i < input.Length; i++)
            maxVal = Math.Max(maxVal, input[i]);

        double sum = 0;
        for (int i = 0; i < input.Length; i++)
        {
            output[i] = Math.Exp(input[i] - maxVal);
            sum += output[i];
        }

        double invSum = 1.0 / sum;
        for (int i = 0; i < output.Length; i++)
            output[i] *= invSum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void UpdateV(
        ReadOnlySpan<double> kernel,
        ReadOnlySpan<double> u,
        ReadOnlySpan<double> p,
        Span<double> v,
        int n)
    {
        for (int j = 0; j < n; j++)
        {
            double denominator = 0;
            for (int i = 0; i < n; i++)
                denominator += kernel[i * n + j] * u[i];
            v[j] = p[j] / Math.Max(1e-12, denominator);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void UpdateU(
        ReadOnlySpan<double> kernel,
        ReadOnlySpan<double> v,
        ReadOnlySpan<double> bar,
        Span<double> u,
        int n)
    {
        for (int i = 0; i < n; i++)
        {
            double denominator = 0;
            for (int j = 0; j < n; j++)
                denominator += kernel[i * n + j] * v[j];
            u[i] = bar[i] / Math.Max(1e-12, denominator);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ComputeTransported(
        ReadOnlySpan<double> kernel,
        ReadOnlySpan<double> u,
        ReadOnlySpan<double> v,
        Span<double> transported,
        int n)
    {
        for (int i = 0; i < n; i++)
        {
            double rowSum = 0;
            for (int j = 0; j < n; j++)
                rowSum += u[i] * kernel[i * n + j] * v[j];
            transported[i] = rowSum;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AccumulateLogWeighted(
        ReadOnlySpan<double> transported,
        double weight,
        Span<double> logAccumulator)
    {
        for (int i = 0; i < transported.Length; i++)
            logAccumulator[i] += weight * Math.Log(Math.Max(1e-12, transported[i]));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void UpdateBarycenter(ReadOnlySpan<double> logAccumulator, Span<double> barycenter)
    {
        for (int i = 0; i < logAccumulator.Length; i++)
            barycenter[i] = Math.Exp(logAccumulator[i]);

        ReadOnlySpan<double> Rbarycenter = barycenter;
        double sum = TensorPrimitives.Sum(Rbarycenter);

        TensorPrimitives.Divide(Rbarycenter, sum, barycenter);
    }
}
public sealed class AssuranceAwareAggregatorOld
{
    // Scaled dot-product attention over expert vectors (decoupled from router scores).
    public double[] FuseVectors(double[] query, IReadOnlyList<double[]> expertVectors, double temperature = 1.0)
    {
        int d = query.Length;
        var scores = new double[expertVectors.Count];
        for (int i = 0; i < expertVectors.Count; i++)
        {
            var v = expertVectors[i];
            double dot = 0; for (int j = 0; j < d; j++) dot += query[j] * v[j];
            scores[i] = dot / Math.Sqrt(d) / Math.Max(1e-6, temperature);
        }
        var w = Softmax(scores);
        var outv = new double[d];
        for (int i = 0; i < expertVectors.Count; i++)
            for (int j = 0; j < d; j++)
                outv[j] += w[i] * expertVectors[i][j];
        return outv;
    }

    // Wasserstein (entropic) barycenter for probability distributions on a fixed support.
    public double[] FuseDistributions(
        IReadOnlyList<double[]> distributions,
        IReadOnlyList<double> weights,
        double[,] groundCost,
        double epsilon = 0.05,
        int iters = 40)
    {
        int n = distributions[0].Length;
        // Kernel
        var K = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                K[i, j] = Math.Exp(-groundCost[i, j] / Math.Max(1e-8, epsilon));

        // Initialize barycenter uniformly
        var bar = new double[n]; for (int i = 0; i < n; i++) bar[i] = 1.0 / n;

        // Iterative Bregman projections (Sinkhorn barycenter)
        for (int t = 0; t < iters; t++)
        {
            var tmp = new double[n]; // log-domain accumulation
            for (int m = 0; m < distributions.Count; m++)
            {
                var p = distributions[m];
                var u = new double[n]; for (int i = 0; i < n; i++) u[i] = 1.0; // row scaling
                var v = new double[n]; for (int i = 0; i < n; i++) v[i] = 1.0; // col scaling

                // one or two Sinkhorn steps suffice for a stable demo (keep light)
                for (int s = 0; s < 2; s++)
                {
                    // v = p ./ (K^T u)
                    for (int j = 0; j < n; j++)
                    {
                        double denom = 0; for (int i = 0; i < n; i++) denom += K[i, j] * u[i];
                        v[j] = p[j] / Math.Max(1e-12, denom);
                    }
                    // u = bar ./ (K v)
                    for (int i = 0; i < n; i++)
                    {
                        double denom = 0; for (int j = 0; j < n; j++) denom += K[i, j] * v[j];
                        u[i] = bar[i] / Math.Max(1e-12, denom);
                    }
                }

                // Compute transported measure T = u .* K .* v, then aggregate in log-space
                var transported = new double[n];
                for (int i = 0; i < n; i++)
                {
                    double row = 0; for (int j = 0; j < n; j++) row += u[i] * K[i, j] * v[j];
                    transported[i] = row;
                }

                // weighted geometric mean in log space
                for (int i = 0; i < n; i++)
                    tmp[i] += weights[m] * Math.Log(Math.Max(1e-12, transported[i]));
            }

            for (int i = 0; i < n; i++) bar[i] = Math.Exp(tmp[i]);
            NormalizeInPlace(bar);
        }
        return bar;
    }

    // Conservative composition of certificates.
    public CertificateBase ComposeCertificates(IEnumerable<CertificateBase> certs, string fusedLabel)
    {
        // Partition by type
        var byType = certs.GroupBy(c => c.Type).ToDictionary(g => g.Key, g => g.ToList());

        // Probabilistic (min radius at fused label)
        if (byType.TryGetValue("smooth", out var smooth))
        {
            var sameLabel = smooth.Cast<SmoothCertificate>().Where(c => c.Label == fusedLabel).ToList();
            if (sameLabel.Count > 0)
            {
                var minR = sameLabel.Min(c => c.Radius);
                var best = sameLabel.OrderByDescending(c => c.Radius).First();
                return best with { Radius = minR };
            }
        }

        // Geometric (AND robust@eps for contributing certs; keep tightest eps)
        if (byType.TryGetValue("geom", out var geom))
        {
            var list = geom.Cast<GeomCertificate>().ToList();
            bool allRobust = list.All(c => c.RobustAtEps);
            double eps = list.Min(c => c.Eps);
            double margin = list.Min(c => c.BoundMargin);
            return new GeomCertificate(fusedLabel, allRobust, eps, margin, Verifier: "compose");
        }

        // Logical (t-norm min)
        if (byType.TryGetValue("logic", out var logic))
        {
            var list = logic.Cast<LogicCertificate>().ToList();
            double sat = list.Min(c => c.Satisfiability);
            var trace = list.SelectMany(c => c.Trace).ToList();
            return new LogicCertificate(fusedLabel, sat, list[0].KnowledgeBaseId, trace, list[0].Engine);
        }

        // Fallback
        return new GeomCertificate(fusedLabel, false, 0, 0, "none");
    }

    static double[] Softmax(double[] z)
    {
        double m = double.NegativeInfinity;
        foreach (var v in z) m = Math.Max(m, v);
        var e = new double[z.Length];
        double s = 0;
        for (int i = 0; i < z.Length; i++)
        {
            e[i] = Math.Exp(z[i] - m); s += e[i];
        }
        for (int i = 0; i < z.Length; i++) e[i] /= s;

        return e;
    }

    static void NormalizeInPlace(double[] p)
    {
        double s = 0;
        foreach (var v in p) s += v;
        if (s <= 0) return;
        for (int i = 0; i < p.Length; i++)
            p[i] /= s;
    }
}