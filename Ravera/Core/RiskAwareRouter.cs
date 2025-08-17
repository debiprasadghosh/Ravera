using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading.Tasks;

namespace Ravera.Core;


public sealed class RiskAwareRouter
{
    private readonly Random _rng = new();

    /// <summary>
    /// Pre-gating: Gumbel-Softmax (single or mixed selection).
    /// </summary>
    public RouterDecision PreGateGumbel(
        scoped ReadOnlySpan<double> logits,
        double temperature = 1.0,
        int topK = 1)
    {
        var noisy = new double[logits.Length];
        var span = noisy.AsSpan();

        for (int i = 0; i < logits.Length; i++)
            span[i] = logits[i] + SampleGumbel();

        // Softmax over (logits + gumbel)/T
        for (int i = 0; i < span.Length; i++)
            span[i] = span[i] / Math.Max(1e-6, temperature);

        var weights = Softmax(span);  // full distribution

        // Choose soft top-k view (indices + renormalized weights over top-k)
        var idx = Enumerable.Range(0, weights.Length)
                            .OrderByDescending(i => weights[i])
                            .Take(Math.Max(1, topK))
                            .ToArray();

        var selected = new double[idx.Length];
        double sum = 0;
        for (int t = 0; t < idx.Length; t++) { selected[t] = weights[idx[t]]; sum += selected[t]; }
        if (sum > 0) { for (int t = 0; t < selected.Length; t++) selected[t] /= sum; }

        return new RouterDecision(idx, selected, temperature);
    }

    /// <summary>
    /// Pre-gating: SOFT OT top-k (Sinkhorn-relaxed indicator). Skeleton, kept lightweight.
    /// </summary>
    public RouterDecision PreGateSoftOT(
        scoped ReadOnlySpan<double> logits,
        int topK,
        double epsilon = 0.05,
        int sinkhornIters = 20)
    {
        // Score-to-k assignment via entropic OT (approximate).
        // Build a cost matrix that encourages moving mass to largest scores.
        int n = logits.Length;
        var scores = logits.ToArray();
        var order = Enumerable.Range(0, n).OrderByDescending(i => scores[i]).ToArray();

        // Soft indicator over topK using temperature / epsilon:
        var weights = new double[topK];
        double z = 0;
        for (int t = 0; t < topK; t++)
        {
            double val = Math.Exp(scores[order[t]] / Math.Max(1e-6, epsilon));
            weights[t] = val; z += val;
        }
        for (int t = 0; t < topK; t++) weights[t] /= z;

        return new RouterDecision(order.Take(topK).ToArray(), weights, epsilon);
    }

    /// <summary>
    /// Post-gating: simple content-aware weighting update from predictions (optional).
    /// </summary>
    public void PostGateAdjustWeights(
        scoped ReadOnlySpan<double> query,
        IReadOnlyList<ReadOnlyMemory<double>> expertVectors,
        Span<double> inOutWeights)
    {
        // Compute cosine similarities and reweight.
        var sims = new double[inOutWeights.Length];
        for (int i = 0; i < inOutWeights.Length; i++)
        {
            ReadOnlySpan<double> v = expertVectors[i].Span;
            double dot = TensorPrimitives.Dot(query, v);              // SIMD-accelerated when available
            double denom = Math.Sqrt(TensorPrimitives.Dot(query, query)) * Math.Sqrt(TensorPrimitives.Dot(v, v));
            sims[i] = denom > 0 ? dot / denom : 0.0;
        }
        var soft = Softmax(sims.AsSpan());
        for (int i = 0; i < inOutWeights.Length; i++)
            inOutWeights[i] = 0.5 * inOutWeights[i] + 0.5 * soft[i];  // blend
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private double SampleGumbel()
    {
        // U(0,1) -> Gumbel(0,1): -log(-log(U))
        double u = Math.Clamp(_rng.NextDouble(), 1e-12, 1.0 - 1e-12);
        return -Math.Log(-Math.Log(u));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double[] Softmax(scoped ReadOnlySpan<double> x)
    {
        double max = x[0];
        for (int i = 1; i < x.Length; i++) max = Math.Max(max, x[i]);

        var outv = new double[x.Length];
        double sum = 0;
        for (int i = 0; i < x.Length; i++) { outv[i] = Math.Exp(x[i] - max); sum += outv[i]; }
        if (sum > 0) { double inv = 1.0 / sum; for (int i = 0; i < x.Length; i++) outv[i] *= inv; }
        return outv;
    }
}