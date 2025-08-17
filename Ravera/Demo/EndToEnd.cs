using Ravera.Aggregation;
using Ravera.Core;


class Program
{
    static async Task Main()
    {
        // --- Build a few VEMs over a tiny linear predictor ---
        var w = new double[,] { { 0.6, -0.2 }, { -0.1, 0.9 } };
        var b = new[] { 0.0, 0.0 };

        var basePredictor = new LinearPredictor(w, b);
        var smoothVem = new Vem("smooth-1", basePredictor, new SmoothingVerifier());
        var geomVem = new Vem("geom-1", basePredictor, new GeometricVerifier());
        var logicVem = new Vem("logic-1", basePredictor, new LogicVerifier("kb:demo"));

        var experts = new[] { smoothVem, geomVem, logicVem };

        // --- Router (pre-gate) ---
        var router = new RiskAwareRouter();
        var logits = new double[] { 1.0, 0.8, 0.5 }; // toy relevance scores
        var decision = router.PreGateGumbel(logits, temperature: 0.7, topK: 2);

        // --- Run selected experts ---
        var x = new double[] { 0.2, -0.5 };
        var vectors = new ReadOnlyMemory<double>[decision.SelectedIndices.Length];
        var certs = new List<CertificateBase>();

        for (int i = 0; i < decision.SelectedIndices.Length; i++)
        {
            var vem = experts[decision.SelectedIndices[i]];
            var (pred, cert) = vem.PredictAndVerify(x, new VerifyParams(Sigma: 0.25, MonteCarlo: 4096, Eps: 0.1), withCertificate: true);
            vectors[i] = pred;
            if (cert is not null) certs.Add(cert);
        }

        // --- Fuse outputs (attention over vectors) ---
        var aggregator = new AssuranceAwareAggregator();
        var fusedVec = aggregator.FuseVectors(x, vectors, temperature: 1.0);

        // For probability outputs, use FuseDistributions(...) with a ground cost.
        // Compose certificates conservatively:
        var fusedLabel = "y_hat"; // placeholder
      

        var fusedCert = aggregator.ComposeCertificates(certs, fusedLabel);

        Console.WriteLine($"Selected: [{string.Join(", ", decision.SelectedIndices)}]");
        Console.WriteLine($"Weights : [{string.Join(", ", decision.SelectionWeights.Select(w => w.ToString("0.###")))}]");
        Console.WriteLine($"Fused[0]: {fusedVec[0]:0.###}");
        Console.WriteLine($"Certificate: {fusedCert.Type} for '{fusedCert.Label}'");
    }
}