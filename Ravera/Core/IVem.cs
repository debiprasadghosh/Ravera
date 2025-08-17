using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Ravera.Core;


public interface IVem
{
    string Id { get; }

    // Primary: predict and (optionally) emit a certificate in one pass.
    (double[] Prediction, CertificateBase? Certificate) PredictAndVerify(
        scoped ReadOnlySpan<double> input, in VerifyParams parms, bool withCertificate = true);

    // For router feature extraction:
    void Predict(scoped ReadOnlySpan<double> input, Span<double> output);
}

public sealed class Vem(
    string id,
    IExpertPredictor predictor,
    IExpertVerifier verifier
) : IVem
{
    public string Id { get; } = id;
    public IExpertPredictor Predictor { get; } = predictor;
    public IExpertVerifier Verifier { get; } = verifier;

    public (double[] Prediction, CertificateBase? Certificate) PredictAndVerify(
        scoped ReadOnlySpan<double> input, in VerifyParams parms, bool withCertificate = true)
    {
        var pred = new double[Predictor.OutputDim];
        Predictor.Predict(input, pred.AsSpan());
        CertificateBase? cert = withCertificate ? Verifier.Verify(input, parms) : null;
        return (pred, cert);
    }

    public void Predict(scoped ReadOnlySpan<double> input, Span<double> output) =>
        Predictor.Predict(input, output);
}