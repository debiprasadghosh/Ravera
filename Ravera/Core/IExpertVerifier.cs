using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Ravera.Core;



public interface IExpertVerifier
{
    // Full certificate for an instance (can be async if your verifier is I/O bound).
    CertificateBase Verify(scoped ReadOnlySpan<double> input, in VerifyParams parms);

    // Optional surrogate for differentiable training signals (e.g., radius proxy).
    double? VerifySurrogate(scoped ReadOnlySpan<double> input, in VerifyParams parms) => null;
}

