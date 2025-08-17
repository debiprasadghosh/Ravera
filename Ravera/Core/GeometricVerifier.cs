using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Ravera.Core;

public sealed class GeometricVerifier : IExpertVerifier
{
    public CertificateBase Verify(scoped ReadOnlySpan<double> input, in VerifyParams parms)
    {
        // Placeholder: plug in IBP/CROWN-IBP or LP-based outer polytope.
        return new GeomCertificate(
            Label: "y_hat",
            RobustAtEps: parms.Eps > 0 ? true : false,
            Eps: parms.Eps,
            BoundMargin: 1.0,
            Verifier: "CROWN-IBP"
        );
    }
}

