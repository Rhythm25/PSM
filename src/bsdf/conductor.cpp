#include "conductor.h"
#include <render/intersection.h>
#include <core/utils.h>
#include <assert.h>
#include "microfacet.h"

BSDF *ConductorBSDF::clone() const
{
    return new ConductorBSDF(*this);
}

static Spectrum fresnelConductorExact(Float cosThetaI, const Spectrum &eta,
                                      const Spectrum &k)
{
    /* Modified from "Optics" by K.D. Moeller, University Science Books, 1988 */

    Float cosThetaI2 = cosThetaI * cosThetaI, sinThetaI2 = 1.0f - cosThetaI2,
          sinThetaI4 = sinThetaI2 * sinThetaI2;

    Spectrum eta2 = eta.square(), k2 = k.square();

    Spectrum temp1 = eta2 - k2 - Spectrum(sinThetaI2),
             a2pb2 = (temp1.square() + k2.cwiseProduct(eta2) * 4.0f).sqrt(),
             a = ((a2pb2 + temp1) * 0.5f).sqrt();

    Spectrum term1 = a2pb2 + Spectrum(cosThetaI2), term2 = a * (2.0f * cosThetaI);

    Spectrum Rs2 = (term1 - term2) / (term1 + term2);

    Spectrum term3 = a2pb2 * cosThetaI2 + Spectrum(sinThetaI4),
             term4 = term2 * sinThetaI2;

    Spectrum Rp2 = Rs2 * (term3 - term4) / (term3 + term4);

    return 0.5f * (Rp2 + Rs2);
}


Spectrum ConductorBSDF::eval(const Intersection &its, const Vector &wo,
                             EBSDFMode mode) const
{

    return Spectrum(0.0f);

}

Spectrum ConductorBSDF::sample(const Intersection &its, const Array3 &rnd,
                               Vector &wo, Float &pdf, Float &eta,
                               EBSDFMode mode) const
{
    if (Frame::cosTheta(its.wi) < Epsilon)
        return Spectrum(0.0f);

    Vector m(0.0, 0.0, 1.0);
    wo = reflect(its.wi, m);

    if (Frame::cosTheta(wo) < Epsilon)
        return Spectrum(0.0f);

    Spectrum F = fresnelConductorExact(its.wi.dot(m), m_eta, m_k);

    pdf = 1.0 / (4.0f * wo.dot(m));

    return m_specularReflectance * F;
}

Float ConductorBSDF::pdf(const Intersection &its, const Vector &wo) const
{
    return 0.f;
}

IMPLEMENT_BSDF_HELPER_FUNCTIONS(ConductorBSDF)