#include "dielectric.h"
#include <render/intersection.h>
#include <core/utils.h>
#include <assert.h>
#include "light_path.h"

BSDF *DielectricBSDF::clone() const
{
    return new DielectricBSDF(*this);
}
Spectrum DielectricBSDF::eval(const Intersection &its, const Vector &wo, EBSDFMode mode) const
{
    return Spectrum(0.0f);
}


Spectrum DielectricBSDF::sample(const Intersection &its, const Array3 &rnd, Vector &wo, Float &pdf, Float &eta, EBSDFMode mode) const
{

    pdf = 1.f;
    Vector m(0.0, 0.0, 1.0);

    Float real_eta = m_eta;
    

    Float cosThetaT;
    Float F = fresnelDielectricExt(its.wi.dot(m), cosThetaT, real_eta);
    Spectrum weight = Spectrum::Ones();

    bool sampleReflection;
    if (rnd[0] > F)
    {
        sampleReflection = false;
        pdf *= 1.0f - F;
    }
    else
    {
        sampleReflection = true;
        pdf *= F;
    }

    Float dwh_dwo;
    if (sampleReflection)
    {
        wo = reflect(its.wi, m);
        eta = 1.0f;

        /* Side check */
        if (Frame::cosTheta(its.wi) * Frame::cosTheta(wo) < Epsilon)
            return Spectrum::Zero();

        /* Jacobian of the half-direction mapping */
        weight *= m_specularReflectance;
        dwh_dwo = 1.0f / (4.0f * wo.dot(m));
    }
    else
    {
        if (std::abs(cosThetaT) < Epsilon)
            return Spectrum::Zero();

        /* Perfect specular transmission based on the microfacet normal */
        wo = refract(its.wi, m, real_eta, cosThetaT);
        eta = cosThetaT < 0 ? real_eta : 1 / real_eta;

        /* Side check */
        if (Frame::cosTheta(its.wi) * Frame::cosTheta(wo) >= 0)
            return Spectrum::Zero();

        Float factor = (mode == EBSDFMode::ERadiance) ? 1.0f : (cosThetaT < 0 ? 1 / real_eta : real_eta);

        weight *= m_specularTransmittance * (factor * factor);

        Float sqrtDenom = its.wi.dot(m) + eta * wo.dot(m);
        dwh_dwo = (eta * eta * wo.dot(m)) / (sqrtDenom * sqrtDenom);
    }

    if (mode == EBSDFMode::EImportanceWithCorrection)
        weight *= correction(its, wo);
    pdf *= std::abs(dwh_dwo);
    return weight;
}

Float DielectricBSDF::pdf(const Intersection &its, const Vector &wo) const
{
    return 0.f;
}

IMPLEMENT_BSDF_HELPER_FUNCTIONS(DielectricBSDF)