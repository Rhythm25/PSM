#pragma once
#include <render/bsdf.h>
#include <core/ptr.h>

struct DielectricBSDF : BSDF
{
    BSDF *clone() const override;
    void merge(BSDF *bsdf) override
    {
        DielectricBSDF *_bsdf = dynamic_cast<DielectricBSDF *>(bsdf);
        m_eta += _bsdf->m_eta;
    }

    void setZero() override
    {
        m_eta = 0;
    }

    inline DielectricBSDF(Float intIOR, Float extIOR)
    {
        m_eta = intIOR / extIOR;
        m_invEta = 1.0f / m_eta;
    }

    inline DielectricBSDF(Float intIOR, Float extIOR,
                               Spectrum specularReflectance, Spectrum specularTransmittance)
        : m_specularReflectance(specularReflectance),
          m_specularTransmittance(specularTransmittance)
    {
        m_eta = intIOR / extIOR;
        m_invEta = 1.0f / m_eta;
    }

    Spectrum eval(const Intersection &its, const Vector &wo,
                  EBSDFMode mode = EBSDFMode::ERadiance) const;

    Spectrum sample(const Intersection &its, const Array3 &rnd, Vector &wo,
                    Float &pdf, Float &eta,
                    EBSDFMode mode = EBSDFMode::ERadiance) const;
                    
    void sampleDual(const Intersection &its, const Array3 &sample,
                    Vector &wo, Vector &woDual, Float &pdf, Float &pdfDual, Float &eta, Float &etaDual, Spectrum &ret, Spectrum &retDual,
                    EBSDFMode mode = EBSDFMode::ERadiance) const {assert(false);}
    Float pdf(const Intersection &its, const Vector &wo) const;

    inline bool isTransmissive() const { return true; }
    inline bool isTwosided() const { return true; }
    inline bool isNull() const { return false; }
    inline bool isConductor() const { return false; }
    inline bool isPureConductor() const { return false; }
    inline bool isDielectric() const { return false; }
	inline bool isPureDielectric() const { return true; }
    inline bool isDiffuse() const { return false; }
    inline Spectrum getConductorEta() const {return Spectrum(0,0,0);}
    inline Spectrum getConductorK() const { return Spectrum(0,0,0); }
	inline Spectrum getSpecularReflectance() const { return m_specularReflectance; }
	inline Spectrum getSpecularTransmittance() const { return m_specularTransmittance; }
	inline Float getEta() const { return m_eta; }
    
    std::string toString() const override
    {
        std::ostringstream oss;
        oss << "BSDF_dielectric [" << '\n'
            << "  eta = " << m_eta << '\n'
            << "]" << std::endl;
        return oss.str();
    }

    Float m_eta, m_invEta;
    Spectrum m_specularReflectance = Spectrum::Ones();
    Spectrum m_specularTransmittance = Spectrum::Ones();

    DECLEAR_BSDF_HELPER_FUNCTIONS()
    PSDR_DECLARE_CLASS(DielectricBSDF)
    PSDR_IMPLEMENT_VIRTUAL_CLASS(DielectricBSDF)
};