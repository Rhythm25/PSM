#pragma once
#include <render/bsdf.h>

#include <core/ptr.h>

struct ConductorBSDF : BSDF
{
	BSDF *clone() const override;
	void merge(BSDF *bsdf) override
	{
		ConductorBSDF *_bsdf = dynamic_cast<ConductorBSDF *>(bsdf);
		m_eta += _bsdf->m_eta;
		m_k += _bsdf->m_k;
	}

	void setZero() override
	{
		m_eta.setZero();
		m_k.setZero();
	}

	inline ConductorBSDF(const Spectrum &intEta,
						 const Spectrum &K)
		: m_eta(intEta), m_k(K) {}

	inline ConductorBSDF(const Spectrum &intEta,
						 const Spectrum &K, Spectrum specularReflectance)
		: m_eta(intEta), m_k(K), m_specularReflectance(specularReflectance) {}

	Spectrum eval(const Intersection &its, const Vector &wo,
				  EBSDFMode mode = EBSDFMode::ERadiance) const;

	Spectrum sample(const Intersection &its, const Array3 &rnd, Vector &wo,
					Float &pdf, Float &eta,
					EBSDFMode mode = EBSDFMode::ERadiance) const;

	void sampleDual(const Intersection &its, const Array3 &rnd,
					Vector &wo, Vector &woDual, Float &pdf, Float &pdfDual, Float &eta, Float &etaDual, Spectrum &ret, Spectrum &retDual,
					EBSDFMode mode = EBSDFMode::ERadiance) const { assert(false); };

	Float pdf(const Intersection &its, const Vector &wo) const;
	inline bool setEta() const { return false; }
	inline bool isTransmissive() const { return false; }
	inline bool isTwosided() const { return false; }
	inline bool isNull() const { return false; }
	inline bool isConductor() const { return false; }
	inline bool isPureConductor() const { return true; }
	inline bool isDielectric() const { return false; }
	inline bool isPureDielectric() const { return false; }
	inline bool isDiffuse() const { return false; }
	inline Spectrum getConductorEta() const { return m_eta; }
	inline Spectrum getConductorK() const { return m_k; }
	inline Spectrum getSpecularReflectance() const { return m_specularReflectance; }
	inline Spectrum getSpecularTransmittance() const { return Spectrum(1,1,1); }
	inline Float getEta() const { return 1.0; }

	std::string toString() const override
	{
		std::ostringstream oss;
		oss << "BSDF_conductor [" << '\n'
			<< "  eta = "
			<< std::endl
			<< "  k = "
			<< std::endl
			<< "]" << std::endl;
		return oss.str();
	}

	Spectrum m_eta, m_k;
	Spectrum m_specularReflectance = Spectrum::Ones();

	DECLEAR_BSDF_HELPER_FUNCTIONS()
	PSDR_DECLARE_CLASS(ConductorBSDF)
	PSDR_IMPLEMENT_VIRTUAL_CLASS(ConductorBSDF)
};