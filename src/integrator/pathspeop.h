#pragma once
#include <render/integrator.h>

struct RndSampler;
struct Ray;
struct SceneAD;

struct PathSpeOp : UnidirectionalPathTracer
{
    PathSpeOp();
    Spectrum Li(const Scene &scene, const Ray &ray, RadianceQueryRecord &rRec) const override;
    void LiAD(SceneAD &sceneAD, const Ray &ray, RadianceQueryRecord &rRec, const Spectrum &d_res) const override;

    std::string getName() const override { return "PathSpeOp"; }
};
