#include "algorithm1.h"
#include <bsdf/microfacet.h>
#include <render/scene.h>

NAMESPACE_BEGIN(algorithm1_pathspewas)

Eigen::Matrix3d dhfdp(const Vector &p0, const Vector &p1, const Vector &p2, const Vector &hf, const Vector &gn, Float m_eta, int id)
{
    // hf=((p0-p1).n+(p2-p1).n).n
    // hf= ((p0-p1).n + (p2-p1).n * eta).normalized();
    // for global frame

    Vector wi = (p0 - p1);
    Float wil = wi.norm();
    wi /= wil;

    Vector wo = (p2 - p1);
    Float wol = wo.norm();
    wo /= wol;

    bool is_reflect = hf.dot(wi) * hf.dot(wo) > 0;

    if (is_reflect)
    {
        Vector h = wi + wo;
        Float hl = h.norm();

        Eigen::Matrix3d dhdwo = 1.0 / (hl * hl * hl) * (hl * hl * Eigen::Matrix3d::Identity() - h * h.transpose());

        if (id == 0)
        {
            Eigen::Matrix3d dwidp0 = 1.0 / (wil * wil * wil) * (wil * wil * Eigen::Matrix3d::Identity() - (p0 - p1) * (p0 - p1).transpose());

            return dhdwo * dwidp0;
        }
        else if (id == 1)
        {
            Eigen::Matrix3d dwodp1 = -1.0 / (wol * wol * wol) * (wol * wol * Eigen::Matrix3d::Identity() - (p2 - p1) * (p2 - p1).transpose());
            Eigen::Matrix3d dwidp1 = -1.0 / (wil * wil * wil) * (wil * wil * Eigen::Matrix3d::Identity() - (p0 - p1) * (p0 - p1).transpose());

            return dhdwo * (dwodp1 + dwidp1);
        }
        else if (id == 2)
        {
            Eigen::Matrix3d dwodp2 = 1.0 / (wol * wol * wol) * (wol * wol * Eigen::Matrix3d::Identity() - (p2 - p1) * (p2 - p1).transpose());

            return dhdwo * dwodp2;
        }
    }
    else
    {
        Float eta = m_eta;
        if (wi.dot(gn) > 0)
            eta = m_eta;
        else
            eta = 1.0f / m_eta;

        Vector h = wi + wo * eta;
        Float hl = h.norm();

        Eigen::Matrix3d dhdwi = 1.0 / (hl * hl * hl) * (hl * hl * Eigen::Matrix3d::Identity() - h * h.transpose());
        Eigen::Matrix3d dhdwo = eta / (hl * hl * hl) * (hl * hl * Eigen::Matrix3d::Identity() - h * h.transpose());

        if (id == 0)
        {
            Eigen::Matrix3d dwidp0 = 1.0 / (wil * wil * wil) * (wil * wil * Eigen::Matrix3d::Identity() - (p0 - p1) * (p0 - p1).transpose());

            return dhdwi * dwidp0;
        }
        else if (id == 1)
        {
            Eigen::Matrix3d dwodp1 = -1.0 / (wol * wol * wol) * (wol * wol * Eigen::Matrix3d::Identity() - (p2 - p1) * (p2 - p1).transpose());
            Eigen::Matrix3d dwidp1 = -1.0 / (wil * wil * wil) * (wil * wil * Eigen::Matrix3d::Identity() - (p0 - p1) * (p0 - p1).transpose());

            return dhdwo * dwodp1 + dhdwi * dwidp1;
        }
        else if (id == 2)
        {
            Eigen::Matrix3d dwodp2 = 1.0 / (wol * wol * wol) * (wol * wol * Eigen::Matrix3d::Identity() - (p2 - p1) * (p2 - p1).transpose());

            return dhdwo * dwodp2;
        }
    }

    return Eigen::Matrix3d::Zero();
}

Eigen::Matrix<double, 2, 3> dCdp(const Vector &p0, const Vector &p1, const Vector &p2, const Vector &hf, const Vector &gn, Float m_eta, int id)
{
    Eigen::Matrix<double, 2, 3> dxydh = Eigen::Matrix<double, 2, 3>::Zero();
    dxydh(0, 0) = 1.0;
    dxydh(1, 1) = 1.0;

    Eigen::Matrix3d dhdpM = dhfdp(p0, p1, p2, hf, gn, m_eta, id);

    return dxydh * dhdpM;
}

bool getPoint(const Scene &scene, Intersection &v)
{
    if (v.type == EVSensor)
    {
        v.p = scene.camera.cpos;
        return true;
    }
    if (v.type & EVSurface)
    {
        const Shape *shape = scene.shape_list[v.shape_id];
        const Vector3i &ind = shape->indices[v.triangle_id];
        const Vector &v0 = shape->getVertex(ind[0]),
                     &v1 = shape->getVertex(ind[1]),
                     &v2 = shape->getVertex(ind[2]);
        v.p = (1. - v.barycentric.x() - v.barycentric.y()) * v0 +
              v.barycentric.x() * v1 +
              v.barycentric.y() * v2;
        Vector geo_n = shape->getFaceNormal(v.triangle_id);
        Vector sh_n = shape->getShadingNormal(v.triangle_id, v.barycentric);
        v.geoFrame = Frame(geo_n);
        v.shFrame = Frame(sh_n);
        v.uv = shape->getUV(v.triangle_id, v.barycentric);
        v.J = shape->getArea(v.triangle_id);
        v.J /= detach(v.J);
        return true;
    }
    if (v.type == EVInvalid)
        return true;
    assert(false);
    return false;
}

bool getPath(const Scene &scene, LightPathWAS &path)
{
    for (int i = 0; i < path.vertices.size(); i++)
    {
        if (!getPoint(scene, path.vertices[i]))
            return false;
    }
    return true;
}

void __getPointSpeIntFwd(const Scene &scene, Intersection &spev, Intersection &nextv)
{

    Vector local_wo = spev.toLocal((nextv.p - spev.p).normalized());

    bool reflect = Frame::cosTheta(spev.wi) * Frame::cosTheta(local_wo) > 0;

    if (reflect)
    {
        spev.hf = (spev.wi.normalized() + local_wo.normalized()).normalized();
    }
    else
    {
        Float eta = spev.getBSDF()->getEta();

        if (Frame::cosTheta(spev.wi) < 0)
        {
            eta = 1.0f / eta;
        }
        spev.hf = (spev.wi + local_wo * eta).normalized();
    }
    spev.hf *= math::signum(Frame::cosTheta(spev.hf));
}

bool getPathfwd(const Scene &scene, LightPathWAS &path)
{
    auto &vertices = path.vertices;
    const auto &vtxIds = path.vs;

    for (int i = 1; i < vtxIds.size(); i++)
    {
        Intersection &spev = vertices[vtxIds[i]];
        const Shape *ptr_shape1 = scene.shape_list[spev.shape_id];
        const BSDF *ptr_bsdf1 = scene.bsdf_list[ptr_shape1->bsdf_id];

        if (ptr_bsdf1->isPureDielectric() || ptr_bsdf1->isConductor() || ptr_bsdf1->isDielectric() || ptr_bsdf1->isPureConductor())
        {
            if (spev.l_bsdf_id != -1)
            {
                __getPointSpeIntFwd(scene, spev, vertices[spev.l_bsdf_id]);
            }

            if (i != vtxIds.size() - 1)
            {
                __getPointSpeIntFwd(scene, spev, vertices[vtxIds[i + 1]]);
            }
        }
    }
    return true;
}

Spectrum evalFirstVertexContribWAS(
    const Scene &scene, RndSampler *sampler, const Array2i &pixel_idx,
    const Intersection &curV, const Intersection &nextV)
{
    assert(curV.type & EVSensor);
    Spectrum value = Spectrum::Zero();
    if (nextV.type & EVVolume)
        value = scene.camera.evalFilter(pixel_idx[0], pixel_idx[1],
                                        nextV.p);
    if (nextV.type & EVSurface)
        value = scene.camera.evalFilter(pixel_idx[0], pixel_idx[1],
                                        nextV.p, nextV.geoFrame.n);

    return value;
}
void __evalFirstVertexContribWAS(
    const Scene &scene, RndSampler *sampler, const Array2i &pixel_idx,
    const Intersection &curV, const Intersection &nextV, Spectrum &value)
{
    value = evalFirstVertexContribWAS(scene, sampler, pixel_idx, curV, nextV);
}

Spectrum evalVertexContribWAS(
    const Scene &scene, RndSampler *sampler,
    const Intersection &preV, Intersection &curV, const Intersection &nextV)
{
    curV.wi = curV.toLocal((preV.p - curV.p).normalized());
    assert(curV.type != EVInvalid);

    Spectrum value = Spectrum::Ones();

    assert(curV.type & EVSurface);
    if (curV.type & EVSurface)
    {
        const Shape *ptr_shape = scene.shape_list[curV.shape_id];
        const BSDF *ptr_bsdf = scene.bsdf_list[ptr_shape->bsdf_id];
        value *= ptr_bsdf->eval(curV, curV.toLocal((nextV.p - curV.p).normalized()));
    }

    assert(nextV.type & EVSurface);
    if (nextV.type & EVSurface)
    {
        value *= geometric(curV.p, nextV.p, nextV.geoFrame.n);
    }
    value *= curV.J / curV.pdf;
    return value;
}
void __evalVertexContribWAS(
    const Scene &scene, RndSampler *sampler,
    const Intersection &preV, Intersection &curV, const Intersection &nextV, Spectrum &value)
{
    value = evalVertexContribWAS(scene, sampler, preV, curV, nextV);
}

Spectrum evalLastVertexContribWAS(const Scene &scene,
                                  const Intersection &curV, const Intersection &neeV)
{
    const Shape *ptr_emitter = scene.shape_list[neeV.shape_id];
    const Emitter *emitter = scene.emitter_list[ptr_emitter->light_id];
    return emitter->eval(neeV.geoFrame.n, (curV.p - neeV.p).normalized()) *
           neeV.J / neeV.pdf;
}
void __evalLastVertexContribWAS(const Scene &scene,
                                const Intersection &curV, const Intersection &neeV, Spectrum &value)
{
    value = evalLastVertexContribWAS(scene, curV, neeV);
}

void d_evalFirstVertexContribWAS(const Scene &scene, Scene &d_scene,
                                 RndSampler *sampler, const Array2i &pixel_idx,
                                 const Intersection &curV, Intersection &d_curV,
                                 const Intersection &nextV, Intersection &d_nextV,
                                 Spectrum d_value)
{
    [[maybe_unused]] Spectrum value;
#if defined(ENZYME) && defined(PATH)
    __enzyme_autodiff((void *)__evalFirstVertexContribWAS,
                      enzyme_dup, &scene, &d_scene,
                      enzyme_const, sampler,
                      enzyme_const, &pixel_idx,
                      enzyme_dup, &curV, &d_curV,
                      enzyme_dup, &nextV, &d_nextV,
                      enzyme_dup, &value, &d_value);
#endif
}
void d_evalVertexContribWAS(const Scene &scene, Scene &d_scene,
                            RndSampler *sampler,
                            const Intersection &preV, Intersection &d_preV,
                            const Intersection &curV, Intersection &d_curV,
                            const Intersection &nextV, Intersection &d_nextV,
                            Spectrum d_value)
{
    [[maybe_unused]] Spectrum value;
#if defined(ENZYME) && defined(PATH)
    __enzyme_autodiff((void *)__evalVertexContribWAS,
                      enzyme_dup, &scene, &d_scene,
                      enzyme_const, sampler,
                      enzyme_dup, &preV, &d_preV,
                      enzyme_dup, &curV, &d_curV,
                      enzyme_dup, &nextV, &d_nextV,
                      enzyme_dup, &value, &d_value);
#endif
}
void d_evalLastVertexContribWAS(const Scene &scene, Scene &d_scene,
                                const Intersection &curV, Intersection &d_curV,
                                const Intersection &neeV, Intersection &d_neeV,
                                Spectrum d_value)
{
    [[maybe_unused]] Spectrum value;
#if defined(ENZYME) && defined(PATH)
    __enzyme_autodiff((void *)__evalLastVertexContribWAS,
                      enzyme_dup, &scene, &d_scene,
                      enzyme_dup, &curV, &d_curV,
                      enzyme_dup, &neeV, &d_neeV,
                      enzyme_dup, &value, &d_value);
#endif
}

void evalVertexWAS(const Scene &scene, LightPathWAS &path, RndSampler *sampler)
{
    const Array2i &pixel_idx = path.pixel_idx;
    auto &vertices = path.vertices;
    const auto &vtxIds = path.vs;

    Intersection &camV = vertices[0];
    if (path.vs.size() <= 1 || vertices[vtxIds[1]].type == EVInvalid)
        return;
    Intersection &firstV = vertices[vtxIds[1]];
    camV.value = evalFirstVertexContribWAS(scene, sampler, pixel_idx, camV, firstV);
    if (firstV.type == EVEmitter)
    {
        camV.nee_bsdf = evalLastVertexContribWAS(scene, camV, firstV);

        // std::cout << "<-------------CamV.nee_bsdf------------>" << std::endl;
        // std::cout << camV.nee_bsdf << std::endl;
    }
    for (int i = 1; i < vtxIds.size(); i++)
    {
        Intersection &preV = vertices[vtxIds[i - 1]];
        Intersection &curV = vertices[vtxIds[i]];
        if (i < vtxIds.size() - 1)
        {
            Intersection &nextV = vertices[vtxIds[i + 1]];
            curV.value = evalVertexContribWAS(scene, sampler, preV, curV, nextV);
        }
        // handle nee: emitter sampling and bsdf sampling
        for (int nee_id : {curV.l_nee_id, curV.l_bsdf_id})
        {
            if (nee_id == -1)
                continue;
            // compute bsdf/phase * (sig_s) * transmittance * G * J / pdf
            Intersection &neeV = vertices[nee_id];
            Spectrum value = evalVertexContribWAS(scene, sampler, preV, curV, neeV);
            if (nee_id == curV.l_nee_id)
            {
                curV.nee_bsdf = value;
                // std::cout << "<-------------V[" << i << "].nee_bsdf------------>" << std::endl;
                // std::cout << curV.nee_bsdf << std::endl;
            }
            if (nee_id == curV.l_bsdf_id)
                curV.bsdf_bsdf = value;

            // compute Le
            neeV.value = evalLastVertexContribWAS(scene, curV, neeV);
        }
    }
}

void d_evalVertexWAS(const Scene &scene, Scene &d_scene,
                     const LightPathWAS &path, LightPathWAS &d_path,
                     RndSampler *sampler)
{
    const Array2i &pixel_idx = path.pixel_idx;
    auto &vertices = path.vertices;
    auto &d_vertices = d_path.vertices;
    const auto &vtxIds = path.vs;

    const Intersection &camV = vertices[0];
    Intersection &d_camV = d_vertices[0];
    if (path.vs.size() <= 1 || vertices[vtxIds[1]].type == EVInvalid)
        return;
    const Intersection &firstV = vertices[vtxIds[1]];
    Intersection &d_firstV = d_vertices[vtxIds[1]];
    d_evalFirstVertexContribWAS(
        scene, d_scene, sampler, pixel_idx,
        camV, d_camV, firstV, d_firstV,
        d_camV.value);

    if (firstV.type == EVEmitter)
    {
        d_evalLastVertexContribWAS(
            scene, d_scene,
            camV, d_camV, firstV, d_firstV,
            d_camV.nee_bsdf);
    }

    for (int i = 1; i < vtxIds.size(); i++)
    {
        const Intersection &preV = vertices[vtxIds[i - 1]];
        Intersection &d_preV = d_vertices[vtxIds[i - 1]];
        const Intersection &curV = vertices[vtxIds[i]];
        Intersection &d_curV = d_vertices[vtxIds[i]];
        if (i < vtxIds.size() - 1)
        {
            const Intersection &nextV = vertices[vtxIds[i + 1]];
            Intersection &d_nextV = d_vertices[vtxIds[i + 1]];
            d_evalVertexContribWAS(
                scene, d_scene, sampler,
                preV, d_preV, curV, d_curV, nextV, d_nextV,
                d_curV.value);
        }
        // handle nee: emitter sampling and bsdf sampling
        for (int nee_id : {curV.l_nee_id, curV.l_bsdf_id})
        {
            if (nee_id == -1)
                continue;
            // compute bsdf/phase * (sig_s) * transmittance * G * J / pdf
            const Intersection &neeV = vertices[nee_id];
            Intersection &d_neeV = d_vertices[nee_id];
            if (nee_id == curV.l_nee_id)
                d_evalVertexContribWAS(
                    scene, d_scene, sampler,
                    preV, d_preV, curV, d_curV, neeV, d_neeV,
                    d_curV.nee_bsdf);
            if (nee_id == curV.l_bsdf_id)
                d_evalVertexContribWAS(
                    scene, d_scene, sampler,
                    preV, d_preV, curV, d_curV, neeV, d_neeV,
                    d_curV.bsdf_bsdf);
            // compute Le
            d_evalLastVertexContribWAS(
                scene, d_scene,
                curV, d_curV, neeV, d_neeV,
                d_neeV.value);
        }
    }
}

Spectrum evalPath(const Scene &scene, LightPathWAS &path)
{
    Spectrum value = Spectrum::Zero();
    Spectrum throughput = Spectrum::Ones();

    if (path.vs.size() <= 1 || path.vertices[path.vs[1]].type == EVInvalid)
        return Spectrum::Zero();
    const Intersection &camV = path.vertices[0];
    const Intersection &firstV = path.vertices[path.vs[1]];
    if (firstV.type == EVEmitter)
        value += camV.value * camV.nee_bsdf;

    for (int i = 0; i < path.vs.size() - 1; i++)
    {
        Intersection &preV = path.vertices[path.vs.at(i)];
        Intersection &curV = path.vertices[path.vs.at(i + 1)];
        throughput *= preV.value;

        // emitter sampling
        if (curV.l_nee_id >= 0)
        {
            Intersection &neeV = path.vertices[curV.l_nee_id];
            value += throughput * curV.nee_bsdf * neeV.value;
        }

        // bsdf sampling
        if (curV.l_bsdf_id >= 0)
        {
            Intersection &bsdfV = path.vertices[curV.l_bsdf_id];
            value += throughput * curV.bsdf_bsdf * bsdfV.value;
        }
    }
    return value;
}

void __evalPath(const Scene &scene, LightPathWAS &path, Spectrum &value)
{
    value = evalPath(scene, path);
}

void d_evalPath(const Scene &scene, Scene &d_scene,
                const LightPathWAS &path, LightPathWAS &d_path,
                Spectrum d_value)
{
    [[maybe_unused]] Spectrum value;
#if defined(ENZYME) && defined(PATH)
    __enzyme_autodiff((void *)__evalPath,
                      enzyme_dup, &scene, &d_scene,
                      enzyme_dup, &path, &d_path,
                      enzyme_dup, &value, &d_value);
#endif
}

int sampleSurfaceWAS(const Vector2 &rnd2, const Scene &scene, const Intersection &primal, Intersection &aux, Float sigma)
{
    // Vector2 rnd2(_rnd2);
    Vector2 _rnd2(rnd2);
    // std::cout << "<------sample surface------>" << std::endl;
    Float rnd1 = _rnd2[0];
    _rnd2[0] = _rnd2[0] > 0.5 ? (_rnd2[0] - 0.5) * 2.0 : _rnd2[0] * 2.0;
    const Shape *shape = scene.getShape(primal.shape_id);
    const Vector3i &ind = shape->indices[primal.triangle_id];
    const Vector &v0 = shape->vertices[ind[0]], &v1 = shape->vertices[ind[1]], &v2 = shape->vertices[ind[2]];
    Vector2 barycentric = primal.barycentric;
    Vector x0 = (1.0f - primal.barycentric[0] - primal.barycentric[1]) * v0 + primal.barycentric[0] * v1 + primal.barycentric[1] * v2;

    // std::cout << barycentric << std::endl;
    Vector coord_system[3];
    coord_system[0] = shape->faceNormals[primal.triangle_id];
    coordinateSystem(coord_system[0], coord_system[1], coord_system[2]);
    // Intersection its;
    Ray ray;
    Vector2 diskpos = squareToGaussianDisk(_rnd2, sigma);
    int axis = 0;

    Vector sphereCoord = Vector(diskpos(0), diskpos(1), 1e-2);
    Vector origin = x0 + sphereCoord[2] * coord_system[axis] // * direction
                    + sphereCoord[0] * coord_system[(axis + 1) % 3] + sphereCoord[1] * coord_system[(axis + 2) % 3];

    Intersection its0, its1;
    // one ray down
    ray = Ray(origin, -coord_system[axis]);
    bool its0_exists = scene.rayIntersect(ray, its0, IntersectionMode::ESpatial);
    if (its0.t > 0.1)
        its0_exists = false;
    if (its0.shape_id != primal.shape_id)
        its0_exists = false;

    // one ray up
    ray = Ray(origin, coord_system[axis]);
    bool its1_exists = scene.rayIntersect(ray, its1, IntersectionMode::ESpatial);
    // std::cout << "origin: " << origin << std::endl;
    // std::cout << "ray_dir: " << coord_system[axis] << std::endl;
    // std::cout << "its.p: " << its0.p << ", " << its1.p << std::endl;
    if (its1.t > 0.1)
        its1_exists = false;
    if (its1.shape_id != primal.shape_id)
        its1_exists = false;
    // std::cout << "exists: " << its0_exists << ", " << its1_exists << std::endl;
    if (its0_exists && its1_exists)
    {
        if (rnd1 > 0.5)
            aux = its0;
        else
            aux = its1;
        return 2;
    }
    else if (its0_exists)
    {
        aux = its0;
        return 1;
    }
    else if (its1_exists)
    {
        aux = its1;
        return 1;
    }
    else
    {
        return 0;
    }
    // std::cout << "<----sample surface end---->" << std::endl;
}

void sampleSurfacePairWAS(const Vector2 &rnd2, const Scene &scene, const Intersection &primal, Intersection &aux_0, Intersection &aux_1, int &found0, int &found1, Float sigma)
{
    Vector2 _rnd2 = rnd2;
    found0 = sampleSurfaceWAS(_rnd2, scene, primal, aux_0, sigma);
    _rnd2[1] = (_rnd2[1] + 0.5) > 1 ? _rnd2[1] - 0.5 : _rnd2[1] + 0.5;
    found1 = sampleSurfaceWAS(_rnd2, scene, primal, aux_1, sigma);
}

Float sampleSurfacePdfWAS(const Scene &scene, const Intersection &primal, const Intersection &aux, Float sigma)
{
    const Shape *shape = scene.getShape(primal.shape_id);

    Vector coord_system[3];
    coord_system[0] = shape->faceNormals[primal.triangle_id];
    coordinateSystem(coord_system[0], coord_system[1], coord_system[2]);
    Vector off = aux.p - primal.p;
    int axis = 0;
    Vector2 diskpos = Vector2(coord_system[(axis + 1) % 3].dot(off), coord_system[(axis + 2) % 3].dot(off));
    // std::cout << "<---------------sampleSurfacePdf-------------->" << std::endl;
    Float pdf = squareToGaussianDiskPdf(diskpos, sigma);
    // std::cout << diskpos << std::endl;
    // std::cout << sigma << ", " << pdf << std::endl;
    // std::cout << "<-------------sampleSurfacePdf end------------>" << std::endl;
    // assert(pdf > 0);
    return pdf;
}

void harmonic_weightWAS(const Vector &prim, const Vector &aux, const Float &rayLength, const Float &sigma, const Float &B, Float &w, Vector &dw)
{ // hand derived
    Float dist = (prim - aux).squaredNorm();
    Float D = pow(rayLength / sigma, power) * (1.0 - exp(-dist / sigma / rayLength));
    w = 1.0 / ((pow(D, 3) + B));
    dw = -3.0 * pow(D, 2) / pow((pow(D, 3) + B), 2) * pow(rayLength / sigma, power) * (exp(-dist / sigma / rayLength) / sigma / rayLength * 2.0 * (prim - aux));
}

void harmonic_weight_dir_fwdWAS(const Vector &prim, const Vector &aux, const Vector orig, const Float &rayLength, const Float &sigma, const Float &B, Float &w)
{ // hand derived
    Vector prim_dir = (prim - orig).normalized();
    Vector aux_dir = (aux - orig).normalized();
    Float dist = rayLength * rayLength;
    Float kappa = (dist * dist) / (2 * sigma * sigma);
    Float D = exp(kappa * (1 - prim_dir.dot(aux_dir))) - 1;
    // FloatAD w = 1.0 / (D + B).pow(2);
    Float gauss = exp(kappa / 2.0 * (prim_dir.dot(aux_dir) - 1));
    w = pow(gauss, 2) / pow(1.0 - gauss * B, 2);
}

void d_harmonic_weight_dirWAS(const Vector &prim, const Vector &aux, const Vector orig, const Float &rayLength, const Float &sigma, const Float &B, Float &w, Vector &dw)
{
    Float _dw = 1.0;
    __enzyme_autodiff((void *)harmonic_weight_dir_fwdWAS,
                      enzyme_dup, &prim, &dw,
                      enzyme_const, &aux,
                      enzyme_const, &orig,
                      enzyme_const, &rayLength,
                      enzyme_const, &sigma,
                      enzyme_const, &B,
                      enzyme_dup, &w, &_dw);
}

void harmonic_weight_dirWAS(const Vector &prim, const Vector &aux, const Vector orig, const Float &rayLength, const Float &sigma, const Float &B, Float &w, Vector &dw)
{ // hand derived
    harmonic_weight_dir_fwdWAS(prim, aux, orig, rayLength, sigma, B, w);
    Float _w = w;
    d_harmonic_weight_dirWAS(prim, aux, orig, rayLength, sigma, B, _w, dw);
}

void sampleVertexWASSpe(const Scene &scene, RndSampler *sampler, /*const Intersection &cur, const Intersection &prev, const Intersection &nextV,
                        std::vector<WASCache> &cache_list*/
                        LightPathWAS &path, int begin_id, int end_id)
{
    Intersection &cur = path.vertices[path.vs.at(begin_id)];
    Intersection &prev = path.vertices[path.vs.at(begin_id - 1)];

    int valid_sample[64];
    Float rayLength = std::sqrt((prev.p - cur.p).norm());
    Float sigma = base_sigma * rayLength;
    bool ANTITHETIC = true;
    // assert(!ANTITHETIC || (NUM_AUX_SAMPLES % 2 == 0));
    Intersection antithetic_buffer;

    int next_id;
    if (begin_id == path.vs.size() - 1)
    {
        next_id = cur.l_bsdf_id;
    }
    else
    {
        next_id = path.vs.at(begin_id + 1);
    }
    Intersection &nextV = path.vertices[next_id];

    for (int i = 0; i < NUM_AUX_SAMPLES; i++)
    {
        // std::cout << "<-------------iter " << i << " ------------>" << std::endl;
        Intersection x_aux;
        x_aux.shape_id = cur.shape_id;
        // std::cout << "x bary" << x->its.barycentric << std::endl;
        if (!ANTITHETIC)
        {
            valid_sample[i] = sampleSurfaceWAS(sampler->next2D(), scene, cur, x_aux, sigma);
        }
        else if (i % 2 == 0)
        {
            sampleSurfacePairWAS(sampler->next2D(), scene, cur,
                                 x_aux, antithetic_buffer, valid_sample[i], valid_sample[i + 1], sigma);
        }
        else
        {
            x_aux = antithetic_buffer;
        }

        if (valid_sample[i] == 0)
        {
            path.vertex_cache[next_id][i].VALID = false;
            continue;
        }

        Vector n_local = cur.geoFrame.toLocal(x_aux.geoFrame.n);
        Float area_J = n_local[2];
        Float pdf = sampleSurfacePdfWAS(scene, cur, x_aux, sigma) * area_J / valid_sample[i];
        path.vertex_cache[next_id][i].aux_half = x_aux;

        Intersection isec_half;
        Vector dir = (x_aux.p - prev.p).normalized();
        Ray ray(prev.p, dir);
        bool half_found = scene.rayIntersect(ray, true, isec_half);
        Float B = 1.0;
        if (!half_found)
        {
            path.vertex_cache[next_id][i].VALID = false;
            continue;
        }
        if (isec_half.shape_id < 0)
        {
            path.vertex_cache[next_id][i].VALID = false;
            continue;
        }

        bool on_manifold = true;
        bool already_occluded = false;
        bool has_velocity = false;
        Intersection x_aux_tmp = x_aux;
        for (int j = begin_id; j <= end_id; j++)
        {
            Intersection &cur_tmp = path.vertices[path.vs.at(j)];
            Intersection &pre_tmp = path.vertices[path.vs.at(j - 1)];
            int next_id_tmp;
            if (j == path.vs.size() - 1)
            {
                next_id_tmp = cur_tmp.l_bsdf_id;
            }
            else
            {
                next_id_tmp = path.vs.at(j + 1);
            }
            Intersection &next_tmp = path.vertices[next_id_tmp];

            Vector local_h = cur_tmp.hf;
            Vector local_wi = x_aux_tmp.toLocal((pre_tmp.p - x_aux_tmp.p)).normalized();

            Vector local_wi_tmp = cur_tmp.toLocal((pre_tmp.p - cur_tmp.p)).normalized();
            Vector local_wo_tmp = cur_tmp.toLocal(next_tmp.p - cur_tmp.p).normalized();
            bool is_reflect = Frame::cosTheta(local_wi_tmp) * Frame::cosTheta(local_wo_tmp) > 0;

            Vector local_wo(0, 0, 0);

            if (is_reflect)
            {
                local_wo = reflect(local_wi, local_h);
            }
            else
            {
                local_wo = refract(local_wi, local_h, cur_tmp.getBSDF()->getEta());
            }
            Vector global_wo = x_aux_tmp.toWorld(local_wo).normalized();

            Ray rayref(x_aux_tmp.p, global_wo);
            Intersection isec_final;
            bool final_found = scene.rayIntersect(rayref, true, isec_final);

            if (!final_found)
            {
                on_manifold = false;
                break;
            }
            if (isec_final.shape_id < 0)
            {
                on_manifold = false;
                break;
            }

            const Shape *shapeN = scene.shape_list[next_tmp.shape_id];
            const Shape *shapeH = scene.shape_list[isec_final.shape_id];

            if (isec_final.shape_id != next_tmp.shape_id)
            {
                if (!already_occluded)
                {
                    already_occluded = true;
                    B = std::abs(global_wo.dot(isec_final.shFrame.n));
                    path.vertex_cache[next_id_tmp][i].has_occluder = true;
                }
            }

            Intersection isec_light;
            bool m_found = scene.rayIntersectShape(next_tmp.shape_id, rayref, isec_light);

            if (!m_found)
            {
                on_manifold = false;
                break;
            }

            if (isec_light.shape_id < 0)
            {
                on_manifold = false;
                break;
            }
#ifdef FORWARD
            if (shapeN->requires_grad || shapeH->requires_grad)
            {
                has_velocity = true;
            }
#endif
            path.vertex_cache[next_id_tmp][i].aux_half = x_aux;

            path.vertex_cache[next_id_tmp][i].aux = isec_final;

            path.vertex_cache[next_id_tmp][i].aux_manifold = isec_light;

            x_aux_tmp = isec_light;
        }

        if (!on_manifold)
        {
            path.vertex_cache[next_id][i].VALID = false;
            continue;
        }

        if (!already_occluded)
        {
            path.vertex_cache[next_id][i].force_zero = true;
        }

#ifdef FORWARD
        if (!has_velocity)
        {
            path.vertex_cache[next_id][i].force_zero = true;
        }
#endif
        harmonic_weightWAS(cur.p, x_aux.p, rayLength, sigma, B, path.vertex_cache[next_id][i].w, path.vertex_cache[next_id][i].dw);
        path.vertex_cache[next_id][i].w /= pdf;
        path.vertex_cache[next_id][i].dw /= pdf;
    }
}

void sampleVertexWAS(const Scene &scene, RndSampler *sampler, const Intersection &cur, const Intersection &prev,
                     std::vector<WASCache> &cache_list)
{

    // std::cout << "<---------------sample Vertex-------------->" << std::endl;
    int valid_sample[64];
    Float rayLength = std::sqrt((prev.p - cur.p).norm());
    Float sigma = base_sigma * rayLength;
    bool ANTITHETIC = true;
    // assert(!ANTITHETIC || (NUM_AUX_SAMPLES % 2 == 0));
    Intersection antithetic_buffer;

    for (int i = 0; i < NUM_AUX_SAMPLES; i++)
    {
        // std::cout << "<-------------iter " << i << " ------------>" << std::endl;
        Intersection x_aux;
        x_aux.shape_id = cur.shape_id;
        WASCache was_cache;
        // std::cout << "x bary" << x->its.barycentric << std::endl;
        if (!ANTITHETIC)
        {
            valid_sample[i] = sampleSurfaceWAS(sampler->next2D(), scene, cur, x_aux, sigma);
        }
        else if (i % 2 == 0)
        {
            sampleSurfacePairWAS(sampler->next2D(), scene, cur,
                                 x_aux, antithetic_buffer, valid_sample[i], valid_sample[i + 1], sigma);
        }
        else
        {
            x_aux = antithetic_buffer;
        }

        if (valid_sample[i] == 0)
        {
            was_cache.VALID = false;
            cache_list[i] = was_cache;
            continue;
        }

        Vector n_local = cur.geoFrame.toLocal(x_aux.geoFrame.n);
        Float area_J = n_local[2];
        Float pdf = sampleSurfacePdfWAS(scene, cur, x_aux, sigma) * area_J / valid_sample[i];
        was_cache.aux = x_aux;

        Intersection isec_half;
        Vector dir = (x_aux.p - prev.p).normalized();
        Ray ray(prev.p, dir);
        bool half_found = scene.rayIntersect(ray, true, isec_half);
        Float B = 1.0;
        if (!half_found)
        {
            was_cache.VALID = false;
            cache_list[i] = was_cache;
            continue;
        }

        if (isec_half.shape_id < 0)
        {
            was_cache.VALID = false;
            cache_list[i] = was_cache;
            continue;
        }
        B = (scene.shape_list[isec_half.shape_id])->B(ray, isec_half);

        if (isec_half.t < 1e-5)
        {
            B = 1;
            // B = (scene.shape_list[isec_half.shape_id])->B(ray, isec_half);
            was_cache.force_zero = true;
        }
        if ((isec_half.p - x_aux.p).norm() < 1e-3)
        {
            B = 1;

            // B = (scene.shape_list[isec_half.shape_id])->B(ray, isec_half);
            was_cache.force_zero = true;
        }

        // harmonic_weight(cur.p, x_aux.p, rayLength, sigma, B, was_cache.w, was_cache.dw);
        harmonic_weightWAS(cur.p, x_aux.p, rayLength, sigma, B, was_cache.w, was_cache.dw);
        was_cache.w /= pdf;
        was_cache.dw /= pdf;
        if ((isec_half.p - x_aux.p).norm() > 1e-3)
        {
            // std::cout << "<-------------sampleVertex " << i << "------------>" << std::endl;
            // std::cout << "force_zero: " << was_cache.force_zero << std::endl;
            // std::cout << "prim: " << cur.p << ", " << cur.shape_id << ", " << cur.triangle_id << std::endl;
            // std::cout << "aux: " << x_aux.p << ", " << x_aux.shape_id << ", " << x_aux.triangle_id << std::endl;
            // std::cout << "w, dw: " << was_cache.w << ", " << was_cache.dw << std::endl;
            // std::cout << "aux_half: " << isec_half.p << ", " << isec_half.shape_id << std::endl;
        }
        was_cache.aux_half = isec_half;
        cache_list[i] = was_cache;
    }
    assert(cache_list.size() == NUM_AUX_SAMPLES);
    // std::cout << cache_list.size() << "\n";
    // std::cout << "<-------------sample Vertex end------------>" << std::endl;
}

void sampleWarpWAS(const Scene &scene, LightPathWAS &path, RndSampler *sampler, int begin_id, int end_id)
{
    if (path.vs.size() <= 1 || path.vertices[path.vs[1]].type == EVInvalid)
        return;

    for (int i = 0; i < begin_id; i++)
    {
        Intersection &preV = path.vertices[path.vs.at(i)];
        Intersection &curV = path.vertices[path.vs.at(i + 1)];
        // std::cout << "path size: " << path.vs.size() << std::endl;
        if (i > 0)
        {
            sampleVertexWAS(scene, sampler, curV, preV, path.vertex_cache[path.vs.at(i + 1)]);
        }
        // emitter sampling
        if (curV.l_nee_id >= 0)
        {
            Intersection &neeV = path.vertices[curV.l_nee_id];
            // std::cout << "<-------------sample_NEE------------>" << std::endl;
            // std::cout << "nee: " << neeV.p << ", " << neeV.shape_id << ", " << neeV.triangle_id << std::endl;
            sampleVertexWAS(scene, sampler, neeV, curV, path.vertex_cache[curV.l_nee_id]);
            // std::cout << "<-----------sample_NEE end---------->" << std::endl;
        }

        // bsdf sampling
        if (curV.l_bsdf_id >= 0)
        {
            Intersection &bsdfV = path.vertices[curV.l_bsdf_id];
            // std::cout << "<-------------sample_BSDF------------>" << std::endl;
            // std::cout << "nee: " << bsdfV.p << ", " << bsdfV.shape_id << ", " << bsdfV.triangle_id << std::endl;
            sampleVertexWAS(scene, sampler, bsdfV, curV, path.vertex_cache[curV.l_bsdf_id]);
            // std::cout << "<-----------sample_BSDF end---------->" << std::endl;
        }
    }

    sampleVertexWASSpe(scene, sampler, path, begin_id, end_id);

    for (int i = std::max(end_id, 0); i < path.vs.size() - 1; i++) // i==0: Camera, i==1: CameraVertex
    {
        Intersection &preV = path.vertices[path.vs.at(i)];
        Intersection &curV = path.vertices[path.vs.at(i + 1)];
        // std::cout << "path size: " << path.vs.size() << std::endl;
        if (i > std::max(end_id, 0))
        {
            sampleVertexWAS(scene, sampler, curV, preV, path.vertex_cache[path.vs.at(i + 1)]);
        }
        // emitter sampling
        if (curV.l_nee_id >= 0)
        {
            Intersection &neeV = path.vertices[curV.l_nee_id];
            // std::cout << "<-------------sample_NEE------------>" << std::endl;
            // std::cout << "nee: " << neeV.p << ", " << neeV.shape_id << ", " << neeV.triangle_id << std::endl;
            sampleVertexWAS(scene, sampler, neeV, curV, path.vertex_cache[curV.l_nee_id]);
            // std::cout << "<-----------sample_NEE end---------->" << std::endl;
        }

        // bsdf sampling
        if (curV.l_bsdf_id >= 0)
        {
            Intersection &bsdfV = path.vertices[curV.l_bsdf_id];
            // std::cout << "<-------------sample_BSDF------------>" << std::endl;
            // std::cout << "nee: " << bsdfV.p << ", " << bsdfV.shape_id << ", " << bsdfV.triangle_id << std::endl;
            sampleVertexWAS(scene, sampler, bsdfV, curV, path.vertex_cache[curV.l_bsdf_id]);
            // std::cout << "<-----------sample_BSDF end---------->" << std::endl;
        }
    }
}

INACTIVE_FN(sampleWarpWAS, sampleWarpWAS);

void warpSurfaceWAS(const std::vector<WASCache> &cache_list,
                    Vector &Warp, Float &divWarp)
{
    double Z = 0.0;
    Vector dZ;
    dZ.setZero();

    for (int i = 0; i < NUM_AUX_SAMPLES; i++)
    {
        if (!cache_list[i].VALID)
            continue;
        Z += cache_list[i].w;
        dZ += cache_list[i].dw;
    }

    Vector X_holder;
    X_holder.setZero();
    Float dwV = 0.0, wVd = 0.0;
    for (int i = 0; i < NUM_AUX_SAMPLES; i++)
    {
        const WASCache &cache = cache_list[i];
        if (!cache.VALID)
            continue;
        if (cache.force_zero)
            continue;
        X_holder += cache.w * (cache.aux.p - cache.aux_manifold.p);
        dwV += cache.dw.dot(cache.aux.p - cache.aux_manifold.p);
        wVd += cache.w * dZ.dot(cache.aux.p - cache.aux_manifold.p);

        // X_holder += cache.w * (cache.aux.p);
        // dwV += cache.dw.dot(cache.aux.p);
        // wVd += cache.w * dZ.dot(cache.aux.p);
    }

    Warp = X_holder / Z;
    divWarp = (dwV / Z - wVd / (Z * Z));
}

void d_warpSurfaceWAS(const std::vector<WASCache> &cache_list, std::vector<WASCache> &d_cache_list,
                      Vector &d_warp, Float &d_div_warp)
{
    [[maybe_unused]] Vector warp;
    [[maybe_unused]] Float div_warp;
#if defined(ENZYME) && defined(PATH)
    __enzyme_autodiff((void *)warpSurfaceWAS,
                      enzyme_dup, &cache_list, &d_cache_list,
                      enzyme_dup, &warp, &d_warp,
                      enzyme_dup, &div_warp, &d_div_warp);
#endif
}

void evalWarpWAS(const Scene &scene, LightPathWAS &path, int begin_id, int end_id)
{
    if (path.vs.size() <= 1 || path.vertices[path.vs[1]].type == EVInvalid)
        return;

    for (int i = 0; i < begin_id; i++) // i==0: Camera, i==1: CameraVertex
    {
        Intersection &preV = path.vertices[path.vs.at(i)];
        Intersection &curV = path.vertices[path.vs.at(i + 1)];
        bool valid;
        if (i > 0)
        {
            warpSurfaceWAS(path.vertex_cache[path.vs.at(i + 1)],
                           path.warped_X[path.vs.at(i + 1)], path.div_warped_X[path.vs.at(i + 1)]);
        }

        // emitter sampling
        if (curV.l_nee_id >= 0)
        {
            Intersection &neeV = path.vertices[curV.l_nee_id];
            warpSurfaceWAS(path.vertex_cache[curV.l_nee_id],
                           path.warped_X[curV.l_nee_id], path.div_warped_X[curV.l_nee_id]);
        }

        // bsdf sampling
        if (curV.l_bsdf_id >= 0)
        {
            Intersection &bsdfV = path.vertices[curV.l_bsdf_id];
            warpSurfaceWAS(path.vertex_cache[curV.l_bsdf_id],
                           path.warped_X[curV.l_bsdf_id], path.div_warped_X[curV.l_bsdf_id]);
        }
    }

    if (begin_id > 0)
    {
        int next_id;
        if (begin_id == path.vs.size() - 1)
        {
            next_id = path.vertices[path.vs.at(begin_id)].l_bsdf_id;
        }
        else
        {
            next_id = path.vs.at(begin_id + 1);
        }

        warpSurfaceWAS(path.vertex_cache[next_id],
                       path.warped_X[next_id], path.div_warped_X[next_id]);
    }

    for (int i = std::max(end_id, 0); i < path.vs.size() - 1; i++) // i==0: Camera, i==1: CameraVertex
    {
        Intersection &preV = path.vertices[path.vs.at(i)];
        Intersection &curV = path.vertices[path.vs.at(i + 1)];
        bool valid;
        if (i > std::max(end_id, 0))
        {
            warpSurfaceWAS(path.vertex_cache[path.vs.at(i + 1)],
                           path.warped_X[path.vs.at(i + 1)], path.div_warped_X[path.vs.at(i + 1)]);
        }

        // emitter sampling
        if (curV.l_nee_id >= 0)
        {
            Intersection &neeV = path.vertices[curV.l_nee_id];
            warpSurfaceWAS(path.vertex_cache[curV.l_nee_id],
                           path.warped_X[curV.l_nee_id], path.div_warped_X[curV.l_nee_id]);
        }

        // bsdf sampling
        if (curV.l_bsdf_id >= 0)
        {
            Intersection &bsdfV = path.vertices[curV.l_bsdf_id];
            warpSurfaceWAS(path.vertex_cache[curV.l_bsdf_id],
                           path.warped_X[curV.l_bsdf_id], path.div_warped_X[curV.l_bsdf_id]);
        }
    }
}

void d_evalWarpWAS(const Scene &scene,
                   const LightPathWAS &path, LightPathWAS &d_path, int begin_id, int end_id)
{
    if (path.vs.size() <= 1 || path.vertices[path.vs[1]].type == EVInvalid)
        return;
    for (int i = 0; i < begin_id; i++) // i==0: Camera, i==1: CameraVertex
    {
        const Intersection &preV = path.vertices[path.vs.at(i)];
        const Intersection &curV = path.vertices[path.vs.at(i + 1)];

        if (i > 0)
        {
            // std::cout << "<-------------d_evalwarp " << i << "------------>" << std::endl;
            // std::cout << "d_warp: " << d_path.warped_X[curV.l_nee_id] << "\n";
            // std::cout << "d_div_warp: " << d_path.div_warped_X[curV.l_nee_id] << "\n";
            d_warpSurfaceWAS(path.vertex_cache[path.vs.at(i + 1)], d_path.vertex_cache[path.vs.at(i + 1)],
                             d_path.warped_X[path.vs.at(i + 1)], d_path.div_warped_X[path.vs.at(i + 1)]);
        }

        // emitter sampling
        if (curV.l_nee_id >= 0)
        {
            const Intersection &neeV = path.vertices[curV.l_nee_id];
            // std::cout << "<-------------d_evalwarp " << i << "------------>" << std::endl;
            // std::cout << "d_warp: " << d_path.warped_X[curV.l_nee_id] << "\n";
            // std::cout << "d_div_warp: " << d_path.div_warped_X[curV.l_nee_id] << "\n";
            d_warpSurfaceWAS(path.vertex_cache[curV.l_nee_id], d_path.vertex_cache[curV.l_nee_id],
                             d_path.warped_X[curV.l_nee_id], d_path.div_warped_X[curV.l_nee_id]);
        }

        // bsdf sampling
        if (curV.l_bsdf_id >= 0)
        {
            const Intersection &bsdfV = path.vertices[curV.l_bsdf_id];
            d_warpSurfaceWAS(path.vertex_cache[curV.l_bsdf_id], d_path.vertex_cache[curV.l_bsdf_id],
                             d_path.warped_X[curV.l_bsdf_id], d_path.div_warped_X[curV.l_bsdf_id]);
        }
    }

    if (begin_id > 0)
    {
        int next_id;
        if (begin_id == path.vs.size() - 1)
        {
            next_id = path.vertices[path.vs.at(begin_id)].l_bsdf_id;
        }
        else
        {
            next_id = path.vs.at(begin_id + 1);
        }

        d_warpSurfaceWAS(path.vertex_cache[next_id], d_path.vertex_cache[next_id],
                         d_path.warped_X[next_id], d_path.div_warped_X[next_id]);
    }

    for (int i = std::max(end_id, 0); i < path.vs.size() - 1; i++) // i==0: Camera, i==1: CameraVertex
    {
        const Intersection &preV = path.vertices[path.vs.at(i)];
        const Intersection &curV = path.vertices[path.vs.at(i + 1)];

        if (i > std::max(end_id, 0))
        {
            // std::cout << "<-------------d_evalwarp " << i << "------------>" << std::endl;
            // std::cout << "d_warp: " << d_path.warped_X[curV.l_nee_id] << "\n";
            // std::cout << "d_div_warp: " << d_path.div_warped_X[curV.l_nee_id] << "\n";
            d_warpSurfaceWAS(path.vertex_cache[path.vs.at(i + 1)], d_path.vertex_cache[path.vs.at(i + 1)],
                             d_path.warped_X[path.vs.at(i + 1)], d_path.div_warped_X[path.vs.at(i + 1)]);
        }

        // emitter sampling
        if (curV.l_nee_id >= 0)
        {
            const Intersection &neeV = path.vertices[curV.l_nee_id];
            // std::cout << "<-------------d_evalwarp " << i << "------------>" << std::endl;
            // std::cout << "d_warp: " << d_path.warped_X[curV.l_nee_id] << "\n";
            // std::cout << "d_div_warp: " << d_path.div_warped_X[curV.l_nee_id] << "\n";
            d_warpSurfaceWAS(path.vertex_cache[curV.l_nee_id], d_path.vertex_cache[curV.l_nee_id],
                             d_path.warped_X[curV.l_nee_id], d_path.div_warped_X[curV.l_nee_id]);
        }

        // bsdf sampling
        if (curV.l_bsdf_id >= 0)
        {
            const Intersection &bsdfV = path.vertices[curV.l_bsdf_id];
            d_warpSurfaceWAS(path.vertex_cache[curV.l_bsdf_id], d_path.vertex_cache[curV.l_bsdf_id],
                             d_path.warped_X[curV.l_bsdf_id], d_path.div_warped_X[curV.l_bsdf_id]);
        }
    }

    // std::cout << "<-------------d_warp end------------>" << std::endl;
}

void evalBoundaryWASSpe(const Scene &scene, const LightPathWAS &path, const Spectrum &F, const Vector &Frdp, const Vector &Fgdp, const Vector &Fbdp, Spectrum &final_value)
{
    final_value = Spectrum::Zero();

    for (int i = 2; i < path.vertices.size(); i++)
    {
        final_value += Spectrum(Frdp.dot(path.warped_X[i]), Fgdp.dot(path.warped_X[i]), Fbdp.dot(path.warped_X[i]));
        final_value += F * path.div_warped_X[i];
    }
}

void d_evalBoundaryWASSpe(const Scene &scene,
                          const LightPathWAS &path, LightPathWAS &d_path, const Spectrum &F, const Vector &Frdp, const Vector &Fgdp, const Vector &Fbdp,
                          Spectrum d_value)
{
    [[maybe_unused]] Spectrum value;
    __enzyme_autodiff((void *)evalBoundaryWASSpe,
                      enzyme_const, &scene,
                      enzyme_dup, &path, &d_path,
                      enzyme_const, &F,
                      enzyme_const, &Frdp,
                      enzyme_const, &Fgdp,
                      enzyme_const, &Fbdp,
                      enzyme_dup, &value, &d_value);
    return;
}

Spectrum evalBoundaryWAS(const Scene &scene, const LightPathWAS &path, const LightPathWAS &d_vertex)
{
    // std::cout << "<-------------evalBoundary------------>" << std::endl;
    Spectrum value = Spectrum::Zero();
    Spectrum throughput = Spectrum::Ones();

    if (path.vs.size() <= 1 || path.vertices[path.vs[1]].type == EVInvalid)
        return Spectrum::Zero();
    const Intersection &camV = path.vertices[0];

    for (int i = 0; i < path.vs.size() - 1; i++)
    {
        const Intersection &preV = path.vertices[path.vs.at(i)];
        const Intersection &curV = path.vertices[path.vs.at(i + 1)];
        throughput *= (preV.value);

        // emitter sampling
        if (curV.l_nee_id >= 0)
        {
            const Intersection &neeV = path.vertices[curV.l_nee_id];
            Spectrum nee_throughput = (throughput * curV.nee_bsdf * neeV.value);
            for (int j = 1; j < path.vs.size() - 1; j++)
            {                                                                   // 0->1: pixel discont.;
                value += nee_throughput * path.div_warped_X[path.vs.at(j + 1)]; // warp stored in "the next vertex"
            }
            value += nee_throughput * (path.div_warped_X[curV.l_nee_id]); // also add nee contribution
        }

        // bsdf sampling
        if (curV.l_bsdf_id >= 0)
        {
            const Intersection &bsdfV = path.vertices[curV.l_bsdf_id];
            Spectrum bsdf_throughput = (throughput * curV.bsdf_bsdf * bsdfV.value);
            for (int j = 1; j < path.vs.size() - 1; j++)
            {                                                                    // 0->1: pixel discont.;
                value += bsdf_throughput * path.div_warped_X[path.vs.at(j + 1)]; // warp stored in "the next vertex"
            }
            value += bsdf_throughput * (path.div_warped_X[curV.l_bsdf_id]); // also add bsdf contribution
        }
    }
    // for (int i = 2; i < d_vertex.vertices.size(); i++)
    // {
    //     value += d_vertex.vertices[i].p.dot(path.warped_X[i]);
    // }
    // std::cout << "<-----------evalBoundary end---------->" << std::endl;
    return value;
}

void __evalBoundaryWAS(const Scene &scene, const LightPathWAS &path, const LightPathWAS &d_vertex, Spectrum &value)
{
    value = evalBoundaryWAS(scene, path, d_vertex);
}

void d_evalBoundaryWAS(const Scene &scene,
                       const LightPathWAS &path, LightPathWAS &d_path, // only use Warp and divWarp
                       const LightPathWAS &d_vertex,                   // here d_vertex is dL/dx (or dL/dp), and is used as a constant
                       Spectrum d_value)
{
    [[maybe_unused]] Spectrum value;
    __enzyme_autodiff((void *)__evalBoundaryWAS,
                      enzyme_const, &scene,
                      enzyme_dup, &path, &d_path,
                      enzyme_const, d_vertex,
                      enzyme_dup, &value, &d_value);
    return;
}

void velocityWAS(const Vector &xS_0, const Vector &xS_1, const Vector &xS_2, const Float &uS, const Float &vS,
                 const Vector &xB_0, const Vector &xB_1, const Vector &xB_2, const Float &uB, const Float &vB,
                 const Vector &xD_0, const Vector &xD_1, const Vector &xD_2,
                 Vector &x)
{
    const Vector &xB = (1.0 - uB - vB) * xB_0 +
                       uB * xB_1 + vB * xB_2;
    const Vector &xS = (1.0 - uS - vS) * xS_0 +
                       uS * xS_1 + vS * xS_2;
    Ray ray(xS, (xB - xS).normalized());

    Vector uvt = rayIntersectTriangle(xD_0, xD_1, xD_2, ray);
    Float u = uvt(0), v = uvt(1);
    x = (1.0 - u - v) * detach(xD_0) +
        u * detach(xD_1) +
        v * detach(xD_2);
}

void rayIntersectEdgeExtWAS(const Scene &scene, const Intersection &origin, const Intersection &edge_ext, const Intersection &aux, Vector &x)
{
    /* the desired dxdt will be stored in dxdt.der, since it has the correct size */
    // std::cout << "<-------------convUniDir------------>" << std::endl;
    const Shape *shapeB = scene.shape_list[edge_ext.shape_id];
    const Vector3i &indB = shapeB->getIndices(edge_ext.triangle_id);
    const Vector &xB_0 = shapeB->getVertex(indB[0]);
    const Vector &xB_1 = shapeB->getVertex(indB[1]);
    const Vector &xB_2 = shapeB->getVertex(indB[2]);
    const Float uB = edge_ext.barycentric[0],
                vB = edge_ext.barycentric[1];

    const Shape *shapeS = scene.shape_list[origin.shape_id];
    const auto &indS = shapeS->getIndices(origin.triangle_id);
    const Vector &xS_0 = shapeS->getVertex(indS[0]);
    const Vector &xS_1 = shapeS->getVertex(indS[1]);
    const Vector &xS_2 = shapeS->getVertex(indS[2]);
    const Float uS = origin.barycentric[0],
                vS = origin.barycentric[1];

    const Shape *shapeD = scene.shape_list[aux.shape_id];
    const auto &indD = shapeD->getIndices(aux.triangle_id);
    const Vector &xD_0 = shapeD->getVertex(indD[0]);
    const Vector &xD_1 = shapeD->getVertex(indD[1]);
    const Vector &xD_2 = shapeD->getVertex(indD[2]);

    velocityWAS(xS_0, xS_1, xS_2,
                uS, vS,
                xB_0, xB_1, xB_2,
                uB, vB,
                xD_0, xD_1, xD_2,
                x);
}

void d_rayIntersectEdgeExtWAS(const Scene &scene, Scene &d_scene,
                              const Intersection &origin, const Intersection &edge_ext, const Intersection &aux, Vector &d_x)
{
    [[maybe_unused]] Vector x;
#if defined(ENZYME) && defined(PATH)
    __enzyme_autodiff((void *)rayIntersectEdgeExtWAS,
                      enzyme_dup, &scene, &d_scene,
                      enzyme_const, &origin,
                      enzyme_const, &edge_ext,
                      enzyme_const, &aux,
                      enzyme_dup, &x, &d_x);
#endif
}

void velocityMatrix(const Scene &scene, const Intersection &endv, const Eigen::Matrix<double, 2, 3> &RHSM, const Eigen::Matrix<double, 3, 2> &dpduv, Vector &d_x)
{

    const Shape *shape3 = scene.shape_list[endv.shape_id];
    const auto &ind3 = shape3->getIndices(endv.triangle_id);
    const Vector &x3_0 = shape3->getVertex(ind3[0]);
    const Vector &x3_1 = shape3->getVertex(ind3[1]);
    const Vector &x3_2 = shape3->getVertex(ind3[2]);

    Vector nextp3 = (1. - endv.barycentric.x() - endv.barycentric.y()) * x3_0 +
                    endv.barycentric.x() * x3_1 +
                    endv.barycentric.y() * x3_2;

    Vector2 duv1dtheta = RHSM * nextp3;
    d_x = dpduv * duv1dtheta;
}

void d_velocityMatrix(const Scene &scene, Scene &d_scene, const Intersection &endv, const Eigen::Matrix<double, 2, 3> &RHSM, const Eigen::Matrix<double, 3, 2> &dpduv, Vector &d_x)
{
    [[maybe_unused]] Vector x;
    __enzyme_autodiff((void *)velocityMatrix,
                      enzyme_dup, &scene, &d_scene,
                      enzyme_const, &endv,
                      enzyme_const, &RHSM,
                      enzyme_const, &dpduv,
                      enzyme_dup, &x, &d_x);
}

void d_getWASPathWAS(const Scene &scene, Scene &d_scene, LightPathWAS &path, LightPathWAS &d_path, int begin_id, int end_id)
{
    if (path.vs.size() <= 1 || path.vertices[path.vs[1]].type == EVInvalid)
        return;
    for (int i = 0; i < begin_id; i++) // i==0: Camera, i==1: CameraVertex
    {
        Intersection &preV = path.vertices[path.vs.at(i)];
        Intersection &curV = path.vertices[path.vs.at(i + 1)];
        if (i > 0)
        {
            Intersection &camV = path.vertices[path.vs.at(i - 1)];
            for (int j = 0; j < path.vertex_cache[path.vs.at(i + 1)].size(); j++)
            { // for every aux_point
                WASCache &cache = path.vertex_cache[path.vs.at(i + 1)][j];
                WASCache &d_cache = d_path.vertex_cache[path.vs.at(i + 1)][j];
                if (!cache.VALID)
                    continue;

                d_rayIntersectEdgeExtWAS(scene, d_scene, preV, cache.aux_half, cache.aux, d_cache.aux.p);
            }
        }
        // emitter
        if (curV.l_nee_id >= 0)
        {
            for (int j = 0; j < path.vertex_cache[curV.l_nee_id].size(); j++)
            {
                WASCache &cache = path.vertex_cache[curV.l_nee_id][j];
                WASCache &d_cache = d_path.vertex_cache[curV.l_nee_id][j];
                if (!cache.VALID)
                    continue;

                d_rayIntersectEdgeExtWAS(scene, d_scene, curV, cache.aux_half, cache.aux, d_cache.aux.p);
            }
        }

        // bsdf
        if (curV.l_bsdf_id >= 0)
        {
            for (int j = 0; j < path.vertex_cache[curV.l_bsdf_id].size(); j++)
            {
                WASCache &cache = path.vertex_cache[curV.l_bsdf_id][j];
                WASCache &d_cache = d_path.vertex_cache[curV.l_bsdf_id][j];
                if (!cache.VALID)
                    continue;
                d_rayIntersectEdgeExtWAS(scene, d_scene, curV, cache.aux_half, cache.aux, d_cache.aux.p);
            }
        }
    }

    if (begin_id > 0)
    {
        int next_id;
        if (begin_id == path.vs.size() - 1)
        {
            next_id = path.vertices[path.vs.at(begin_id)].l_bsdf_id;
        }
        else
        {
            next_id = path.vs.at(begin_id + 1);
        }

        std::vector<Intersection> inters(end_id - begin_id + 3);
        inters[0] = path.vertices[path.vs.at(begin_id - 1)];

        for (int j = 0; j < path.vertex_cache[next_id].size(); j++)
        {
            WASCache &cache = path.vertex_cache[next_id][j];
            WASCache &d_cache = d_path.vertex_cache[next_id][j];
            if (!cache.VALID)
                continue;

            inters[1] = cache.aux_half;
            int inters_size = 2;
            bool is_occluded = false;

            int begin_vis_id = begin_id, end_vis_id = end_id;

            for (int k = begin_id; k <= end_id; k++)
            {
                int next_id_tmp;
                if (k == path.vs.size() - 1)
                {
                    next_id_tmp = path.vertices[path.vs.at(k)].l_bsdf_id;
                }
                else
                {
                    next_id_tmp = path.vs.at(k + 1);
                }

                WASCache &cache_tmp = path.vertex_cache[next_id_tmp][j];

                if (cache_tmp.has_occluder)
                {
                    inters[k - begin_id + 2] = cache_tmp.aux;
                    inters_size++;
                    is_occluded = true;
                    break;
                }
                else
                {
                    inters[k - begin_id + 2] = cache_tmp.aux_manifold;
                    inters_size++;
                }
            }

            if (is_occluded)
            {
                int row_num = inters_size - 2;
                Eigen::MatrixXd LHS(2 * row_num, 2 * row_num);
                Eigen::MatrixXd RHS(2 * row_num, 3);
                LHS.setZero();
                RHS.setZero();

                for (int k = 1; k < inters_size - 1; k++)
                {
                    Intersection &firstV = inters[k - 1];
                    Intersection &secondV = inters[k];
                    Intersection &thirdV = inters[k + 1];

                    Intersection &pathV = path.vertices[path.vs.at(begin_id + k - 1)];

                    Vector p0 = firstV.p;
                    Vector p1 = secondV.p;
                    Vector p2 = thirdV.p;

                    Vector global_wo = (p2 - p1).normalized();
                    Vector global_wi = (p0 - p1).normalized();

                    Vector hf = secondV.toWorld(pathV.hf);
                    Float base_eta = secondV.getBSDF()->getEta();

                    for (int n = k - 1; n <= k + 1; n++)
                    {
                        if (n == 0)
                            continue;

                        Eigen::Matrix<double, 2, 3> dCdpM = dCdp(p0, p1, p2, hf, secondV.shFrame.n, base_eta, n - k + 1);

                        Intersection it_tmp = firstV;
                        if (n == k)
                        {
                            it_tmp = secondV;
                        }
                        if (n == k + 1)
                        {
                            it_tmp = thirdV;
                        }

                        const Shape *shape1 = scene.shape_list[it_tmp.shape_id];
                        const auto &ind1 = shape1->getIndices(it_tmp.triangle_id);
                        const Vector &x1_0 = shape1->getVertex(ind1[0]);
                        const Vector &x1_1 = shape1->getVertex(ind1[1]);
                        const Vector &x1_2 = shape1->getVertex(ind1[2]);

                        Eigen::Matrix<double, 3, 2> T1;
                        T1.col(0) = -x1_0 + x1_1;
                        T1.col(1) = -x1_0 + x1_2;

                        if (n <= inters_size - 2)
                        {
                            LHS.block<2, 2>(2 * (k - 1), 2 * (n - 1)) = dCdpM * T1;
                        }
                        if (n == inters_size - 1)
                        {
                            RHS.block<2, 3>(2 * (k - begin_id), 0) = -dCdpM;
                        }
                    }
                }
                Eigen::MatrixXd resultM(2 * row_num, 3);
                resultM = LHS.inverse() * RHS;

                Eigen::Matrix<double, 2, 3> RHS_final = resultM.block<2, 3>(0, 0);

                const Intersection &aux = inters[1];

                const Shape *shapeD = scene.shape_list[aux.shape_id];
                const auto &indD = shapeD->getIndices(aux.triangle_id);
                const Vector &xD_0 = shapeD->getVertex(indD[0]);
                const Vector &xD_1 = shapeD->getVertex(indD[1]);
                const Vector &xD_2 = shapeD->getVertex(indD[2]);

                Eigen::Matrix<double, 3, 2> dpduv;
                dpduv.col(0) = -xD_0 + xD_1;
                dpduv.col(1) = -xD_0 + xD_2;

                Intersection &lastV = inters[inters_size - 1];

                d_velocityMatrix(scene, d_scene, lastV, RHS_final, dpduv, d_cache.aux.p);
            }
        }
    }

    for (int i = std::max(end_id, 0); i < path.vs.size() - 1; i++) // i==0: Camera, i==1: CameraVertex
    {
        Intersection &preV = path.vertices[path.vs.at(i)];
        Intersection &curV = path.vertices[path.vs.at(i + 1)];
        if (i > std::max(end_id, 0))
        {
            Intersection &camV = path.vertices[path.vs.at(i - 1)];
            for (int j = 0; j < path.vertex_cache[path.vs.at(i + 1)].size(); j++)
            { // for every aux_point
                WASCache &cache = path.vertex_cache[path.vs.at(i + 1)][j];
                WASCache &d_cache = d_path.vertex_cache[path.vs.at(i + 1)][j];
                if (!cache.VALID)
                    continue;

                d_rayIntersectEdgeExtWAS(scene, d_scene, preV, cache.aux_half, cache.aux, d_cache.aux.p);
            }
        }
        // emitter
        if (curV.l_nee_id >= 0)
        {
            for (int j = 0; j < path.vertex_cache[curV.l_nee_id].size(); j++)
            {
                WASCache &cache = path.vertex_cache[curV.l_nee_id][j];
                WASCache &d_cache = d_path.vertex_cache[curV.l_nee_id][j];
                if (!cache.VALID)
                    continue;

                d_rayIntersectEdgeExtWAS(scene, d_scene, curV, cache.aux_half, cache.aux, d_cache.aux.p);
            }
        }

        // bsdf
        if (curV.l_bsdf_id >= 0)
        {
            for (int j = 0; j < path.vertex_cache[curV.l_bsdf_id].size(); j++)
            {
                WASCache &cache = path.vertex_cache[curV.l_bsdf_id][j];
                WASCache &d_cache = d_path.vertex_cache[curV.l_bsdf_id][j];
                if (!cache.VALID)
                    continue;
                d_rayIntersectEdgeExtWAS(scene, d_scene, curV, cache.aux_half, cache.aux, d_cache.aux.p);
            }
        }
    }
}

void evalPathSpecular1(const Scene &scene, LightPathWAS &path, const int &begin_id, const int &end_id, const Vector &p, Float &final_value, const int &eval_id)
{
    auto &vertices = path.vertices;
    const auto &vtxIds = path.vs;

    if (path.vs.size() <= 1 || path.vertices[path.vs[1]].type == EVInvalid)
        return;

    Intersection &camv = vertices[0];
    const Camera &camera = scene.camera;

    Spectrum final_value_spe = Spectrum::Ones();
    Spectrum final_result = Spectrum::Zero();

    Float cam_value;

    if (begin_id == 1)
    {
        Intersection &spev = vertices[vtxIds[begin_id]];
        cam_value = camera.evalFilter(path.pixel_idx[0], path.pixel_idx[1],
                                      p, spev.geoFrame.n);
        final_value_spe *= cam_value;
    }
    else
    {
        Intersection &spev = vertices[vtxIds[1]];
        cam_value = camera.evalFilter(path.pixel_idx[0], path.pixel_idx[1],
                                      spev.p, spev.geoFrame.n);
        final_value_spe *= cam_value;

        for (int i = 1; i < begin_id; i++)
        {
            Intersection &curV = vertices[vtxIds[i]];
            const Shape *ptr_shape = scene.shape_list[curV.shape_id];
            const BSDF *ptr_bsdf = scene.bsdf_list[ptr_shape->bsdf_id];
            Intersection &nextV = vertices[vtxIds[i + 1]];

            if (i == begin_id - 1)
            {
                final_value_spe *= ptr_bsdf->eval(curV, curV.toLocal((p - curV.p).normalized()));
                final_value_spe *= geometric(curV.p, p, nextV.geoFrame.n);
            }
            else
            {
                final_value_spe *= ptr_bsdf->eval(curV, curV.toLocal((nextV.p - curV.p).normalized()));
                final_value_spe *= geometric(curV.p, nextV.p, nextV.geoFrame.n);
            }
            final_value_spe *= curV.J / curV.pdf;
        }
    }

    Vector curp = p;
    Vector prep = vertices[vtxIds[begin_id - 1]].p;

    for (int i = begin_id; i <= end_id; i++)
    {
        Intersection &curv = path.vertices[path.vs[i]];
        int next_id = i;
        if (i == end_id)
        {
            if (i == path.vs.size() - 1)
                next_id = path.vertices[path.vs[i]].l_bsdf_id;
            else
                next_id = path.vs[i + 1];
        }
        else
        {
            next_id = path.vs[i + 1];
        }
        Intersection &nextv = path.vertices[next_id];

        const Shape *ptr_shape1 = scene.shape_list[curv.shape_id];
        const BSDF *ptr_bsdf1 = scene.bsdf_list[ptr_shape1->bsdf_id];

        Vector global_wi = (prep - curp).normalized();
        Vector local_h = curv.hf;
        Vector local_wi = curv.toLocal(global_wi);

        Vector local_wo_tmp = curv.toLocal(nextv.p - curv.p).normalized();
        bool is_reflect = Frame::cosTheta(curv.wi) * Frame::cosTheta(local_wo_tmp) > 0;

        Float dwh_dwo = 0;
        Float dwh_dwo_detach = 0;

        Vector local_wo(0, 0, 0);
        if (is_reflect)
        {
            local_wo = reflect(local_wi, local_h);

            dwh_dwo = 1.0f / (4.0f * local_wo.dot(local_h));
            dwh_dwo_detach = 1.0f / (4.0f * local_wo_tmp.dot(local_h));
        }
        else
        {
            Float base_eta = ptr_bsdf1->getEta();
            local_wo = refract(local_wi, local_h, base_eta);

            Float eta = Frame::cosTheta(curv.wi) > 0 ? base_eta : 1.0 / base_eta;

            /* Jacobian of the half-direction mapping */
            Float sqrtDenom = local_wi.dot(local_h) + eta * local_wo.dot(local_h);
            dwh_dwo = (eta * eta * local_wo.dot(local_h)) / (sqrtDenom * sqrtDenom);

            Float sqrtDenom_detach = curv.wi.dot(local_h) + eta * local_wo_tmp.dot(local_h);
            dwh_dwo_detach = (eta * eta * local_wo_tmp.dot(local_h)) / (sqrtDenom_detach * sqrtDenom_detach);
        }

        Vector wo = curv.toWorld(local_wo);

        Ray ray(curp, wo);

        const Shape *shape2 = scene.shape_list[nextv.shape_id];
        const Vector3i &ind = shape2->indices[nextv.triangle_id];
        const Vector &ver0 = shape2->getVertex(ind[0]),
                     &ver1 = shape2->getVertex(ind[1]),
                     &ver2 = shape2->getVertex(ind[2]);

        Vector ver0_detach = detach(ver0);
        Vector ver1_detach = detach(ver1);
        Vector ver2_detach = detach(ver2);

        Vector uvt = rayIntersectTriangle(ver0_detach, ver1_detach, ver2_detach, ray);

        Vector nextp = (1. - uvt(0) - uvt(1)) * ver0_detach +
                       uvt(0) * ver1_detach +
                       uvt(1) * ver2_detach;

        curv.wi = local_wi;

        Spectrum brdf_value1 = ptr_bsdf1->eval(curv, local_wo, ERadiance);

        Spectrum final_value_color = Spectrum::Ones();

        if (is_reflect)
        {
            final_value_color *= ptr_bsdf1->getSpecularReflectance();
        }
        else
        {
            final_value_color *= ptr_bsdf1->getSpecularTransmittance();
        }

        if (ptr_bsdf1->isPureConductor())
        {
            Spectrum m_eta = ptr_bsdf1->getConductorEta();
            Spectrum m_k = ptr_bsdf1->getConductorK();

            Float cosThetaI = local_wi.dot(local_h);

            Float cosThetaI2 = cosThetaI * cosThetaI, sinThetaI2 = 1.0f - cosThetaI2,
                  sinThetaI4 = sinThetaI2 * sinThetaI2;

            Spectrum eta2 = m_eta.square(), k2 = m_k.square();

            Spectrum temp1 = eta2 - k2 - Spectrum(sinThetaI2),
                     a2pb2 = (temp1.square() + k2.cwiseProduct(eta2) * 4.0f).sqrt(),
                     a = ((a2pb2 + temp1) * 0.5f).sqrt();

            Spectrum term1 = a2pb2 + Spectrum(cosThetaI2), term2 = a * (2.0f * cosThetaI);

            Spectrum Rs2 = (term1 - term2) / (term1 + term2);

            Spectrum term3 = a2pb2 * cosThetaI2 + Spectrum(sinThetaI4),
                     term4 = term2 * sinThetaI2;

            Spectrum Rp2 = Rs2 * (term3 - term4) / (term3 + term4);

            Spectrum F = 0.5f * (Rp2 + Rs2);

            brdf_value1 = F * dwh_dwo;

            brdf_value1 *= final_value_color;
        }
        else if (ptr_bsdf1->isPureDielectric())
        {
            Float cosThetaT;

            Float F = fresnelDielectricExt(local_wi.dot(local_h), cosThetaT, ptr_bsdf1->getEta());

            if (is_reflect)
            {
                brdf_value1 = Spectrum(1, 1, 1) * F * std::abs(dwh_dwo);
            }
            else
            {
                brdf_value1 = Spectrum(1, 1, 1) * (1.0 - F) * std::abs(dwh_dwo);
            }

            brdf_value1 *= final_value_color;
        }

        Float Gdetach = geometric(curv.p, nextv.p, nextv.geoFrame.n);

        brdf_value1 *= Gdetach * curv.J / dwh_dwo / curv.pdf * dwh_dwo_detach;

        final_value_spe *= brdf_value1;

        prep = curp;
        curp = nextp;
    }

    for (int i = end_id + 1; i < vtxIds.size(); i++)
    {
        Intersection &curv = vertices[vtxIds[i]];

        const Shape *shape2 = scene.shape_list[curv.shape_id];
        const BSDF *ptr_bsdf2 = scene.bsdf_list[shape2->bsdf_id];
        curv.wi = curv.toLocal((prep - curp).normalized());

        for (int nee_id : {curv.l_nee_id, curv.l_bsdf_id})
        {
            if (nee_id == -1)
                continue;

            Intersection &nextv = vertices[nee_id];

            Spectrum brdf_value2 = ptr_bsdf2->eval(curv, curv.toLocal((nextv.p - curp).normalized()));

            brdf_value2 *= geometric(curp, nextv.p, nextv.geoFrame.n);

            brdf_value2 *= curv.J / curv.pdf;

            const Shape *ptr_emitter = scene.shape_list[nextv.shape_id];
            const Emitter *emitter = scene.emitter_list[ptr_emitter->light_id];

            Spectrum light_value = emitter->eval(nextv, (curp - nextv.p).normalized()) * nextv.J / nextv.pdf;

            final_result += brdf_value2 * light_value * final_value_spe;
        }

        if (i != path.vs.size() - 1)
        {
            Intersection &nextv = vertices[vtxIds[i + 1]];

            Spectrum brdf_value2 = ptr_bsdf2->eval(curv, curv.toLocal((nextv.p - curp).normalized()));

            brdf_value2 *= geometric(curp, nextv.p, nextv.geoFrame.n);

            brdf_value2 *= curv.J / curv.pdf;

            final_value_spe *= brdf_value2;

            prep = curp;
            curp = nextv.p;
        }
    }

    if (vertices[vtxIds[vtxIds.size() - 1]].getBSDF()->isConductor() || vertices[vtxIds[vtxIds.size() - 1]].getBSDF()->isDielectric() || vertices[vtxIds[vtxIds.size() - 1]].getBSDF()->isPureConductor() || vertices[vtxIds[vtxIds.size() - 1]].getBSDF()->isPureDielectric())
    {
        Intersection &lightv = vertices[vertices[vtxIds[vtxIds.size() - 1]].l_bsdf_id];

        const Shape *ptr_emitter = scene.shape_list[lightv.shape_id];
        const Emitter *emitter = scene.emitter_list[ptr_emitter->light_id];

        Spectrum light_value = emitter->eval(lightv, (prep - curp).normalized()) * lightv.J / lightv.pdf;

        final_value_spe *= light_value;

        final_result += final_value_spe;
    }

    final_value = final_result[eval_id];
}

void d_evalPathSpecular1(const Scene &scene, Scene &d_scene,
                         const LightPathWAS &path, LightPathWAS &d_path, const int &begin_id, const int &end_id, const Vector &p, Vector &dpr, Vector &dpg, Vector &dpb, Spectrum &final_value)
{
    Float d_value = 1.0;
    int eval_r = 0, eval_g = 1, eval_b = 2;
    Float final_value_r = 0.f;
    Float final_value_g = 0.f;
    Float final_value_b = 0.f;
#if defined(ENZYME) && defined(PATH)
    __enzyme_autodiff((void *)evalPathSpecular1,
                      enzyme_dup, &scene, &d_scene,
                      enzyme_dup, &path, &d_path,
                      enzyme_const, &begin_id,
                      enzyme_const, &end_id,
                      enzyme_dup, &p, &dpr,
                      enzyme_dup, &final_value_r, &d_value,
                      enzyme_const, &eval_r);

    __enzyme_autodiff((void *)evalPathSpecular1,
                      enzyme_dup, &scene, &d_scene,
                      enzyme_dup, &path, &d_path,
                      enzyme_const, &begin_id,
                      enzyme_const, &end_id,
                      enzyme_dup, &p, &dpg,
                      enzyme_dup, &final_value_g, &d_value,
                      enzyme_const, &eval_g);

    __enzyme_autodiff((void *)evalPathSpecular1,
                      enzyme_dup, &scene, &d_scene,
                      enzyme_dup, &path, &d_path,
                      enzyme_const, &begin_id,
                      enzyme_const, &end_id,
                      enzyme_dup, &p, &dpb,
                      enzyme_dup, &final_value_b, &d_value,
                      enzyme_const, &eval_b);

#endif
    final_value = Spectrum(final_value_r, final_value_g, final_value_b);
}

void d_evalSpecular(const Scene &scene, Scene &d_scene,
                    LightPathWASAD &pathAD,
                    Spectrum d_value, Spectrum fwdvalue, RndSampler *sampler)
{

    // This basic version of the code does not support the case where both the occluder and the occluded object have velocities. Simply copy the computation of the manifold boundary velocity over to d_cache.aux_manifold.p.
    
    auto &path = pathAD.val;
    auto &d_path = pathAD.der;
    d_path.resize(pathAD.val.vertices.size());
    d_path.setZero();

    LightPathWAS d_vertex = path;
    d_vertex.setZero();
    if (!getPath(scene, path))
        return;

    auto &vertices = path.vertices;
    const auto &vtxIds = path.vs;

    if (vtxIds.size() < 2)
        return;

    int begin_id = -1, end_id = -1;
    for (int i = 1; i < vtxIds.size(); i++)
    {
        if (vertices[vtxIds[i]].getBSDF()->isConductor() || vertices[vtxIds[i]].getBSDF()->isPureConductor() || vertices[vtxIds[i]].getBSDF()->isDielectric() || vertices[vtxIds[i]].getBSDF()->isPureDielectric())
        {
            if (begin_id == -1)
            {
                begin_id = i;
            }

            end_id = i;
        }
    }

    if (begin_id == -1)
    {
        evalVertexWAS(scene, path, sampler);
        Spectrum L = evalPath(scene, path);
        Spectrum dL = Spectrum(1.0);
        if (!L.allFinite())
            return;

        d_evalPath(scene, d_scene, path, d_vertex, dL);           // gets dL/dF(x)
        d_evalVertexWAS(scene, d_scene, path, d_vertex, sampler); // dL/dF(x) * dF(x)/dx

        sampleWarpWAS(scene, path, sampler, -1, -1); // sample warp field

        evalWarpWAS(scene, path, -1, -1);

        L = evalBoundaryWAS(scene, path, d_vertex);
        if (!L.allFinite())
            return;

        d_path.resize(path);
        d_path.setZero();

        Spectrum _dv = d_value;
        d_evalBoundaryWAS(scene, path, d_path, d_vertex, d_value);

        d_evalWarpWAS(scene, path, d_path, -1, -1);
        d_getWASPathWAS(scene, d_scene, path, d_path, -1, -1);
    }
    else
    {
        getPathfwd(scene, path);

        Vector Frdp(0, 0, 0);
        Vector Fgdp(0, 0, 0);
        Vector Fbdp(0, 0, 0);

        Spectrum final_value;

        d_evalPathSpecular1(scene, d_scene, path, d_path, begin_id, end_id, vertices[vtxIds[begin_id]].p, Frdp, Fgdp, Fbdp, final_value);

        sampleWarpWAS(scene, path, sampler, begin_id, end_id); // sample warp field

        evalWarpWAS(scene, path, begin_id, end_id);

        d_path.resize(path);
        d_path.setZero();

        d_evalBoundaryWASSpe(scene, path, d_path, final_value, Frdp, Fgdp, Fbdp, d_value);

        d_evalWarpWAS(scene, path, d_path, begin_id, end_id);
        d_getWASPathWAS(scene, d_scene, path, d_path, begin_id, end_id);
    }

    d_path.setZero();
    path.setZero();
}

NAMESPACE_END(algorithm1_pathspewas)