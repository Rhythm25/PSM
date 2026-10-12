#include "algorithm1.h"
#include <bsdf/microfacet.h>
#include <render/scene.h>

NAMESPACE_BEGIN(algorithm1_pathspeop)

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

            Eigen::Matrix3d result = dhdwo * (dwodp1 + dwidp1);

            return result;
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
    Eigen::Matrix<double, 2, 3> dxzdh = Eigen::Matrix<double, 2, 3>::Zero();
    dxzdh(0, 0) = 1.0;

    dxzdh(1, 1) = 1.0;

    Eigen::Matrix3d dhdpM = dhfdp(p0, p1, p2, hf, gn, m_eta, id);

    Eigen::Matrix<double, 2, 3> result = dxzdh * dhdpM;

    if (result.row(0).norm() < 1e-4 || result.row(1).norm() < 1e-4)
    {
        dxzdh(1, 1) = 0.0;
        dxzdh(1, 2) = 1.0;
        result = dxzdh * dhdpM;
    }

    return result;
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

void d_getPoint(const Scene &scene, Scene &d_scene, const Intersection &v, Intersection &d_v)
{
#if defined(ENZYME) && defined(PATH)
    __enzyme_autodiff((void *)getPoint,
                      enzyme_dup, &scene, &d_scene,
                      enzyme_dup, &v, &d_v);
#endif
}

void d_getPath(const Scene &scene, Scene &d_scene, LightPathWAS &path, LightPathWAS &d_path)
{
    for (int i = 0; i < path.vertices.size(); i++)
        if (path.vertices[i].type & EVSurface || path.vertices[i].type & EVVolume)
            d_getPoint(scene, d_scene, path.vertices[i], d_path.vertices[i]);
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

void __getPointSpeInt(const Scene &scene, Intersection &spev, Intersection &nextv)
{
    const Shape *shape = scene.shape_list[nextv.shape_id];
    const Vector3i &ind = shape->indices[nextv.triangle_id];
    const Vector &v0 = shape->getVertex(ind[0]),
                 &v1 = shape->getVertex(ind[1]),
                 &v2 = shape->getVertex(ind[2]);

    Vector local_h = spev.hf;

    Vector local_wo_tmp = spev.toLocal(nextv.p - spev.p).normalized();
    bool is_reflect = Frame::cosTheta(spev.wi) * Frame::cosTheta(local_wo_tmp) > 0;

    Float J = 1.0;
    Vector local_wo(0, 0, 0);

    Float base_eta = detach(spev.getBSDF()->getEta());

    if (is_reflect)
    {
        local_wo = reflect(spev.wi, local_h);
        J = (4.0f * local_wo.dot(local_h));
    }
    else
    {
        local_wo = refract(spev.wi, local_h, base_eta);

        Float eta = Frame::cosTheta(spev.wi) > 0 ? base_eta : 1.0 / base_eta;

        /* Jacobian of the half-direction mapping */
        Float sqrtDenom = spev.wi.dot(local_h) + eta * local_wo.dot(local_h);
        J = (sqrtDenom * sqrtDenom) / (eta * eta * local_wo.dot(local_h));
    }

    Vector global_wo = spev.toWorld(local_wo);

    Ray ray(spev.p, global_wo);

    Vector uvt = rayIntersectTriangle(v0, v1, v2, ray);
    Vector uvt_detach = detach(uvt);
    Vector ptmp = (1. - uvt(0) - uvt(1)) * v0 +
                  (uvt(0)) * v1 +
                  (uvt(1)) * v2;

    nextv.p = ptmp;
    Vector geo_n = shape->getFaceNormal(nextv.triangle_id);
    Vector sh_n = shape->getShadingNormal(nextv.triangle_id, Vector2(uvt_detach.x(), uvt_detach.y()));

    nextv.geoFrame = Frame(geo_n);
    nextv.shFrame = Frame(sh_n);

    nextv.uv = shape->getUV(nextv.triangle_id, Vector2(uvt_detach.x(), uvt_detach.y()));

    Float G = geometric(spev.p, nextv.p, nextv.geoFrame.n);
    nextv.J = J * detach(G) / detach(J) / G;
}

void d_getPointSpeInt(const Scene &scene, Scene &d_scene, const Intersection &spev, Intersection &d_spev, const Intersection &nextv, Intersection &d_nextv)
{
    __enzyme_autodiff((void *)__getPointSpeInt,
                      enzyme_dup, &scene, &d_scene,
                      enzyme_dup, &spev, &d_spev,
                      enzyme_dup, &nextv, &d_nextv);
}

void d_getPathSpeInt(const Scene &scene, Scene &d_scene, LightPathWAS &path, LightPathWAS &d_path, int begin_id, int end_id)
{
    auto &vertices = path.vertices;
    const auto &vtxIds = path.vs;

    for (int i = 1; i <= begin_id; i++)
    {
        d_getPoint(scene, d_scene, path.vertices[vtxIds[i]], d_path.vertices[vtxIds[i]]);
    }

    for (int i = begin_id; i < end_id; i++)
    {
        d_getPointSpeInt(scene, d_scene, path.vertices[vtxIds[i]], d_path.vertices[vtxIds[i]], path.vertices[vtxIds[i + 1]], d_path.vertices[vtxIds[i + 1]]);
    }

    if (end_id == vtxIds.size() - 1)
    {
        Intersection &lastV = vertices[vtxIds[end_id]];
        d_getPointSpeInt(scene, d_scene, path.vertices[vtxIds[end_id]], d_path.vertices[vtxIds[end_id]], path.vertices[lastV.l_bsdf_id], d_path.vertices[lastV.l_bsdf_id]);
    }
    else
    {
        d_getPointSpeInt(scene, d_scene, path.vertices[vtxIds[end_id]], d_path.vertices[vtxIds[end_id]], path.vertices[vtxIds[end_id + 1]], d_path.vertices[vtxIds[end_id + 1]]);

        Intersection &lastV = vertices[vtxIds[end_id + 1]];
        d_getPoint(scene, d_scene, path.vertices[lastV.l_nee_id], d_path.vertices[lastV.l_nee_id]);
    }
}

Spectrum evalFirstVertexContrib(
    const Scene &scene, const Array2i &pixel_idx,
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
void __evalFirstVertexContrib(
    const Scene &scene, const Array2i &pixel_idx,
    const Intersection &curV, const Intersection &nextV, Spectrum &value)
{
    value = evalFirstVertexContrib(scene, pixel_idx, curV, nextV);
}

Spectrum evalVertexContrib(
    const Scene &scene,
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

void __evalVertexContrib(
    const Scene &scene,
    const Intersection &preV, Intersection &curV, const Intersection &nextV, Spectrum &value)
{
    value = evalVertexContrib(scene, preV, curV, nextV);
}

Spectrum evalLastVertexContrib(const Scene &scene,
                               const Intersection &curV, const Intersection &neeV)
{
    const Shape *ptr_emitter = scene.shape_list[neeV.shape_id];
    const Emitter *emitter = scene.emitter_list[ptr_emitter->light_id];
    return emitter->eval(neeV, (curV.p - neeV.p).normalized()) *
           neeV.J / neeV.pdf;
}
void __evalLastVertexContrib(const Scene &scene,
                             const Intersection &curV, const Intersection &neeV, Spectrum &value)
{
    value = evalLastVertexContrib(scene, curV, neeV);
}

void d_evalFirstVertexContrib(const Scene &scene, Scene &d_scene,
                              const Array2i &pixel_idx,
                              const Intersection &curV, Intersection &d_curV,
                              const Intersection &nextV, Intersection &d_nextV,
                              Spectrum d_value)
{
    [[maybe_unused]] Spectrum value;
#if defined(ENZYME) && defined(PATH)
    __enzyme_autodiff((void *)__evalFirstVertexContrib,
                      enzyme_dup, &scene, &d_scene,
                      enzyme_const, &pixel_idx,
                      enzyme_dup, &curV, &d_curV,
                      enzyme_dup, &nextV, &d_nextV,
                      enzyme_dup, &value, &d_value);
#endif
}
void d_evalVertexContrib(const Scene &scene, Scene &d_scene,

                         const Intersection &preV, Intersection &d_preV,
                         const Intersection &curV, Intersection &d_curV,
                         const Intersection &nextV, Intersection &d_nextV,
                         Spectrum d_value)
{
    [[maybe_unused]] Spectrum value;
#if defined(ENZYME) && defined(PATH)
    __enzyme_autodiff((void *)__evalVertexContrib,
                      enzyme_dup, &scene, &d_scene,
                      enzyme_dup, &preV, &d_preV,
                      enzyme_dup, &curV, &d_curV,
                      enzyme_dup, &nextV, &d_nextV,
                      enzyme_dup, &value, &d_value);
#endif
}
void d_evalLastVertexContrib(const Scene &scene, Scene &d_scene,
                             const Intersection &curV, Intersection &d_curV,
                             const Intersection &neeV, Intersection &d_neeV,
                             Spectrum d_value)
{
    [[maybe_unused]] Spectrum value;
#if defined(ENZYME) && defined(PATH)
    __enzyme_autodiff((void *)__evalLastVertexContrib,
                      enzyme_dup, &scene, &d_scene,
                      enzyme_dup, &curV, &d_curV,
                      enzyme_dup, &neeV, &d_neeV,
                      enzyme_dup, &value, &d_value);
#endif
}

void evalVertex(const Scene &scene, LightPathWAS &path)
{
    const Array2i &pixel_idx = path.pixel_idx;
    auto &vertices = path.vertices;
    const auto &vtxIds = path.vs;

    Intersection &camV = vertices[0];
    if (path.vs.size() <= 1 || vertices[vtxIds[1]].type == EVInvalid)
        return;
    Intersection &firstV = vertices[vtxIds[1]];
    camV.value = evalFirstVertexContrib(scene, pixel_idx, camV, firstV);
    if (firstV.type == EVEmitter)
    {
        camV.nee_bsdf = evalLastVertexContrib(scene, camV, firstV);
    }
    for (int i = 1; i < vtxIds.size(); i++)
    {
        Intersection &preV = vertices[vtxIds[i - 1]];
        Intersection &curV = vertices[vtxIds[i]];
        if (i < vtxIds.size() - 1)
        {
            Intersection &nextV = vertices[vtxIds[i + 1]];
            curV.value = evalVertexContrib(scene, preV, curV, nextV);
        }
        // handle nee: emitter sampling and bsdf sampling
        for (int nee_id : {curV.l_nee_id, curV.l_bsdf_id})
        {
            if (nee_id == -1)
                continue;
            // compute bsdf/phase * (sig_s) * transmittance * G * J / pdf
            Intersection &neeV = vertices[nee_id];
            Spectrum value = evalVertexContrib(scene, preV, curV, neeV);
            if (nee_id == curV.l_nee_id)
                curV.nee_bsdf = value;
            if (nee_id == curV.l_bsdf_id)
                curV.bsdf_bsdf = value;

            // compute Le
            neeV.value = evalLastVertexContrib(scene, curV, neeV);
        }
    }
}

void d_evalVertex(const Scene &scene, Scene &d_scene,
                  LightPathWAS &path, LightPathWAS &d_path)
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
    d_evalFirstVertexContrib(
        scene, d_scene, pixel_idx,
        camV, d_camV, firstV, d_firstV,
        d_camV.value);

    if (firstV.type == EVEmitter)
    {
        d_evalLastVertexContrib(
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
            d_evalVertexContrib(
                scene, d_scene,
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
                d_evalVertexContrib(
                    scene, d_scene,
                    preV, d_preV, curV, d_curV, neeV, d_neeV,
                    d_curV.nee_bsdf);
            if (nee_id == curV.l_bsdf_id)
                d_evalVertexContrib(
                    scene, d_scene,
                    preV, d_preV, curV, d_curV, neeV, d_neeV,
                    d_curV.bsdf_bsdf);
            // compute Le
            d_evalLastVertexContrib(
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

void evalPathAllFullSSLInt(const Scene &scene, LightPathWAS &path, Spectrum &final_value)
{
    const Array2i &pixel_idx = path.pixel_idx;
    auto &vertices = path.vertices;
    const auto &vtxIds = path.vs;

    final_value = Spectrum::Zero();

    if (path.vs.size() < 2 || path.vertices[path.vs[1]].type == EVInvalid)
        return;

    Spectrum throughput = Spectrum::Ones();

    Intersection &camV = vertices[0];

    Intersection &firstV = vertices[vtxIds[1]];

    camV.value = scene.camera.evalFilter(pixel_idx[0], pixel_idx[1],
                                         firstV.p, firstV.geoFrame.n);

    Intersection &lastV = vertices[vtxIds[vtxIds.size() - 1]];

    for (int i = 1; i < vtxIds.size(); i++)
    {
        Intersection &curV = vertices[vtxIds[i]];

        int next_id = i;
        if (i == vtxIds.size() - 1)
        {
            if (curV.getBSDF()->isPureDielectric() || curV.getBSDF()->isConductor() || curV.getBSDF()->isDielectric() || curV.getBSDF()->isPureConductor())
                next_id = curV.l_bsdf_id;
            else
                next_id = curV.l_nee_id;
        }
        else
        {
            next_id = path.vs[i + 1];
        }

        Intersection &nextV = vertices[next_id];

        Intersection &preV = vertices[vtxIds[i - 1]];
        curV.wi = curV.toLocal((preV.p - curV.p).normalized());

        const Shape *ptr_shape1 = scene.shape_list[curV.shape_id];
        const BSDF *ptr_bsdf1 = scene.bsdf_list[ptr_shape1->bsdf_id];
        Spectrum brdf_value1 = Spectrum::Ones();

        Spectrum final_value_color = Spectrum::Ones();

        if (ptr_bsdf1->isPureDielectric())
        {
            Vector local_wo = curV.toLocal((nextV.p - curV.p).normalized());

            Float m_eta = ptr_bsdf1->getEta();

            Float cosThetaT;
            Float F = fresnelDielectricExt(curV.wi.dot(curV.hf), cosThetaT, m_eta);

            Float dwh_dwo;

            bool reflect = Frame::cosTheta(curV.wi) * Frame::cosTheta(local_wo) > 0;

            if (reflect)
            {
                final_value_color *= ptr_bsdf1->getSpecularReflectance();
            }
            else
            {
                final_value_color *= ptr_bsdf1->getSpecularTransmittance();
            }

            if (reflect)
            {
                dwh_dwo = 1.0f / (4.0f * local_wo.dot(curV.hf));
                brdf_value1 *= F;
            }
            else
            {
                Float eta = cosThetaT < 0 ? m_eta : 1.0 / m_eta;

                Float sqrtDenom = curV.wi.dot(curV.hf) + eta * local_wo.dot(curV.hf);
                dwh_dwo = (eta * eta * local_wo.dot(curV.hf)) / (sqrtDenom * sqrtDenom);

                brdf_value1 *= (1.0 - F);
            }

            brdf_value1 *= std::abs(dwh_dwo);
            brdf_value1 *= final_value_color;
        }
        else if (!ptr_bsdf1->isPureConductor())
        {
            brdf_value1 *= ptr_bsdf1->eval(curV, curV.toLocal((nextV.p - curV.p).normalized()));
        }
        else
        {
            final_value_color *= ptr_bsdf1->getSpecularReflectance();

            Vector local_wo = curV.toLocal((nextV.p - curV.p).normalized());

            Float dwh_dwo = 0;

            Spectrum m_eta = ptr_bsdf1->getConductorEta();
            Spectrum m_k = ptr_bsdf1->getConductorK();

            Vector local_wi = curV.wi;
            Vector local_h = curV.hf;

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

            dwh_dwo = 1.0f / (4.0f * local_wo.dot(local_h));

            brdf_value1 *= std::abs(dwh_dwo) * F;
            brdf_value1 *= final_value_color;
        }

        brdf_value1 *= geometric(curV.p, nextV.p, nextV.geoFrame.n);

        brdf_value1 *= curV.J / curV.pdf;

        throughput *= brdf_value1;
    }

    int next_id = 0;
    if (lastV.getBSDF()->isPureDielectric() || lastV.getBSDF()->isConductor() || lastV.getBSDF()->isDielectric() || lastV.getBSDF()->isPureConductor())
        next_id = lastV.l_bsdf_id;
    else
        next_id = lastV.l_nee_id;

    Intersection &lightV = vertices[next_id];
    const Shape *ptr_emitter = scene.shape_list[lightV.shape_id];
    const Emitter *emitter = scene.emitter_list[ptr_emitter->light_id];

    Spectrum light_value = emitter->eval(lightV, (lastV.p - lightV.p).normalized()) * lightV.J / lightV.pdf;

    final_value += camV.value * throughput * light_value;
}

void d_evalPathAllFullSSLInt(const Scene &scene, Scene &d_scene,
                             const LightPathWAS &path, LightPathWAS &d_path,
                             Spectrum &value, Spectrum d_value)
{
#if defined(ENZYME) && defined(PATH)
    __enzyme_autodiff((void *)evalPathAllFullSSLInt,
                      enzyme_dup, &scene, &d_scene,
                      enzyme_dup, &path, &d_path,
                      enzyme_dup, &value, &d_value);
#endif
}

void distanceweightGeneral(const Scene &scene, LightPathWAS &path, int begin_id, int end_id, const Vector &p, Float &w)
{
    Vector prep = path.vertices[path.vs[begin_id - 1]].p;
    Vector curp = p;

    const Array2i &pixel_idx = path.pixel_idx;
    Vector2 pixel_idx_f = Vector2(pixel_idx.x(), pixel_idx.y());

    w = 1;

    Float B = 0;

    for (int i = begin_id; i <= end_id; i++)
    {
        Intersection &curv = path.vertices[path.vs[i]];
        Vector local_h = curv.hf;

        Vector e_v0N = curv.boundary_edge1;
        Vector e_v1N = curv.boundary_edge2;

        Vector edgeDirC = (e_v1N - e_v0N).normalized();
        Vector ptDirC = curp - e_v0N;
        if (i == 1 && scene.camera.rfilter->isDiscontinuous())
        {
            Vector2 dis_min_p(e_v0N[0], e_v0N[1]);
            Vector2 dis_min_d(e_v1N[0], e_v1N[1]);

            Vector cam_d = (curp - scene.camera.cpos).normalized();
            Vector2 cam_p = scene.camera.getPixelUV(cam_d) - pixel_idx_f;
            Vector2 cam_edge = cam_p - dis_min_p;

            Vector2 cam_min_p = dis_min_p + cam_edge.dot(dis_min_d) * dis_min_d + pixel_idx_f;
            Ray ray_min_cam = scene.camera.samplePrimaryRay(cam_min_p.x(), cam_min_p.y());

            Vector global_h = curv.shFrame.n;
            Float ttmp = (curp - ray_min_cam.org).dot(global_h) / ray_min_cam.dir.dot(global_h);
            Vector cam_inter_p = ray_min_cam.org + ttmp * ray_min_cam.dir;
            Float cam_dis = (cam_inter_p - curp).norm();
            curv.boundary_B = cam_dis;
        }
        else if (i == begin_id)
        {
            curv.boundary_B = (ptDirC - edgeDirC.dot(ptDirC) * edgeDirC).norm() * 10;
        }
        else
            curv.boundary_B = (ptDirC - edgeDirC.dot(ptDirC) * edgeDirC).norm() * 10;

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

        Vector local_wi = curv.toLocal((prep - curp)).normalized();

        Vector local_wo_tmp = curv.toLocal(nextv.p - curp).normalized();
        bool is_reflect = Frame::cosTheta(curv.wi) * Frame::cosTheta(local_wo_tmp) > 0;

        Vector local_wo(0, 0, 0);

        if (is_reflect)
        {
            local_wo = reflect(local_wi, local_h);
        }
        else
        {
            local_wo = refract(local_wi, local_h, curv.getBSDF()->getEta());
        }

        Vector wo = curv.toWorld(local_wo);

        Ray ray(curp, wo);

        const Shape *shapeN = scene.shape_list[nextv.shape_id];
        const Vector3i &indN = shapeN->indices[nextv.triangle_id];
        const Vector &v0N = shapeN->getVertex(indN[0]),
                     &v1N = shapeN->getVertex(indN[1]),
                     &v2N = shapeN->getVertex(indN[2]);

        auto uvt = rayIntersectTriangle(v0N, v1N, v2N, ray);

        Vector nextp = (1.0f - uvt(0) - uvt(1)) * v0N + uvt(0) * v1N + uvt(1) * v2N;

        if (i == end_id)
        {
            if (shapeN->is_open)
            {
                Vector edgeDir = (nextv.boundary_edge2 - nextv.boundary_edge1).normalized();
                Vector ptDir = nextp - nextv.boundary_edge1;

                Float dist;
                Float disttmp = edgeDir.dot(ptDir);
                if (disttmp < 0)
                {
                    dist = ptDir.norm();
                }
                else if (disttmp > ((nextv.boundary_edge2 - nextv.boundary_edge1).norm()))
                {
                    dist = (nextp - nextv.boundary_edge2).norm();
                }
                else
                {
                    dist = (ptDir - edgeDir.dot(ptDir) * edgeDir).norm();
                }

                B = dist;
            }
            else if (shapeN->m_use_face_normals)
            {
                Vector edge_dir = (nextv.boundary_edge2 - nextv.boundary_edge1).normalized();
                Vector edge = nextp - nextv.boundary_edge1;
                B = (edge - edge.dot(edge_dir) * edge_dir).norm();
            }
            else
            {
                // There may be some better boundary test functions, such as the distance over which the ray passes through the interior of the object.

                const Vector &n0 = shapeN->getVertexNormal(indN[0]),
                             &n1 = shapeN->getVertexNormal(indN[1]),
                             &n2 = shapeN->getVertexNormal(indN[2]);
                Vector shading_normal = ((1.0f - uvt(0) - uvt(1)) * n0 + uvt(0) * n1 + uvt(1) * n2).normalized();

                B = std::abs(shading_normal.dot(wo)) * 0.01f;
            }
        }

        prep = curp;
        curp = nextp;
    }

    Float k = 6;

    for (int i = begin_id; i <= end_id; i++)
    {
        Intersection &curv = path.vertices[path.vs[i]];
        Float B1 = curv.boundary_B;
        w *= pow(B1, k) / (pow(B1, k) + pow(B, k));
    }
    // w = exp(-10000 * B);
}

void d_distanceweightGeneral(const Scene &scene, LightPathWAS &path, int begin_id, int end_id, const Vector &p, Float &w, Vector &dw)
{
    Float _dw = 1.0;
    __enzyme_autodiff((void *)distanceweightGeneral,
                      enzyme_const, &scene,
                      enzyme_const, &path,
                      enzyme_const, begin_id,
                      enzyme_const, end_id,
                      enzyme_dup, &p, &dw,
                      enzyme_dup, &w, &_dw);
}

void getweight(const Scene &scene,
               LightPathWAS &path, int begin_id, int end_id)
{
    const Array2i &pixel_idx = path.pixel_idx;
    auto &vertices = path.vertices;
    const auto &vtxIds = path.vs;

    if (path.vs.size() <= 1 || path.vertices[path.vs[1]].type == EVInvalid)
        return;

    WASCache was_cache;

    was_cache.VALID = true;
    was_cache.force_zero = false;

    Intersection &firstV = vertices[vtxIds[begin_id]];
    Intersection &lastV = vertices[vtxIds[end_id]];

    for (int i = begin_id; i <= end_id + 1; i++)
    {
        int cur_id = i;
        if (i == end_id + 1)
        {
            if (i == path.vs.size())
                cur_id = path.vertices[path.vs[i - 1]].l_bsdf_id;
            else
                cur_id = path.vs[i];
        }
        else
        {
            cur_id = path.vs[i];
        }
        Intersection &curV = path.vertices[cur_id];

        const Shape *ptr_spe = scene.shape_list[curV.shape_id];

        if (cur_id == 1 && scene.camera.rfilter->isDiscontinuous())
        {
            // Note that the interpolated velocity field is not unique. Therefore, for a continuous filter, interpolation by using the boundary distance of the footprint is also OK, but the parameters used to balance different distances may need to be chosen carefully.

            Vector2 pixel_idx_f = Vector2(pixel_idx.x(), pixel_idx.y());
            Vector2 cam_p = scene.camera.getPixelUV((firstV.p - scene.camera.cpos).normalized()) - pixel_idx_f;

            Vector2 cam_min_p, dir_min_p;

            Vector2 dir_min_ps[4] = {Vector2(1, 0), Vector2(0, 1), Vector2(-1, 0), Vector2(0, -1)};
            Vector2 cam_min_ps[4] = {Vector2(0, 0), Vector2(1, 0), Vector2(1, 1), Vector2(0, 1)};

            Float min_dis = 1e5;

            int current_min_idx = -1;

            for (int i = 0; i < 4; i++)
            {
                Vector2 cam_edge = cam_p - cam_min_ps[i];
                Float pixel_distances = (cam_edge - cam_edge.dot(dir_min_ps[i]) * dir_min_ps[i]).norm();
                if (pixel_distances < min_dis)
                {
                    min_dis = pixel_distances;
                    cam_min_p = cam_min_ps[i];
                    dir_min_p = dir_min_ps[i];
                    current_min_idx = i;
                }
            }

            curV.boundary_edge1 = Vector(cam_min_p.x(), cam_min_p.y(), 0);
            curV.boundary_edge2 = Vector(dir_min_p.x(), dir_min_p.y(), 0);
        }
        else if (ptr_spe->is_open)
        {
            Float min_dis_spe = 1e10;
            Vector e_v0N_spe, e_v1N_spe;

            for (int m = 0; m < ptr_spe->boundaryEdge.size(); m++)
            {
                // i is face_id
                for (int n = 0; n < ptr_spe->boundaryEdge[m].size(); n++)
                {
                    Vector3i ind = ptr_spe->getIndices(m);
                    int nonB = 0;

                    for (int k = 0; k < 3; k++)
                    {
                        if (ind[k] == ptr_spe->boundaryEdge[m][n])
                            nonB = k;
                    }

                    Vector edgeDir = (ptr_spe->vertices[ind[(nonB + 1) % 3]] - ptr_spe->vertices[ind[(nonB + 2) % 3]]).normalized();
                    Vector ptDir = curV.p - ptr_spe->vertices[ind[(nonB + 2) % 3]];

                    Float ttmp = edgeDir.dot(ptDir);
                    Float min_dis_tmp;
                    if (ttmp < 0)
                    {
                        min_dis_tmp = ptDir.norm();
                    }
                    else if (ttmp > (ptr_spe->vertices[ind[(nonB + 1) % 3]] - ptr_spe->vertices[ind[(nonB + 2) % 3]]).norm())
                    {
                        min_dis_tmp = (curV.p - ptr_spe->vertices[ind[(nonB + 1) % 3]]).norm();
                    }
                    else
                    {
                        min_dis_tmp = (ptDir - edgeDir.dot(ptDir) * edgeDir).norm();
                    }

                    if (min_dis_tmp < min_dis_spe)
                    {
                        min_dis_spe = min_dis_tmp;

                        e_v0N_spe = ptr_spe->vertices[ind[(nonB + 1) % 3]];
                        e_v1N_spe = ptr_spe->vertices[ind[(nonB + 2) % 3]];
                    }
                }
            }

            curV.boundary_edge1 = e_v0N_spe;
            curV.boundary_edge2 = e_v1N_spe;
        }
        else if (ptr_spe->m_use_face_normals)
        {
            const Vector3i &ind2 = ptr_spe->indices[curV.triangle_id];
            const Vector &ver0 = ptr_spe->getVertex(ind2[0]),
                         &ver1 = ptr_spe->getVertex(ind2[1]),
                         &ver2 = ptr_spe->getVertex(ind2[2]);

            Vector ps[3] = {ver0, ver1, ver2};
            Vector dirs[3] = {(ver1 - ver0).normalized(), (ver2 - ver1).normalized(), (ver0 - ver2).normalized()};

            Float min_dis = 10000;
            int min_id = 0;
            for (int i = 0; i < 3; i++)
            {
                Vector edge = curV.p - ps[i];
                Float dis_tmp = (edge - edge.dot(dirs[i]) * dirs[i]).norm();
                if (dis_tmp < min_dis)
                {
                    min_dis = dis_tmp;
                    min_id = i;
                }
            }
            curV.boundary_edge1 = ps[min_id];
            curV.boundary_edge2 = ps[(min_id + 1) % 3];
        }
    }

    int last_id = end_id;

    if (end_id == vtxIds.size() - 1)
    {
        last_id = lastV.l_bsdf_id;
    }
    else
    {
        last_id = vtxIds[end_id + 1];
    }

    Intersection &bsdfV = vertices[last_id];
    d_distanceweightGeneral(scene, path, begin_id, end_id, firstV.p, was_cache.w, was_cache.dw);

    was_cache.aux_half = firstV;

    if (begin_id == end_id && begin_id == vtxIds.size() - 1)
    {
        was_cache.aux = bsdfV;
    }
    else
    {
        was_cache.aux = vertices[vtxIds[begin_id + 1]];
    }

    path.vertex_cache[1][0] = was_cache;

    WASCache was_cache1;

    was_cache1.VALID = false;

    path.vertex_cache[1][1] = was_cache1;
}

void evalPathSpecularGeometry(const Scene &scene, LightPathWAS &path, const int &begin_id, const int &end_id, const Vector &p, const int &ele_id, Float &element)
{
    auto &vertices = path.vertices;
    const auto &vtxIds = path.vs;

    if (path.vs.size() <= 1 || path.vertices[path.vs[1]].type == EVInvalid)
        return;

    Intersection &camv = vertices[0];
    const Camera &camera = scene.camera;

    Intersection &firstV = vertices[begin_id];

    int row_num = end_id - begin_id + 1;
    Eigen::Matrix2d LHS;
    Eigen::Matrix<double, 2, 3> RHS;
    LHS.setZero();
    RHS.setZero();

    Vector curp = p;
    Vector prep = vertices[vtxIds[begin_id - 1]].p;

    Vector2 final_uv;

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

        Vector local_wo(0, 0, 0);
        if (is_reflect)
        {
            local_wo = reflect(local_wi, local_h);
        }
        else
        {
            Float base_eta = ptr_bsdf1->getEta();
            local_wo = refract(local_wi, local_h, base_eta);
        }

        Vector global_wo = curv.toWorld(local_wo);

        Ray ray(curp, global_wo);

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

        if (i == end_id)
            final_uv = Vector2(uvt(0), uvt(1));
        curv.wi = local_wi;

        Eigen::Matrix<double, 2, 3> dxzdh = Eigen::Matrix<double, 2, 3>::Zero();
        dxzdh(0, 0) = 1.0;
        dxzdh(1, 1) = 1.0;

        Vector wi = (prep - curp);
        Float wil = wi.norm();
        wi /= wil;

        Vector wo = (nextp - curp);
        Float wol = wo.norm();
        wo /= wol;

        Vector hf = curv.toWorld(local_h);
        Vector gn = curv.shFrame.n;

        Vector p0 = prep, p1 = curp, p2 = nextp;

        Vector h = wi + wo;
        Float hl = h.norm();

        Eigen::Matrix3d dhdwo = 1.0 / (hl * hl * hl) * (hl * hl * Eigen::Matrix3d::Identity() - h * h.transpose());

        Eigen::Matrix3d dwodp1 = -1.0 / (wol * wol * wol) * (wol * wol * Eigen::Matrix3d::Identity() - (p2 - p1) * (p2 - p1).transpose());
        Eigen::Matrix3d dwidp1 = -1.0 / (wil * wil * wil) * (wil * wil * Eigen::Matrix3d::Identity() - (p0 - p1) * (p0 - p1).transpose());

        Eigen::Matrix3d dCdp1 = dhdwo * (dwodp1 + dwidp1);

        Eigen::Matrix3d dwodp2 = 1.0 / (wol * wol * wol) * (wol * wol * Eigen::Matrix3d::Identity() - (p2 - p1) * (p2 - p1).transpose());

        Eigen::Matrix3d dCdp2 = dhdwo * dwodp2;

        const Shape *shape1 = scene.shape_list[curv.shape_id];
        const auto &ind1 = shape1->getIndices(curv.triangle_id);
        const Vector &x1_0 = shape1->getVertex(ind1[0]);
        const Vector &x1_1 = shape1->getVertex(ind1[1]);
        const Vector &x1_2 = shape1->getVertex(ind1[2]);

        Eigen::Matrix<double, 3, 2> T1;
        T1.col(0) = -x1_0 + x1_1;
        T1.col(1) = -x1_0 + x1_2;

        if ((dxzdh * dCdp1).row(0).norm() < 1e-4 || (dxzdh * dCdp1).row(1).norm() < 1e-4)
        {
            dxzdh(1, 1) = 0.0;
            dxzdh(1, 2) = 1.0;
        }

        Eigen::Matrix<double, 2, 2> tmp = dxzdh * dCdp1 * T1;

        LHS = tmp;

        RHS = -dxzdh * dCdp2;

        prep = curp;
        curp = nextp;
    }

    Eigen::Matrix<double, 2, 3> resultM = LHS.inverse() * RHS;
    const Intersection &aux = vertices[vtxIds[begin_id]];

    const Shape *shapeD = scene.shape_list[aux.shape_id];
    const auto &indD = shapeD->getIndices(aux.triangle_id);
    const Vector &xD_0 = shapeD->getVertex(indD[0]);
    const Vector &xD_1 = shapeD->getVertex(indD[1]);
    const Vector &xD_2 = shapeD->getVertex(indD[2]);

    Eigen::Matrix<double, 3, 2> dpduv;
    dpduv.col(0) = -xD_0 + xD_1;
    dpduv.col(1) = -xD_0 + xD_2;

    Eigen::Matrix<double, 3, 3> M = dpduv * resultM;

    Eigen::Matrix<double, 18, 1> vec18;

    vec18(0, 0) = final_uv.x() * M(0, 0);
    vec18(1, 0) = final_uv.x() * M(1, 0);
    vec18(2, 0) = final_uv.x() * M(2, 0);
    vec18(3, 0) = final_uv.x() * M(0, 1);
    vec18(4, 0) = final_uv.x() * M(1, 1);
    vec18(5, 0) = final_uv.x() * M(2, 1);
    vec18(6, 0) = final_uv.x() * M(0, 2);
    vec18(7, 0) = final_uv.x() * M(1, 2);
    vec18(8, 0) = final_uv.x() * M(2, 2);

    vec18(0 + 9, 0) = final_uv.y() * M(0, 0);
    vec18(1 + 9, 0) = final_uv.y() * M(1, 0);
    vec18(2 + 9, 0) = final_uv.y() * M(2, 0);
    vec18(3 + 9, 0) = final_uv.y() * M(0, 1);
    vec18(4 + 9, 0) = final_uv.y() * M(1, 1);
    vec18(5 + 9, 0) = final_uv.y() * M(2, 1);
    vec18(6 + 9, 0) = final_uv.y() * M(0, 2);
    vec18(7 + 9, 0) = final_uv.y() * M(1, 2);
    vec18(8 + 9, 0) = final_uv.y() * M(2, 2);

    element = vec18(ele_id, 0);
}

void evalPathSpecularGeometry1(const Scene &scene, LightPathWAS &path, const int &begin_id, const int &end_id, const Vector &p, const int &ele_id, Float &element)
{
    auto &vertices = path.vertices;
    const auto &vtxIds = path.vs;

    if (path.vs.size() <= 1 || path.vertices[path.vs[1]].type == EVInvalid)
        return;

    Intersection &camv = vertices[0];
    const Camera &camera = scene.camera;

    Intersection &firstV = vertices[begin_id];

    int row_num = end_id - begin_id + 1;

    Eigen::Matrix<double, 2, 3> dC1dp1, dC1dp2, dC2dp0, dC2dp1, dC2dp2;
    Eigen::Matrix<double, 2, 3> RHS2;

    Vector curp = p;
    Vector prep = vertices[vtxIds[begin_id - 1]].p;

    Vector2 final_uv;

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

        Vector local_wo(0, 0, 0);
        if (is_reflect)
        {
            local_wo = reflect(local_wi, local_h);
        }
        else
        {
            Float base_eta = ptr_bsdf1->getEta();
            local_wo = refract(local_wi, local_h, base_eta);
        }

        Vector global_wo = curv.toWorld(local_wo);

        Ray ray(curp, global_wo);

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

        if (i == end_id)
            final_uv = Vector2(uvt(0), uvt(1));
        curv.wi = local_wi;

        Eigen::Matrix<double, 2, 3> dxzdh = Eigen::Matrix<double, 2, 3>::Zero();

        dxzdh(0, 0) = 1.0;
        dxzdh(1, 1) = 1.0;

        Vector wi = (prep - curp);
        Float wil = wi.norm();
        wi /= wil;

        Vector wo = (nextp - curp);
        Float wol = wo.norm();
        wo /= wol;

        Vector hf = curv.toWorld(local_h);
        Vector gn = curv.shFrame.n;

        Vector p0 = prep, p1 = curp, p2 = nextp;

        Eigen::Matrix3d dCdp0, dCdp1, dCdp2;

        if (is_reflect)
        {
            Vector h = wi + wo;
            Float hl = h.norm();

            Eigen::Matrix3d dhdwo = 1.0 / (hl * hl * hl) * (hl * hl * Eigen::Matrix3d::Identity() - h * h.transpose());

            Eigen::Matrix3d dwidp0 = 1.0 / (wil * wil * wil) * (wil * wil * Eigen::Matrix3d::Identity() - (p0 - p1) * (p0 - p1).transpose());

            dCdp0 = dhdwo * dwidp0;

            Eigen::Matrix3d dwodp1 = -1.0 / (wol * wol * wol) * (wol * wol * Eigen::Matrix3d::Identity() - (p2 - p1) * (p2 - p1).transpose());
            Eigen::Matrix3d dwidp1 = -1.0 / (wil * wil * wil) * (wil * wil * Eigen::Matrix3d::Identity() - (p0 - p1) * (p0 - p1).transpose());

            dCdp1 = dhdwo * (dwodp1 + dwidp1);

            Eigen::Matrix3d dwodp2 = 1.0 / (wol * wol * wol) * (wol * wol * Eigen::Matrix3d::Identity() - (p2 - p1) * (p2 - p1).transpose());

            dCdp2 = dhdwo * dwodp2;
        }
        else
        {
            Float eta = ptr_bsdf1->getEta();
            if (wi.dot(gn) > 0)
                eta = ptr_bsdf1->getEta();
            else
                eta = 1.0f / ptr_bsdf1->getEta();

            Vector h = wi + wo * eta;
            Float hl = h.norm();

            Eigen::Matrix3d dhdwi = 1.0 / (hl * hl * hl) * (hl * hl * Eigen::Matrix3d::Identity() - h * h.transpose());
            Eigen::Matrix3d dhdwo = eta / (hl * hl * hl) * (hl * hl * Eigen::Matrix3d::Identity() - h * h.transpose());

            Eigen::Matrix3d dwidp0 = 1.0 / (wil * wil * wil) * (wil * wil * Eigen::Matrix3d::Identity() - (p0 - p1) * (p0 - p1).transpose());

            dCdp0 = dhdwi * dwidp0;

            Eigen::Matrix3d dwodp1 = -1.0 / (wol * wol * wol) * (wol * wol * Eigen::Matrix3d::Identity() - (p2 - p1) * (p2 - p1).transpose());
            Eigen::Matrix3d dwidp1 = -1.0 / (wil * wil * wil) * (wil * wil * Eigen::Matrix3d::Identity() - (p0 - p1) * (p0 - p1).transpose());

            dCdp1 = dhdwo * dwodp1 + dhdwi * dwidp1;

            Eigen::Matrix3d dwodp2 = 1.0 / (wol * wol * wol) * (wol * wol * Eigen::Matrix3d::Identity() - (p2 - p1) * (p2 - p1).transpose());

            dCdp2 = dhdwo * dwodp2;
        }

        if (i == begin_id)
        {
            dC1dp1 = dxzdh * dCdp1;
            dC1dp2 = dxzdh * dCdp2;
        }

        if (i == end_id)
        {
            dC2dp0 = dxzdh * dCdp0;
            dC2dp1 = dxzdh * dCdp1;
            dC2dp2 = dxzdh * dCdp2;

            RHS2 = -dC2dp2;
        }

        prep = curp;
        curp = nextp;
    }

    const Intersection &inter1 = vertices[vtxIds[begin_id]];

    const Shape *shapeD = scene.shape_list[inter1.shape_id];
    const auto &indD = shapeD->getIndices(inter1.triangle_id);
    const Vector &xD_0 = shapeD->getVertex(indD[0]);
    const Vector &xD_1 = shapeD->getVertex(indD[1]);
    const Vector &xD_2 = shapeD->getVertex(indD[2]);

    Eigen::Matrix<double, 3, 2> T1;
    T1.col(0) = -xD_0 + xD_1;
    T1.col(1) = -xD_0 + xD_2;

    const Intersection &inter2 = vertices[vtxIds[end_id]];

    const Shape *shapeD2 = scene.shape_list[inter2.shape_id];
    const auto &indD2 = shapeD2->getIndices(inter2.triangle_id);
    const Vector &xD2_0 = shapeD2->getVertex(indD2[0]);
    const Vector &xD2_1 = shapeD2->getVertex(indD2[1]);
    const Vector &xD2_2 = shapeD2->getVertex(indD2[2]);

    Eigen::Matrix<double, 3, 2> T2;
    T2.col(0) = -xD2_0 + xD2_1;
    T2.col(1) = -xD2_0 + xD2_2;

    Eigen::Matrix2d dC1dp2T2inv = (dC1dp2 * T2).inverse();
    Eigen::Matrix2d LHSuv1M = dC2dp1 * T1 - dC2dp2 * T2 * dC1dp2T2inv * dC1dp1 * T1;

    Eigen::Matrix<double, 3, 3> M = T1 * LHSuv1M.inverse() * RHS2;

    Eigen::Matrix<double, 18, 1> vec18;

    vec18(0, 0) = final_uv.x() * M(0, 0);
    vec18(1, 0) = final_uv.x() * M(1, 0);
    vec18(2, 0) = final_uv.x() * M(2, 0);
    vec18(3, 0) = final_uv.x() * M(0, 1);
    vec18(4, 0) = final_uv.x() * M(1, 1);
    vec18(5, 0) = final_uv.x() * M(2, 1);
    vec18(6, 0) = final_uv.x() * M(0, 2);
    vec18(7, 0) = final_uv.x() * M(1, 2);
    vec18(8, 0) = final_uv.x() * M(2, 2);

    vec18(0 + 9, 0) = final_uv.y() * M(0, 0);
    vec18(1 + 9, 0) = final_uv.y() * M(1, 0);
    vec18(2 + 9, 0) = final_uv.y() * M(2, 0);
    vec18(3 + 9, 0) = final_uv.y() * M(0, 1);
    vec18(4 + 9, 0) = final_uv.y() * M(1, 1);
    vec18(5 + 9, 0) = final_uv.y() * M(2, 1);
    vec18(6 + 9, 0) = final_uv.y() * M(0, 2);
    vec18(7 + 9, 0) = final_uv.y() * M(1, 2);
    vec18(8 + 9, 0) = final_uv.y() * M(2, 2);

    element = vec18(ele_id, 0);
}

void getMatrixDerivatives(const Scene &scene, LightPathWAS &path, const int &begin_id, const int &end_id, const Vector &p, Eigen::Matrix<double, 3, 6> &M)
{
    M.setZero();

    if (end_id - begin_id == 0)
    {
        for (int i = 0; i < 18; i++)
        {
            Vector d_x;
            [[maybe_unused]] Float value;
            Float d_value = 1.f;
            __enzyme_autodiff((void *)evalPathSpecularGeometry,
                              enzyme_const, &scene,
                              enzyme_const, &path,
                              enzyme_const, &begin_id,
                              enzyme_const, &end_id,
                              enzyme_dup, &p, &d_x,
                              enzyme_const, &i,
                              enzyme_dup, &value, &d_value);
            M(i / 6, i % 6) = d_x[i / 6];
        }
    }
    else if (end_id - begin_id == 1)
    {
        for (int i = 0; i < 18; i++)
        {
            Vector d_x;
            [[maybe_unused]] Float value;
            Float d_value = 1.f;
            __enzyme_autodiff((void *)evalPathSpecularGeometry1,
                              enzyme_const, &scene,
                              enzyme_const, &path,
                              enzyme_const, &begin_id,
                              enzyme_const, &end_id,
                              enzyme_dup, &p, &d_x,
                              enzyme_const, &i,
                              enzyme_dup, &value, &d_value);
            M(i / 6, i % 6) = d_x[i / 6];
        }
    }

    // For longer paths, due to Enzyme's limitations in automatic differentiation regarding branches and the degrees of freedom in matrix dimensions, the code must be handled individually on a case-by-case basis. In addition, the divergence of the velocity has only a minor impact on the result. Therefore, ignoring the effect of the divergence is acceptable, and this version retains only a portion of the basic code.
}

void velocityDivergence(const Scene &scene, const Intersection &endv, const Eigen::Matrix<double, 3, 6> &M, Float &div)
{
    const Shape *shape3 = scene.shape_list[endv.shape_id];
    const auto &ind3 = shape3->getIndices(endv.triangle_id);
    const Vector &x3_0 = shape3->getVertex(ind3[0]);
    const Vector &x3_1 = shape3->getVertex(ind3[1]);
    const Vector &x3_2 = shape3->getVertex(ind3[2]);

    Eigen::Matrix<double, 3, 2> T1;
    T1.col(0) = -x3_0 + x3_1;
    T1.col(1) = -x3_0 + x3_2;

    Eigen::Matrix<double, 6, 1> T1v;
    T1v(0, 0) = T1(0, 0);
    T1v(1, 0) = T1(1, 0);
    T1v(2, 0) = T1(2, 0);
    T1v(3, 0) = T1(0, 1);
    T1v(4, 0) = T1(1, 1);
    T1v(5, 0) = T1(2, 1);

    Eigen::Matrix<double, 3, 1> resultv = M * T1v;
    div = resultv(0, 0) + resultv(1, 0) + resultv(2, 0);
}

void d_velocityDivergence(const Scene &scene, Scene &d_scene, const Intersection &endv, const Eigen::Matrix<double, 3, 6> &M, Float &d_div)
{
    [[maybe_unused]] Float x;
    __enzyme_autodiff((void *)velocityDivergence,
                      enzyme_dup, &scene, &d_scene,
                      enzyme_const, &endv,
                      enzyme_const, &M,
                      enzyme_dup, &x, &d_div);
}

void d_getVelocityDivergence(const Scene &scene, Scene &d_scene, LightPathWAS &path, LightPathWAS &d_path, int begin_id, int end_id)
{
    if (path.vs.size() <= 1 || path.vertices[path.vs[1]].type == EVInvalid)
        return;

    auto &vertices = path.vertices;
    const auto &vtxIds = path.vs;

    int last_id = end_id;

    if (end_id == path.vs.size() - 1)
        last_id = path.vertices[path.vs[end_id]].l_bsdf_id;
    else
        last_id = vtxIds[end_id + 1];

    Intersection &lastV = vertices[last_id];
    Intersection &firstV = vertices[path.vs[begin_id]];

    Eigen::Matrix<double, 3, 6> M;
    getMatrixDerivatives(scene, path, begin_id, end_id, firstV.p, M);

    WASCache &cache = path.vertex_cache[begin_id][0];
    WASCache &d_cache = d_path.vertex_cache[begin_id][0];
    if (!cache.VALID)
        return;

    d_velocityDivergence(scene, d_scene, lastV, M, d_cache.div);
}

void evalPathSpecular(const Scene &scene, LightPathWAS &path, const int &begin_id, const int &end_id, const Vector &p, Float &final_value, const int &eval_id)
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

void d_evalPathSpecular(const Scene &scene, Scene &d_scene,
                        const LightPathWAS &path, LightPathWAS &d_path, const int &begin_id, const int &end_id, const Vector &p, Vector &dpr, Vector &dpg, Vector &dpb, Spectrum &final_value)
{
    Float d_value = 1.0;
    int eval_r = 0, eval_g = 1, eval_b = 2;
    Float final_value_r = 0.f;
    Float final_value_g = 0.f;
    Float final_value_b = 0.f;
#if defined(ENZYME) && defined(PATH)
    __enzyme_autodiff((void *)evalPathSpecular,
                      enzyme_dup, &scene, &d_scene,
                      enzyme_dup, &path, &d_path,
                      enzyme_const, &begin_id,
                      enzyme_const, &end_id,
                      enzyme_dup, &p, &dpr,
                      enzyme_dup, &final_value_r, &d_value,
                      enzyme_const, &eval_r);

    __enzyme_autodiff((void *)evalPathSpecular,
                      enzyme_dup, &scene, &d_scene,
                      enzyme_dup, &path, &d_path,
                      enzyme_const, &begin_id,
                      enzyme_const, &end_id,
                      enzyme_dup, &p, &dpg,
                      enzyme_dup, &final_value_g, &d_value,
                      enzyme_const, &eval_g);

    __enzyme_autodiff((void *)evalPathSpecular,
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

void evalBoundaryDiffuse(const Scene &scene, const LightPathWAS &path, const Spectrum &F, const Vector &Frdp, const Vector &Fgdp, const Vector &Fbdp, Spectrum &value)
{
    value = Spectrum::Zero();

    if (path.vs.size() <= 1 || path.vertices[path.vs[1]].type == EVInvalid)
        return;

    value += F * path.vertex_cache[1][0].dw.dot(path.vertex_cache[1][0].aux.p);

    value += path.vertex_cache[1][0].w * Spectrum(Frdp.dot(path.vertex_cache[1][0].aux.p), Fgdp.dot(path.vertex_cache[1][0].aux.p), Fbdp.dot(path.vertex_cache[1][0].aux.p));

    value += F * path.vertex_cache[1][0].w * path.vertex_cache[1][0].div;
}

void d_evalBoundaryDiffuse(const Scene &scene, const LightPathWAS &path, LightPathWAS &d_path, const Spectrum &F, const Vector &Frdp, const Vector &Fgdp, const Vector &Fbdp, Spectrum d_value)
{
    [[maybe_unused]] Spectrum value;
    __enzyme_autodiff((void *)evalBoundaryDiffuse,
                      enzyme_const, &scene,
                      enzyme_dup, &path, &d_path,
                      enzyme_const, &F,
                      enzyme_const, &Frdp,
                      enzyme_const, &Fgdp,
                      enzyme_const, &Fbdp,
                      enzyme_dup, &value, &d_value);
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

void d_getWASPathMatrix(const Scene &scene, Scene &d_scene, LightPathWAS &path, LightPathWAS &d_path, int begin_id, int end_id)
{
    if (path.vs.size() <= 1 || path.vertices[path.vs[1]].type == EVInvalid)
        return;

    auto &vertices = path.vertices;
    const auto &vtxIds = path.vs;

    int row_num = end_id - begin_id + 1;
    Eigen::MatrixXd LHS(2 * row_num, 2 * row_num);
    Eigen::MatrixXd RHS(2 * row_num, 3);
    LHS.setZero();
    RHS.setZero();

    for (int i = begin_id; i <= end_id; i++)
    {
        Intersection &firstV = vertices[vtxIds[i - 1]];
        Intersection &secondV = vertices[vtxIds[i]];

        int next_id = i;

        if (i == path.vs.size() - 1)
            next_id = secondV.l_bsdf_id;
        else
            next_id = vtxIds[i + 1];

        Intersection &thirdV = vertices[next_id];

        Float base_eta = secondV.getBSDF()->getEta();

        Vector p0 = firstV.p;
        Vector p1 = secondV.p;
        Vector p2 = thirdV.p;

        Vector global_wo = (p2 - p1).normalized();
        Vector global_wi = (p0 - p1).normalized();
        Float eta = base_eta;
        if (global_wi.dot(secondV.shFrame.n) < 0)
        {
            eta = 1.0f / eta;
        }
        Vector hf = (global_wi + global_wo * eta).normalized();

        for (int j = i - 1; j <= i + 1; j++)
        {
            if (j == begin_id - 1)
                continue;

            Eigen::Matrix<double, 2, 3> dCdpM = dCdp(p0, p1, p2, hf, secondV.shFrame.n, base_eta, j - i + 1);

            Intersection it_tmp = firstV;
            if (j == i)
            {
                it_tmp = secondV;
            }
            if (j == i + 1)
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

            int blkRowL = 2 * (i - begin_id);
            int blkColL = 2 * (j - begin_id);

            if (j <= end_id)
            {
                LHS.block<2, 2>(2 * (i - begin_id), 2 * (j - begin_id)) = dCdpM * T1;
            }
            if (j == end_id + 1)
            {
                RHS.block<2, 3>(2 * (i - begin_id), 0) = -dCdpM;
            }
        }
    }

    Eigen::MatrixXd resultM(2 * row_num, 3);
    resultM = LHS.inverse() * RHS;

    Eigen::Matrix<double, 2, 3> RHS_final = resultM.block<2, 3>(0, 0);

    WASCache &cache = path.vertex_cache[begin_id][0];
    WASCache &d_cache = d_path.vertex_cache[begin_id][0];
    if (!cache.VALID)
        return;

    const Intersection &aux = vertices[vtxIds[begin_id]];

    const Shape *shapeD = scene.shape_list[aux.shape_id];
    const auto &indD = shapeD->getIndices(aux.triangle_id);
    const Vector &xD_0 = shapeD->getVertex(indD[0]);
    const Vector &xD_1 = shapeD->getVertex(indD[1]);
    const Vector &xD_2 = shapeD->getVertex(indD[2]);

    Eigen::Matrix<double, 3, 2> dpduv;
    dpduv.col(0) = -xD_0 + xD_1;
    dpduv.col(1) = -xD_0 + xD_2;

    int last_id = end_id;

    if (end_id == path.vs.size() - 1)
        last_id = path.vertices[path.vs[end_id]].l_bsdf_id;
    else
        last_id = vtxIds[end_id + 1];

    Intersection &lastV = vertices[last_id];

    d_velocityMatrix(scene, d_scene, lastV, RHS_final, dpduv, d_cache.aux.p);
}

void d_evalSpecular(const Scene &scene, Scene &d_scene,
                    LightPathWASAD &pathAD, Spectrum fwdvalue,
                    Spectrum d_value)
{
    // The current base code supports differentiating with respect to the end-point object of a specular path segment, and only supports a light path that contains a single specular path segment.

    auto &path = pathAD.val;
    auto &d_path = pathAD.der;
    d_path.resize(pathAD.val.vertices.size());
    d_path.setZero();

    auto &vertices = path.vertices;
    const auto &vtxIds = path.vs;

    if (vtxIds.size() < 2)
        return;

    if (!getPath(scene, path))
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
        // not specular path
        evalVertex(scene, path);
        Spectrum value = evalPath(scene, path);
        if (!value.allFinite())
            return;
        d_evalPath(scene, d_scene, path, d_path, d_value);
        d_evalVertex(scene, d_scene, path, d_path);
        d_getPath(scene, d_scene, path, d_path);
    }
    else
    {
        if (end_id == vtxIds.size() - 1)
        {
            if (vertices[vtxIds[end_id]].l_bsdf_id == -1)
            {
                return;
            }
        }
        else
        {
            if (vertices[vtxIds[vtxIds.size() - 1]].l_nee_id == -1)
                return;

            const Shape *shapeD = scene.shape_list[vertices[vtxIds[end_id + 1]].shape_id];
#ifdef FORWARD
            if (!shapeD->requires_grad)
            {
                return;
            }
#endif
        }

        getPathfwd(scene, path);

        path.vertex_cache[begin_id].resize(2);
        d_path.vertex_cache[begin_id].resize(2);

        getweight(scene, path, begin_id, end_id);

        // Float final_value = 0.0;
        Vector Frdp(0, 0, 0);
        Vector Fgdp(0, 0, 0);
        Vector Fbdp(0, 0, 0);

        Spectrum final_value;

        d_evalPathSpecular(scene, d_scene, path, d_path, begin_id, end_id, vertices[vtxIds[begin_id]].p, Frdp, Fgdp, Fbdp, final_value);

        d_evalBoundaryDiffuse(scene, path, d_path, final_value, Frdp, Fgdp, Fbdp, d_value);

        d_getWASPathMatrix(scene, d_scene, path, d_path, begin_id, end_id);

        // d_getVelocityDivergence(scene, d_scene, path, d_path, begin_id, end_id);

        d_path.setZero();

        Spectrum value2(0, 0, 0);
        d_evalPathAllFullSSLInt(scene, d_scene, path, d_path, value2, d_value);
        d_getPathSpeInt(scene, d_scene, path, d_path, begin_id, end_id);
    }
}

NAMESPACE_END(algorithm1_pathspeop)