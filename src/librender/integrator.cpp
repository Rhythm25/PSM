#include <render/integrator.h>
#include <core/sampler.h>
#include <core/ray.h>
#include <render/imageblock.h>
#include <render/scene.h>
#include <core/timer.h>
#include <render/spiral.h>
#include <fmt/core.h>

ArrayXd UnidirectionalPathTracer::renderC(const Scene &scene, const RenderOptions &options) const
{
    if (verbose)
        printf("%s renderC:\n", getName().c_str());
    Timer _("Forward rendering");
    const int nworker = omp_get_num_procs();
    const auto &camera = scene.camera;
    int block_size = 8;
    Spiral spiral(camera.getCropSize(), camera.getOffset(), block_size);
    ImageBlock image = ImageBlock(camera.getOffset(), camera.getCropSize());
#pragma omp parallel for num_threads(nworker) schedule(dynamic, 1)
    for (int i = 0; i < spiral.block_count(); i++)
    {
        auto [offset, size, block_id] = spiral.next_block();
        ImageBlock block(offset, size);
        for (Array2i pixelIdx = block.curPixel(); block.hasNext(); pixelIdx = block.nextPixel())
        {
            int pixel_ravel_idx = ravel_multi_index(pixelIdx, {camera.width, camera.height});
            RndSampler sampler(options.seed, pixel_ravel_idx);
            PixelQueryRecord pRec{pixelIdx, &sampler, options, options.num_samples, enable_antithetic};
            block.put(pixelIdx, pixelColor(scene, pRec));
        }
        // accumulate the block into the image
        image.put(block);
        if (verbose)
#pragma omp critical
            progressIndicator(static_cast<Float>(spiral.block_counter()) / spiral.block_count());
    }
    if (verbose)
        printf("\n");
    return image.flattened();
}

ArrayXd UnidirectionalPathTracer::renderD(SceneAD &sceneAD, const RenderOptions &options, const ArrayXd &__d_image) const
{
    if (verbose)
        printf("%s renderD:\n", getName().c_str());
    const Scene &scene = sceneAD.val;
    GradientManager<Scene> &gm = sceneAD.gm;
    Scene &d_scene = sceneAD.der;
    gm.setZero(); // zero multi-thread gradientn

    const int nworker = omp_get_num_procs();
    Timer _("Render interior");

    const auto &camera = scene.camera;

    int block_size = 8;
    Spiral spiral(camera.getCropSize(), camera.getOffset(), block_size);
    ImageBlock grad_image = ImageBlock(camera.getOffset(), camera.getCropSize());
    ImageBlock d_image = ImageBlock(camera.getOffset(), camera.getCropSize(), __d_image);

    // gradient image
    std::vector<Spectrum> g_image_spec_list(camera.getNumPixels(), Spectrum::Zero());
#if defined(FORWARD)
    int shape_idx = scene.getShapeRequiresGrad();
    int shape_idx1 = scene.getShapeRequiresGrad1();
#endif

    int blockProcessed = 0;
#pragma omp parallel for num_threads(nworker) schedule(dynamic, 1)
    for (int i = 0; i < spiral.block_count(); i++)
    {
        auto [offset, size, block_id] = spiral.next_block();
        ImageBlock block(offset, size);
        const int tid = omp_get_thread_num();
        for (Array2i pixelIdx = block.curPixel(); block.hasNext(); pixelIdx = block.nextPixel())
        {
#ifdef FORWARD
            gm.get(tid).shape_list[shape_idx]->param = 0;
            Float param = gm.get(tid).shape_list[shape_idx]->param;
            Float param1 = 0;
            if (shape_idx1 != -1)
            {
                gm.get(tid).shape_list[shape_idx1]->param = 0;
                param1 = gm.get(tid).shape_list[shape_idx1]->param;
            }
#endif
            int pixel_ravel_idx = ravel_multi_index(pixelIdx, {camera.width, camera.height});
            RndSampler sampler(options.seed, pixel_ravel_idx);
            PixelQueryRecord pRec{pixelIdx, &sampler, options, options.num_samples, enable_antithetic};
            pixelColorAD(sceneAD, pRec, d_image.get(pixelIdx));
#ifdef FORWARD
            if (isfinite(gm.get(tid).shape_list[shape_idx]->param))
            {
                param = gm.get(tid).shape_list[shape_idx]->param - param;
                if (shape_idx1 != -1)
                {
                    if (isfinite(gm.get(tid).shape_list[shape_idx1]->param))
                    {
                        param1 = gm.get(tid).shape_list[shape_idx1]->param - param1;
                    }
                }
                block.put(pixelIdx, Spectrum(param + param1, 0.f, 0.f));
            }
#endif
        }
        grad_image.put(block);
        if (verbose)
#pragma omp critical
            progressIndicator(static_cast<Float>(spiral.block_counter()) / spiral.block_count());
    }
    if (verbose)
        printf("\n");

    gm.merge();

    /* normal related */
#ifdef NORMAL_PREPROCESS
    Timer _2("normal preprocess");
    d_precompute_normal(scene, d_scene);
#endif

    return grad_image.flattened();
}

Spectrum UnidirectionalPathTracer::pixelColor(const Scene &scene, PixelQueryRecord &pRec) const
{
    const Camera &cam = scene.camera;
    Spectrum res = Spectrum::Zero();
    for (int i = 0; i < pRec.nsamples; i++)
    {
        Ray ray;
        cam.samplePrimaryRayFromFilter(pRec.pixel_idx.x(), pRec.pixel_idx.y(), pRec.sampler->next2D(), ray);
        res += Li(scene, ray, pRec);
    }
    res /= pRec.nsamples;
    return res;
}

void UnidirectionalPathTracer::pixelColorAD(SceneAD &sceneAD, PixelQueryRecord &pRec, const Spectrum &_d_res) const
{
    const Scene &scene = sceneAD.val;
    const auto &cam = scene.camera;
    Spectrum d_res = _d_res / pRec.nsamples;
    for (int i = 0; i < pRec.nsamples; i++)
    {
        if (enable_antithetic)
        {
            Ray rays[4];
            cam.samplePrimaryRayFromFilter(pRec.pixel_idx.x(), pRec.pixel_idx.y(), pRec.sampler->next2D(), rays);
            pRec.sampler->save();
#ifndef TWO_POINT_ANTITHETIC
            for (int i = 0; i < 4; ++i)
            {
                pRec.sampler->restore();
                LiAD(sceneAD, rays[i], pRec, d_res / 4.0);
            }
#else
            LiAD(sceneAD, rays[0], pRec, d_res / 2.0);
            pRec.sampler->restore();
            LiAD(sceneAD, rays[3], pRec, d_res / 2.0);
#endif
        }
        else
        {
            Ray ray;
            cam.samplePrimaryRayFromFilter(pRec.pixel_idx.x(), pRec.pixel_idx.y(), pRec.sampler->next2D(), ray);
            LiAD(sceneAD, ray, pRec, d_res);
        }
    }
}