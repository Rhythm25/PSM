import sys
import os

build_path = os.path.join(os.path.dirname(__file__), '..', 'build')
build_path = os.path.abspath(build_path)

sys.path.insert(0, build_path)

import numpy as np
# import torch
import psdr_cpu as psdr
from pypsdr.utils.io import imwrite
from pypsdr.validate import RenderOptions, Scene

psdr.set_verbose(True)

file = "../data/scenes/directop/deri.xml"
integrator = psdr.PathSpeOp()

scene = Scene(file)
shape = scene.shape_list[0]

height, width = scene.camera.getCropSize()

max_depth=2

options = RenderOptions(0, max_depth, 16, 0, 0, 0, 0)

image2 = integrator.renderC(scene, options).reshape(width, height, 3)
image2 = np.abs(image2)
imwrite(image2, "./output/directop/fwd.exr")

shape.requires_grad = True
shape.setTranslation([1., 0., 0.])
sceneAD = psdr.SceneAD(scene)

d_image = np.ones((height, width, 3))
d_image[:, :, 1:3] = 0
grad_image = integrator.renderD(sceneAD, options, d_image.reshape(-1))

grad_image = grad_image.reshape(height, width, 3)

imwrite(grad_image, "./output/directop/grad.exr")

grad_image = np.abs(grad_image.reshape(height, width, 3))

imwrite(grad_image, "./output/directop/grad_abs.exr")