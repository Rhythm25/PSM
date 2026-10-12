from typing import List
import gin

import sys
import os
sys.path = [p for p in sys.path if p != "/home/rhythm/psdr"]
for p in sys.path:
    print(p)

build_path = os.path.join(os.path.dirname(__file__), '..', 'build')
build_path = os.path.abspath(build_path)

sys.path.insert(0, build_path)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from pypsdr.plot import write_obj
import psdr_cpu
import dataclasses
from dataclasses import field
from pypsdr.validate import *
from pypsdr.utils.io import *
from pypsdr.loss import compute_render_loss, uniform_laplacian
from pypsdr.optimize import Camera
from pypsdr.optimizer import LGDescent,sparse_eye
from pypsdr.renderer import Render2
from scipy.spatial.transform import Rotation as R

from random import randrange, seed

import scipy
import scipy.sparse.linalg
import datetime


@gin.configurable
# generate the constructor
@dataclasses.dataclass
class TrainRunner:
    scene_init_file: str = "./kitty/ini.xml"
    scene_target_file: str = "./kitty/tar.xml"
    shape_id: int = 0  # shape to be optimized
    niter: int = 500
    options: psdr_cpu.RenderOptions = None
    guiding_options: GuidingOptions = None
    out_dir: str = "./output"          # output directory
    # directory that contains target images
    target_dir: str = "./kitty/output/kitty/target"
    test_indices: List = field(
        default_factory=lambda: [0, 14, 32, 57])

    lr: float = 1.0
    lmbda: float = 500.0
    batch_size: int = 10
    print_size: int = 10

    integrator: psdr_cpu.Integrator = psdr_cpu.Direct()

    def __post_init__(self):
        print('post init')
        mkdir(self.out_dir)
        mkdir(os.path.join(self.out_dir, "iter"))
        print(self.scene_init_file)
        self.scene_init = Scene(self.scene_init_file)
        self.width = self.scene_init.camera.width
        self.height = self.scene_init.camera.height
        self.fov = self.scene_init.camera.fov
        print(self.target_dir)
        self.train_images = np.array(read_images(self.target_dir))
        self.test_images = self.train_images[self.test_indices]
        self.test_image = np.concatenate(self.test_images, axis=1)
        imwrite(self.test_image,
                os.path.join(self.out_dir, "test.png"))

        self.train_images = torch.from_numpy(self.train_images)
        self.test_images = torch.from_numpy(self.test_images)
        self.cameras = [self.scene_init.camera]
        self.sceneAD = psdr_cpu.SceneAD(self.scene_init)

        self.obj_pos = np.loadtxt('obj_pos.txt')
        self.render = Render2(self.sceneAD, self.cameras,
                             self.integrator, self.options, self.guiding_options, 0, self.obj_pos)

        
        psdr_cpu.set_verbose(True)


    def run(self):
        print('run')
        guiding_options = GuidingOptions()

        F = torch.tensor(self.scene_init.shapes[0].indices).long()
        E = torch.tensor(
            self.scene_init.shapes[0].getEdges()).long()
        V = torch.tensor(
            self.scene_init.shapes[0].vertices,
            dtype=torch.float32,
            requires_grad=True)

        print('Starting optimization')
        L = uniform_laplacian(V, E).detach() * \
            self.lmbda
        I = sparse_eye(L.shape[0])
        IL_term = I + L
        Lv = np.asarray(IL_term.coalesce().values())
        Li = np.asarray(IL_term.coalesce().indices())
        IL_term_s = scipy.sparse.coo_matrix((Lv, Li), shape=L.shape)
        IL_term_s_solver = scipy.sparse.linalg.factorized(IL_term_s)

        optimizer = LGDescent(
            params=[
                {'params': V,
                 'lr':  self.lr},
            ],
            IL_term=IL_term,
            IL_solver=IL_term_s_solver)
        
        #optimizer = torch.optim.Adam(params=[V], lr = self.lr)
        ### WARN: add edge sort here ###
        if guiding_options.guide_type != "":
            self.sceneAD.val.shapes[0].sort_config = guiding_options.sort_config
            self.sceneAD.val.shapes[0].enable_draw = True
            for i in range(1, len(self.sceneAD.val.shapes)):
                self.sceneAD.val.shapes[i].enable_edge = False

        seed(1)
        error = []

        for iter in range(self.niter):
            now = datetime.datetime.now()

            options = RenderOptions(
                iter, gin.REQUIRED, gin.REQUIRED, gin.REQUIRED)
            optimizer.zero_grad()
            print(self.batch_size)

            for j in range(self.batch_size):
                pos_id = (iter*self.batch_size+j) % len(self.train_images)

                img = self.render(V, pos_id, {"options": options, "guiding_options": guiding_options})
                img[img.isnan()] = 0.0
                img_loss = compute_render_loss(
                    img, self.train_images[pos_id], 1.0)
                print(img_loss)
                loss = img_loss.item()
                img_loss.backward()

                print("Rendering camera:", pos_id,
                        "loss:", img_loss.item())
                del img_loss
            # V.grad = Vg
            V.grad[0] += 0.0000000001
            optimizer.step()
            # update scene
            self.sceneAD.val.shapes[self.shape_id].setVertices(V.detach().numpy())
            self.render.setState({'sceneAD': self.sceneAD})

            # print stat
            print("grad: ", np.abs(V.grad).sum().item())
            end = datetime.datetime.now() - now
            print('Iteration:', iter,
                  'Loss:', loss,
                  'Total time:', end.seconds + end.microseconds / 1000000.0)
            error.append(loss)
            np.savetxt(self.out_dir+"/iter/loss.log", error)

            write_obj(V.detach(), F.detach(),
                          os.path.join(self.out_dir, "iter", "iter_%d.obj" % iter))
            # write files
            if iter % self.print_size == 0:
                
                test_images = []
                for test_id in self.test_indices:
                    print("Testing camera:", test_id, end='\r')
                    test_img = self.render(V.detach(), test_id,
                                           {"options": RenderOptions(iter, gin.REQUIRED, 64, 0, 0)})
                    test_images.append(test_img)
                test_image = np.concatenate(test_images, axis=1)
                imwrite(np.concatenate([self.test_image, test_image], axis=0),
                        os.path.join(self.out_dir, "iter", "iter_%d.png" % iter))




import argparse
if __name__ == "__main__":
    default_config = './direct_shadow.conf'
    parser = argparse.ArgumentParser(
        description='Script for generating validation results')
    parser.add_argument('config_file', metavar='config_file',
                        type=str, nargs='?', default=default_config, help='config file')
    args, unknown = parser.parse_known_args()
    # Dependency injection: Arguments are injected into the function from the gin config file.
    gin.parse_config_file(args.config_file, skip_unknown=True)

    train_runner = TrainRunner()
    train_runner.run()