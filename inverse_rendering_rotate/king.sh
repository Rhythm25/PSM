python remesh.py --input ../data/scenes/king_rotate/meshes/sphere.obj --output ../data/scenes/king_rotate/meshes/mesh.obj --vertex=20000

python optimize.py direct_shadow.conf

python remesh.py --input output/king_rotate_/iter/iter_300.obj --output ../data/scenes/king_rotate/meshes/mesh.obj --vertex=20000

python optimize.py direct_shadow2.conf

python remesh.py --input output/king_rotate2_/iter/iter_400.obj --output ../data/scenes/king_rotate/meshes/mesh.obj --vertex=20000

python optimize.py direct_shadow3.conf