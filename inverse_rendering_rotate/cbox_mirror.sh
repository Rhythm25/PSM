# python preprocess.py cbox_mirror.conf

python remesh.py --input ../data/scenes/cbox_mirror/meshes/sphere.obj --output ../data/scenes/cbox_mirror/meshes/mesh.obj --vertex=8000

python optimize.py cbox_mirror.conf

# python remesh.py --input output/mirror/iter/iter_600.obj --output ../data/scenes/napoleon/meshes/mesh.obj --vertex=2000

# python optimize.py mirror2.conf

# python remesh.py --input output/mirror2/iter/iter_400.obj --output ../data/scenes/napoleon/meshes/mesh.obj --vertex=2000

# python optimize.py mirror3.conf
