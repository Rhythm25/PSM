# python preprocess.py lamp.conf

# python remesh.py --input ../data/scenes/lamp_bulb/meshes/sphere.obj --output ../data/scenes/lamp_bulb/meshes/init.obj --vertex=20000

python optimize.py lamp.conf

# python remesh.py --input output/lamp_bulb/iter/iter_400.obj --output ../data/scenes/lamp_bulb/meshes/mesh.obj --vertex=20000

# python optimize.py lamp2.conf
