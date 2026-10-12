python3 preprocess.py directop.conf

python3 optimize.py directop.conf

python3 mesh_fix.py --input output/directop/iter/iter_200.obj --output ../data/scenes/directop/meshes/iter_200.obj --vertex=20000

python3 optimize.py directop1.conf