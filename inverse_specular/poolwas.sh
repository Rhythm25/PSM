python3 preprocess.py poolwas.conf

python3 optimize.py poolwas.conf


python3 mesh_fix.py --input output/pool/iter/iter_200.obj --output ../data/scenes/pool/meshes/iter_200.obj --vertex=20000

python3 optimize.py poolwas1.conf


python3 mesh_fix.py --input output/pool/200/iter/iter_200.obj --output ../data/scenes/pool/meshes/iter_400.obj --vertex=20000

python3 optimize.py poolwas2.conf

python3 mesh_fix.py --input output/pool/400/iter/iter_200.obj --output ../data/scenes/pool/meshes/iter_600.obj --vertex=30000

python3 optimize.py poolwas3.conf