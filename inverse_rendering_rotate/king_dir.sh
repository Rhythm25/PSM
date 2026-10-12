python remesh.py --input ../data/scenes/king_rotate/meshes/sphere.obj --output ../data/scenes/king_rotate/meshes/mesh.obj --vertex=20000

python optimize.py direct_shadow_dir.conf

python remesh.py --input output/king_rotate_dir/iter/iter_300.obj --output ../data/scenes/king_rotate/meshes/mesh.obj --vertex=20000

python optimize.py direct_shadow_dir2.conf

python remesh.py --input output/king_rotate_dir2/iter/iter_400.obj --output ../data/scenes/king_rotate/meshes/mesh.obj --vertex=20000

python optimize.py direct_shadow_dir3.conf