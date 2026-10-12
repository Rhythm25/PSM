# python remesh.py --input ../data/scenes/king_rotate/meshes/sphere.obj --output ../data/scenes/king_rotate/meshes/mesh.obj --vertex=20000

python optimize_redner.py direct_shadow_redner.conf

# python remesh.py --input output/king_rotate_redner/iter/iter_300.obj --output ../data/scenes/king_rotate/meshes/mesh.obj --vertex=20000

# python optimize_redner.py direct_shadow_redner2.conf

# python remesh.py --input output/king_rotate_redner2/iter/iter_400.obj --output ../data/scenes/king_rotate/meshes/mesh.obj --vertex=20000

# python optimize_redner.py direct_shadow_redner3.conf