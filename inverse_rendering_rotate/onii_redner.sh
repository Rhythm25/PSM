# python remesh.py --input ../data/scenes/bunny_in_cbox_rotate/meshes/sphere.obj --output ../data/scenes/bunny_in_cbox_rotate/meshes/mesh.obj --vertex=20000

# python optimize_redner.py gen1_redner.conf

# python remesh.py --input output/bunny_in_cbox_rotate_redner/iter/iter_400.obj --output ../data/scenes/bunny_in_cbox_rotate/meshes/mesh.obj --vertex=20000

python optimize_redner.py gen2_redner.conf
