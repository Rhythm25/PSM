import igl
import argparse
import os
import numpy as np
import pymeshfix as mf


parser = argparse.ArgumentParser()
parser.add_argument('--input',  type=str,  default='sphere.obj')
parser.add_argument('--output', type=str,  default='out.obj')
parser.add_argument('--vertex', type=str,  default='5000')

args = parser.parse_args()

input_obj_fn = args.input 
output_obj_fn = args.output 
v, f = igl.read_triangle_mesh(input_obj_fn)

meshfix = mf.MeshFix(v, f)
 
# 执行修复
meshfix.repair()

igl.write_triangle_mesh(output_obj_fn, meshfix.v, meshfix.f)

print(f"fix mesh {input_obj_fn} to {output_obj_fn}")


print("Instant_meshes:")

cmd = "instant_meshes   -o " + args.output + " -t 32 -S 10 -d -p 6 -r 6 -v " + args.vertex + " " + args.output 
os.system(cmd)

input_obj_fn = args.output 
output_obj_fn = args.output 
v, f = igl.read_triangle_mesh(input_obj_fn)

meshfix = mf.MeshFix(v, f)
 
# 执行修复
meshfix.repair()

igl.write_triangle_mesh(output_obj_fn, meshfix.v, meshfix.f)

print(f"fix mesh {input_obj_fn} to {output_obj_fn}")