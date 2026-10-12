# Differentiable Rendering for Specular Materials via Projected Specular Manifolds

## About ##
Code for our SIGGRAPH Asia 2026 (ToG) paper: [Differentiable Rendering for Specular Materials via Projected Specular Manifolds](https://rhythm25.github.io/PSMpage/).

## Build ##
The project is based on [PSDR-Enzyme](https://projects.shuangz.com/psdr-was-sa23/). It is tested on Ubuntu 20.04. Please follow the build instructions of PSDR-Enzyme (see README_PSDR.md).

Note that `embree_DIR` may need to be specified in `CMakeLists.txt`.


## Examples ##
We provide some examples. After building the project, please run them according to the following instructions.

### Forward derivative computation ###
```
cd experiments
python3 test_boards.py
python3 test_pool.py
python3 test_sig.py
python3 test_squirrel.py
python3 test_type.py
```

### Optimization ###
Find `#define FORWARD` in `include\config.h` and comment out this line. Then recompile and rebuild the project.

```
cd inverse_specular
./bear.sh
./directop.sh
./poolwas.sh
```
The `sys.path` setting in `optimize.py` and `preprocess.py` may need to be modified.

## Acknowledgement ##
Our work relies on the codebase of [Warped-Area Reparameterization of Differential Path Integrals](https://projects.shuangz.com/psdr-was-sa23/). We sincerely thank the authors for making their code publicly available, which greatly facilitated our research.

