#include "omp.h"
#include <igl/copyleft/tetgen/tetrahedralize.h>
#include <igl/in_element.h>

__attribute__((noinline)) int _in_element(
    const Eigen::MatrixXd &TV, const Eigen::MatrixXi &TT,
    const Vector &p, const igl::AABB<Eigen::MatrixXd, 3> &tree);