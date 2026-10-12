#pragma once
// #include <core/fwd.h>
#include <Eigen/Dense>
typedef Eigen::Vector3d Vector;
struct Object
{
    virtual Vector eval(double v) = 0;
};