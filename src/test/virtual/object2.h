#pragma once
#include "object_base.h"

struct Object2 : Object
{
    Vector eval(double v)
    {
        return val;
    }
    Vector val;
};