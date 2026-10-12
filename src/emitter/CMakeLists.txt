set(INC_DIR "../../include")

add_library(emitter-obj OBJECT
    ${INC_DIR}/render/emitter.h         emitter.cpp
    area.h                              area.cpp
)
target_compile_options(emitter-obj PUBLIC -flto)
# include the header files
target_link_libraries(emitter-obj 
    PUBLIC
    psdr-core-obj
    psdr-render-obj
)