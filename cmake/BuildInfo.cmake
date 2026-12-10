# Writes OUT (BuildInfo.hpp) with the commit the build is made from, for
# `image_generator --version`. Run at every build (the build_info target), and
# the file is rewritten only when its text changes, so nothing is compiled
# again for nothing. Without git, or outside a checkout: "unknown".
#   cmake -DSRC=<source dir> -DOUT=<file> -P cmake/BuildInfo.cmake
set(commit "unknown")
set(date "")
find_program(GIT git)
if(GIT)
    execute_process(COMMAND ${GIT} -C ${SRC} describe --always --dirty --abbrev=7 --exclude=*
                    OUTPUT_VARIABLE described OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE failed)
    if(NOT failed AND described)
        set(commit "${described}")
        execute_process(COMMAND ${GIT} -C ${SRC} log -1 --format=%cs
                        OUTPUT_VARIABLE date OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    endif()
endif()
set(text "#pragma once\n// Written by cmake/BuildInfo.cmake at each build.\n#define BUILD_COMMIT \"${commit}\"\n#define BUILD_COMMIT_DATE \"${date}\"\n")
set(old "")
if(EXISTS ${OUT})
    file(READ ${OUT} old)
endif()
if(NOT old STREQUAL text)
    file(WRITE ${OUT} "${text}")
endif()
