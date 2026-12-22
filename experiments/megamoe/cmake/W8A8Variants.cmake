# Copyright (c) 2026, Lu Lu

# All W8A8 specializations use the same compiler flags for syntax checks and
# production objects. Keep the primary object names stable for incremental builds.
function(megamoe_w8a8_object direction variant object_name)
    set(source "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe/mega_moe_w8a8_${direction}.cpp")
    set(object "${CMAKE_CURRENT_BINARY_DIR}/${object_name}.o")
    set(flags ${w8a8_flags} ${ARGN})
    megamoe_device_object("${object}" "${source}" ${flags})
    set(megamoe_objects ${megamoe_objects} "${object}" PARENT_SCOPE)

    set(target "w8a8_${direction}_${variant}")
    add_custom_target(megamoe_check_${target}
        COMMAND "${BISHENG}" ${flags} -fsyntax-only "${source}" VERBATIM)
    add_custom_target(megamoe_objects_${target} DEPENDS "${object}")
    foreach(kind IN ITEMS check objects)
        add_dependencies(megamoe_${kind}_w8a8_${direction} megamoe_${kind}_${target})
    endforeach()
endfunction()

function(megamoe_w8a8_backward variant recompute flexbal)
    # The saved, fixed-placement variant also dispatches the public Host entry.
    set(kernel mega_moe_w8a8_backward)
    if(recompute OR flexbal)
        string(APPEND kernel "_${variant}")
    endif()
    megamoe_w8a8_object(backward "${variant}" "${kernel}"
        "-DDEEPEP_W8A8_BWD_KERNEL=${kernel}" "-DDEEPEP_W8A8_BWD_ENTRY=${kernel}_do"
        "-DDEEPEP_W8A8_BWD_RECOMPUTE=${recompute}" "-DDEEPEP_W8A8_BWD_FLEXBAL=${flexbal}")
    set(megamoe_objects ${megamoe_objects} PARENT_SCOPE)
endfunction()

foreach(kind IN ITEMS check objects)
    add_custom_target(megamoe_${kind}_w8a8)
    foreach(direction IN ITEMS forward backward)
        add_custom_target(megamoe_${kind}_w8a8_${direction})
        add_dependencies(megamoe_${kind}_w8a8 megamoe_${kind}_w8a8_${direction})
    endforeach()
endforeach()

set(w8a8_flags ${megamoe_device_flags})
if(DEEPEP_MEGAMOE_COMPILE_POLICY STREQUAL "schedule")
    list(APPEND w8a8_flags -DDEEPEP_W8A8_STAGE_NOINLINE=1)
elseif(DEEPEP_MEGAMOE_FAST_COMPILE)
    list(APPEND w8a8_flags -fno-inline-functions)
endif()

if(DEEPEP_MEGAMOE_COMPILE_POLICY STREQUAL "default")
    megamoe_w8a8_object(forward default mega_moe_w8a8_forward)
else()
    set(forward_flags)
    if(DEEPEP_MEGAMOE_COMPILE_POLICY MATCHES "^(split_noinline|schedule)$")
        list(APPEND forward_flags -DDEEPEP_W8A8_FWD_NOINLINE=1)
    endif()
    megamoe_w8a8_object(forward routed mega_moe_w8a8_forward        ${forward_flags} -DDEEPEP_W8A8_FWD_SHARED=0)
    megamoe_w8a8_object(forward shared mega_moe_w8a8_forward_shared ${forward_flags} -DDEEPEP_W8A8_FWD_SHARED=1)
endif()

#                                  Recompute  FlexBal
megamoe_w8a8_backward(saved_fixed       false  false)
megamoe_w8a8_backward(flexbal           false  true)
megamoe_w8a8_backward(recompute         true   false)
megamoe_w8a8_backward(recompute_flexbal true   true)
