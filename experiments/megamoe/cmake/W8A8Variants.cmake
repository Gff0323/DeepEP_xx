# Copyright (c) 2026, Lu Lu

# All W8A8 specializations use the same compiler flags for syntax checks and
# production objects. Keep the primary object names stable for incremental builds.
function(megamoe_w8a8_object direction variant object_name)
    set(source "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe/mega_moe_w8a8_${direction}.cpp")
    set(object "${CMAKE_CURRENT_BINARY_DIR}/${object_name}.o")
    set(flags ${megamoe_device_flags} ${ARGN})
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

foreach(kind IN ITEMS check objects)
    add_custom_target(megamoe_${kind}_w8a8)
    foreach(direction IN ITEMS forward backward)
        add_custom_target(megamoe_${kind}_w8a8_${direction})
        add_dependencies(megamoe_${kind}_w8a8 megamoe_${kind}_w8a8_${direction})
    endforeach()
endforeach()

if(DEEPEP_MEGAMOE_COMPILE_POLICY STREQUAL "fast")
    # The primary objects retain the public Host entries and dispatch to their siblings.
    megamoe_w8a8_object(forward routed mega_moe_w8a8_forward           -DDEEPEP_W8A8_FWD_SHARED=0)
    megamoe_w8a8_object(forward shared mega_moe_w8a8_forward_shared    -DDEEPEP_W8A8_FWD_SHARED=1)
    megamoe_w8a8_object(backward saved mega_moe_w8a8_backward         -DDEEPEP_W8A8_BWD_RECOMPUTE=0)
    megamoe_w8a8_object(backward recompute mega_moe_w8a8_backward_recompute -DDEEPEP_W8A8_BWD_RECOMPUTE=1)
else()
    megamoe_w8a8_object(forward default mega_moe_w8a8_forward)
    megamoe_w8a8_object(backward default mega_moe_w8a8_backward)
endif()
