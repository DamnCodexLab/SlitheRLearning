/* Program, constants, variables and stack in the 64 KB of processor.sv. */
ENTRY(_start)
MEMORY { ram : ORIGIN = 0, LENGTH = 64K }
SECTIONS {
    .text : { *(.start) *(.text .text.*) } > ram
    .rodata : ALIGN(4) { *(.rodata .rodata.* .srodata .srodata.*) } > ram
    .init_array : ALIGN(4) { init_start = .; KEEP(*(.init_array .init_array.*)) init_end = .; } > ram
    .data : ALIGN(4) { __global_pointer$ = . + 0x800; *(.data .data.* .sdata .sdata.*) . = ALIGN(4); } > ram
    .bss (NOLOAD) : ALIGN(4) { bss_start = .; *(.sbss .sbss.* .bss .bss.* COMMON) . = ALIGN(4); bss_end = .; } > ram
    /DISCARD/ : { *(.note*) }
    stack_top = ORIGIN(ram) + LENGTH(ram);
    ASSERT(stack_top - bss_end >= 4096, "less than 4 KB left for the stack")
}
