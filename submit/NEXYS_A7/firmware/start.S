# First thing the processor does: float on, stack at the end of the memory, variables to zero.
    .section .start
    .globl _start
_start:
    li t0, 0x2000
    csrs mstatus, t0
    fscsr zero
    .option push
    .option norelax                  # or the linker makes this "mv gp, gp" and gp stays 0
    la gp, __global_pointer$
    .option pop
    la sp, stack_top
    la t0, bss_start
    la t1, bss_end
1:  bgeu t0, t1, 2f
    sw zero, 0(t0)
    addi t0, t0, 4
    j 1b
2:  la t0, init_start
    la t1, init_end
3:  bgeu t0, t1, 4f
    lw t2, 0(t0)
    addi t0, t0, 4
    addi sp, sp, -16
    sw t0, 0(sp)
    sw t1, 4(sp)
    jalr t2
    lw t0, 0(sp)
    lw t1, 4(sp)
    addi sp, sp, 16
    j 3b
4:  call main
    j 4b
