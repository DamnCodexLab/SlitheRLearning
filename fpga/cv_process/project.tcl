# What: collect one export of export.py in a new directory, with a Vivado project for it.
# Why: build.tcl leaves no project, and the course wants NEXYS_A7.xpr with everything it needs.
# Goal: a directory that opens and builds on its own, on any computer with Vivado 2024.2.
#
#     vivado -mode batch -source fpga/cv_process/project.tcl -tclargs <export> <new directory>
lassign $argv from out
set from [file normalize $from]
set firmware [file normalize [file join [file dirname [info script]] firmware]]
if {[file exists $out]} { error "$out exists already" }
file mkdir $out
cd $out

set circuit {ethernet_rx.sv jpeg.sv pixels.sv planes.sv processor.sv display.sv cv_top.sv dwc_usb.sv gait.sv}
set memory {program0.hex program1.hex program2.hex gait.hex map0.hex map1.hex map2.hex map3.hex firmware.hex}
foreach name [concat $circuit $memory board.xdc] { file copy [file join $from $name] . }
# To read: firmware.hex is compiled from these.
file mkdir firmware
foreach name {start.S main.cpp snake.hpp link.ld} { file copy [file join $firmware $name] firmware }
file copy [file join $from config.hpp] firmware

# The settings of build.tcl that an .xdc cannot hold or that need the finished netlist.
set file [open implementation.tcl w]
puts $file {# Signals between these three go through synchronizers or stay still long enough.
set_clock_groups -asynchronous \
    -group [concat [get_clocks -of_objects [get_nets {rmii early}]] [get_clocks phy]] \
    -group [get_clocks -of_objects [get_nets fast]] \
    -group [get_clocks clk]
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
set_property BITSTREAM.CONFIG.CONFIGRATE 33 [current_design]}
close $file

create_project NEXYS_A7 . -part xc7a100tcsg324-1
add_files $circuit
add_files $memory
set_property file_type {Memory File} [get_files *.hex]
add_files -fileset constrs_1 {board.xdc implementation.tcl}
set_property used_in_synthesis false [get_files implementation.tcl]
create_ip -vlnv xilinx.com:ip:microblaze_riscv -module_name core
set_property -dict {CONFIG.C_USE_FPU 1 CONFIG.C_USE_MULDIV 2 CONFIG.C_USE_BARREL 1 CONFIG.C_DEBUG_ENABLED 0} [get_ips core]
set_property top cv_top [current_fileset]
set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
close_project
