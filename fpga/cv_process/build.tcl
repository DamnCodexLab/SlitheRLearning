# Run in the directory export.py has written. The results are cv_top.bit, the file for the
# flash of the board cv_top.bin, and reports of timing and size.
create_project -in_memory -part xc7a100tcsg324-1
file mkdir ip
create_ip -vlnv xilinx.com:ip:microblaze_riscv -module_name core -dir ip
set_property -dict {CONFIG.C_USE_FPU 1 CONFIG.C_USE_MULDIV 2 CONFIG.C_USE_BARREL 1 CONFIG.C_DEBUG_ENABLED 0} [get_ips core]
generate_target synthesis [get_ips core]
synth_ip [get_ips core]
read_verilog -sv {ethernet_rx.sv jpeg.sv pixels.sv planes.sv processor.sv display.sv cv_top.sv dwc_usb.sv gait.sv}
read_xdc board.xdc
synth_design -top cv_top -part xc7a100tcsg324-1
# Signals between these three go through synchronizers or stay still long enough.
set_clock_groups -asynchronous \
    -group [concat [get_clocks -of_objects [get_nets {rmii early}]] [get_clocks phy]] \
    -group [get_clocks -of_objects [get_nets fast]] \
    -group [get_clocks clk]
report_utilization -hierarchical -file modules.rpt
opt_design
place_design
phys_opt_design
route_design
report_timing_summary -report_unconstrained -file timing.rpt
report_utilization -file utilization.rpt
foreach delay {min max} {
    set path [get_timing_paths -delay_type $delay -max_paths 1]
    if {![llength $path] || [get_property SLACK $path] < 0} { error "Check timing.rpt" }
}
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
set_property BITSTREAM.CONFIG.CONFIGRATE 33 [current_design]
write_bitstream -force cv_top.bit
write_cfgmem -force -format bin -size 16 -interface SPIx1 -loadbit {up 0 cv_top.bit} -file cv_top.bin
