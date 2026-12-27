# Build the camera route of fpga/ethernet with the delay measurement around it.
# Run from scripts/sysid/fpga. The results are build/latency_fpga.bit, the file for the flash
# build/latency_fpga.bin, and a timing report. As fpga/ethernet/build.tcl, one level deeper.
set ethernet ../../../fpga/ethernet
file delete -force build
file mkdir build
create_project -in_memory -part xc7a100tcsg324-1
create_ip -vlnv xilinx.com:ip:mig_7series -module_name ddr2 -dir build
set_property CONFIG.XML_INPUT_FILE [file normalize $ethernet/mig.prj] [get_ips ddr2]
generate_target synthesis [get_ips ddr2]
synth_ip [get_ips ddr2]
foreach file {ethernet_rx jpeg vga ethernet_test} { read_verilog -sv $ethernet/$file.sv }
read_verilog -sv latency_fpga.sv
# Take the pins and clocks from there too. Only the one cell they name is inside `route` here.
set in [open $ethernet/board.xdc]
set out [open build/board.xdc w]
puts $out [string map {forward/C route/forward/C} [read $in]]
close $in
close $out
read_xdc build/board.xdc
read_xdc light.xdc
synth_design -top latency_fpga -part xc7a100tcsg324-1
set_clock_groups -asynchronous \
    -group [concat [get_clocks -of_objects [get_nets {route/rmii route/early}]] [get_clocks phy]] \
    -group [get_clocks -of_objects [get_nets route/ui_clk]] \
    -group [get_clocks -of_objects [get_nets route/pixel_clk]]
opt_design
place_design
phys_opt_design
route_design
report_timing_summary -report_unconstrained -file build/timing.rpt
report_utilization -file build/utilization.rpt
foreach delay {min max} {
    set path [get_timing_paths -delay_type $delay -max_paths 1]
    if {![llength $path] || [get_property SLACK $path] < 0} { error "Check build/timing.rpt" }
}
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
set_property BITSTREAM.CONFIG.CONFIGRATE 33 [current_design]
write_bitstream -force build/latency_fpga.bit
write_cfgmem -force -format bin -size 16 -interface SPIx1 -loadbit {up 0 build/latency_fpga.bit} -file build/latency_fpga.bin
