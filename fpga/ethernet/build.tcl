# Build the design that shows the Pi's camera pictures on VGA, before enabling motion.
# Run from fpga/ethernet. The results are build/ethernet_test.bit, the file for the flash of
# the board build/ethernet_test.bin, and a timing report.
file delete -force build
file mkdir build
create_project -in_memory -part xc7a100tcsg324-1
create_ip -vlnv xilinx.com:ip:mig_7series -module_name ddr2 -dir build
set_property CONFIG.XML_INPUT_FILE [file normalize mig.prj] [get_ips ddr2]
generate_target synthesis [get_ips ddr2]
synth_ip [get_ips ddr2]
read_verilog -sv {ethernet_rx.sv jpeg.sv vga.sv ethernet_test.sv}
read_xdc board.xdc
synth_design -top ethernet_test -part xc7a100tcsg324-1
# Signals between these three go through synchronizers or stay still long enough.
set_clock_groups -asynchronous \
    -group [concat [get_clocks -of_objects [get_nets {rmii early}]] [get_clocks phy]] \
    -group [get_clocks -of_objects [get_nets ui_clk]] \
    -group [get_clocks -of_objects [get_nets pixel_clk]]
opt_design
place_design
phys_opt_design
route_design
report_timing_summary -report_unconstrained -file build/timing.rpt
report_utilization -hierarchical -file build/modules.rpt
report_utilization -file build/utilization.rpt
foreach delay {min max} {
    set path [get_timing_paths -delay_type $delay -max_paths 1]
    if {![llength $path] || [get_property SLACK $path] < 0} { error "Check build/timing.rpt" }
}
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
set_property BITSTREAM.CONFIG.CONFIGRATE 33 [current_design]
write_bitstream -force build/ethernet_test.bit
write_cfgmem -force -format bin -size 16 -interface SPIx1 -loadbit {up 0 build/ethernet_test.bit} -file build/ethernet_test.bin
