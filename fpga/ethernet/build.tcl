# Build the standalone Ethernet tester to verify the link before enabling motion.
# Run from fpga/ethernet. The result is build/ethernet_test.bit and a timing report.
file mkdir build
read_verilog -sv {ethernet_rx.sv ethernet_test.sv}
read_xdc board.xdc
synth_design -top ethernet_test -part xc7a100tcsg324-1
opt_design
place_design
route_design
report_timing_summary -report_unconstrained -file build/timing.rpt
foreach delay {min max} {
    set path [get_timing_paths -delay_type $delay -max_paths 1]
    if {![llength $path] || [get_property SLACK $path] < 0} { error "Check build/timing.rpt" }
}
write_bitstream -force build/ethernet_test.bit
