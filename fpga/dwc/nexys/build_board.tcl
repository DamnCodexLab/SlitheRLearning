# Run in the exported directory. Build a JTAG-programmable Nexys A7-100T image.
read_verilog -sv {dwc_policy.sv board_top.sv}
read_xdc board.xdc
synth_design -top board_top -part xc7a100tcsg324-1 -include_dirs [pwd]
opt_design
place_design
route_design
report_utilization -file board_utilization.rpt
report_timing_summary -report_unconstrained -file board_timing.rpt
if {[llength [get_clocks -quiet policy_clock]] != 1} { error "Missing policy clock" }
foreach delay {max min} {
    set path [get_timing_paths -delay_type $delay -max_paths 1]
    if {![llength $path] || [get_property SLACK $path] < 0} {
        error "Check $delay timing in board_timing.rpt"
    }
}
write_bitstream nexys_dwc.bit
