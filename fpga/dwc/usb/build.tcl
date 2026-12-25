# Run in the exported directory. Build a Nexys A7-100T image and its flash file, for area.
read_verilog -sv {dwc_usb.sv gait.sv}
read_xdc board.xdc
synth_design -top dwc_usb -part xc7a100tcsg324-1 -directive AreaOptimized_high
opt_design -directive ExploreArea
place_design
route_design
report_utilization -file utilization.rpt
report_timing_summary -report_unconstrained -file timing.rpt
foreach delay {max min} {
    set path [get_timing_paths -delay_type $delay -max_paths 1]
    if {![llength $path] || [get_property SLACK $path] < 0} { error "Check $delay timing in timing.rpt" }
}
write_bitstream dwc_usb.bit
write_cfgmem -format bin -size 16 -interface SPIx1 -loadbit {up 0 dwc_usb.bit} -file dwc_usb.bin
