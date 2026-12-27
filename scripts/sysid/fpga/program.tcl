# Run in scripts/sysid/fpga. Write a .bin into the flash of the Nexys A7, which keeps it without
# power, and start it from there: -tclargs build/latency_fpga.bin, or a backup to put it back.
# Needs the jumper JP1 on QSPI. As fpga/dwc/usb/program.tcl.
open_hw_manager
connect_hw_server
open_hw_target
set device [get_hw_devices xc7a100t_0]
current_hw_device $device
set flash [create_hw_cfgmem -hw_device $device [lindex [get_cfgmem_parts s25fl128sxxxxxx0-spi-x1_x2_x4] 0]]
set_property PROGRAM.FILES [lindex $argv 0] $flash
set_property PROGRAM.ADDRESS_RANGE use_file $flash
foreach step {ERASE CFG_PROGRAM VERIFY} { set_property PROGRAM.$step 1 $flash }
create_hw_bitstream -hw_device $device [get_property PROGRAM.HW_CFGMEM_BITFILE $device]
program_hw_devices $device
program_hw_cfgmem $flash
boot_hw_device $device
close_hw_target
disconnect_hw_server
