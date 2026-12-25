# Run in the exported directory. Write dwc_usb.bin into the flash of the Nexys A7, which
# keeps it without power, and start it from there. Needs the jumper JP1 on QSPI.
open_hw_manager
connect_hw_server
open_hw_target
set device [get_hw_devices xc7a100t_0]
current_hw_device $device
set flash [create_hw_cfgmem -hw_device $device [lindex [get_cfgmem_parts s25fl128sxxxxxx0-spi-x1_x2_x4] 0]]
set_property PROGRAM.FILES dwc_usb.bin $flash
set_property PROGRAM.ADDRESS_RANGE use_file $flash
foreach step {ERASE CFG_PROGRAM VERIFY} { set_property PROGRAM.$step 1 $flash }
# Vivado reaches the flash through a small circuit of its own.
create_hw_bitstream -hw_device $device [get_property PROGRAM.HW_CFGMEM_BITFILE $device]
program_hw_devices $device
program_hw_cfgmem $flash
boot_hw_device $device
close_hw_target
disconnect_hw_server
