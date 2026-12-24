# Digilent Nexys-A7-100T-Master.xdc: CLK100MHZ, BTNC, SW[0], LED[0:1].
set_property -dict {PACKAGE_PIN E3 IOSTANDARD LVCMOS33} [get_ports clk]
set_property -dict {PACKAGE_PIN N17 IOSTANDARD LVCMOS33} [get_ports btnc]
set_property -dict {PACKAGE_PIN J15 IOSTANDARD LVCMOS33} [get_ports sw0]
set_property -dict {PACKAGE_PIN H17 IOSTANDARD LVCMOS33} [get_ports pass_led]
set_property -dict {PACKAGE_PIN K15 IOSTANDARD LVCMOS33} [get_ports fail_led]
create_clock -name sys_clk -period 10.000 [get_ports clk]
create_generated_clock -name policy_clock -source [get_ports clk] -divide_by 16 [get_pins policy_clk_reg/Q]
# Asynchronous human controls feed only the first synchronizer stages.
set_false_path -from [get_ports {btnc sw0}]
