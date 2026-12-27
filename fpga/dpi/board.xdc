# GPIO number, Pi physical header pin, Nexys header. JA is unused.
set_property -dict {PACKAGE_PIN H16 IOSTANDARD LVCMOS33} [get_ports {pclk}]; # GPIO0 pin 27 JB10
set_property -dict {PACKAGE_PIN G16 IOSTANDARD LVCMOS33} [get_ports {de}]; # GPIO1 pin 28 JB3
set_property -dict {PACKAGE_PIN F16 IOSTANDARD LVCMOS33} [get_ports {vsync}]; # GPIO2 pin 3 JB2
set_property -dict {PACKAGE_PIN D14 IOSTANDARD LVCMOS33} [get_ports {hsync}]; # GPIO3 pin 5 JB1
set_property -dict {PACKAGE_PIN H14 IOSTANDARD LVCMOS33} [get_ports {b[0]}]; # GPIO4 pin 7 JB4
set_property -dict {PACKAGE_PIN E16 IOSTANDARD LVCMOS33} [get_ports {b[1]}]; # GPIO5 pin 29 JB7
set_property -dict {PACKAGE_PIN F13 IOSTANDARD LVCMOS33} [get_ports {b[2]}]; # GPIO6 pin 31 JB8
set_property -dict {PACKAGE_PIN G13 IOSTANDARD LVCMOS33} [get_ports {b[3]}]; # GPIO7 pin 26 JB9
set_property -dict {PACKAGE_PIN A13 IOSTANDARD LVCMOS33} [get_ports {b[4]}]; # GPIO8 pin 24 JXADC1
set_property -dict {PACKAGE_PIN A15 IOSTANDARD LVCMOS33} [get_ports {b[5]}]; # GPIO9 pin 21 JXADC2
set_property -dict {PACKAGE_PIN B16 IOSTANDARD LVCMOS33} [get_ports {b[6]}]; # GPIO10 pin 19 JXADC3
set_property -dict {PACKAGE_PIN B18 IOSTANDARD LVCMOS33} [get_ports {b[7]}]; # GPIO11 pin 23 JXADC4
set_property -dict {PACKAGE_PIN H4 IOSTANDARD LVCMOS33} [get_ports {g[0]}]; # GPIO12 pin 32 JD1
set_property -dict {PACKAGE_PIN H1 IOSTANDARD LVCMOS33} [get_ports {g[1]}]; # GPIO13 pin 33 JD2
set_property -dict {PACKAGE_PIN G1 IOSTANDARD LVCMOS33} [get_ports {g[2]}]; # GPIO14 pin 8 JD3
set_property -dict {PACKAGE_PIN G3 IOSTANDARD LVCMOS33} [get_ports {g[3]}]; # GPIO15 pin 10 JD4
set_property -dict {PACKAGE_PIN H2 IOSTANDARD LVCMOS33} [get_ports {g[4]}]; # GPIO16 pin 36 JD7
set_property -dict {PACKAGE_PIN G4 IOSTANDARD LVCMOS33} [get_ports {g[5]}]; # GPIO17 pin 11 JD8
set_property -dict {PACKAGE_PIN G2 IOSTANDARD LVCMOS33} [get_ports {g[6]}]; # GPIO18 pin 12 JD9
set_property -dict {PACKAGE_PIN F3 IOSTANDARD LVCMOS33} [get_ports {g[7]}]; # GPIO19 pin 35 JD10
set_property -dict {PACKAGE_PIN K1 IOSTANDARD LVCMOS33} [get_ports {r[0]}]; # GPIO20 pin 38 JC1
set_property -dict {PACKAGE_PIN F6 IOSTANDARD LVCMOS33} [get_ports {r[1]}]; # GPIO21 pin 40 JC2
set_property -dict {PACKAGE_PIN J2 IOSTANDARD LVCMOS33} [get_ports {r[2]}]; # GPIO22 pin 15 JC3
set_property -dict {PACKAGE_PIN G6 IOSTANDARD LVCMOS33} [get_ports {r[3]}]; # GPIO23 pin 16 JC4
set_property -dict {PACKAGE_PIN E7 IOSTANDARD LVCMOS33} [get_ports {r[4]}]; # GPIO24 pin 18 JC7
set_property -dict {PACKAGE_PIN J3 IOSTANDARD LVCMOS33} [get_ports {r[5]}]; # GPIO25 pin 22 JC8
set_property -dict {PACKAGE_PIN J4 IOSTANDARD LVCMOS33} [get_ports {r[6]}]; # GPIO26 pin 37 JC9
set_property -dict {PACKAGE_PIN E6 IOSTANDARD LVCMOS33} [get_ports {r[7]}]; # GPIO27 pin 13 JC10
create_clock -name pclk -period 26.936 [get_ports pclk]
# Initial assumed data arrival relative to rising PCLK. Verify on the cable.
set_input_delay -clock pclk -min -3.0 [get_ports {de hsync vsync r[*] g[*] b[*]}]
set_input_delay -clock pclk -max  3.0 [get_ports {de hsync vsync r[*] g[*] b[*]}]
set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]
set_property -dict {PACKAGE_PIN H17 IOSTANDARD LVCMOS33} [get_ports {led[0]}]
set_property -dict {PACKAGE_PIN K15 IOSTANDARD LVCMOS33} [get_ports {led[1]}]
set_property -dict {PACKAGE_PIN J13 IOSTANDARD LVCMOS33} [get_ports {led[2]}]
set_property -dict {PACKAGE_PIN N14 IOSTANDARD LVCMOS33} [get_ports {led[3]}]
