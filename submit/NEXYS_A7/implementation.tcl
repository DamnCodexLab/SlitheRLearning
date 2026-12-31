# Signals between these three go through synchronizers or stay still long enough.
set_clock_groups -asynchronous  -group [concat [get_clocks -of_objects [get_nets {rmii early}]] [get_clocks phy]]  -group [get_clocks -of_objects [get_nets fast]]  -group [get_clocks clk]
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
set_property BITSTREAM.CONFIG.CONFIGRATE 33 [current_design]
