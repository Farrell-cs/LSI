# Standalone Spartan-7 (ZERO7 board: xc7s25csga225-1) Synthesis & Implementation
# Target: xc7s25csga225-1 @ 100 MHz (CLKS_PER_BIT = 868 -> 115,200 bps)
# Run with: vivado -mode batch -source vivado/synth_spartan7.tcl

set root [file normalize "."]
set proj_dir "$root/vivado/proj_zero7_s7"
file mkdir $proj_dir

set s7_parts [get_parts -quiet xc7s25csga225-1]
if {[llength $s7_parts] == 0} {
    puts "ERROR: Target part xc7s25csga225-1 is NOT installed in this Vivado installation."
    puts "Installed 7-series / Zynq parts sample: [lrange [get_parts -quiet xc7*] 0 19]"
    exit 1
}

create_project -force cnn_zero7_s7 $proj_dir -part xc7s25csga225-1
add_files -fileset sources_1 -norecurse [glob $root/rtl/*.v]

set hex_files [list \
    $root/sim/hex/conv_weights.hex \
    $root/sim/hex/conv_biases.hex \
    $root/sim/hex/fc_ee_weights.hex \
    $root/sim/hex/fc_ee_biases.hex \
    $root/sim/hex/fc_deep_weights.hex \
    $root/sim/hex/fc_deep_biases.hex \
]
add_files -fileset sources_1 -norecurse $hex_files
set_property file_type {Memory Initialization Files} [get_files -of_objects [get_filesets sources_1] *.hex]

add_files -fileset constrs_1 -norecurse $root/vivado/zero7_s7.xdc
set_property top fpga_board_top [get_filesets sources_1]
update_compile_order -fileset sources_1

# Synthesis & Full Implementation
synth_design -top fpga_board_top -part xc7s25csga225-1 -generic CLKS_PER_BIT=868
opt_design
place_design
phys_opt_design
route_design

report_utilization               -file $root/vivado/util_xc7s25csga225.rpt
report_utilization -hierarchical -file $root/vivado/util_hier_xc7s25csga225.rpt
report_timing_summary            -file $root/vivado/timing_xc7s25csga225.rpt
report_power                     -file $root/vivado/power_xc7s25csga225.rpt
write_checkpoint -force          $proj_dir/post_route.dcp

puts "Spartan-7 ZERO7 post-route implementation complete. Reports saved to ./vivado/"
