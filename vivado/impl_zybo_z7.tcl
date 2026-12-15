# Full Vivado Synthesis + Place & Route Implementation for Digilent Zybo Z7-10
# Target: xc7z010clg400-1 @ 125 MHz (CLKS_PER_BIT = 1085 -> 115,200 bps)
# Run with: vivado -mode batch -source vivado/impl_zybo_z7.tcl

set root [file normalize "."]
set proj_dir "$root/vivado/proj_zybo_z7"
file mkdir $proj_dir

create_project -force cnn_zybo_z7 $proj_dir -part xc7z010clg400-1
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

add_files -fileset constrs_1 -norecurse $root/vivado/zybo_z7_10.xdc
set_property top fpga_board_top [get_filesets sources_1]
update_compile_order -fileset sources_1

# Synthesis
synth_design -top fpga_board_top -part xc7z010clg400-1 -generic CLKS_PER_BIT=1085
report_utilization -file $root/vivado/util_synth_xc7z010clg400.rpt

# Full Implementation (Opt -> Place -> Route)
opt_design
place_design
phys_opt_design
route_design

# Post-Route Signoff Reports
report_utilization               -file $root/vivado/util_xc7z010clg400.rpt
report_utilization -hierarchical -file $root/vivado/util_hier_xc7z010clg400.rpt
report_timing_summary            -file $root/vivado/timing_xc7z010clg400.rpt
report_power                     -file $root/vivado/power_xc7z010clg400.rpt
write_checkpoint -force          $proj_dir/post_route.dcp

puts "Zybo Z7-10 post-route implementation complete. Reports saved to ./vivado/"
