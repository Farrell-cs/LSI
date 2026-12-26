# Standalone Spartan-7 ZERO7 (xc7s25csga225-1) Synthesis, Implementation & Bitstream
# Uses 20 MHz crystal (B13) -> MMCME2_BASE -> 140.0 MHz (CLKFBOUT_MULT_F=56.0, CLKOUT0_DIVIDE_F=8.0, CLKS_PER_BIT=1215)
# Run with: vivado -mode batch -nojournal -nolog -source vivado/synth_spartan7.tcl

set root [file normalize "."]
set proj_dir "$root/vivado/proj_zero7_s7"
file mkdir $proj_dir

set s7_parts [get_parts -quiet xc7s25csga225-1]
if {[llength $s7_parts] == 0} {
    puts "ERROR: Target part xc7s25csga225-1 is NOT installed in this Vivado installation."
    exit 1
}

create_project -force cnn_zero7_s7 $proj_dir -part xc7s25csga225-1
add_files -fileset sources_1 -norecurse [glob $root/rtl/*.v]

set hex_files [list \
    $root/sim/hex/prog_mem.hex \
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
set_property top zero7_top [get_filesets sources_1]
update_compile_order -fileset sources_1

# Synthesis & Full Implementation (140.0 MHz via MMCM from 20 MHz crystal)
synth_design -top zero7_top -part xc7s25csga225-1 -generic CLK_FREQ_HZ=140000000 -generic CLKFBOUT_MULT_F=56.0 -generic CLKOUT0_DIVIDE_F=8.0 -generic CLKS_PER_BIT=1215
opt_design
place_design -directive Explore
phys_opt_design -directive Explore
route_design -directive Explore
phys_opt_design -directive AggressiveExplore
route_design -directive AggressiveExplore

report_utilization               -file $root/vivado/util_xc7s25csga225.rpt
report_utilization -hierarchical -file $root/vivado/util_hier_xc7s25csga225.rpt
report_timing_summary            -file $root/vivado/timing_xc7s25csga225.rpt
set_operating_conditions -airflow 0 -heatsink none -board_layers 4to7 -board small -ambient_temp 25.0
if {[file exists "$root/vivado/zero7_s7.saif"]} {
    read_saif -strip_path tb_zero7_top/dut "$root/vivado/zero7_s7.saif"
}
report_power                     -file $root/vivado/power_xc7s25csga225.rpt
report_drc                       -file $root/vivado/drc_xc7s25csga225.rpt
report_methodology               -file $root/vivado/methodology_xc7s25csga225.rpt
report_cdc                       -file $root/vivado/cdc_xc7s25csga225.rpt
write_checkpoint -force          $proj_dir/post_route.dcp
write_bitstream -force           $root/vivado/zero7_top_xc7s25.bit

puts "Spartan-7 ZERO7 post-route implementation and bitstream complete."
