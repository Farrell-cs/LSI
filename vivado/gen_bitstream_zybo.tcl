# Open post-route checkpoint and generate verified Zybo Z7-10 bitstream
set root [file normalize "."]
open_checkpoint $root/vivado/proj_zybo_z7/post_route.dcp
report_drc -file $root/vivado/drc_xc7z010clg400.rpt
write_bitstream -force $root/vivado/fpga_board_top_zybo_z7.bit
puts "Bitstream generated: $root/vivado/fpga_board_top_zybo_z7.bit"
