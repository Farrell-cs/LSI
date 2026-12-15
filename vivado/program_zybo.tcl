# Auto-connect to Digilent Zybo Z7-10 via JTAG and program fpga_board_top_zybo_z7.bit
# Run with: vivado -mode batch -nojournal -nolog -source vivado/program_zybo.tcl

set root [file normalize "."]
set bit_file "$root/vivado/fpga_board_top_zybo_z7.bit"

if {![file exists $bit_file]} {
    puts "ERROR: Bitstream not found at $bit_file"
    exit 1
}

open_hw_manager
connect_hw_server -allow_non_jtag
open_hw_target

set devs [get_hw_devices xc7z010*]
if {[llength $devs] == 0} {
    puts "ERROR: No xc7z010 JTAG device detected. Check Zybo Z7-10 USB power/JTAG cable and JP5 jumper."
    close_hw_target
    disconnect_hw_server
    close_hw_manager
    exit 1
}

set dev [lindex $devs 0]
current_hw_device $dev
refresh_hw_device -update_hw_probes false $dev
set_property PROGRAM.FILE $bit_file $dev
program_hw_devices $dev
refresh_hw_device $dev

puts "SUCCESS: Programmed $bit_file onto $dev"
close_hw_target
disconnect_hw_server
close_hw_manager
