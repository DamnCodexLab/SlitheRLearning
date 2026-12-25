"""Export a standalone synthesizable SystemVerilog policy core and test vectors."""
from pathlib import Path
import shutil
import subprocess

import numpy as np

from fpga.dwc.controller import quantize


def literal(value, bits):
    return f"{'-' if value < 0 else ''}{bits}'sd{abs(int(value))}"


def packed_hex(values):
    return ''.join(f'{int(x) & 0xffff:04x}' for x in reversed(values))


def export_rtl(model, directory, observations):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    obs_dim, bits = model.thresholds.shape
    actions = model.actions
    lines = [
        '// Generated DWC. Observation 0 and action 0 occupy the least significant words.',
        '// Inputs: signed 16-bit, per-channel scales in model.npz. Outputs: action/32767.',
        '// One registered output stage; accepts a vector on each in_valid clock.',
        'module dwc_policy(',
        '  input wire clk, input wire rst, input wire in_valid,',
        f'  input wire [{obs_dim * 16 - 1}:0] obs,',
        f'  output reg [{actions * 16 - 1}:0] action, output reg out_valid);',
    ]
    # Frozen wiring makes every unreferenced thermometer bit dead logic.
    # Individual wires also avoid rescheduling a wide bus on every bit change.
    used = sorted(set(model.mapping[0].ravel().tolist()))
    for d in sorted({index // bits for index in used}):
        lines.append(f'wire signed [15:0] raw{d} = obs[{d * 16} +: 16];')
    for index in used:
        d, b = divmod(index, bits)
        t = model.thresholds[d, b]
        lines.append(f'wire thermo{index} = (raw{d} >= {literal(t, 17)});')
    previous = None
    for layer, (mapping, tables) in enumerate(zip(model.mapping, model.tables)):
        name = f'layer{layer}'
        for i, (wires, table) in enumerate(zip(mapping, tables)):
            init = sum(int(value) << addr for addr, value in enumerate(table))
            address = ', '.join(f'thermo{int(w)}' if layer == 0 else f'{previous}_{int(w)}'
                                for w in reversed(wires))
            lines.extend([f"localparam [63:0] T{layer}_{i} = 64'h{init:016x};",
                          f'wire {name}_{i} = T{layer}_{i}[{{{address}}}];'])
        previous = name
    group = len(model.tables[-1]) // actions
    for d, rom in enumerate(model.rom):
        # Balanced popcount tree, zero-padding the leaves if needed.
        size = 1 << (group - 1).bit_length()
        for i in range(size):
            source = f'{previous}_{d * group + i}' if i < group else "1'b0"
            lines.append(f'wire p{d}_0_{i} = {source};')
        level = 0
        while size > 1:
            for i in range(size // 2):
                lines.append(f'wire [{level+1}:0] p{d}_{level+1}_{i} = '
                             f'{{1\'b0, p{d}_{level}_{2*i}}} + '
                             f'{{1\'b0, p{d}_{level}_{2*i+1}}};')
            size //= 2
            level += 1
        lines.extend([f'function [15:0] decode{d};', '  input integer count;',
                      '  begin case (count)'])
        lines.extend(f"    {i}: decode{d} = 16'h{int(v) & 0xffff:04x};"
                     for i, v in enumerate(rom))
        lines.extend([f"    default: decode{d} = 16'h0000;",
                      '  endcase end', 'endfunction'])
    lines.extend(['always @(posedge clk) begin', '  if (rst) begin',
                  "    action <= '0; out_valid <= 1'b0;", '  end else begin',
                  '    out_valid <= in_valid;', '    if (in_valid) begin'])
    for d in range(actions):
        lines.append(f'      action[{d*16} +: 16] <= decode{d}(p{d}_{level}_0);')
    lines.extend(['    end', '  end', 'end', 'endmodule', ''])
    (directory / 'dwc_policy.sv').write_text('\n'.join(lines))
    (directory / 'synth.tcl').write_text('''# Run from this directory; optional argument selects the exact FPGA part.
set part xc7a100tcsg324-1
if {$argc > 0} { set part [lindex $argv 0] }
read_verilog -sv dwc_policy.sv
synth_design -top dwc_policy -part $part -mode out_of_context
create_clock -name clk -period 10.000 [get_ports clk]
opt_design
place_design
phys_opt_design
route_design
report_utilization -file utilization.rpt
report_timing_summary -file timing.rpt
write_checkpoint dwc_policy_routed.dcp
''')

    q = quantize(observations, model.scale)
    expected = model.predict_quantized(q)
    (directory / 'inputs.hex').write_text('\n'.join(map(packed_hex, q)) + '\n')
    (directory / 'outputs.hex').write_text('\n'.join(map(packed_hex, expected)) + '\n')
    tb = f'''`timescale 1ns/1ps
module tb;
reg clk=0; always #5 clk=~clk;
reg rst=1, in_valid=0;
reg [{obs_dim*16-1}:0] obs=0;
wire [{actions*16-1}:0] action;
wire out_valid;
reg [{obs_dim*16-1}:0] inputs [0:{len(q)-1}];
reg [{actions*16-1}:0] outputs [0:{len(q)-1}];
integer i;
dwc_policy dut(clk,rst,in_valid,obs,action,out_valid);
initial begin
  $readmemh("inputs.hex",inputs); $readmemh("outputs.hex",outputs);
  @(posedge clk); #1;
  if (out_valid !== 0) $fatal(1,"Reset failed");
  @(negedge clk); rst=0;
  for (i=0; i<{len(q)}; i=i+1) begin
    @(negedge clk); in_valid=1; obs=inputs[i];
    @(posedge clk); #1;
    if (out_valid !== 1 || action !== outputs[i])
      $fatal(1,"Mismatch vector %0d: got %h expected %h",i,action,outputs[i]);
    @(negedge clk); in_valid=0;
    @(posedge clk); #1;
    if (out_valid !== 0 || action !== outputs[i]) $fatal(1,"Idle failed");
  end
  // Consecutive valid inputs must also produce consecutive registered outputs.
  for (i=0; i<{len(q)}; i=i+1) begin
    @(negedge clk); in_valid=1; obs=inputs[i];
    @(posedge clk); #1;
    if (out_valid !== 1 || action !== outputs[i]) $fatal(1,"Streaming failed %0d",i);
  end
  @(negedge clk); rst=1;
  @(posedge clk); #1;
  if (out_valid !== 0 || action !== 0) $fatal(1,"Reset after data failed");
  $display("PASS: {len(q)} vectors, reset, idle and streaming"); $finish;
end
endmodule
'''
    (directory / 'tb.sv').write_text(tb)
    return len(q)


def simulate(directory):
    missing = [name for name in ('iverilog', 'vvp') if shutil.which(name) is None]
    if missing:
        raise RuntimeError(f"RTL simulation requires PATH tools: {', '.join(missing)}")
    directory = Path(directory).resolve()
    for command in (['iverilog', '-g2012', '-s', 'tb', '-o', 'simulation',
                     'dwc_policy.sv', 'tb.sv'], ['vvp', 'simulation']):
        result = subprocess.run(command, cwd=directory, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"{command[0]} failed:\n{result.stdout}\n{result.stderr}")
    return result.stdout.strip()
