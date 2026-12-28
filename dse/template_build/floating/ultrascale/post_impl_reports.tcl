# Vitis/Vivado post-route reporting for the Versal GEMM implementation.
# Invoked by: prop=run.impl_1.STEPS.POST_ROUTE_PHYS_OPT_DESIGN.TCL.POST=./post_impl_reports.tcl
# Uses the *already open* routed, post-phys-opt full-system design; no open_project/open_run.
# Reports go to _x.<target>.<platform>/reports/link/post_impl/.
# Existing reports/link/utilization.rpt is preserved for compatibility.
#
# Individual report wall times are printed to the Vivado log and saved in
# reports/link/post_impl/report_timings.csv.
#
# Report tiers (inclusive):
#   1 = S: essential route, setup timing, utilization, DRC, QoR,  power, congestion
#   2 = A: hold timing, SLR, methodology, clocks [DEFAULT]
#   3 = B: targeted debugging / optimization
#   4 = C: potentially verbose specialist diagnostics
# To override from the shell: POST_IMPL_TIER=1 make all_strategies
# NOTE: This hook runs AFTER post-route physical optimization (requires POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED=true).

set REPORT_TIER 1
if {[info exists ::env(POST_IMPL_TIER)]} {
    set candidate $::env(POST_IMPL_TIER)
    if {[string is integer -strict $candidate] && $candidate >= 1 && $candidate <= 4} {
        set REPORT_TIER $candidate
    } else {
        puts "WARNING: Ignoring invalid POST_IMPL_TIER='$candidate' (expected 1..4)"
    }
}

# Locate _x.* from Vivado's working directory without hard-coded paths.
set here [file normalize [pwd]]
set cursor $here
set temp_dir ""
while {1} {
    if {[string match "_x.*" [file tail $cursor]]} {
        set temp_dir $cursor
        break
    }
    set parent [file dirname $cursor]
    if {$parent eq $cursor} {
        error "Post-route reports: no _x.* build directory above $here"
    }
    set cursor $parent
}

set report_dir [file join $temp_dir reports link]
set out_dir [file join $report_dir post_impl]
file mkdir $report_dir
# Do not keep stale optional reports from a previous invocation of the hook.
file delete -force $out_dir
file mkdir $out_dir

# One line per report, printed in Vivado's log AND stored as CSV.
# Flush after each report so partial results survive a failed implementation.
set timing_csv [file join $out_dir report_timings.csv]
set all_reports_start_ms [clock milliseconds]
set timing_fp [open $timing_csv w]
puts $timing_fp "report,elapsed_seconds,status"
flush $timing_fp

# Run a report against Vivado's already open design and measure wall-clock time.
# Reporting errors are logged but do not fail the implementation.
proc timed_report {path command} {
    global timing_fp out_dir
    set label [expr {[file dirname $path] eq $out_dir
        ? "post_impl/[file tail $path]" : "link/[file tail $path]"}]
    set start_ms [clock milliseconds]
    set args [concat $command [list -file $path]]
    set failed [catch {uplevel #0 $args} err]
    set seconds [expr {([clock milliseconds] - $start_ms) / 1000.0}]
    set state [expr {$failed ? "FAILED" : "OK"}]

    puts [format "INFO: REPORT_TIME: %-35s %9.3f s (%s)" $label $seconds $state]
    puts $timing_fp [format "%s,%.3f,%s" $label $seconds $state]
    flush $timing_fp

    if {$failed} {
        puts "WARNING: Could not generate $path: $err"
        file delete -force $path
    }
}

# Run only reports enabled by the selected tier.
proc run_report {tier filename command} {
    global REPORT_TIER out_dir
    if {$tier > $REPORT_TIER} { return }
    timed_report [file join $out_dir $filename] $command
}

puts "INFO: Generating post-route reports (tiers 1..$REPORT_TIER)"

# ============================================================================
# TIER 1 (S) -- CORE: keep on every implementation
# ============================================================================

# 1. Was routing completed? How many nets have errors?
run_report 1 route_status.rpt        {report_route_status}
# 2. Actual routed setup slack / critical paths at the target frequency.
run_report 1 timing_setup_summary.rpt {report_timing_summary -delay_type max -max_paths 10}
# 3. Full device (including platform) resources: DSPFP32, LUT, FF, BRAM, URAM.
run_report 1 utilization.rpt         {report_utilization -hierarchical}
# 4. Implementation DRC violations.
run_report 1 drc.rpt                 {report_drc}
# 5. Overall quality / likely timing bottleneck categories.
# run_report 1 qor_assessment.rpt      {report_qor_assessment}
# 6. Routed power estimate (NOT measured power; accuracy depends on activity).
run_report 1 power_routed.rpt        {report_power}
# 7. Congestion details: particularly helpful comparing link strategies.
run_report 1 design_congestion.rpt   {report_design_analysis -congestion}

# ============================================================================
# TIER 2 (A) -- RECOMMENDED: enable for congestion/timing/power studies
# ============================================================================

# 8. Routed hold violations / worst min-delay paths.
run_report 2 timing_hold_summary.rpt {report_timing_summary -delay_type min -max_paths 10}
# 9. Check resource balance and crossings by SLR.
run_report 2 utilization_slr.rpt     {report_utilization -slr}
# 10. Design methodology / problematic clocks, resets and constraints.
run_report 2 methodology.rpt        {report_methodology}
# 11. Clocking usage and clock routing resources.
run_report 2 clock_utilization.rpt   {report_clock_utilization}

# ============================================================================
# TIER 3 (B) -- DEBUG: enable only when optimizing a specific issue
# ============================================================================
# 12. Large fanout nets that may limit routing/timing.
run_report 3 high_fanout_nets.rpt    {report_high_fanout_nets -max_nets 100}
# 13. Excessive control sets impacting FF packing and placement.
run_report 3 control_sets.rpt       {report_control_sets -verbose}
# 14. Constraint-driven bus skew checks (may be empty without constraints).
run_report 3 bus_skew_routed.rpt    {report_bus_skew -warn_on_violation}
# 15. Complexity/hierarchy risk; useful for larger systolic arrays.
run_report 3 design_complexity.rpt  {report_design_analysis -complexity}
# 16. QoR improvement suggestions.
run_report 3 qor_suggestions.rpt    {report_qor_suggestions}
# 17. Additional QoR summary analysis (may overlap QoR assessment).
run_report 3 qor_summary.rpt        {report_design_analysis -qor_summary}

# ============================================================================
# TIER 4 (C) -- DEEP DIAGNOSTICS: most redundant/verbose; normally disabled
# ============================================================================
# 18. Detailed lists of unrouted nets (typically empty after good routing).
run_report 4 unrouted_nets.rpt      {report_route_status -route_type UNROUTED -list_all_nets}
# 19. Partially routed net lists.
run_report 4 partial_routes.rpt     {report_route_status -route_type PARTIAL -list_all_nets}
# 20. Routing conflict net lists.
run_report 4 route_conflicts.rpt    {report_route_status -route_type CONFLICTS -list_all_nets}
# 21. I/O allocation (often platform-related rather than kernel-related).
run_report 4 io.rpt                 {report_io}

set total_seconds [expr {([clock milliseconds] - $all_reports_start_ms) / 1000.0}]
puts [format "INFO: REPORT_TIME: TOTAL (all enabled reports) %.3f s" $total_seconds]
puts $timing_fp [format "TOTAL,%.3f,DONE" $total_seconds]
close $timing_fp
puts "INFO: Individual report timings saved to $timing_csv"
puts "INFO: Post-route reports finished: $out_dir (through tier $REPORT_TIER)"