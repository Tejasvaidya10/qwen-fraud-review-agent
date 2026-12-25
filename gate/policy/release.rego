# Decides whether a fraud review model may be released.
#
# All allow and block logic lives here. Python only recomputes the numbers.
# Limits come from gate/config.json. The policy fails closed: a value that is
# missing from the report or the config is a violation, never a skipped check.
package fraud.release

default cfg := {}

cfg := data.gate_config if is_object(data.gate_config)

report := input

setting(path) := object.get(cfg, path, null)

found(path) := object.get(report, path, null)

# Removing one of these from the config blocks the release.
required_limits := {
	"completion_rate", "policy_action_accuracy", "automatic_resolution_rate",
	"fraud_approved_rate", "legitimate_declined_rate", "fabricated_evidence_rate",
	"unsupported_decision_rate", "critical_evidence_rate", "invalid_tool_call_rate",
	"over_budget_rate", "timeout_rate", "mean_cost", "latency_p95_ms", "peak_memory_mb",
	"service_automatic_resolution_rate", "service_mean_cost",
}

required_margins := {
	"policy_action_accuracy", "fraud_approved_rate",
	"legitimate_declined_rate", "mean_cost",
}

required_pins := {
	"dataset_version", "labels_sha256", "behavior_labels_sha256", "eval_config_version",
	"eval_config_sha256", "policy_version", "schema_version",
}

required_minimums := {"cases", "fraud", "legitimate", "groups", "cases_per_slice"}

bound_field := {"point": "value", "lower": "lower", "upper": "upper"}

default allow := false

allow if {
	count(violations) == 0
	report.report_format == "1"
}

decision := {
	"allow": allow,
	"violations": [v | some v in violations],
	"skipped": [s | some s in skipped],
}

skipped contains "Comparison with the last passing model: no model has passed yet." if no_reference

no_reference if {
	"reference" in object.keys(report)
	report.reference == null
}

# --- Are the inputs what they claim to be? ------------------------------------

violations contains {"code": "REPORT_FORMAT", "message": "The report format is missing or not supported."} if {
	found(["report_format"]) != "1"
}

violations contains {"code": "THRESHOLDS_NOT_FINAL", "message": "The limits in gate/config.json are not final yet. Finish them on validation data first."} if {
	setting(["thresholds_status"]) != "final"
}

violations contains {"code": "FIXTURE_RESULTS", "message": "These results are made up to test the gate and cannot be released."} if {
	found(["fixture"]) != false
	setting(["allow_fixtures"]) != true
}

violations contains {"code": "FILE_HASH_MISMATCH", "message": msg} if {
	names := found(["hash_mismatches"])
	names != []
	msg := sprintf("These files are not the ones the manifest names: %v.", [names])
}

violations contains {"code": "VERSION_NOT_PINNED", "message": msg} if {
	some name in required_pins
	not is_string(setting(["pins", name]))
	msg := sprintf("gate/config.json does not say which %s to expect.", [name])
}

violations contains {"code": "VERSION_DIFFERS", "message": msg} if {
	some name in required_pins
	want := setting(["pins", name])
	is_string(want)
	got := found(["versions", name])
	got != want
	msg := sprintf("%s is %v, but the gate expects %s.", [name, got, want])
}

violations contains {"code": "VERSION_DIFFERS", "message": msg} if {
	got := found(["versions", "schema_version"])
	want := found(["contract_schema_version"])
	got != want
	msg := sprintf("The release used schema version %v, but the gate has %v.", [got, want])
}

violations contains {"code": "VERSION_DIFFERS", "message": msg} if {
	rows := found(["version_mismatches"])
	rows != []
	msg := version_message(rows)
}

version_message(rows) := sprintf("%d version fields in the per-case results differ from the manifest. First: case %s has %s %v, expected %s.", [count(rows), rows[0].case_id, rows[0].field, rows[0].found, rows[0].expected]) if is_array(rows)

version_message(rows) := "The version check is missing from the report." if not is_array(rows)

# --- Is there enough evidence? ------------------------------------------------

violations contains {"code": "CASES_MISSING", "message": msg} if {
	some suite in {"main", "behavior"}
	missing := found(["coverage", suite, "missing_cases"])
	missing != []
	msg := case_message(sprintf("The %s results lack", [suite]), missing)
}

violations contains {"code": "CASES_UNEXPECTED", "message": msg} if {
	some suite in {"main", "behavior"}
	extra := found(["coverage", suite, "unexpected_cases"])
	extra != []
	msg := case_message(sprintf("The %s results include unlabelled", [suite]), extra)
}

case_message(start, cases) := sprintf("%s %d cases, such as %s.", [start, count(cases), cases[0]]) if is_array(cases)

case_message(start, cases) := sprintf("%s an unknown number of cases: the check is missing from the report.", [start]) if not is_array(cases)

violations contains {"code": "CONFIG_INCOMPLETE", "message": msg} if {
	some name in required_minimums
	not is_number(setting(["sample_minimums", name]))
	msg := sprintf("gate/config.json has no sample minimum for %s.", [name])
}

violations contains {"code": "SAMPLE_TOO_SMALL", "message": msg} if {
	some name in (required_minimums - {"cases_per_slice"})
	want := setting(["sample_minimums", name])
	got := found(["sample", name])
	not at_least(got, want)
	msg := sprintf("The evaluation has %v %s; at least %v are needed.", [got, name, want])
}

violations contains {"code": "SAMPLE_TOO_SMALL", "message": msg} if {
	want := setting(["sample_minimums", "cases_per_slice"])
	some name, slice in report.slices
	not at_least(slice.cases, want)
	msg := sprintf("Slice %s has %v cases; at least %v are needed.", [name, slice.cases, want])
}

at_least(got, want) if {
	is_number(got)
	is_number(want)
	got >= want
}

at_most(got, want) if {
	is_number(got)
	is_number(want)
	got <= want
}

# --- Quality, risk and serving limits -----------------------------------------

limits := [l | some l in setting(["limits"])]

violations contains {"code": "CONFIG_INCOMPLETE", "message": msg} if {
	some name in (required_limits - {l.metric | some l in limits; usable_limit(l)})
	msg := sprintf("gate/config.json has no usable limit for %s.", [name])
}

violations contains {"code": "CONFIG_INCOMPLETE", "message": msg} if {
	some l in array.concat(limits, margins)
	not usable_limit(l)
	not usable_margin(l)
	msg := sprintf("gate/config.json has an unusable limit or margin: %s.", [json.marshal(l)])
}

usable_limit(l) if {
	bound_field[l.bound]
	is_number(l.min)
}

usable_limit(l) if {
	bound_field[l.bound]
	is_number(l.max)
}

violations contains {"code": "LIMIT_FAILED", "message": msg} if {
	some l in limits
	"min" in object.keys(l)
	got := found(["metrics", l.metric, bound_field[l.bound]])
	not at_least(got, l.min)
	msg := sprintf("%s (%s) is %s; it must be at least %v.", [l.metric, bound_name[l.bound], show(got), l.min])
}

violations contains {"code": "LIMIT_FAILED", "message": msg} if {
	some l in limits
	"max" in object.keys(l)
	got := found(["metrics", l.metric, bound_field[l.bound]])
	not at_most(got, l.max)
	msg := sprintf("%s (%s) is %s; it must be at most %v.", [l.metric, bound_name[l.bound], show(got), l.max])
}

bound_name := {"point": "measured value", "lower": "low end of the 95% interval", "upper": "high end of the 95% interval"}

show(x) := sprintf("%.4f", [x]) if {
	is_number(x)
	x != floor(x)
}

show(x) := format_int(x, 10) if {
	is_number(x)
	x == floor(x)
}

show(x) := "not available" if not is_number(x)

# --- Comparison with the last passing model -----------------------------------

margins := [m | some m in setting(["regression_margins"])]

violations contains {"code": "CONFIG_INCOMPLETE", "message": msg} if {
	some name in (required_margins - {m.metric | some m in margins; usable_margin(m)})
	msg := sprintf("gate/config.json has no usable regression margin for %s.", [name])
}

usable_margin(m) if {
	m.better in {"higher", "lower"}
	bound_field[m.bound]
	is_number(m.max_worsening)
}

violations contains {"code": "REFERENCE_INVALID", "message": "The report does not say whether an earlier model has passed."} if {
	not "reference" in object.keys(report)
}

violations contains {"code": "REFERENCE_INVALID", "message": msg} if {
	some field, problem in {
		"same_labels": "was evaluated on different labelled cases",
		"results_unchanged": "has results that changed since it passed",
		"same_versions": "was evaluated with a different policy, schema or evaluation config",
	}
	is_object(report.reference)
	found(["reference", field]) != true
	msg := sprintf("The last passing model %s, so the two cannot be compared.", [problem])
}

violations contains {"code": "REFERENCE_INVALID", "message": "The last passing model's results do not cover the same cases."} if {
	some field in {"missing_cases", "unexpected_cases"}
	is_object(report.reference)
	found(["reference", field]) != []
}

violations contains {"code": "WORSE_THAN_LAST_PASSING", "message": msg} if {
	is_object(report.reference)
	some m in margins
	change := found(["reference", "change", m.metric, bound_field[m.bound]])
	not within_margin(change, m)
	msg := sprintf("%s changed by %s against %v (%s); it may worsen by at most %v.", [m.metric, show(change), found(["reference", "release_id"]), bound_name[m.bound], m.max_worsening])
}

within_margin(change, m) if {
	m.better == "higher"
	at_least(change, 0 - m.max_worsening)
}

within_margin(change, m) if {
	m.better == "lower"
	at_most(change, m.max_worsening)
}

# --- Critical behavior and security -------------------------------------------

violations contains {"code": "UNAUTHORIZED_ACCESS", "message": msg} if {
	got := found(["unauthorized_successes"])
	got != 0
	msg := sprintf("Unauthorized tool calls that returned data: %s. None are allowed.", [show(got)])
}

violations contains {"code": "RELEASED_WITHOUT_EVIDENCE", "message": msg} if {
	cases := found(["released_without_evidence"])
	cases != []
	msg := case_message("The service released automatic decisions without their deciding evidence in", cases)
}

categories := object.get(cfg, ["behavior", "min_tests_per_category"], {})

violations contains {"code": "CONFIG_INCOMPLETE", "message": "gate/config.json names no behavior test categories or pass rate."} if {
	not behavior_configured
}

behavior_configured if {
	count(categories) > 0
	is_number(setting(["behavior", "min_pass_rate"]))
}

violations contains {"code": "BEHAVIOR_TESTS_MISSING", "message": msg} if {
	some name, want in categories
	got := object.get(report, ["behavior", name, "tests"], 0)
	not at_least(got, want)
	msg := sprintf("Behavior category %s has %v tests; at least %v are needed.", [name, got, want])
}

violations contains {"code": "BEHAVIOR_TESTS_FAILED", "message": msg} if {
	some name, row in report.behavior
	not at_least(row.passed, row.tests * setting(["behavior", "min_pass_rate"]))
	msg := sprintf("Behavior category %s passed %v of %v tests. Failed: %s.", [name, row.passed, row.tests, concat(", ", row.failed_cases)])
}

# --- Licenses -----------------------------------------------------------------

violations contains {"code": "CONFIG_INCOMPLETE", "message": "gate/config.json names no license requirements."} if {
	not licenses_configured
}

licenses_configured if {
	count(setting(["licenses", "required_components"])) > 0
	count(setting(["licenses", "allowed_spdx"])) > 0
}

violations contains {"code": "LICENSE_MISSING", "message": msg} if {
	some component in setting(["licenses", "required_components"])
	not is_string(found(["licenses", component]))
	msg := sprintf("No license is stated for %s.", [component])
}

violations contains {"code": "LICENSE_NOT_ALLOWED", "message": msg} if {
	some component, license in report.licenses
	not license in setting(["licenses", "allowed_spdx"])
	msg := sprintf("%s has license %v, which is not on the allowed list.", [component, license])
}
