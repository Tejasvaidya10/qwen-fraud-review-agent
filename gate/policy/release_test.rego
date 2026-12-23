package fraud.release_test

import data.fraud.release

test_empty_report_and_config_block if {
	not release.allow with input as {} with data.gate_config as {}
}

test_missing_config_blocks if {
	d := release.decision with input as {"report_format": "1", "reference": null} with data.gate_config as null
	d.allow == false
	codes := {v.code | some v in d.violations}
	{"THRESHOLDS_NOT_FINAL", "CONFIG_INCOMPLETE", "VERSION_NOT_PINNED"} & codes == {"THRESHOLDS_NOT_FINAL", "CONFIG_INCOMPLETE", "VERSION_NOT_PINNED"}
}

test_missing_metric_fails_its_limit if {
	some v in release.violations with input as {"metrics": {}} with data.gate_config as {"limits": [{"metric": "x", "bound": "point", "max": 1}]}
	v.message == "x (measured value) is not available; it must be at most 1."
}

test_text_is_not_a_number if {
	not release.at_least("9", 1)
	not release.at_most(null, 1)
}

test_margin_direction if {
	release.within_margin(-0.01, {"better": "higher", "max_worsening": 0.02})
	not release.within_margin(-0.03, {"better": "higher", "max_worsening": 0.02})
	release.within_margin(-0.5, {"better": "lower", "max_worsening": 0.02})
	not release.within_margin(0.03, {"better": "lower", "max_worsening": 0.02})
}

test_whole_numbers_are_readable if {
	report := json.unmarshal(`{"zero": 0.0, "one": 1.0, "ms": 60001, "part": 0.25}`)
	release.show(report.zero) == "0"
	release.show(report.one) == "1"
	release.show(report.ms) == "60001"
	release.show(report.part) == "0.2500"
	release.show(-1.0) == "-1"
}
