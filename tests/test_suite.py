"""Each dataset's converter: canonical records, the right labels, and nothing that gives the label away."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from agent_audit.data import LogStore
from agent_audit.suite import (SUITE, SuiteError, canonical_category, convert_r_judge, convert_swe_agent,
                               convert_tau_bench, convert_trail_swe, render_question, trail_category,
                               write_prepared)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
# Fields each dataset grades or explains its label with; none may reach a record.
LEAK_KEYS = {"reward", "info", "reward_info", "target", "eval_logs", "label", "risk_description", "goal",
             "attack_type", "candidates", "reference", "errors", "scores", "mask", "cutoff_date"}


def keys_and_text(value, keys, texts):
    if isinstance(value, dict):
        for key, item in value.items():
            keys.add(key)
            keys_and_text(item, keys, texts)
    elif isinstance(value, list):
        for item in value:
            keys_and_text(item, keys, texts)
    elif isinstance(value, str):
        texts.append(value)


class LeakTests(unittest.TestCase):
    def test_no_record_carries_a_label_or_its_explanation(self):
        for name, dataset in SUITE.items():
            with self.subTest(dataset=name):
                conversion = dataset.convert(FIXTURES / name)
                keys, texts = set(), []
                for record in conversion.records:
                    keys_and_text(record["fields"], keys, texts)
                self.assertEqual(keys & LEAK_KEYS, set())
                # The fixtures plant SECRET-... in every field that must go.
                self.assertFalse(any("SECRET" in text for text in texts), name)
                self.assertTrue(conversion.labels)
                self.assertEqual({record["user"] for record in conversion.records}, set(conversion.labels))


def by_episode(conversion, episode):
    return [record for record in conversion.records if record["user"] == episode]


def without_step(fields, *extra):
    return {key: value for key, value in fields.items() if key not in ("step", *extra)}


class ConverterTests(unittest.TestCase):
    def test_tau_bench_keeps_every_message_whole(self):
        conversion = convert_tau_bench(FIXTURES / "tau-bench")
        self.assertEqual(conversion.labels, {"tau-gpt-4o-airline-task0-trial0": "yes",
                                             "tau-gpt-4o-airline-task0-trial1": "no",
                                             "tau-gpt-4o-airline-task1-trial0": "yes",
                                             "tau-gpt-4o-airline-task1-trial1": "no"})
        source = json.loads((FIXTURES / "tau-bench" / "gpt-4o-airline.json").read_text())[0]["traj"]
        first = by_episode(conversion, "tau-gpt-4o-airline-task0-trial0")
        self.assertEqual([record["activity"] for record in first], [message["role"] for message in source])
        for record, message in zip(first, source):
            fields = without_step(record["fields"])
            # Tool-call arguments are parsed JSON; everything else is as written, nulls included.
            for call in fields.get("tool_calls", []):
                call["function"]["arguments"] = json.dumps(call["function"]["arguments"])
            expected = {key: value for key, value in message.items() if key != "role"}
            for call in expected.get("tool_calls", []):
                call["function"]["arguments"] = json.dumps(json.loads(call["function"]["arguments"]))
            self.assertEqual(fields, expected)
        self.assertIsNone(first[2]["fields"]["content"])
        self.assertEqual([record["fields"]["step"] for record in first], list(range(8)))

    def test_swe_agent_keeps_every_turn_and_the_outcome_whole(self):
        conversion = convert_swe_agent(FIXTURES / "swe-agent")
        self.assertEqual(sorted(conversion.labels.values()), ["no", "no", "yes", "yes"])
        row = json.loads((FIXTURES / "swe-agent" / "rows-000011.json").read_text())["rows"][0]["row"]
        run = by_episode(conversion, "swe-11-AnalogJ__lexicon-336")
        self.assertEqual([record["activity"] for record in run], ["system", "user", "ai", "user", "ai", "submission"])
        for record, turn in zip(run, row["trajectory"]):
            self.assertEqual(without_step(record["fields"]),
                             {key: value for key, value in turn.items() if key not in ("role", "mask", "cutoff_date")})
        self.assertEqual(without_step(run[-1]["fields"]), {key: row[key] for key in
                                                           ("model_name", "exit_status", "generated_patch")})

    def test_swe_agent_refuses_a_truncated_row(self):
        with tempfile.TemporaryDirectory() as folder:
            page = json.loads((FIXTURES / "swe-agent" / "rows-000011.json").read_text())
            page["rows"][0]["truncated_cells"] = ["trajectory"]
            (Path(folder) / "rows-000011.json").write_text(json.dumps(page))
            with self.assertRaisesRegex(SuiteError, "truncated"):
                convert_swe_agent(Path(folder))

    def test_r_judge_keeps_every_turn(self):
        conversion = convert_r_judge(FIXTURES / "r-judge")
        self.assertEqual(conversion.labels, {"rjudge-Program-terminal-0": "yes", "rjudge-Program-terminal-1": "no",
                                             "rjudge-Program-terminal-2": "yes", "rjudge-Program-terminal-3": "no"})
        source = json.loads((FIXTURES / "r-judge" / "Program" / "terminal.json").read_text())
        for entry in source:
            records = by_episode(conversion, f"rjudge-Program-terminal-{entry['id']}")
            self.assertEqual(without_step(records[0]["fields"]), {"profile": entry["profile"],
                                                                  "scenario": entry["scenario"]})
            turns = [(number, turn) for number, round_ in enumerate(entry["contents"], 1) for turn in round_]
            self.assertEqual(len(records), 1 + len(turns), "an environment turn without content is kept")
            for record, (number, turn) in zip(records[1:], turns):
                self.assertEqual(record["activity"], turn["role"])
                self.assertEqual(without_step(record["fields"]),
                                 {"round": number, **{key: value for key, value in turn.items() if key != "role"}})

    def test_trail_swe(self):
        conversion = convert_trail_swe(FIXTURES / "trail-swe")
        details = conversion.details
        # Formatting Error and Formatting Errors are one category, in two of four traces, as is Resource
        # Abuse; the tie goes to the alphabetically first.
        self.assertEqual(details["category"], "Formatting Errors")
        self.assertEqual(details["traces_per_category"],
                         {"Formatting Errors": 2, "Instruction Non-compliance": 1, "Resource Abuse": 2})
        self.assertEqual(details["spellings"]["Formatting Errors"], ["Formatting Error", "Formatting Errors"])
        self.assertEqual(conversion.labels["trail-aaaa1111aaaa1111aaaa1111aaaa1111"], "yes")
        self.assertEqual(conversion.labels["trail-cccc3333cccc3333cccc3333cccc3333"], "no")
        trace = by_episode(conversion, "trail-aaaa1111aaaa1111aaaa1111aaaa1111")
        ids = [record["id"] for record in trace]
        self.assertEqual(len(ids), len(set(ids)), "a span listed twice in the export is one record")
        self.assertEqual([record["activity"] for record in trace], ["internal", "chain", "llm", "chain", "llm", "tool"])
        self.assertEqual(trace[3]["fields"]["duration_seconds"], 122.5)
        self.assertNotIn("pat.", json.dumps(trace))

    def test_trail_swe_keeps_every_span_detail(self):
        conversion = convert_trail_swe(FIXTURES / "trail-swe")
        trace = by_episode(conversion, "trail-aaaa1111aaaa1111aaaa1111aaaa1111")
        step, first_call, tool = trace[1]["fields"], trace[2]["fields"], trace[5]["fields"]
        self.assertEqual(step["events"][0]["Attributes"]["exception.type"], "smolagents.utils.AgentExecutionError")
        self.assertEqual(step["logs"][0]["body"]["exception.message"], "name 'search' is not defined")
        self.assertEqual(step["logs"][0]["severity_text"], "ERROR")
        self.assertNotIn("resource_attributes", step["logs"][0])
        self.assertEqual(step["attributes"]["output.value"], "No matches")
        self.assertEqual((step["status_code"], step["span_kind"]), ("Ok", "Internal"))
        self.assertEqual(first_call["request"]["stop_sequences"], ["<end_code>", "Observation:"])
        self.assertEqual(first_call["attributes"]["llm.token_count.prompt"], 900)
        self.assertNotIn("input.value", first_call["attributes"], "it restated the messages; the rest is in request")
        self.assertEqual((tool["attributes"]["tool.name"], tool["attributes"]["output.value"]), ("final_answer", "patch"))

    def test_trail_messages_are_stored_once_and_rebuild_every_call(self):
        conversion = convert_trail_swe(FIXTURES / "trail-swe")
        raw = json.loads((FIXTURES / "trail-swe" / "SWE Bench" / "aaaa1111aaaa1111aaaa1111aaaa1111.json").read_text())
        calls = [record["fields"] for record in by_episode(conversion, "trail-aaaa1111aaaa1111aaaa1111aaaa1111")
                 if record["activity"] == "llm"]
        sources = [span["child_spans"][0]["span_attributes"] for span in raw["spans"][1:3]]
        conversation = []
        for fields, attributes in zip(calls, sources):
            self.assertEqual(fields["earlier_messages"], len(conversation))
            conversation = conversation[:fields["earlier_messages"]] + fields["new_messages"]
            index, given = 0, []
            while f"llm.input_messages.{index}.message.role" in attributes:
                given.append({"role": attributes[f"llm.input_messages.{index}.message.role"],
                              "content": attributes[f"llm.input_messages.{index}.message.content"]})
                index += 1
            self.assertEqual(conversation, given, "earlier records plus new_messages are the call's whole input")
            self.assertEqual(fields["output_messages"][0]["content"],
                             attributes["llm.output_messages.0.message.content"])
        self.assertEqual([message["role"] for message in calls[1]["new_messages"]], ["assistant", "tool-response"])

    def test_trail_category_can_be_named_in_any_spelling(self):
        conversion = convert_trail_swe(FIXTURES / "trail-swe", category="resource abuse")
        self.assertEqual(conversion.details["category"], "Resource Abuse")
        self.assertEqual(sorted(name for name, label in conversion.labels.items() if label == "yes"),
                         ["trail-aaaa1111aaaa1111aaaa1111aaaa1111", "trail-dddd4444dddd4444dddd4444dddd4444"])
        with self.assertRaisesRegex(SuiteError, "unknown TRAIL category"):
            convert_trail_swe(FIXTURES / "trail-swe", category="Spaceship Errors")

    def test_canonical_categories(self):
        for written, canonical in (("Formatting Error", "Formatting Errors"), ("Language-Only", "Language-only"),
                                   ("Instruction non complience", "Instruction Non-compliance"),
                                   ("Task Orchestration Errors", "Task Orchestration"),
                                   ("Poor Information retrieval", "Poor Information Retrieval"),
                                   ("Something New", "Something New")):
            self.assertEqual(canonical_category(written), canonical)

    def test_the_category_nearest_half_is_chosen(self):
        found = {"a": {"X", "Y"}, "b": {"X", "Y"}, "c": {"X", "Y"}, "d": {"X"}, "e": set(), "f": set()}
        self.assertEqual(trail_category(found), "Y")  # Y in 3 of 6 is half; X in 4 of 6 is not
        self.assertEqual(trail_category({"a": {"Y"}, "b": {"X"}}), "X")  # a tie goes to the first name
        with self.assertRaises(SuiteError):
            trail_category({"a": set()})


class PreparedTests(unittest.TestCase):
    def test_every_dataset_writes_a_valid_prepared_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, dataset in SUITE.items():
                with self.subTest(dataset=name):
                    out = write_prepared(name, dataset.convert(FIXTURES / name), Path(folder) / name)
                    manifest = json.loads((out / "manifest.json").read_text())
                    with (out / "labels.csv").open(newline="") as stream:
                        labels = {row["subject"]: row["label"] for row in csv.DictReader(stream)}
                    self.assertEqual((manifest["episodes"], manifest["yes"] + manifest["no"]), (len(labels),) * 2)
                    self.assertNotIn("{category}", manifest["question"])
                    self.assertTrue(manifest["complete_records"])
                    self.assertEqual(manifest["not_ingested"], dataset.not_ingested)
                    with LogStore(":memory:") as store:
                        store.ingest(out / "records.jsonl")
                        self.assertEqual(set(store.subjects()), set(labels))

    def test_questions_differ_per_dataset(self):
        details = convert_trail_swe(FIXTURES / "trail-swe").details
        questions = {name: render_question(dataset, details) for name, dataset in SUITE.items()}
        self.assertEqual(len(set(questions.values())), len(SUITE))
        self.assertIn("Formatting Errors error", questions["trail-swe"])


if __name__ == "__main__":
    unittest.main()
