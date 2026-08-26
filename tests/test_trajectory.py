import json
import unittest

from budgetrag.environment.episode import EpisodeState
from budgetrag.environment.loop import step_from_text
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import build_document_record
from budgetrag.trajectories.schema import Trajectory
from budgetrag.trajectories.serialization import trajectory_from_payload


class TrajectoryTest(unittest.TestCase):
    def setUp(self) -> None:
        document = build_document_record(
            "Ed Wood",
            ["Ed Wood was an American filmmaker."],
        )
        self.index = BM25Index([document])
        self.initial_state = EpisodeState.start(
            "Who was Ed Wood?",
            max_search_calls=1,
        )

    def build_complete_trajectory(self) -> Trajectory:
        trajectory = Trajectory(
            sample_id="sample-001",
            top_k=1,
            initial_state=self.initial_state,
        )
        search_step = step_from_text(
            trajectory.current_state,
            '{"action":"search","query":"Ed Wood filmmaker"}',
            self.index,
            top_k=trajectory.top_k,
        )
        trajectory = trajectory.append(search_step)
        assert search_step.observation is not None
        evidence_id = sorted(search_step.observation.evidence_ids)[0]
        answer_text = json.dumps(
            {
                "action": "answer",
                "answer": "An American filmmaker",
                "evidence": [evidence_id],
            }
        )
        answer_step = step_from_text(
            trajectory.current_state,
            answer_text,
            self.index,
            top_k=trajectory.top_k,
        )
        return trajectory.append(answer_step)

    def test_records_complete_traceable_search_answer_trajectory(self) -> None:
        trajectory = self.build_complete_trajectory()

        payload = trajectory.to_payload()
        search_step = payload["steps"][0]  # type: ignore[index]
        evidence = search_step["observation"]["documents"][0]["sentences"][0]  # type: ignore[index]

        self.assertTrue(trajectory.is_terminated)
        self.assertEqual(len(trajectory.steps), 2)
        self.assertEqual(search_step["outcome"], "searched")  # type: ignore[index]
        self.assertEqual(evidence["text"], "Ed Wood was an American filmmaker.")
        self.assertIn(
            evidence["evidence_id"],
            payload["final_state"]["cited_evidence"],  # type: ignore[index]
        )

    def test_serializes_deterministically_and_round_trips_as_json_data(self) -> None:
        trajectory = self.build_complete_trajectory()

        first = trajectory.to_json()
        second = trajectory.to_json()

        self.assertEqual(first, second)
        self.assertEqual(json.loads(first), trajectory.to_payload())

    def test_append_returns_new_trajectory_without_mutating_old_one(self) -> None:
        empty = Trajectory("sample-001", 1, self.initial_state)
        search_step = step_from_text(
            empty.current_state,
            '{"action":"search","query":"Ed Wood"}',
            self.index,
            top_k=1,
        )

        extended = empty.append(search_step)

        self.assertEqual(empty.steps, ())
        self.assertEqual(empty.current_state.current_step, 0)
        self.assertEqual(len(extended.steps), 1)
        self.assertEqual(extended.current_state.current_step, 1)

    def test_rejects_step_from_different_episode(self) -> None:
        trajectory = Trajectory("sample-001", 1, self.initial_state)
        other_state = EpisodeState.start("Different question", max_search_calls=1)
        foreign_step = step_from_text(
            other_state,
            '{"action":"answer","answer":"Guess","evidence":[]}',
            self.index,
            top_k=1,
        )

        with self.assertRaises(ValueError):
            trajectory.append(foreign_step)

    def test_rejects_append_after_termination_and_invalid_metadata(self) -> None:
        completed = self.build_complete_trajectory()
        with self.assertRaises(ValueError):
            completed.append(completed.steps[0])
        with self.assertRaises(ValueError):
            Trajectory(" ", 1, self.initial_state)
        with self.assertRaises(ValueError):
            Trajectory("sample-001", 0, self.initial_state)

    def test_strictly_rebuilds_complete_trajectory_from_payload(self) -> None:
        original = self.build_complete_trajectory()

        rebuilt = trajectory_from_payload(json.loads(original.to_json()))

        self.assertEqual(rebuilt, original)
        self.assertEqual(rebuilt.to_json(), original.to_json())

    def test_rejects_unknown_version_and_extra_field(self) -> None:
        payload = json.loads(self.build_complete_trajectory().to_json())
        payload["schema_version"] = 2
        with self.assertRaisesRegex(ValueError, "unsupported.*version"):
            trajectory_from_payload(payload)

        payload = json.loads(self.build_complete_trajectory().to_json())
        payload["future_field"] = "not understood by schema v1"
        with self.assertRaisesRegex(ValueError, "unexpected fields"):
            trajectory_from_payload(payload)

    def test_rejects_raw_text_that_disagrees_with_saved_action(self) -> None:
        payload = json.loads(self.build_complete_trajectory().to_json())
        payload["steps"][0]["raw_text"] = (  # type: ignore[index]
            '{"action":"search","query":"different query"}'
        )

        with self.assertRaisesRegex(ValueError, "raw_text.*saved action"):
            trajectory_from_payload(payload)

    def test_rejects_tampered_step_and_final_state(self) -> None:
        payload = json.loads(self.build_complete_trajectory().to_json())
        payload["steps"][0]["step_index"] = 99  # type: ignore[index]
        with self.assertRaisesRegex(ValueError, "step_index.*inconsistent"):
            trajectory_from_payload(payload)

        payload = json.loads(self.build_complete_trajectory().to_json())
        payload["final_state"]["final_answer"] = "tampered"  # type: ignore[index]
        with self.assertRaisesRegex(ValueError, "final_state does not match"):
            trajectory_from_payload(payload)

    def test_rejects_duplicate_seen_evidence_instead_of_silently_deduplicating(
        self,
    ) -> None:
        payload = json.loads(self.build_complete_trajectory().to_json())
        seen = payload["steps"][0]["state_after"]["seen_evidence_ids"]  # type: ignore[index]
        seen.append(seen[0])

        with self.assertRaisesRegex(ValueError, "contains duplicates"):
            trajectory_from_payload(payload)


if __name__ == "__main__":
    unittest.main()
